"""H8.1: lemma против raw на формуле v1. Дефолт агента не переключает.

Этап 1 не принимает гипотезу. См. RESEARCH.md §9f.
"""

from __future__ import annotations

import copy
import time
from typing import Any, Mapping

import numpy as np
import pandas as pd

from src.metrics import auroc
from src.rag.agent import RagAgent
from src.rag.confidence import CANONICAL_PROBES, PROBE_GROUP
from src.rag.kb import load_eval, load_nearmiss, load_probes

HARD_GROUPS = frozenset({"pdn_other", "faq_like"})


def _bars(params: Mapping[str, Any]) -> dict[str, float]:
    cfg = params["rag"]["h81"]
    return {
        "delta_auroc_min": float(cfg["delta_auroc_min"]),
        "hit_at_1_min": float(cfg["hit_at_1_min"]),
        "hit_at_5_required": float(cfg["hit_at_5_required"]),
        "mean_gap_min": float(cfg["mean_gap_min"]),
        "hard_auroc_floor": float(cfg["hard_auroc_floor"]),
    }


def _agent(params: Mapping[str, Any], *, lemmatize: bool) -> RagAgent:
    cfg = copy.deepcopy(dict(params))
    cfg.setdefault("rag", {})
    cfg["rag"]["lemmatize"] = bool(lemmatize)
    cfg["rag"]["embedder"] = "hashing"
    return RagAgent.from_files(embedder="hashing", params=cfg)


def _rows(agent: RagAgent) -> list[dict[str, Any]]:
    gold = load_eval()
    probes = load_probes()
    if [q["query"] for q in probes] != list(CANONICAL_PROBES):
        raise RuntimeError("пробы разошлись с каноническим списком")
    out: list[dict[str, Any]] = []

    def add(query: str, *, split: str, answerable: bool, gold_ids: list[str], probe_group: str, pair_id: str, role: str) -> None:
        t0 = time.perf_counter()
        ret = agent.retrieve(query)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        top1 = ret.hits[0].chunk.id if ret.hits else ""
        ids = [h.chunk.id for h in ret.hits]
        hit1 = bool(gold_ids) and top1 in set(gold_ids)
        hit5 = bool(gold_ids) and bool(set(gold_ids) & set(ids))
        out.append(
            {
                "split": split,
                "query": query,
                "answerable": bool(answerable),
                "probe_group": probe_group,
                "pair_id": pair_id,
                "role": role,
                "gold_id": str(gold_ids[0]) if gold_ids else "",
                "p": float(ret.p_hat),
                "coverage": float(ret.features.get("coverage", 0.0)),
                "uncovered": float(ret.features.get("uncovered", 0.0)),
                "n_leftover": float(ret.features.get("n_leftover", 0.0)),
                "top1": top1,
                "hit1": hit1,
                "hit5": hit5,
                "retrieve_ms": elapsed_ms,
            }
        )

    for q in gold:
        add(q["query"], split="gold", answerable=True, gold_ids=list(q["gold_ids"]), probe_group="", pair_id="", role="")
    for i, q in enumerate(probes):
        add(q["query"], split="probe", answerable=False, gold_ids=[], probe_group=PROBE_GROUP[i], pair_id="", role="")
    for item in load_nearmiss():
        add(
            item["query"],
            split="nearmiss",
            answerable=bool(item["answerable"]),
            gold_ids=list(item["gold_ids"]),
            probe_group="",
            pair_id=str(item["pair_id"]),
            role=str(item["role"]),
        )
    return out


def paired_delta_ci(y: np.ndarray, s_new: np.ndarray, s_old: np.ndarray, *, n_boot: int, seed: int = 42) -> dict[str, Any]:
    point = float(auroc(y, s_new) - auroc(y, s_old))
    rng = np.random.default_rng(seed)
    n = len(y)
    draws = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        ix = rng.integers(0, n, n)
        draws[i] = auroc(y[ix], s_new[ix]) - auroc(y[ix], s_old[ix])
    lo, hi = np.nanquantile(draws, [0.025, 0.975])
    return {
        "auroc_new": float(auroc(y, s_new)),
        "auroc_old": float(auroc(y, s_old)),
        "delta": point,
        "ci95": [float(lo), float(hi)],
        "ci_note": "парный bootstrap, один индекс ресемпла, seed 42",
    }


def _frame_y(raw: pd.DataFrame, lemma: pd.DataFrame, mask: pd.Series) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y = raw.loc[mask, "answerable"].to_numpy(dtype=bool)
    return y, lemma.loc[mask, "p"].to_numpy(dtype=float), raw.loc[mask, "p"].to_numpy(dtype=float)


def stage1_from_frames(raw: pd.DataFrame, lemma: pd.DataFrame, params: Mapping[str, Any]) -> dict[str, Any]:
    bars = _bars(params)
    n_boot = int(params["policy"]["n_boot"])
    if len(raw) != len(lemma) or not (raw["query"].to_numpy() == lemma["query"].to_numpy()).all():
        raise RuntimeError("raw и lemma разошлись по запросам")
    core = raw["split"].isin(["gold", "probe"])
    gold = core & (raw["split"] == "gold")
    probe = core & (raw["split"] == "probe")
    pooled = gold | (probe & (raw["probe_group"] != "garbage"))
    hard = gold | (probe & raw["probe_group"].isin(list(HARD_GROUPS)))
    y_p, s_l, s_r = _frame_y(raw, lemma, pooled)
    y_h, h_l, h_r = _frame_y(raw, lemma, hard)
    pack_p = paired_delta_ci(y_p, s_l, s_r, n_boot=n_boot)
    pack_h = paired_delta_ci(y_h, h_l, h_r, n_boot=n_boot)
    gold_n = int(gold.sum())
    hit1 = float(lemma.loc[gold, "hit1"].mean()) if gold_n else float("nan")
    hit5 = float(lemma.loc[gold, "hit5"].mean()) if gold_n else float("nan")
    gap = float(lemma.loc[gold, "p"].mean() - lemma.loc[probe, "p"].mean())
    gap_raw = float(raw.loc[gold, "p"].mean() - raw.loc[probe, "p"].mean())
    a_pass = pack_p["delta"] >= bars["delta_auroc_min"] and pack_p["ci95"][0] > 0.0
    b_pass = pack_h["delta"] >= bars["delta_auroc_min"]
    c_pass = hit1 >= bars["hit_at_1_min"]
    c2_pass = hit5 == bars["hit_at_5_required"]
    d_pass = gap >= bars["mean_gap_min"]
    flags = {"a": a_pass, "b": b_pass, "c": c_pass, "c2": c2_pass, "d": d_pass}
    hard_hit5 = hit5 < bars["hit_at_5_required"]
    hard_floor = pack_h["auroc_new"] < bars["hard_auroc_floor"]
    hard_both = pack_p["delta"] < 0.0 and not d_pass
    changed = raw.loc[gold, "uncovered"].to_numpy() != lemma.loc[gold, "uncovered"].to_numpy()
    med_ms = float(np.median(lemma.loc[gold, "retrieve_ms"].to_numpy(dtype=float)))
    return {
        "hypothesis": "H8.1",
        "stage": 1,
        "stage1_is_confirmation": False,
        "accept": False,
        "stage1_necessary_ok": all(flags.values()),
        "accept_blocked_reason": (
            "этап 1 не держит необходимые условия"
            if not all(flags.values())
            else "слепой этап 2 не собран: этот чат видел скоры"
        ),
        "agent_version": str(params["rag"]["p_hat"]["version"]),
        "default_lemmatize": bool(params["rag"].get("lemmatize", False)),
        "bars": bars,
        "pooled": pack_p,
        "hard": pack_h,
        "hit_at_1": hit1,
        "hit_at_5": hit5,
        "hit_at_1_n": int(lemma.loc[gold, "hit1"].sum()),
        "hit_at_5_n": int(lemma.loc[gold, "hit5"].sum()),
        "n_gold": gold_n,
        "mean_gap_lemma": gap,
        "mean_gap_raw": gap_raw,
        "flags": flags,
        "failed": [name for name, ok in flags.items() if not ok],
        "hard_reject_hit5": bool(hard_hit5),
        "hard_reject_hard_auroc": bool(hard_floor),
        "hard_reject_delta_and_gap": bool(hard_both),
        "hard_reject": bool(hard_hit5 or hard_floor or hard_both),
        "uncovered_gold_changed_n": int(changed.sum()),
        "retrieve_median_ms_gold": med_ms,
        "stage2": {"ran": False, "reason": "слепой набор собирается в отдельном чате без reports"},
    }


def evaluate_h81(params: Mapping[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    raw_agent = _agent(params, lemmatize=False)
    lemma_agent = _agent(params, lemmatize=True)
    # Прогрев кэша лемм до замера латентности.
    lemma_agent.retrieve(load_eval()[0]["query"])
    raw = pd.DataFrame(_rows(raw_agent))
    lemma = pd.DataFrame(_rows(lemma_agent))
    summary = stage1_from_frames(raw, lemma, params)
    score_cols = ["p", "coverage", "uncovered", "n_leftover", "top1", "hit1", "hit5", "retrieve_ms"]
    id_cols = ["split", "query", "answerable", "probe_group", "pair_id", "role", "gold_id"]
    table = pd.concat(
        [
            raw[id_cols + score_cols].rename(columns={c: f"raw_{c}" for c in score_cols}).reset_index(drop=True),
            lemma[score_cols].add_prefix("lemma_").reset_index(drop=True),
        ],
        axis=1,
    )
    return table, summary
