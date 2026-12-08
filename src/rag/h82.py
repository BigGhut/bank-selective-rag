from __future__ import annotations

import copy
import hashlib
import json
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from src.metrics import _json_safe, auroc
from src.rag.agent import RagAgent
from src.rag.confidence import CANONICAL_PROBES, PROBE_GROUP
from src.rag.h81 import paired_delta_ci
from src.rag.kb import load_eval, load_nearmiss, load_probes
from src.rag.p_hat import V3_FEATURES, v3_weights_from_feature_auroc

ROOT = Path(__file__).resolve().parents[2]
H79_CSV = ROOT / "reports" / "h79_per_query.csv"
H82_WEIGHTS = ROOT / "reports" / "h82_weights.json"
HARD_GROUPS = frozenset({"pdn_other", "faq_like"})


def _agent(params: Mapping[str, Any]) -> RagAgent:
    cfg = copy.deepcopy(dict(params))
    cfg["rag"]["lemmatize"] = False
    cfg["rag"]["embedder"] = "hashing"
    cfg["rag"]["rerank"]["enabled"] = True
    cfg["rag"]["p_hat"]["version"] = "v1"
    return RagAgent.from_files(embedder="hashing", params=cfg)


def _rows(agent: RagAgent, *, decide: bool) -> list[dict[str, Any]]:
    gold = load_eval()
    probes = load_probes()
    if [q["query"] for q in probes] != list(CANONICAL_PROBES):
        raise RuntimeError("пробы разошлись с каноническим списком")
    out: list[dict[str, Any]] = []

    def add(
        query: str,
        *,
        split: str,
        answerable: bool,
        gold_ids: list[str],
        probe_group: str,
        pair_id: str,
        role: str,
    ) -> None:
        if decide:
            decision = agent.decide(query)
            ret = decision.retrieve
            action, risk, reason = decision.action, decision.risk, decision.reason
        else:
            ret = agent.retrieve(query)
            action = risk = reason = ""
        top1 = ret.hits[0].chunk.id if ret.hits else ""
        ids = [h.chunk.id for h in ret.hits]
        out.append(
            {
                "split": split,
                "query": query,
                "answerable": bool(answerable),
                "probe_group": probe_group,
                "pair_id": pair_id,
                "role": role,
                "gold_id": str(gold_ids[0]) if gold_ids else "",
                "p_v3": float(ret.p_hat),
                "coverage": float(ret.features.get("coverage", 0.0)),
                "fused_gap": float(ret.features.get("fused_gap", 0.0)),
                "fused_top": float(ret.features.get("fused_top", 0.0)),
                "ce_top": float(ret.features.get("ce_top", 0.0)),
                "ce_margin": float(ret.features.get("ce_margin", 0.0)),
                "uncovered": float(ret.features.get("uncovered", 0.0)),
                "top1": top1,
                "hit1": bool(gold_ids) and top1 in set(gold_ids),
                "hit5": bool(gold_ids) and bool(set(gold_ids) & set(ids)),
                "action": action,
                "risk": risk,
                "reason": reason,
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


def _attach_v2_baseline(df: pd.DataFrame, path: Path = H79_CSV) -> tuple[pd.DataFrame, str]:
    baseline = pd.read_csv(path)
    for col in ("split", "query", "role"):
        baseline[col] = baseline[col].fillna("").astype(str)
    keys = ["split", "query", "role"]
    if len(baseline) != len(df) or not baseline[keys].equals(df[keys]):
        raise RuntimeError("H8.2 и замороженный H7.9 разошлись по строкам")
    out = df.copy()
    out["p_v2"] = baseline["p_v2_raw"].to_numpy(dtype=float)
    return out, hashlib.sha256(path.read_bytes()).hexdigest()


def _pooled_mask(df: pd.DataFrame) -> pd.Series:
    core = df["split"].isin(["gold", "probe"])
    return core & ((df["split"] == "gold") | (df["probe_group"] != "garbage"))


def _freeze_weights(
    initial: pd.DataFrame,
    params: Mapping[str, Any],
    path: Path = H82_WEIGHTS,
) -> tuple[dict[str, Any], str]:
    pooled = initial[_pooled_mask(initial)]
    y = pooled["answerable"].to_numpy(dtype=bool)
    feature_auroc = {
        name: float(auroc(y, pooled[name].to_numpy(dtype=float))) for name in V3_FEATURES
    }
    fitted = v3_weights_from_feature_auroc(
        feature_auroc,
        floor=float(params["rag"]["p_hat"]["floor"]),
        ceil=float(params["rag"]["p_hat"]["ceil"]),
    )
    if path.exists():
        frozen = json.loads(path.read_text(encoding="utf-8"))
        if frozen.get("frozen") is not True:
            raise RuntimeError("H8.2 weights не заморожены")
        for name, value in fitted["weights"].items():
            if not np.isclose(float(frozen["weights"][name]), float(value), rtol=0.0, atol=1e-12):
                raise RuntimeError(f"Замороженные веса H8.2 не совпадают с правилом: {name}")
        return frozen, "frozen_file"
    payload = {
        "hypothesis": "H8.2",
        "seed": int(params["seed"]),
        "pool": "20 gold + 13 non-garbage probes",
        "rule": "w_i ∝ max(AUROC_i - 0.5, 0); L1 over coverage, fused_gap, fused_top, ce_top, ce_margin",
        **fitted,
        "frozen": True,
        "weights_source": "fitted_this_run",
    }
    path.write_text(json.dumps(_json_safe(payload), ensure_ascii=False, indent=2), encoding="utf-8")
    return payload, "fitted_this_run"


def _nearmiss(df: pd.DataFrame) -> tuple[list[dict[str, Any]], float]:
    rows: list[dict[str, Any]] = []
    absolute: list[float] = []
    for pair_id, group in df[df["split"] == "nearmiss"].groupby("pair_id", sort=False):
        ans = group[group["role"] == "answerable"]
        un = group[group["role"] == "unanswerable"]
        if len(ans) != 1 or len(un) != 1:
            raise RuntimeError(f"near-miss пара {pair_id} не содержит двух ролей")
        delta = float(ans["ce_top"].iloc[0] - un["ce_top"].iloc[0])
        absolute.append(abs(delta))
        rows.append(
            {
                "pair_id": str(pair_id),
                "ce_top_answerable": float(ans["ce_top"].iloc[0]),
                "ce_top_unanswerable": float(un["ce_top"].iloc[0]),
                "signed_delta": delta,
                "absolute_delta": abs(delta),
            }
        )
    return rows, float(np.median(absolute))


def _bars(params: Mapping[str, Any]) -> dict[str, float]:
    cfg = params["rag"]["h82"]
    return {
        key: float(cfg[key])
        for key in (
            "delta_auroc_min",
            "hit_at_1_min",
            "hit_at_5_required",
            "nearmiss_median_abs_ce_top_min",
            "latency_p95_max_ms",
            "hard_reject_ce_top_auroc_min",
            "hard_reject_latency_p95_ms",
        )
    }


def stage1_from_frames(
    df: pd.DataFrame,
    latency_ms_gold: np.ndarray,
    params: Mapping[str, Any],
    *,
    onnx_p95_ms: float | None = None,
) -> dict[str, Any]:
    bars = _bars(params)
    core = df["split"].isin(["gold", "probe"])
    gold = core & (df["split"] == "gold")
    probe = core & (df["split"] == "probe")
    hard = gold | (probe & df["probe_group"].isin(HARD_GROUPS))
    pooled = _pooled_mask(df)
    pooled_pack = paired_delta_ci(
        df.loc[pooled, "answerable"].to_numpy(dtype=bool),
        df.loc[pooled, "p_v3"].to_numpy(dtype=float),
        df.loc[pooled, "p_v2"].to_numpy(dtype=float),
        n_boot=int(params["policy"]["n_boot"]),
        seed=int(params["seed"]),
    )
    hard_pack = paired_delta_ci(
        df.loc[hard, "answerable"].to_numpy(dtype=bool),
        df.loc[hard, "p_v3"].to_numpy(dtype=float),
        df.loc[hard, "p_v2"].to_numpy(dtype=float),
        n_boot=int(params["policy"]["n_boot"]),
        seed=int(params["seed"]),
    )
    hit1 = float(df.loc[gold, "hit1"].mean())
    hit5 = float(df.loc[gold, "hit5"].mean())
    nearmiss, nearmiss_median = _nearmiss(df)
    ce_top_auroc = float(
        auroc(
            df.loc[pooled, "answerable"].to_numpy(dtype=bool),
            df.loc[pooled, "ce_top"].to_numpy(dtype=float),
        )
    )
    p95 = float(np.percentile(np.asarray(latency_ms_gold, dtype=float), 95))
    flags = {
        "a": pooled_pack["delta"] >= bars["delta_auroc_min"] and pooled_pack["ci95"][0] > 0.0,
        "b": hard_pack["delta"] >= bars["delta_auroc_min"],
        "c": hit1 >= bars["hit_at_1_min"] and hit5 == bars["hit_at_5_required"],
        "d": nearmiss_median >= bars["nearmiss_median_abs_ce_top_min"],
        "e": p95 <= bars["latency_p95_max_ms"],
    }
    hard_delta = pooled_pack["delta"] < 0.0
    hard_hit5 = hit5 < bars["hit_at_5_required"]
    hard_ce = ce_top_auroc < bars["hard_reject_ce_top_auroc_min"]
    latency_pending = p95 > bars["hard_reject_latency_p95_ms"] and onnx_p95_ms is None
    hard_latency = bool(
        p95 > bars["hard_reject_latency_p95_ms"]
        and onnx_p95_ms is not None
        and onnx_p95_ms > bars["latency_p95_max_ms"]
    )
    return {
        "hypothesis": "H8.2",
        "stage": 1,
        "stage1_is_confirmation": False,
        "accept": False,
        "stage1_necessary_ok": all(flags.values()),
        "accept_blocked_reason": (
            "этап 1 не держит необходимые условия"
            if not all(flags.values())
            else "слепой этап 2 не собран: этот чат видел скоры"
        ),
        "default_agent_version": str(params["rag"]["p_hat"]["version"]),
        "default_rerank_enabled": bool(params["rag"]["rerank"]["enabled"]),
        "default_lemmatize": bool(params["rag"]["lemmatize"]),
        "bars": bars,
        "pooled": pooled_pack,
        "hard": hard_pack,
        "hit_at_1": hit1,
        "hit_at_5": hit5,
        "hit_at_1_n": int(df.loc[gold, "hit1"].sum()),
        "hit_at_5_n": int(df.loc[gold, "hit5"].sum()),
        "ce_top_standalone_auroc": ce_top_auroc,
        "nearmiss": nearmiss,
        "nearmiss_median_absolute_ce_top_delta": nearmiss_median,
        "latency_gold_ms": {
            "n": int(len(latency_ms_gold)),
            "median": float(np.median(latency_ms_gold)),
            "p95": p95,
            "values": [float(x) for x in latency_ms_gold],
            "onnx_p95": onnx_p95_ms,
        },
        "gap01_saturated_n": int((df["fused_gap"] >= 1.0).sum()),
        "flags": flags,
        "failed": [name for name, ok in flags.items() if not ok],
        "hard_reject_delta_negative": bool(hard_delta),
        "hard_reject_hit5": bool(hard_hit5),
        "hard_reject_ce_top_auroc": bool(hard_ce),
        "hard_reject_latency_pending_onnx": bool(latency_pending),
        "hard_reject_latency": hard_latency,
        "hard_reject": bool(hard_delta or hard_hit5 or hard_ce or hard_latency),
        "onnx_required": bool(p95 > bars["latency_p95_max_ms"] and onnx_p95_ms is None),
        "stage2": {"ran": False, "reason": "слепой набор собирается в отдельном чате без reports"},
    }


def evaluate_h82(params: Mapping[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    agent = _agent(params)
    agent.retrieve(load_eval()[0]["query"])
    initial = pd.DataFrame(_rows(agent, decide=False))
    weights, weights_source = _freeze_weights(initial, params)
    agent.index.p_hat_cfg = {
        **dict(agent.index.p_hat_cfg or {}),
        "version": "v3",
        "v3": dict(weights["weights"]),
    }
    scored = pd.DataFrame(_rows(agent, decide=True))
    scored, baseline_sha256 = _attach_v2_baseline(scored)
    latency = []
    for item in load_eval():
        t0 = time.perf_counter()
        agent.retrieve(item["query"])
        latency.append((time.perf_counter() - t0) * 1000.0)
    summary = stage1_from_frames(scored, np.asarray(latency), params)
    summary.update(
        {
            "weights_source": weights_source,
            "weights": weights["weights"],
            "feature_auroc": weights["feature_auroc"],
            "baseline_h79_per_query_sha256": baseline_sha256,
            "model_name": params["rag"]["rerank"]["model_name"],
            "model_revision": params["rag"]["rerank"]["revision"],
            "backend": "transformers_torch_fp32_cpu",
            "num_threads": int(params["rag"]["rerank"]["num_threads"]),
            "max_length": int(params["rag"]["rerank"]["max_length"]),
            "batch_size": int(params["rag"]["rerank"]["batch_size"]),
            "n_rows": int(len(scored)),
        }
    )
    return scored, summary
