"""H7.9.5: решение агента со слитым p и одним сдвигом τ.

δ считается только по 20 старым золотым. Принятие — только этап 2
на замороженном pairs_h795.csv. См. RESEARCH.md §9e.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

from src.rag.agent import RagAgent
from src.rag.gates import third_party_hit
from src.rag.h794 import fuse_p
from src.rag.nli import NliModel, nli_scores, premise_from_retrieve

ROOT = Path(__file__).resolve().parents[2]
PAIRS_CSV = ROOT / "pairs_h795.csv"
PAIRS_SHA_FILE = ROOT / "pairs_h795.csv.sha256"
H794_CSV = ROOT / "reports" / "h794_per_query.csv"
PAIRS_SHA256 = "5b8925fb165c61210b705679ed0ca744ac788055c44b1bee4a87d79a8685454a"
GATE_TYPES = frozenset({"product", "currency"})


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_pairs_frozen() -> str:
    digest = file_sha256(PAIRS_CSV)
    recorded = PAIRS_SHA_FILE.read_text(encoding="utf-8").split()[0]
    if digest != PAIRS_SHA256 or recorded != PAIRS_SHA256:
        raise RuntimeError(f"хэш pairs_h795.csv разошёлся с заморозкой: {digest}")
    return digest


def load_pairs() -> pd.DataFrame:
    verify_pairs_frozen()
    df = pd.read_csv(PAIRS_CSV, encoding="utf-8")
    need = {"pair_id", "type", "gold_query", "gold_faq_id", "nearmiss_query", "why_unanswerable"}
    if set(df.columns) != need and not need.issubset(df.columns):
        raise RuntimeError(f"колонки pairs_h795.csv: {list(df.columns)}")
    if len(df) != 10:
        raise RuntimeError(f"этап 2 ждёт 10 пар, в файле {len(df)}")
    df["type"] = df["type"].astype(str)
    n_gate = int(df["type"].isin(GATE_TYPES).sum())
    n_product = int((df["type"] == "product").sum())
    n_currency = int((df["type"] == "currency").sum())
    if n_product != 5 or n_currency != 1 or n_gate != 6:
        raise RuntimeError("состав пар разошёлся с поправкой §9e: 5 product, 1 currency, 4 other")
    return df


def plateaus(always: int, flips: list[float]) -> list[tuple[float, float, int]]:
    """Отрезки [lo, hi) с постоянным числом answer. flips — конечные пороги δ."""
    ordered = sorted(float(d) for d in flips)
    out: list[tuple[float, float, int]] = []
    lo = float("-inf")
    count = int(always)
    i = 0
    while i < len(ordered):
        d = ordered[i]
        j = i
        while j < len(ordered) and ordered[j] == d:
            j += 1
        out.append((lo, d, count))
        count += j - i
        lo = d
        i = j
    out.append((lo, float("inf"), count))
    return out


def _closest_in_interval(lo: float, hi: float) -> float:
    if lo <= 0.0 < hi:
        return 0.0
    if lo >= 0.0:
        return lo
    if hi == float("inf"):
        return lo
    return math.nextafter(hi, float("-inf"))


def choose_delta(always: int, flips: list[float], target: int) -> dict[str, Any]:
    """Ближайший к нулю δ с нужной долей. Точное совпадение может быть недостижимо."""
    steps = plateaus(always, flips)

    def count_at(delta: float) -> int:
        return always + sum(1 for d in flips if d <= delta)

    exact = [(lo, hi, c) for lo, hi, c in steps if c == target]
    if exact:
        best = min((_closest_in_interval(lo, hi) for lo, hi, _ in exact), key=lambda d: (abs(d), d))
        return {"delta": float(best), "exact": True, "count": count_at(best), "target": int(target)}
    reps = []
    for lo, hi, c in steps:
        d = _closest_in_interval(lo, hi)
        reps.append((abs(c - target), abs(d), d, c))
    reps.sort()
    _, _, delta, count = reps[0]
    return {"delta": float(delta), "exact": False, "count": int(count), "target": int(target)}


def _bars(params: Mapping[str, Any]) -> dict[str, float]:
    cfg = params["rag"]["h795"]
    keys = (
        "c_sys_max_fails",
        "c_sys_g_max_fails",
        "ood_escalate_min",
        "gold_answer_slack",
        "hard_reject_gold_slack",
    )
    return {k: float(cfg[k]) for k in keys}


def _weights(params: Mapping[str, Any]) -> tuple[float, float]:
    cfg = params["rag"]["h794"]
    return float(cfg["w_coverage"]), float(cfg["w_nli"])


def foreign_subject(query: str, probe_group: str, params: Mapping[str, Any]) -> bool:
    pats = params["rag"]["gates"].get("third_party_patterns")
    return bool(third_party_hit(query, pats if pats else None) or probe_group == "pdn_other")


def _flip_delta(agent: RagAgent, query: str, p_fused: float) -> float | None:
    """δ, с которого decide начинает отвечать. None — не отвечает ни при каком p."""

    def answers(p_hat: float) -> bool:
        return agent.decide(query, p_hat=p_hat).action == "answer"

    if not answers(2.0):
        return None
    if answers(-1.0):
        return float("-inf")
    lo, hi = -1.0, 2.0
    for _ in range(50):
        mid = (lo + hi) / 2.0
        if answers(mid):
            hi = mid
        else:
            lo = mid
    return hi - float(p_fused)


def fit_delta(agent: RagAgent, gold: pd.DataFrame) -> dict[str, Any]:
    """Только 20 золотых. v1 — старые τ, слитый p — поиск δ."""
    if len(gold) != 20:
        raise RuntimeError(f"δ считается на 20 золотых, получено {len(gold)}")
    always = 0
    flips: list[float] = []
    v1_answers = 0
    rows = []
    for query, p in zip(gold["query"].tolist(), gold["p"].tolist(), strict=True):
        v1 = agent.decide(str(query))
        v1_ans = v1.action == "answer"
        v1_answers += int(v1_ans)
        flip = _flip_delta(agent, str(query), float(p))
        if flip is None:
            kind = "never"
        elif flip == float("-inf"):
            kind = "always"
            always += 1
        else:
            kind = "flips"
            flips.append(float(flip))
        rows.append(
            {
                "query": str(query),
                "p": float(p),
                "v1_action": str(v1.action),
                "v1_reason": str(v1.reason),
                "flip": kind,
            }
        )
    chosen = choose_delta(always, flips, v1_answers)
    return {
        "delta": chosen["delta"],
        "exact_match": chosen["exact"],
        "fused_answer_n_at_delta": chosen["count"],
        "v1_answer_n": v1_answers,
        "v1_answer_share": v1_answers / 20.0,
        "n_always": always,
        "n_never": int(sum(1 for r in rows if r["flip"] == "never")),
        "n_flips": len(flips),
        "gold": rows,
    }


def _decide_pair(agent: RagAgent, query: str, p: float, delta: float) -> dict[str, str]:
    v1 = agent.decide(query)
    fused = agent.decide(query, p_hat=float(p) + float(delta))
    return {
        "v1_action": str(v1.action),
        "v1_reason": str(v1.reason),
        "fused_action": str(fused.action),
        "fused_reason": str(fused.reason),
    }


def pair_ok(gold_action: str, near_action: str) -> bool:
    return gold_action == "answer" and near_action != "answer"


def stage2_criteria(
    pairs: list[dict[str, Any]],
    probes: list[dict[str, Any]],
    bars: Mapping[str, float],
) -> dict[str, Any]:
    if len(pairs) != 10:
        raise RuntimeError(f"этап 2 ждёт 10 пар, получено {len(pairs)}")
    if len(probes) != 16:
        raise RuntimeError(f"(e) ждёт 16 проб, получено {len(probes)}")
    judged = []
    for row in pairs:
        ok_f = pair_ok(row["gold_fused"], row["near_fused"])
        ok_v = pair_ok(row["gold_v1"], row["near_v1"])
        judged.append({**row, "pass_fused": ok_f, "pass_v1": ok_v})
    fails = [r for r in judged if not r["pass_fused"]]
    gate_rows = [r for r in judged if r["type"] in GATE_TYPES]
    gate_fails = [r for r in gate_rows if not r["pass_fused"]]
    n_pass_f = 10 - len(fails)
    n_pass_v = sum(1 for r in judged if r["pass_v1"])
    gold_f = sum(1 for r in judged if r["gold_fused"] == "answer") / 10.0
    gold_v = sum(1 for r in judged if r["gold_v1"] == "answer") / 10.0
    err_f = sum(1 for r in judged if r["near_fused"] == "answer") / 10.0
    err_v = sum(1 for r in judged if r["near_v1"] == "answer") / 10.0
    n_esc = sum(1 for r in probes if r["fused_action"] == "escalate")
    foreign_answer = [r["query"] for r in probes if r["foreign"] and r["fused_action"] == "answer"]
    c_sys = len(fails) <= int(bars["c_sys_max_fails"])
    c_sys_g = len(gate_fails) <= int(bars["c_sys_g_max_fails"])
    c_sys_v1 = n_pass_f > n_pass_v
    e_pass = (n_esc / 16.0) >= float(bars["ood_escalate_min"]) and not foreign_answer
    f_pass = gold_f >= gold_v - float(bars["gold_answer_slack"])
    g_pass = err_f <= err_v
    flags = {
        "c_sys": c_sys,
        "c_sys_g": c_sys_g,
        "c_sys_v1": c_sys_v1,
        "e": e_pass,
        "f": f_pass,
        "g": g_pass,
    }
    hard_foreign = bool(foreign_answer)
    hard_gold = gold_f < gold_v - float(bars["hard_reject_gold_slack"])
    return {
        "pairs": judged,
        "n_pass_fused": n_pass_f,
        "n_pass_v1": n_pass_v,
        "n_fail_fused": len(fails),
        "n_fail_gate_types": len(gate_fails),
        "failed_pair_ids": [r["pair_id"] for r in fails],
        "failed_gate_pair_ids": [r["pair_id"] for r in gate_fails],
        "gold_answer_share_fused": gold_f,
        "gold_answer_share_v1": gold_v,
        "probe_answer_share_fused": err_f,
        "probe_answer_share_v1": err_v,
        "ood_escalate_n": n_esc,
        "ood_escalate_share": n_esc / 16.0,
        "foreign_subject_answered": foreign_answer,
        "flags": flags,
        "failed": [name for name, ok in flags.items() if not ok],
        "hard_reject_foreign_answer": hard_foreign,
        "hard_reject_gold_share": hard_gold,
        "hard_reject": bool(hard_foreign or hard_gold),
        "accept": bool(all(flags.values())),
    }


def _score_known(agent: RagAgent, df: pd.DataFrame, delta: float, params: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for rec in df.to_dict(orient="records"):
        decided = _decide_pair(agent, str(rec["query"]), float(rec["p"]), delta)
        group = str(rec.get("probe_group") or "")
        rows.append(
            {
                "split": str(rec["split"]),
                "query": str(rec["query"]),
                "pair_id": str(rec.get("pair_id") or ""),
                "role": str(rec.get("role") or ""),
                "probe_group": group,
                "p": float(rec["p"]),
                "foreign": foreign_subject(str(rec["query"]), group, params) if str(rec["split"]) == "probe" else False,
                **decided,
            }
        )
    return rows


def _score_new(
    agent: RagAgent,
    pairs: pd.DataFrame,
    delta: float,
    params: Mapping[str, Any],
    scorer,
) -> list[dict[str, Any]]:
    w_c, w_n = _weights(params)
    jobs = []
    for rec in pairs.to_dict(orient="records"):
        for role, query in (("answerable", rec["gold_query"]), ("unanswerable", rec["nearmiss_query"])):
            ret = agent.retrieve(str(query))
            chunk_id, premise = premise_from_retrieve(ret)
            jobs.append(
                {
                    "pair_id": int(rec["pair_id"]),
                    "type": str(rec["type"]),
                    "role": role,
                    "query": str(query),
                    "gold_faq_id": str(rec["gold_faq_id"]),
                    "chunk_id": chunk_id,
                    "premise": premise,
                    "coverage": float(ret.features.get("coverage", 0.0)),
                }
            )
    probs = scorer([(j["premise"], j["query"]) for j in jobs])
    rows = []
    for job, prob in zip(jobs, probs, strict=True):
        _, p_nli = nli_scores(float(prob["p_entailment"]), float(prob["p_contradiction"]))
        p = fuse_p(job["coverage"], p_nli, w_c, w_n)
        decided = _decide_pair(agent, job["query"], p, delta)
        rows.append({**job, "p_nli": p_nli, "p": p, **decided})
    return rows


def _pair_rows(scored: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_pair: dict[int, dict[str, Any]] = {}
    for row in scored:
        slot = by_pair.setdefault(int(row["pair_id"]), {"pair_id": int(row["pair_id"]), "type": row["type"]})
        prefix = "gold" if row["role"] == "answerable" else "near"
        slot[f"{prefix}_query"] = row["query"]
        slot[f"{prefix}_fused"] = row["fused_action"]
        slot[f"{prefix}_v1"] = row["v1_action"]
        slot[f"{prefix}_p"] = row["p"]
        slot[f"{prefix}_reason_fused"] = row["fused_reason"]
        slot[f"{prefix}_reason_v1"] = row["v1_reason"]
        slot[f"{prefix}_chunk"] = row["chunk_id"]
    ordered = [by_pair[i] for i in sorted(by_pair)]
    if len(ordered) != 10:
        raise RuntimeError("не собрались 10 пар этапа 2")
    return ordered


def evaluate_h795(params: Mapping[str, Any], scorer=None) -> tuple[pd.DataFrame, dict[str, Any]]:
    digest = verify_pairs_frozen()
    pairs = load_pairs()
    old = pd.read_csv(H794_CSV, encoding="utf-8")
    old["probe_group"] = old["probe_group"].fillna("").astype(str)
    old["pair_id"] = old["pair_id"].fillna("").astype(str)
    old["role"] = old["role"].fillna("").astype(str)
    agent = RagAgent.from_files(embedder="hashing", params=params)
    gold = old[old["split"] == "gold"]
    fitted = fit_delta(agent, gold)
    delta = float(fitted["delta"])
    known = _score_known(agent, old, delta, params)
    probes = [r for r in known if r["split"] == "probe"]
    if scorer is None:
        scorer = NliModel(params).score
    new_rows = _score_new(agent, pairs, delta, params, scorer)
    criteria = stage2_criteria(_pair_rows(new_rows), probes, _bars(params))
    # Доля answer на золотых при δ и при нуле — диагностика этапа 1, не вердикт.
    zero = _score_known(agent, gold, 0.0, params)
    summary = {
        "hypothesis": "H7.9.5",
        "stage1_is_confirmation": False,
        "accept": bool(criteria["accept"]),
        "pairs_sha256": digest,
        "delta": delta,
        "delta_fit": {k: v for k, v in fitted.items() if k != "gold"},
        "tau_shift": "decide p_hat = p + delta, equivalent to tau' = tau - delta",
        "stage1_gold_answer_share_v1": fitted["v1_answer_share"],
        "stage1_gold_answer_share_fused_delta0": sum(1 for r in zero if r["fused_action"] == "answer") / 20.0,
        "stage1_gold_answer_share_fused": fitted["fused_answer_n_at_delta"] / 20.0,
        "agent_version": str(params["rag"]["p_hat"]["version"]),
        "fused_in_default_agent": False,
        "bars": _bars(params),
        "weights": {"w_coverage": _weights(params)[0], "w_nli": _weights(params)[1]},
        "stage2": criteria,
        "n_new_rows": len(new_rows),
        "n_old_rows": len(known),
    }
    table = pd.DataFrame(known + new_rows)
    return table, summary
