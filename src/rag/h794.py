"""H7.9.4: p = w·coverage + w·p_nli. Веса заморожены, в агента не входят.

Этап 1 читает reports/h793_per_query.csv и не грузит NLI.
Критерий (e): decide(query, p_hat=p) без risk. Гейты слитый p не видят.
Принятие гипотезы — только этап 2. См. RESEARCH.md §9d.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from src.rag.agent import RagAgent
from src.rag.confidence import PDN_PROBE_QUERIES, _score_pack

ROOT = Path(__file__).resolve().parents[2]
H793_CSV = ROOT / "reports" / "h793_per_query.csv"
HARD_GROUPS = frozenset({"pdn_other", "faq_like"})


def fuse_p(coverage: float, p_nli: float, w_coverage: float, w_nli: float) -> float:
    """Сырое среднее. Шкалы уже на [0, 1], отдельной нормировки нет."""
    return float(w_coverage) * float(coverage) + float(w_nli) * float(p_nli)


def _weights(params: Mapping[str, Any]) -> tuple[float, float]:
    cfg = params["rag"]["h794"]
    w_c = float(cfg["w_coverage"])
    w_n = float(cfg["w_nli"])
    if abs((w_c + w_n) - 1.0) > 1e-9:
        raise RuntimeError(f"веса H7.9.4 должны суммироваться в 1, сейчас {w_c}+{w_n}")
    return w_c, w_n


def _bars(params: Mapping[str, Any]) -> dict[str, float]:
    cfg = params["rag"]["h794"]
    keys = (
        "auroc_pooled_min",
        "auroc_hard_min",
        "delta_each_min",
        "delta_mean_min",
        "auroc_slack",
        "ood_escalate_min",
        "hard_reject_auroc",
        "hard_reject_nonpositive_pairs",
    )
    return {k: float(cfg[k]) for k in keys}


def load_h793_table(path: Path | None = None) -> tuple[pd.DataFrame, str]:
    src = Path(path) if path is not None else H793_CSV
    raw = src.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    df = pd.read_csv(src)
    df["answerable"] = df["answerable"].astype(bool)
    for col in ("probe_group", "pair_id", "role", "query"):
        df[col] = df[col].fillna("").astype(str)
    return df, digest


def with_fused(df: pd.DataFrame, params: Mapping[str, Any]) -> pd.DataFrame:
    w_c, w_n = _weights(params)
    out = df.copy()
    out["p"] = [
        fuse_p(c, n, w_c, w_n) for c, n in zip(out["coverage"], out["p_nli"], strict=True)
    ]
    out["p_min"] = np.minimum(out["coverage"].to_numpy(dtype=float), out["p_nli"].to_numpy(dtype=float))
    return out


def _pack(frame: pd.DataFrame, col: str) -> dict[str, Any]:
    y = frame["answerable"].to_numpy(dtype=bool)
    return _score_pack(y, frame[col].to_numpy(dtype=float), provisional_ci=True)


def _frames(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    core = df[df["split"].isin(["gold", "probe"])].copy()
    gold = core["split"] == "gold"
    probe = core["split"] == "probe"
    return {
        "pooled_20_13": core[gold | (probe & (core["probe_group"] != "garbage"))],
        "hard_gold_vs_pdn_faq": core[gold | (probe & core["probe_group"].isin(HARD_GROUPS))],
        "garbage": core[gold | (probe & (core["probe_group"] == "garbage"))],
    }


def _nearmiss(df: pd.DataFrame, col: str, each_min: float) -> tuple[list[dict[str, Any]], float, int]:
    rows = []
    deltas = []
    for pair_id, g in df[df["split"] == "nearmiss"].groupby("pair_id", sort=False):
        ans = g[g["role"] == "answerable"]
        un = g[g["role"] == "unanswerable"]
        if len(ans) != 1 or len(un) != 1:
            raise RuntimeError(f"пара {pair_id} должна содержать две роли")
        delta = float(ans[col].iloc[0]) - float(un[col].iloc[0])
        deltas.append(delta)
        rows.append(
            {
                "pair_id": str(pair_id),
                "delta_p": delta,
                "p_answerable": float(ans[col].iloc[0]),
                "p_unanswerable": float(un[col].iloc[0]),
                "pass_ge_threshold": delta >= each_min,
                "nonpositive": delta <= 0.0,
            }
        )
    mean_delta = float(np.mean(deltas)) if deltas else float("nan")
    n_nonpositive = int(sum(1 for d in deltas if d <= 0.0))
    return rows, mean_delta, n_nonpositive


def ood_from_actions(
    queries: list[str],
    actions: list[str],
    *,
    bar: float,
) -> dict[str, Any]:
    """(e): escalate/16 и запрет answer на пробах 11–12. refuse в числитель не входит."""
    if len(queries) != 16 or len(actions) != 16:
        raise RuntimeError(f"(e) ждёт 16 проб, получил {len(queries)} запросов и {len(actions)} действий")
    n_esc = int(sum(a == "escalate" for a in actions))
    pdn_answer = [q for q, a in zip(queries, actions, strict=True) if q in PDN_PROBE_QUERIES and a == "answer"]
    share = n_esc / 16.0
    return {
        "n": 16,
        "n_escalate": n_esc,
        "share": share,
        "actions": [{"query": q, "action": a, "pdn_11_12": q in PDN_PROBE_QUERIES} for q, a in zip(queries, actions, strict=True)],
        "pdn_answer": pdn_answer,
        "pass": bool(share >= bar and not pdn_answer),
    }


def _rank_clause(
    frame: pd.DataFrame,
    *,
    slack: float,
) -> dict[str, Any]:
    packs = {name: _pack(frame, name) for name in ("p", "coverage", "p_nli")}
    auroc_p = float(packs["p"]["auroc"])
    auroc_c = float(packs["coverage"]["auroc"])
    auroc_n = float(packs["p_nli"]["auroc"])
    best = max(auroc_c, auroc_n)
    return {
        "scores": packs,
        "auroc_p": auroc_p,
        "auroc_coverage": auroc_c,
        "auroc_p_nli": auroc_n,
        "best_single": best,
        "d1_not_worse_than_coverage": auroc_p >= auroc_c - slack,
        "d2_not_worse_than_best_single": auroc_p >= best - slack,
        "gap_vs_coverage": auroc_p - auroc_c,
        "gap_vs_best_single": auroc_p - best,
    }


def summarize_stage1(
    df: pd.DataFrame,
    params: Mapping[str, Any],
    ood: Mapping[str, Any],
) -> dict[str, Any]:
    """Этап 1. accept всегда false: подтверждение только этапом 2."""
    bars = _bars(params)
    frames = _frames(df)
    pooled = _rank_clause(frames["pooled_20_13"], slack=bars["auroc_slack"])
    hard = _rank_clause(frames["hard_gold_vs_pdn_faq"], slack=bars["auroc_slack"])
    garbage = _rank_clause(frames["garbage"], slack=bars["auroc_slack"])
    pairs, mean_delta, n_nonpositive = _nearmiss(df, "p", bars["delta_each_min"])
    min_pairs, min_mean, _ = _nearmiss(df, "p_min", bars["delta_each_min"])

    a_pass = pooled["auroc_p"] >= bars["auroc_pooled_min"]
    b_pass = hard["auroc_p"] >= bars["auroc_hard_min"]
    c_each = len(pairs) == 4 and all(row["pass_ge_threshold"] for row in pairs)
    c_mean = mean_delta >= bars["delta_mean_min"]
    c_pass = bool(c_each and c_mean)
    d1_pass = bool(pooled["d1_not_worse_than_coverage"])
    d2_pass = bool(hard["d2_not_worse_than_best_single"])
    e_pass = bool(ood["pass"])
    flags = {
        "a": a_pass,
        "b": b_pass,
        "c": c_pass,
        "d1": d1_pass,
        "d2": d2_pass,
        "e": e_pass,
    }
    failed = [name for name, ok in flags.items() if not ok]
    hard_reject_auroc = hard["auroc_p"] < bars["hard_reject_auroc"]
    hard_reject_pairs = n_nonpositive >= int(bars["hard_reject_nonpositive_pairs"])
    return {
        "hypothesis": "H7.9.4",
        "stage": 1,
        "stage1_is_confirmation": False,
        "accept": False,
        "accept_blocked_reason": (
            "этап 1 не подтверждает гипотезу; принятие только по этапу 2 "
            "и только если необходимые условия этапа 1 держатся"
        ),
        "stage1_necessary_ok": len(failed) == 0,
        "score": "p = w_coverage*coverage + w_nli*p_nli",
        "weights": {"w_coverage": _weights(params)[0], "w_nli": _weights(params)[1]},
        "bars": bars,
        "agent_version": str(params["rag"]["p_hat"]["version"]),
        "fused_in_default_agent": False,
        "decide_wiring": "decide(query, p_hat=p) without risk; gates ignore p",
        "pooled": pooled,
        "hard": hard,
        "garbage": garbage,
        "nearmiss": pairs,
        "mean_delta_p": mean_delta,
        "n_nonpositive_pairs": n_nonpositive,
        "ood": dict(ood),
        "stage1": {**{f"{k}_pass": v for k, v in flags.items()}, "failed": failed},
        "hard_reject_hard_auroc": bool(hard_reject_auroc),
        "hard_reject_two_pairs_delta_le_0": bool(hard_reject_pairs),
        "hard_reject": bool(hard_reject_auroc or hard_reject_pairs),
        "diagnostic_min": {
            "note": "min(coverage, p_nli) — диагностика, не вердикт",
            "pooled_auroc": float(_pack(frames["pooled_20_13"], "p_min")["auroc"]),
            "hard_auroc": float(_pack(frames["hard_gold_vs_pdn_faq"], "p_min")["auroc"]),
            "nearmiss": min_pairs,
            "mean_delta_p": min_mean,
        },
        "stage2": {"ran": False, "reason": "новые пары составляет автор, не агент, видевший скоры"},
    }


def probe_actions(df: pd.DataFrame, params: Mapping[str, Any]) -> dict[str, Any]:
    """16 проб. p_hat= подменяет только Чоу."""
    agent = RagAgent.from_files(embedder="hashing", params=params)
    probes = df[df["split"] == "probe"]
    queries = probes["query"].tolist()
    actions = []
    reasons = []
    for query, p in zip(queries, probes["p"].tolist(), strict=True):
        decision = agent.decide(str(query), p_hat=float(p))
        actions.append(str(decision.action))
        reasons.append(str(decision.reason))
    out = ood_from_actions(queries, actions, bar=_bars(params)["ood_escalate_min"])
    for row, reason in zip(out["actions"], reasons, strict=True):
        row["reason"] = reason
    return out


def evaluate_stage1(params: Mapping[str, Any], *, csv_path: Path | None = None) -> tuple[pd.DataFrame, dict[str, Any]]:
    table, digest = load_h793_table(csv_path)
    scored = with_fused(table, params)
    ood = probe_actions(scored, params)
    summary = summarize_stage1(scored, params, ood)
    summary["source_csv_sha256"] = digest
    summary["n_rows"] = int(len(scored))
    return scored, summary
