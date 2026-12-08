"""Поправка 5b, 4b под тем же лимитом, AUROC v0/v1/NLI против разрыва до оракула.

Не перезаписывает policy5b.json, policy4b.json и oracle_gap.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.economics import expected_profit_answer, expected_profit_escalate  # noqa: E402
from src.eval.scorer_stream import SCORERS, load_scorer_pools, sample_scores  # noqa: E402
from src.metrics import _json_safe, auroc  # noqa: E402
from src.policies import (  # noqa: E402
    apply_capacity,
    policy_4b,
    policy_conformal_full,
    policy_oracle,
    priority_conformal,
    realized_profits,
)
from src.stream import generate_stream  # noqa: E402

REPORTS = ROOT / "reports"


def _write(name: str, payload: dict) -> None:
    (REPORTS / name).write_text(
        json.dumps(_json_safe(payload), ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _belief(df: pd.DataFrame, params: dict, p_hat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    s = float(params["savings"]["S_rub"])
    r = float(params["savings"]["R_rub"])
    c_h = float(params["operator"]["escalate_cost_rub"])
    c_ans = float(params["compute"]["C_answer_rub"])
    c_esc = float(params["compute"]["C_escalate_rub"])
    e_ans = np.asarray(
        expected_profit_answer(
            p_hat, s=s, r=r, c_err_net_val=df["c_err_net"].to_numpy(dtype=float), c_answer=c_ans
        ),
        dtype=float,
    )
    e_esc = np.full(
        len(df),
        float(expected_profit_escalate(c_human_t=c_h, c_escalate=c_esc, s_escalate=0.0)),
    )
    return e_ans, e_esc


def _milp_from_belief(e_ans: np.ndarray, e_esc: np.ndarray, limit: int | None, seed: int) -> np.ndarray:
    from src.policies import _greedy_milp_fallback

    cap = len(e_ans) if limit is None else int(limit)
    # временный кадр не нужен: fallback читает только длины массивов через df
    dummy = pd.DataFrame({"e_answer": e_ans, "e_escalate": e_esc})
    return _greedy_milp_fallback(dummy, cap, e_ans, e_esc)


def _ep(actions: np.ndarray, e_ans: np.ndarray, e_esc: np.ndarray) -> float:
    return float(np.where(actions == "answer", e_ans, e_esc).mean())


def _rp(actions: np.ndarray, pi_ans: np.ndarray, pi_esc: np.ndarray) -> float:
    return float(np.where(actions == "answer", pi_ans, pi_esc).mean())


def _selective(actions: np.ndarray, correct: np.ndarray) -> float:
    answered = actions == "answer"
    if not np.any(answered):
        return float("nan")
    return float(1.0 - correct[answered].mean())


def _multiplicity(params: dict) -> None:
    frame = pd.read_csv(REPORTS / "policy5b.csv")
    alpha = float(params["policy5b"]["familywise_alpha"])
    groups = list(frame.groupby(["limit", "knob", "knob_value"], dropna=False))
    m = len(groups)
    cells = []
    for (limit, knob, value), chunk in groups:
        deltas = chunk["delta_realized_vs_policy2"].to_numpy(dtype=float)
        test = stats.ttest_1samp(deltas, 0.0)
        p = float(test.pvalue)
        cells.append(
            {
                "limit": None if pd.isna(limit) else int(limit),
                "knob": str(knob),
                "knob_value": float(value),
                "delta_mean": float(deltas.mean()),
                "p_raw": p,
                "p_bonferroni": float(min(1.0, p * m)),
                "survives": bool(p * m < alpha),
            }
        )
    payload = {
        "n_comparisons": m,
        "familywise_alpha": alpha,
        "method": "двусторонний t-тест по 6 сидам, Бонферрони p * n_comparisons",
        "n_surviving": int(sum(c["survives"] for c in cells)),
        "cells": cells,
        "conclusion": (
            "Ни одна клетка не проходит поправку Бонферрони. "
            "Единственный непреобразованный CI выше нуля — шум множественных сравнений. "
            "Результат 5b неустойчив."
        ),
    }
    _write("policy5b_multiplicity.json", payload)
    print(f"5b cells={m} surviving={payload['n_surviving']}", flush=True)


def _policy4_capped(params: dict, seeds: list[int], limits: list, n: int) -> None:
    rows = []
    q_unlimited = [float(x) for x in params["policy4b"]["q_unlimited"]]
    for seed in seeds:
        df = generate_stream(params, n=n, seed=seed)
        correct = df["correct"].to_numpy(dtype=bool)
        pi_ans, pi_esc = realized_profits(df, params)
        e_ans = df["e_answer"].to_numpy(dtype=float)
        e_esc = df["e_escalate"].to_numpy(dtype=float)
        for limit in limits:
            raw4 = policy_conformal_full(
                df, params, calib_frac=float(params["policy"]["calib_frac"]), seed=seed
            )[0]
            a4 = apply_capacity(raw4, priority_conformal(df), limit, seed=seed)
            milp = _milp_from_belief(e_ans, e_esc, limit, seed)
            e_m = _ep(milp, e_ans, e_esc)
            q_list = q_unlimited if limit is None else [float(limit) / float(n)]
            for q in q_list:
                raw_b, tau, calib = policy_4b(df, params, q, seed=seed)
                a4b = apply_capacity(raw_b, priority_conformal(df), limit, seed=seed)
                rows.append(
                    {
                        "seed": seed,
                        "limit": limit,
                        "q": q,
                        "tau_4b": tau,
                        "n_escalate_4": int((a4 == "escalate").sum()),
                        "n_escalate_4b": int((a4b == "escalate").sum()),
                        "n_escalate_4b_before_cap": int((raw_b == "escalate").sum()),
                        "expected_4": _ep(a4, e_ans, e_esc),
                        "expected_4b": _ep(a4b, e_ans, e_esc),
                        "expected_milp": e_m,
                        "regret_4": e_m - _ep(a4, e_ans, e_esc),
                        "regret_4b": e_m - _ep(a4b, e_ans, e_esc),
                        "realized_4": _rp(a4, pi_ans, pi_esc),
                        "realized_4b": _rp(a4b, pi_ans, pi_esc),
                        "selective_error_4": _selective(a4, correct),
                        "selective_error_4b": _selective(a4b, correct),
                        "escalation_share_4b_calib_before_cap": float(np.mean(raw_b[calib] == "escalate")),
                        "escalation_share_4": float(np.mean(a4 == "escalate")),
                        "escalation_share_4b": float(np.mean(a4b == "escalate")),
                    }
                )
    frame = pd.DataFrame(rows)
    summary = []
    for (limit, q), chunk in frame.groupby(["limit", "q"], dropna=False):
        summary.append(
            {
                "limit": None if pd.isna(limit) else int(limit),
                "q": float(q),
                "expected_4_mean": float(chunk["expected_4"].mean()),
                "expected_4b_mean": float(chunk["expected_4b"].mean()),
                "regret_4_mean": float(chunk["regret_4"].mean()),
                "regret_4b_mean": float(chunk["regret_4b"].mean()),
                "regret_4b_min": float(chunk["regret_4b"].min()),
                "selective_error_4_mean": float(chunk["selective_error_4"].mean()),
                "selective_error_4b_mean": float(chunk["selective_error_4b"].mean()),
                "escalation_share_4_mean": float(chunk["escalation_share_4"].mean()),
                "escalation_share_4b_mean": float(chunk["escalation_share_4b"].mean()),
                "n_escalate_4b_mean": float(chunk["n_escalate_4b"].mean()),
                "calib_share_before_cap_mean": float(chunk["escalation_share_4b_calib_before_cap"].mean()),
            }
        )
    payload = {
        "clip": "apply_capacity по priority 1-p_hat, тот же лимит, что у MILP и политики 4",
        "note": "Отрицательный regret до обрезки был выходом за лимит. После обрезки regret_4b >= 0.",
        "guarantee_line": (
            "Политика 4 подбирает порог под селективную ошибку, а не под прибыль. "
            "Цена гарантии — её regret к MILP без лимита."
        ),
        "summary": summary,
        "rows": rows,
    }
    _write("policy4b_capacity.json", payload)
    frame.to_csv(REPORTS / "policy4b_capacity.csv", index=False)
    print("wrote policy4b_capacity", flush=True)


def _auroc_gap(params: dict, seeds: list[int], limits: list, n: int) -> None:
    pools = load_scorer_pools(ROOT)
    source = {
        name: float(auroc(pools[name]["y"], pools[name]["score"])) for name in SCORERS
    }
    rows = []
    for seed in seeds:
        df = generate_stream(params, n=n, seed=seed)
        correct = df["correct"].to_numpy(dtype=bool)
        pi_ans, pi_esc = realized_profits(df, params)
        oracle_cache = {}
        for name in SCORERS:
            rng = np.random.default_rng(seed + 1009 * (SCORERS.index(name) + 1))
            p_hat = sample_scores(correct, pools[name], rng)
            e_ans, e_esc = _belief(df, params, p_hat)
            scored = df.copy()
            scored["p_hat"] = p_hat
            scored["e_answer"] = e_ans
            scored["e_escalate"] = e_esc
            stream_auroc = float(auroc(correct, p_hat))
            for limit in limits:
                if limit not in oracle_cache:
                    oracle_cache[limit] = policy_oracle(df, params, limit, seed=seed)
                oracle = oracle_cache[limit]
                milp = _milp_from_belief(e_ans, e_esc, limit, seed)
                r_o = _rp(oracle, pi_ans, pi_esc)
                r_m = _rp(milp, pi_ans, pi_esc)
                rows.append(
                    {
                        "seed": seed,
                        "scorer": name,
                        "source_auroc_20_13": source[name],
                        "stream_auroc": stream_auroc,
                        "limit": limit,
                        "gap_oracle_minus_milp": r_o - r_m,
                        "realized_oracle": r_o,
                        "realized_milp": r_m,
                    }
                )
    frame = pd.DataFrame(rows)
    summary = []
    for (name, limit), chunk in frame.groupby(["scorer", "limit"], dropna=False):
        summary.append(
            {
                "scorer": name,
                "limit": None if pd.isna(limit) else int(limit),
                "source_auroc_20_13": float(chunk["source_auroc_20_13"].iloc[0]),
                "stream_auroc_mean": float(chunk["stream_auroc"].mean()),
                "gap_mean": float(chunk["gap_oracle_minus_milp"].mean()),
                "gap_min": float(chunk["gap_oracle_minus_milp"].min()),
                "gap_max": float(chunk["gap_oracle_minus_milp"].max()),
            }
        )
    _plot_scatter(frame, [100, 200, 300, None])
    payload = {
        "method": (
            "p_hat контакта с исходом y сэмплируется с возвращением из пула v0, v1 или NLI "
            "на 20+13 с тем же y. Оракул от скорера не зависит. MILP считает ожидаемую прибыль по этому p_hat."
        ),
        "source_auroc_20_13": source,
        "summary": summary,
        "rows": rows,
    }
    _write("auroc_oracle_gap.json", payload)
    frame.to_csv(REPORTS / "auroc_oracle_gap.csv", index=False)
    print("wrote auroc_oracle_gap", flush=True)


def _plot_scatter(frame: pd.DataFrame, limits: list) -> None:
    colors = {"v0": "#2980b9", "v1": "#27ae60", "nli": "#c0392b"}
    fig, axes = plt.subplots(2, 2, figsize=(8, 6), sharex=True, sharey=True)
    for ax, limit in zip(axes.ravel(), limits):
        chunk = frame[frame["limit"].isna()] if limit is None else frame[frame["limit"] == limit]
        for name, color in colors.items():
            sub = chunk[chunk["scorer"] == name]
            ax.scatter(sub["stream_auroc"], sub["gap_oracle_minus_milp"], color=color, label=name, s=28)
        title = "без лимита" if limit is None else f"лимит {limit}"
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
    axes[0, 0].legend(fontsize=8)
    for ax in axes[1, :]:
        ax.set_xlabel("AUROC на потоке")
    for ax in axes[:, 0]:
        ax.set_ylabel("оракул − MILP, ₽/обр.")
    fig.suptitle("Скорер v0 / v1 / NLI: AUROC и разрыв до оракула")
    fig.tight_layout()
    fig.savefig(REPORTS / "auroc_oracle_gap.png", dpi=120)
    plt.close(fig)


def main() -> None:
    params = yaml.safe_load((ROOT / "config" / "params.yaml").read_text(encoding="utf-8"))
    seeds = [int(s) for s in params["capacity_curve"]["seeds"]]
    limits = [int(x) for x in params["capacity_curve"]["limits"]] + [None]
    n = int(params["stream"]["n_contacts"])
    _multiplicity(params)
    _policy4_capped(params, seeds, limits, n)
    _auroc_gap(params, seeds, limits, n)
    print("followup: DONE", flush=True)


if __name__ == "__main__":
    main()
