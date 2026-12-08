"""Оракул, 5b, 4b и кривая +S. Не перезаписывает capacity_curve.* и прочие старые отчёты."""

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

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.metrics import _json_safe, bootstrap_mean_ci  # noqa: E402
from src.policies import (  # noqa: E402
    _greedy_milp_fallback,
    apply_capacity,
    policy_4b,
    policy_5b,
    policy_conformal_full,
    policy_oracle,
    policy_profit,
    priority_conformal,
    priority_oracle,
    priority_profit,
    realized_profits,
)
from src.stream import generate_stream  # noqa: E402

REPORTS = ROOT / "reports"


def _mean_pi(actions: np.ndarray, pi_ans: np.ndarray, pi_esc: np.ndarray, extra: float = 0.0) -> float:
    pi = np.where(np.asarray(actions) == "answer", pi_ans, pi_esc).astype(float)
    return float(pi.mean() - extra)


def _mean_e(actions: np.ndarray, df: pd.DataFrame, extra: float = 0.0) -> float:
    e = np.where(
        np.asarray(actions) == "answer",
        df["e_answer"].to_numpy(dtype=float),
        df["e_escalate"].to_numpy(dtype=float),
    )
    return float(np.mean(e) - extra)


def _selective_error(actions: np.ndarray, correct: np.ndarray) -> float:
    answered = np.asarray(actions) == "answer"
    if not np.any(answered):
        return float("nan")
    return float(1.0 - correct[answered].mean())


def _milp_actions(df: pd.DataFrame, limit: int | None) -> np.ndarray:
    cap = len(df) if limit is None else int(limit)
    return _greedy_milp_fallback(
        df, cap, df["e_answer"].to_numpy(dtype=float), df["e_escalate"].to_numpy(dtype=float)
    )


def _policy2(df: pd.DataFrame, params: dict, limit: int | None, seed: int) -> np.ndarray:
    pri = priority_profit(df, params)
    return apply_capacity(np.where(pri > 0.0, "escalate", "answer"), pri, limit, seed=seed)


def _policy4(df: pd.DataFrame, params: dict, limit: int | None, seed: int) -> np.ndarray:
    actions = policy_conformal_full(
        df, params, calib_frac=float(params["policy"]["calib_frac"]), seed=seed
    )[0]
    return apply_capacity(actions, priority_conformal(df), limit, seed=seed)


def _limits(cfg: dict) -> list:
    return [int(x) for x in cfg["limits"]] + [None]


def _write(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(_json_safe(payload), ensure_ascii=False, indent=2), encoding="utf-8")


def _ci(values: list[float], n_boot: int, seed: int) -> dict:
    mean, lo, hi = bootstrap_mean_ci(np.asarray(values, dtype=float), n_boot=n_boot, seed=seed)
    return {"mean": mean, "ci95_lo": lo, "ci95_hi": hi, "n_seeds": len(values), "pays_off": bool(lo > 0.0)}


def main() -> None:
    params = yaml.safe_load((ROOT / "config" / "params.yaml").read_text(encoding="utf-8"))
    curve = params["capacity_curve"]
    seeds = [int(s) for s in curve["seeds"]]
    limits = _limits(curve)
    n = int(params["stream"]["n_contacts"])
    c_exp = float(params["compute"]["C_exp_rub"])
    n_boot = int(params["policy"]["n_boot"])
    base_seed = int(params["seed"])
    k_fracs = [float(x) for x in params["policy5b"]["k_fracs"]]
    epsilons = [float(x) for x in params["policy5b"]["epsilons"]]
    q_unlimited = [float(x) for x in params["policy4b"]["q_unlimited"]]

    oracle_rows: list[dict] = []
    p5_rows: list[dict] = []
    p4_rows: list[dict] = []
    plus_rows: list[dict] = []
    oracle_plot: list[dict] = []

    params_s = yaml.safe_load((ROOT / "config" / "params.yaml").read_text(encoding="utf-8"))
    params_s["savings"]["escalate_receives_S"] = True

    for seed in seeds:
        df = generate_stream(params, n=n, seed=seed)
        pi_ans, pi_esc_vec = realized_profits(df, params)
        correct = df["correct"].to_numpy(dtype=bool)
        for limit in limits:
            milp = _milp_actions(df, limit)
            oracle = policy_oracle(df, params, limit, seed=seed)
            zero = np.full(len(df), "answer", dtype=object)
            r_o = _mean_pi(oracle, pi_ans, pi_esc_vec)
            r_m = _mean_pi(milp, pi_ans, pi_esc_vec)
            r_0 = _mean_pi(zero, pi_ans, pi_esc_vec)
            gap = r_o - r_m
            span = r_o - r_0
            oracle_rows.append(
                {
                    "seed": seed,
                    "limit": limit,
                    "realized_oracle": r_o,
                    "realized_milp": r_m,
                    "realized_policy0": r_0,
                    "gap_oracle_minus_milp": gap,
                    "gap_share_of_oracle_minus_policy0": float(gap / span) if span != 0.0 else float("nan"),
                    "n_escalate_oracle": int((oracle == "escalate").sum()),
                    "n_escalate_milp": int((milp == "escalate").sum()),
                    "label": "цена несовершенства p_hat: потолок пользы от лучшего скорера",
                }
            )
            oracle_plot.append(
                {"policy": "6_oracle", "seed": seed, "limit": limit, "realized_profit": r_o}
            )

            a2 = _policy2(df, params, limit, seed)
            r2 = _mean_pi(a2, pi_ans, pi_esc_vec)
            e2 = _mean_e(a2, df)
            e_m = _mean_e(milp, df)
            if limit is None:
                variants = [("epsilon", eps) for eps in epsilons]
            else:
                variants = [("k_frac", k) for k in k_fracs]
            for kind, value in variants:
                kwargs = {"epsilon": value} if kind == "epsilon" else {"k_frac": value}
                actions, called, n_changed = policy_5b(df, params, limit, seed=seed, **kwargs)
                extra = float(called.mean()) * c_exp
                r5 = _mean_pi(actions, pi_ans, pi_esc_vec, extra)
                p5_rows.append(
                    {
                        "seed": seed,
                        "limit": limit,
                        "knob": kind,
                        "knob_value": value,
                        "realized_profit": r5,
                        "realized_policy2": r2,
                        "delta_realized_vs_policy2": r5 - r2,
                        "n_calls": int(called.sum()),
                        "c_exp_total": float(called.sum()) * c_exp,
                        "c_exp_per_contact": extra,
                        "n_changed_step3": n_changed,
                        "n_escalate": int((actions == "escalate").sum()),
                    }
                )

            a4 = _policy4(df, params, limit, seed)
            if limit is None:
                q_list = q_unlimited
            else:
                q_list = [float(limit) / float(n)]
            for q in q_list:
                a4b, tau, calib = policy_4b(df, params, q, seed=seed)
                p4_rows.append(
                    {
                        "seed": seed,
                        "limit": limit,
                        "q": q,
                        "tau_4b": tau,
                        "expected_4": _mean_e(a4, df),
                        "expected_4b": _mean_e(a4b, df),
                        "expected_milp": e_m,
                        "regret_4": e_m - _mean_e(a4, df),
                        "regret_4b": e_m - _mean_e(a4b, df),
                        "realized_4": _mean_pi(a4, pi_ans, pi_esc_vec),
                        "realized_4b": _mean_pi(a4b, pi_ans, pi_esc_vec),
                        "selective_error_4": _selective_error(a4, correct),
                        "selective_error_4b": _selective_error(a4b, correct),
                        "escalation_share_4": float(np.mean(a4 == "escalate")),
                        "escalation_share_4b": float(np.mean(a4b == "escalate")),
                        "escalation_share_4b_calib": float(np.mean(a4b[calib] == "escalate")),
                        "answer_share_4": float(np.mean(a4 == "answer")),
                        "answer_share_4b": float(np.mean(a4b == "answer")),
                    }
                )

            for flag, priced in ((False, params), (True, params_s)):
                milp_s = _milp_actions_for(df, priced, limit, seed)
                a2_s = _policy2(df, priced, limit, seed)
                plus_rows.append(
                    {
                        "seed": seed,
                        "limit": limit,
                        "escalate_receives_S": flag,
                        "expected_milp": _mean_e_params(milp_s, df, priced),
                        "expected_policy2": _mean_e_params(a2_s, df, priced),
                        "n_escalate_milp": int((milp_s == "escalate").sum()),
                        "same_set_as_without_s": None,
                        "escalated_index": None,
                    }
                )
            # Сравнение наборов заполним ниже, индексы не пишем в json целиком.
            set_off = _esc_set(df, params, limit, seed)
            set_on = _esc_set(df, params_s, limit, seed)
            plus_rows[-2]["same_set"] = set_off == set_on
            plus_rows[-1]["same_set"] = set_off == set_on
            plus_rows[-2].pop("escalated_index", None)
            plus_rows[-1].pop("escalated_index", None)
            plus_rows[-2].pop("same_set_as_without_s", None)
            plus_rows[-1].pop("same_set_as_without_s", None)

    _finish_oracle(oracle_rows, seeds, limits)
    _finish_5b(p5_rows, n_boot, base_seed)
    _finish_4b(p4_rows, seeds, limits)
    _finish_plus(plus_rows, seeds, limits)
    _plot_v2(oracle_plot, seeds, limits, n)
    print("oracle extensions: DONE", flush=True)


def _milp_actions_for(df, params, limit, seed):
    pri = priority_profit(df, params)
    # MILP при флаге — топ по ожидаемому выигрышу этих цен, не по колонке e_* исходного потока.
    return apply_capacity(np.where(pri > 0.0, "escalate", "answer"), pri, limit, seed=seed)


def _mean_e_params(actions, df, params) -> float:
    from src.policies import gain_from_score

    # e_answer(p_hat) и константа эскалации при ценах params.
    # gain = e_esc - e_ans ⇒ e_ans = e_esc - gain, но проще пересчитать.
    from src.policies import _cost_tuple
    from src.economics import expected_profit_answer, expected_profit_escalate

    s, r, c_h, c_ans, c_esc, s_esc = _cost_tuple(params)
    e_ans = np.asarray(
        expected_profit_answer(
            df["p_hat"].to_numpy(dtype=float),
            s=s,
            r=r,
            c_err_net_val=df["c_err_net"].to_numpy(dtype=float),
            c_answer=c_ans,
        ),
        dtype=float,
    )
    e_esc = float(expected_profit_escalate(c_human_t=c_h, c_escalate=c_esc, s_escalate=s_esc))
    return float(np.where(np.asarray(actions) == "answer", e_ans, e_esc).mean())


def _esc_set(df, params, limit, seed) -> frozenset:
    actions = _milp_actions_for(df, params, limit, seed)
    return frozenset(np.flatnonzero(actions == "escalate").tolist())


def _finish_oracle(rows: list[dict], seeds: list[int], limits: list) -> None:
    frame = pd.DataFrame(rows)
    summary = []
    for limit in limits:
        chunk = frame[frame["limit"].isna()] if limit is None else frame[frame["limit"] == limit]
        summary.append(
            {
                "limit": limit,
                "gap_mean": float(chunk["gap_oracle_minus_milp"].mean()),
                "gap_min": float(chunk["gap_oracle_minus_milp"].min()),
                "gap_max": float(chunk["gap_oracle_minus_milp"].max()),
                "share_mean": float(chunk["gap_share_of_oracle_minus_policy0"].mean()),
                "share_min": float(chunk["gap_share_of_oracle_minus_policy0"].min()),
                "share_max": float(chunk["gap_share_of_oracle_minus_policy0"].max()),
                "realized_oracle_mean": float(chunk["realized_oracle"].mean()),
                "realized_milp_mean": float(chunk["realized_milp"].mean()),
                "realized_policy0_mean": float(chunk["realized_policy0"].mean()),
            }
        )
    payload = {
        "label": "разрыв оракул−MILP — цена несовершенства p_hat, потолок пользы от лучшего скорера",
        "objective": "реализованная прибыль по истинному y",
        "seeds": seeds,
        "scorer_auroc": {
            "on_stream": ["p_hat"],
            "not_on_stream": ["v0", "v1", "nli"],
            "ran_milp_per_scorer": False,
            "note": (
                "Синтетический поток хранит один p_hat. v0, v1 и NLI есть на 20+13 FAQ, "
                "не в этом потоке. MILP по ним не запускался, точечный график не строился."
            ),
        },
        "summary": summary,
        "rows": rows,
    }
    _write(REPORTS / "oracle_gap.json", payload)
    pd.DataFrame(rows).to_csv(REPORTS / "oracle_gap.csv", index=False)
    print("wrote oracle_gap", flush=True)


def _finish_5b(rows: list[dict], n_boot: int, seed: int) -> None:
    frame = pd.DataFrame(rows)
    summary = []
    for (limit, knob, value), chunk in frame.groupby(["limit", "knob", "knob_value"], dropna=False):
        ci = _ci(chunk["delta_realized_vs_policy2"].tolist(), n_boot, seed)
        summary.append(
            {
                "limit": None if pd.isna(limit) else int(limit),
                "knob": knob,
                "knob_value": float(value),
                "realized_mean": float(chunk["realized_profit"].mean()),
                "policy2_mean": float(chunk["realized_policy2"].mean()),
                "delta": ci,
                "n_calls_mean": float(chunk["n_calls"].mean()),
                "c_exp_total_mean": float(chunk["c_exp_total"].mean()),
                "c_exp_per_contact_mean": float(chunk["c_exp_per_contact"].mean()),
                "n_changed_step3_mean": float(chunk["n_changed_step3"].mean()),
            }
        )
    payload = {
        "objective": "реализованная прибыль минус C_exp за фактические вызовы",
        "pays_off_rule": "нижняя граница 95% CI среднего по сидам > 0",
        "any_setting_pays_off": any(item["delta"]["pays_off"] for item in summary),
        "summary": summary,
        "rows": rows,
    }
    _write(REPORTS / "policy5b.json", payload)
    pd.DataFrame(rows).to_csv(REPORTS / "policy5b.csv", index=False)
    print("wrote policy5b", flush=True)


def _finish_4b(rows: list[dict], seeds: list[int], limits: list) -> None:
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
                "selective_error_4_mean": float(chunk["selective_error_4"].mean()),
                "selective_error_4b_mean": float(chunk["selective_error_4b"].mean()),
                "escalation_share_4_mean": float(chunk["escalation_share_4"].mean()),
                "escalation_share_4b_mean": float(chunk["escalation_share_4b"].mean()),
                "escalation_share_4b_calib_mean": float(chunk["escalation_share_4b_calib"].mean()),
            }
        )
    unlimited = [s for s in summary if s["limit"] is None]
    payload = {
        "selective_error": "доля ошибочных ответов среди отвеченных, весь поток",
        "guarantee_line": (
            "Политика 4 подбирает порог под селективную ошибку на калибровке, а не под прибыль. "
            "Цена этой гарантии — её regret к MILP без лимита."
        ),
        "unlimited_summary": unlimited,
        "summary": summary,
        "rows": rows,
    }
    _write(REPORTS / "policy4b.json", payload)
    pd.DataFrame(rows).to_csv(REPORTS / "policy4b.csv", index=False)
    print("wrote policy4b", flush=True)


def _finish_plus(rows: list[dict], seeds: list[int], limits: list) -> None:
    frame = pd.DataFrame(rows)
    # first limit where any seed has same_set False, scanning finite limits then None
    first_index = None
    per_seed = []
    for seed in seeds:
        sub = frame[frame["seed"] == seed]
        differ_at = []
        for limit in limits:
            chunk = sub[sub["limit"].isna()] if limit is None else sub[sub["limit"] == limit]
            on = chunk[chunk["escalate_receives_S"] == True]  # noqa: E712
            if not bool(on["same_set"].iloc[0]):
                differ_at.append(limit)
        per_seed.append(
            {
                "seed": seed,
                "limits_that_differ": differ_at,
                "first": differ_at[0] if differ_at else None,
            }
        )
        if differ_at:
            idx = limits.index(differ_at[0])
            if first_index is None or idx < first_index:
                first_index = idx
    first = None if first_index is None else limits[first_index]
    summary = []
    for limit in limits:
        for flag in (False, True):
            chunk = frame[frame["escalate_receives_S"] == flag]
            chunk = chunk[chunk["limit"].isna()] if limit is None else chunk[chunk["limit"] == limit]
            summary.append(
                {
                    "limit": limit,
                    "escalate_receives_S": flag,
                    "expected_milp_mean": float(chunk["expected_milp"].mean()),
                    "expected_policy2_mean": float(chunk["expected_policy2"].mean()),
                    "n_escalate_milp_mean": float(chunk["n_escalate_milp"].mean()),
                    "n_seeds_same_set": int(chunk["same_set"].sum()),
                    "n_seeds": int(len(chunk)),
                }
            )
    payload = {
        "first_limit_any_seed_differs": first,
        "any_seed_differs": first_index is not None,
        "differs_at_unlimited": any(
            (None in item["limits_that_differ"]) for item in per_seed
        ),
        "per_seed": per_seed,
        "summary": summary,
        "note": (
            "+S прибавляет одну и ту же величину к выигрышу каждого контакта, "
            "порядок топ-k не меняется, пока лимит не больше числа эскалаций без +S. "
            "Расхождение начинается, когда лимит забирает контакты с отрицательным выигрышем без +S."
        ),
    }
    _write(REPORTS / "plus_s_curve.json", payload)
    keep = frame.drop(columns=[c for c in frame.columns if c == "escalated_index"], errors="ignore")
    keep.to_csv(REPORTS / "plus_s_curve.csv", index=False)
    _plot_plus(summary, first, first_index is not None, limits)
    print("wrote plus_s_curve", flush=True)


def _plot_plus(summary: list[dict], first, any_diff: bool, limits: list) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    xs = [2000 if limit is None else limit for limit in limits]
    for flag, color, label in (
        (False, "#1a1a1a", "MILP без +S"),
        (True, "#27ae60", "MILP и политика 2 при +S"),
    ):
        ys = []
        for limit in limits:
            row = next(
                s for s in summary if s["limit"] == limit and s["escalate_receives_S"] is flag
            )
            ys.append(row["expected_milp_mean"])
        ax.plot(xs, ys, color=color, marker="o", label=label)
    if any_diff and first is None:
        ax.axvline(2000, color="#c0392b", ls="--", label="наборы расходятся без лимита")
    elif first is not None:
        ax.axvline(first, color="#c0392b", ls="--", label=f"наборы расходятся с лимита {first}")
    ax.set_xlabel("лимит эскалаций")
    ax.set_ylabel("ожидаемая прибыль, ₽/обр.")
    ax.set_title("Кривая при «эскалация получает +S»")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(REPORTS / "plus_s_curve.png", dpi=120)
    plt.close(fig)


def _plot_v2(oracle_plot: list[dict], seeds: list[int], limits: list, n: int) -> None:
    old = pd.read_csv(REPORTS / "capacity_curve.csv")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    colors = {
        "0_always": "#7f8c8d",
        "1_accuracy": "#2980b9",
        "2_profit": "#27ae60",
        "3_milp": "#1a1a1a",
        "4_conformal": "#e67e22",
        "5_dynamic": "#c0392b",
        "6_oracle": "#8e44ad",
    }
    x_of = lambda limit: n if limit is None else int(limit)  # noqa: E731
    for name, color in colors.items():
        if name == "6_oracle":
            sub = pd.DataFrame(oracle_plot)
        else:
            sub = old[old["policy"] == name]
        xs, mid, lo, hi = [], [], [], []
        for limit in limits:
            if name == "6_oracle":
                chunk = sub[sub["limit"].isna()] if limit is None else sub[sub["limit"] == limit]
                series = chunk["realized_profit"]
            else:
                if limit is None:
                    chunk = sub[sub["limit"].isna()]
                else:
                    chunk = sub[sub["limit"] == limit]
                series = chunk["realized_profit"]
            xs.append(x_of(limit))
            mid.append(float(series.mean()))
            lo.append(float(series.min()))
            hi.append(float(series.max()))
        ax.fill_between(xs, lo, hi, color=color, alpha=0.12)
        ax.plot(xs, mid, color=color, marker="o", label=name)
    ax.set_xlabel("лимит эскалаций")
    ax.set_ylabel("реализованная прибыль, ₽/обр.")
    ax.set_title("Реализованная прибыль от лимита, с оракулом")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(REPORTS / "capacity_curve_v2.png", dpi=120)
    plt.close(fig)
    print("wrote capacity_curve_v2.png", flush=True)


if __name__ == "__main__":
    main()
