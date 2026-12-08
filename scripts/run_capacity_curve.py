"""Кривая прибыли от лимита. Пишет reports/capacity_curve.json|csv|png.

Старые отчёты не трогает. MILP на одном ограничении совпадает с отбором
limit наибольших выигрышей e_escalate − e_answer(p_hat); scipy.milp сверяется
на seed 42 и лимите 300.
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

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.metrics import _json_safe  # noqa: E402
from src.policies import (  # noqa: E402
    _greedy_milp_fallback,
    apply_capacity,
    policy_accuracy,
    policy_always_answer,
    policy_conformal_full,
    policy_dynamic,
    policy_milp,
    policy_profit,
    priority_accuracy,
    priority_conformal,
    priority_dynamic,
    priority_profit,
)
from src.stream import generate_stream  # noqa: E402

OUT_JSON = ROOT / "reports" / "capacity_curve.json"
OUT_CSV = ROOT / "reports" / "capacity_curve.csv"
OUT_PNG = ROOT / "reports" / "capacity_curve.png"

PRIORITY_NOTE = {
    "0_always": "эскалаций нет, priority не используется",
    "1_accuracy": "1 − p_hat",
    "2_profit": "e_escalate − e_answer(p_hat), без p_true",
    "3_milp": "oracle: тот же выигрыш, это верхняя граница, не эвристика",
    "4_conformal": "nonconformity 1 − p_hat; калибровка не получает бесконечный приоритет",
    "5_dynamic": "−p_used, где p_used = p_exp в серой зоне и p_hat иначе",
    "clip": "лишние escalate становятся answer; политики 0–5 refuse не выпускают",
}


def _expected(actions: np.ndarray, df: pd.DataFrame, used: np.ndarray | None, c_exp: float) -> float:
    e = np.where(
        np.asarray(actions) == "answer",
        df["e_answer"].to_numpy(dtype=float),
        df["e_escalate"].to_numpy(dtype=float),
    ).astype(float)
    if used is not None:
        e = e - np.asarray(used, dtype=float) * c_exp
    return float(e.mean())


def _realized(actions: np.ndarray, df: pd.DataFrame, used: np.ndarray | None, c_exp: float) -> float:
    pi = np.where(
        np.asarray(actions) == "answer",
        df["pi_answer"].to_numpy(dtype=float),
        df["pi_escalate"].to_numpy(dtype=float),
    ).astype(float)
    if used is not None:
        pi = pi - np.asarray(used, dtype=float) * c_exp
    return float(pi.mean())


def _pack(policy: str, seed: int, limit, actions, df, milp_ep: float, used, c_exp: float) -> dict:
    n_esc = int((np.asarray(actions) == "escalate").sum())
    ep = _expected(actions, df, used, c_exp)
    rp = _realized(actions, df, used, c_exp)
    n_calls = 0 if used is None else int(np.asarray(used).sum())
    return {
        "policy": policy,
        "seed": int(seed),
        "limit": None if limit is None else int(limit),
        "n_escalate": n_esc,
        "expected_profit": ep,
        "realized_profit": rp,
        "regret_expected": float(milp_ep - ep),
        "n_exp_calls": n_calls,
        "c_exp_per_contact": float(n_calls * c_exp / len(df)),
    }


def main() -> None:
    params = yaml.safe_load((ROOT / "config" / "params.yaml").read_text(encoding="utf-8"))
    cfg = params["capacity_curve"]
    seeds = [int(s) for s in cfg["seeds"]]
    limits = [int(x) for x in cfg["limits"]]
    n = int(params["stream"]["n_contacts"])
    c_exp = float(params["compute"]["C_exp_rub"])
    rows: list[dict] = []
    scipy_check = None

    for seed in seeds:
        df = generate_stream(params, n=n, seed=seed)
        native = {
            "0_always": policy_always_answer(df),
            "1_accuracy": policy_accuracy(df, float(params["policy"]["accuracy_threshold"])),
            "2_profit": policy_profit(df, params),
            "4_conformal": policy_conformal_full(
                df, params, calib_frac=float(params["policy"]["calib_frac"]), seed=seed
            )[0],
            "5_dynamic": policy_dynamic(df, params)[0],
        }
        pri = {
            "0_always": np.zeros(len(df)),
            "1_accuracy": priority_accuracy(df),
            "2_profit": priority_profit(df, params),
            "4_conformal": priority_conformal(df),
            "5_dynamic": priority_dynamic(df, params)[0],
        }
        _a5, used5 = policy_dynamic(df, params)
        e_ans = df["e_answer"].to_numpy(dtype=float)
        e_esc = df["e_escalate"].to_numpy(dtype=float)
        for limit in list(limits) + [None]:
            cap = len(df) if limit is None else int(limit)
            milp = _greedy_milp_fallback(df, cap, e_ans, e_esc)
            milp_ep = _expected(milp, df, None, c_exp)
            rows.append(_pack("3_milp", seed, limit, milp, df, milp_ep, None, c_exp))
            for name, actions in native.items():
                used = used5 if name == "5_dynamic" else None
                clipped = apply_capacity(actions, pri[name], limit, seed=seed)
                rows.append(_pack(name, seed, limit, clipped, df, milp_ep, used, c_exp))
        if seed == int(params["seed"]) and scipy_check is None:
            cap = int(params["price_sensitivity"]["capacity"])
            solver = policy_milp(df, params, capacity=cap)
            greedy = _greedy_milp_fallback(df, cap, e_ans, e_esc)
            scipy_check = {
                "seed": seed,
                "limit": cap,
                "abs_expected_diff": abs(_expected(solver, df, None, c_exp) - _expected(greedy, df, None, c_exp)),
            }
            print(f"scipy vs greedy |ΔEP|={scipy_check['abs_expected_diff']:.3e}", flush=True)

    table = pd.DataFrame(rows)
    OUT_CSV.write_text(table.to_csv(index=False), encoding="utf-8")

    # График: среднее и полоса min–max по сидам. «Без лимита» — точка x = n.
    fig, ax = plt.subplots(figsize=(8, 4.5))
    colors = {
        "0_always": "#7f8c8d",
        "1_accuracy": "#2980b9",
        "2_profit": "#27ae60",
        "3_milp": "#1a1a1a",
        "4_conformal": "#e67e22",
        "5_dynamic": "#c0392b",
    }
    x_finite = limits
    for name, color in colors.items():
        sub = table[table["policy"] == name]
        xs, mid, lo, hi = [], [], [], []
        for limit in x_finite + [None]:
            chunk = sub[sub["limit"].isna() if limit is None else sub["limit"] == limit]
            xs.append(n if limit is None else limit)
            mid.append(float(chunk["expected_profit"].mean()))
            lo.append(float(chunk["expected_profit"].min()))
            hi.append(float(chunk["expected_profit"].max()))
        ax.fill_between(xs, lo, hi, color=color, alpha=0.15)
        ax.plot(xs, mid, color=color, marker="o", label=name)
    ax.set_xlabel("лимит эскалаций")
    ax.set_ylabel("ожидаемая прибыль, ₽/обр.")
    ax.set_title("Прибыль от лимита операторов (полоса min–max по сидам)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=120)
    plt.close(fig)

    compare = [int(x) for x in cfg["compare_limits"]]
    summary = []
    for limit in compare + [None]:
        for name in colors:
            chunk = table[(table["policy"] == name) & (table["limit"].isna() if limit is None else table["limit"] == limit)]
            summary.append(
                {
                    "policy": name,
                    "limit": limit,
                    "expected_mean": float(chunk["expected_profit"].mean()),
                    "expected_min": float(chunk["expected_profit"].min()),
                    "expected_max": float(chunk["expected_profit"].max()),
                    "regret_mean": float(chunk["regret_expected"].mean()),
                    "n_escalate_mean": float(chunk["n_escalate"].mean()),
                    "realized_mean": float(chunk["realized_profit"].mean()),
                    "n_exp_calls_mean": float(chunk["n_exp_calls"].mean()),
                    "c_exp_per_contact_mean": float(chunk["c_exp_per_contact"].mean()),
                }
            )
    # Где политики 1/4/5 дальше всего от MILP.
    heur = table[table["policy"].isin(["1_accuracy", "4_conformal", "5_dynamic"])]
    worst = heur.loc[heur["regret_expected"].idxmax()]
    pay = []
    for limit in list(limits) + [None]:
        p5 = table[(table["policy"] == "5_dynamic") & (table["limit"].isna() if limit is None else table["limit"] == limit)]
        p2 = table[(table["policy"] == "2_profit") & (table["limit"].isna() if limit is None else table["limit"] == limit)]
        merged = p5.merge(p2, on="seed", suffixes=("_5", "_2"))
        delta_real = float((merged["realized_profit_5"] - merged["realized_profit_2"]).mean())
        pay.append({"limit": limit, "realized_5_minus_2": delta_real, "pays_off": delta_real > 0})

    report = {
        "priority": PRIORITY_NOTE,
        "n": n,
        "seeds": seeds,
        "limits": limits + [None],
        "objective": "expected profit по p_hat; regret = MILP − политика. realized — отдельно, с вычетом C_exp у политики 5",
        "scipy_check": scipy_check,
        "summary": summary,
        "worst_regret": {
            "policy": str(worst["policy"]),
            "seed": int(worst["seed"]),
            "limit": None if pd.isna(worst["limit"]) else int(worst["limit"]),
            "regret_expected": float(worst["regret_expected"]),
        },
        "scorer_pays_off": pay,
        "any_limit_scorer_pays_off": any(item["pays_off"] for item in pay),
    }
    OUT_JSON.write_text(json.dumps(_json_safe(report), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {OUT_JSON}", flush=True)
    print(f"wrote {OUT_CSV}", flush=True)
    print(f"wrote {OUT_PNG}", flush=True)


if __name__ == "__main__":
    main()
