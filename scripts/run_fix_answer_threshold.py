"""Сравнение порога до и после точки безразличия. Пишет только reports/fix_answer_threshold.json."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.economics import c_err_net, thresholds_by_risk  # noqa: E402
from src.metrics import _json_safe  # noqa: E402
from src.policies import (  # noqa: E402
    apply_overflow_penalty,
    policy_accuracy,
    policy_always_answer,
    policy_conformal_full,
    policy_dynamic,
    policy_milp,
    policy_profit,
)
from src.stream import generate_stream  # noqa: E402

OUT = ROOT / "reports" / "fix_answer_threshold.json"

FORMULA = (
    "p* = (C_err_net + C_answer - C_human·t - C_escalate) / (S + R + C_err_net); "
    "старый порог = (C_human·t + C_err_net) / (S + C_err_net + R)"
)


def _legacy_threshold(*, s, r, c_human_t, c_err_net_val, c_answer, c_escalate):
    """Формула до исправления. C_answer и C_escalate игнорируются, как раньше."""
    del c_answer, c_escalate
    net = np.asarray(c_err_net_val, dtype=float)
    den = s + net + r
    invalid = den <= 0
    raw = np.where(invalid, 1.0, (c_human_t + net) / np.where(invalid, 1.0, den))
    clipped = np.clip(raw, 0.0, 1.0)
    if isinstance(c_err_net_val, np.ndarray):
        return clipped
    return float(np.asarray(clipped).reshape(-1)[0])


def _expected(actions: np.ndarray, df: pd.DataFrame, used_exp: np.ndarray | None, c_exp: float) -> float:
    e = np.where(
        np.asarray(actions) == "answer",
        df["e_answer"].to_numpy(dtype=float),
        df["e_escalate"].to_numpy(dtype=float),
    )
    if used_exp is not None:
        e = e - np.asarray(used_exp, dtype=float) * c_exp
    return float(e.mean())


def _expected_overtime(actions: np.ndarray, df: pd.DataFrame, capacity: int, mult: float) -> float:
    e = np.where(
        np.asarray(actions) == "answer",
        df["e_answer"].to_numpy(dtype=float),
        df["e_escalate"].to_numpy(dtype=float),
    ).astype(float)
    esc_idx = np.flatnonzero(np.asarray(actions) == "escalate")
    if len(esc_idx) <= capacity:
        return float(e.mean())
    gain = df["e_escalate"].to_numpy(dtype=float)[esc_idx] - df["e_answer"].to_numpy(dtype=float)[esc_idx]
    order = np.argsort(-gain, kind="stable")
    extra = esc_idx[order[int(capacity) :]]
    e[extra] = mult * df["e_escalate"].to_numpy(dtype=float)[extra]
    return float(e.mean())


def _row(name: str, old: np.ndarray, new: np.ndarray, e_old: float, e_new: float) -> dict:
    changed = int((np.asarray(old) != np.asarray(new)).sum())
    return {
        "policy": name,
        "n": int(len(new)),
        "n_decisions_changed": changed,
        "n_answer_before": int((np.asarray(old) == "answer").sum()),
        "n_answer_after": int((np.asarray(new) == "answer").sum()),
        "expected_profit_before": e_old,
        "expected_profit_after": e_new,
        "delta_expected_profit": e_new - e_old,
    }


def main() -> None:
    params = yaml.safe_load((ROOT / "config" / "params.yaml").read_text(encoding="utf-8"))
    n = int(params["stream"]["n_contacts"])
    seed = int(params["seed"])
    df = generate_stream(params, n=n, seed=seed)
    cap = int(np.floor(float(params["policy"]["tight_capacity_share"]) * len(df)))
    mult = float(params["policy"]["overtime_mult"])
    c_exp = float(params["compute"]["C_exp_rub"])
    calib_frac = float(params["policy"]["calib_frac"])

    s = float(params["savings"]["S_rub"])
    r = float(params["savings"]["R_rub"])
    c_h = float(params["operator"]["escalate_cost_rub"])
    c_err = float(params["error"]["C_err_rub"])
    c_churn = float(params["error"]["C_churn_rub"])
    c_ans = float(params["compute"]["C_answer_rub"])
    c_esc = float(params["compute"]["C_escalate_rub"])

    thresholds = {}
    for risk, c_reg in params["error"]["C_reg_by_risk"].items():
        net = float(c_err_net(c_err, float(c_reg), c_churn))
        old = _legacy_threshold(
            s=s, r=r, c_human_t=c_h, c_err_net_val=net, c_answer=c_ans, c_escalate=c_esc
        )
        thresholds[str(risk)] = {
            "C_err_net": net,
            "old": old,
            "new": thresholds_by_risk(params)[str(risk)],
        }

    import src.policies as pol

    saved = pol.answer_threshold
    pol.answer_threshold = _legacy_threshold
    try:
        a2_old = policy_profit(df, params)
        a5_old, used5_old = policy_dynamic(df, params)
    finally:
        pol.answer_threshold = saved

    a0 = policy_always_answer(df)
    a1 = policy_accuracy(df, float(params["policy"]["accuracy_threshold"]))
    a2 = policy_profit(df, params)
    a3 = policy_milp(df, params, capacity=cap)
    a4, _tau4, test_mask = policy_conformal_full(df, params, calib_frac=calib_frac, seed=seed)
    a5, used5 = policy_dynamic(df, params)

    rows = [
        _row("0_always", a0, a0, _expected(a0, df, None, c_exp), _expected(a0, df, None, c_exp)),
        _row("1_accuracy", a1, a1, _expected(a1, df, None, c_exp), _expected(a1, df, None, c_exp)),
        _row("2_profit", a2_old, a2, _expected(a2_old, df, None, c_exp), _expected(a2, df, None, c_exp)),
        _row(
            "2_overtime",
            a2_old,
            a2,
            _expected_overtime(a2_old, df, cap, mult),
            _expected_overtime(a2, df, cap, mult),
        ),
        _row("3_milp", a3, a3, _expected(a3, df, None, c_exp), _expected(a3, df, None, c_exp)),
        _row(
            "4_conformal_test",
            np.asarray(a4)[test_mask],
            np.asarray(a4)[test_mask],
            _expected(np.asarray(a4)[test_mask], df.iloc[np.flatnonzero(test_mask)], None, c_exp),
            _expected(np.asarray(a4)[test_mask], df.iloc[np.flatnonzero(test_mask)], None, c_exp),
        ),
        _row(
            "5_dynamic",
            a5_old,
            a5,
            _expected(a5_old, df, used5_old, c_exp),
            _expected(a5, df, used5, c_exp),
        ),
    ]
    # Сверка: штраф овертайма на эскалации совпадает с realized-функцией,
    # потому что pi_escalate = e_escalate. Ответные строки в этой сверке не участвуют.
    realized_ot = float(apply_overflow_penalty(a2, df, cap, params=params).mean())

    report = {
        "formula": FORMULA,
        "note": (
            "Ожидаемая прибыль — среднее e_answer / e_escalate по решению. "
            "Политика 5 вычитает C_exp за вызов p_exp. "
            "Порог используют только политика 2 и серая зона политики 5. "
            "MILP сравнивает сами EP и от формулы порога не зависит."
        ),
        "stream": {"n": n, "seed": seed, "tight_capacity": cap},
        "costs": {
            "S": s,
            "R": r,
            "C_human_t": c_h,
            "C_answer": c_ans,
            "C_escalate": c_esc,
        },
        "thresholds_by_risk": thresholds,
        "policies": rows,
        "policy2_overtime_realized_after": realized_ot,
        "sensitivity": (
            "От порога зависят решения политики 2: доля эскалаций H7.8 (e) и H7.9.2 (d) "
            "и рублёвые сравнения deploy. AUROC H7.9.1, H7.9.3 и H8.1 от порога не зависят. "
            "Замороженные reports/h7* не переписывались."
        ),
    }
    OUT.write_text(json.dumps(_json_safe(report), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {OUT}")
    for row in rows:
        print(
            f"{row['policy']}: changed={row['n_decisions_changed']} "
            f"EP {row['expected_profit_before']:.3f} -> {row['expected_profit_after']:.3f}"
        )


if __name__ == "__main__":
    main()
