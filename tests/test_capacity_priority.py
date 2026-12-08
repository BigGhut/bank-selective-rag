"""Лимит операторов режется по собственному priority политики, не по выигрышу MILP."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.policies import (
    _greedy_milp_fallback,
    apply_capacity,
    policy_milp,
    policy_profit,
    priority_profit,
)
from src.stream import generate_stream


def _profit(actions: np.ndarray, df: pd.DataFrame) -> float:
    e = np.where(actions == "answer", df["e_answer"].to_numpy(), df["e_escalate"].to_numpy())
    return float(np.mean(e))


def test_gain_priority_matches_milp(params):
    df = generate_stream(params, n=120, seed=42)
    cap = 15
    native = policy_profit(df, params)
    clipped = apply_capacity(native, priority_profit(df, params), cap, seed=int(params["seed"]))
    milp = policy_milp(df, params, capacity=cap)
    assert abs(_profit(clipped, df) - _profit(milp, df)) < 1e-9
    assert int((clipped == "escalate").sum()) <= cap
    assert set(clipped).issubset({"answer", "escalate"})


def test_random_priority_is_below_milp(params):
    rng = np.random.default_rng(int(params["seed"]))
    n = 80
    base = generate_stream(params, n=n, seed=1)
    df = base.copy()
    # Дорогая половина: эскалация сильно выгоднее, чем у дешёвой.
    df["c_err_net"] = np.where(np.arange(n) < n // 2, 400.0, 30.0)
    df["p_hat"] = np.linspace(0.05, 0.55, n)
    s = float(params["savings"]["S_rub"])
    r = float(params["savings"]["R_rub"])
    c_ans = float(params["compute"]["C_answer_rub"])
    c_h = float(params["operator"]["escalate_cost_rub"])
    c_esc = float(params["compute"]["C_escalate_rub"])
    p = df["p_hat"].to_numpy()
    nets = df["c_err_net"].to_numpy()
    df["e_answer"] = p * (s + r) - (1.0 - p) * nets - c_ans
    df["e_escalate"] = -c_h - c_esc
    cap = 10
    want = np.full(n, "escalate", dtype=object)
    milp = _greedy_milp_fallback(
        df, cap, df["e_answer"].to_numpy(), np.full(n, float(df["e_escalate"].iloc[0]))
    )
    random_pri = rng.random(n)
    clipped = apply_capacity(want, random_pri, cap, seed=int(params["seed"]))
    gap = _profit(milp, df) - _profit(clipped, df)
    assert gap > 1.0
    kept = set(np.flatnonzero(clipped == "escalate"))
    assert kept.issubset(set(np.flatnonzero(want == "escalate")))


def test_tie_break_follows_seed():
    decisions = np.array(["escalate", "escalate", "answer"], dtype=object)
    priority = np.array([1.0, 1.0, 5.0])
    a = apply_capacity(decisions, priority, 1, seed=1)
    b = apply_capacity(decisions, priority, 1, seed=1)
    assert np.array_equal(a, b)
    assert int((a == "escalate").sum()) == 1
    assert a[2] == "answer"
    outcomes = {
        tuple(apply_capacity(decisions, priority, 1, seed=seed)) for seed in range(40)
    }
    assert len(outcomes) >= 2
