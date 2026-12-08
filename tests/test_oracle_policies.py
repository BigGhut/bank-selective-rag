"""Оракул по y, политика 5b при k=0 и доля эскалаций политики 4b."""

from __future__ import annotations

import numpy as np

from src.policies import (
    _greedy_milp_fallback,
    apply_capacity,
    policy_4b,
    policy_5b,
    policy_oracle,
    policy_profit,
    priority_conformal,
    priority_profit,
    realized_profits,
)
from src.stream import generate_stream


def _realized(actions: np.ndarray, pi_ans: np.ndarray, pi_esc: np.ndarray) -> float:
    return float(np.where(actions == "answer", pi_ans, pi_esc).mean())


def test_oracle_realized_beats_milp(params):
    df = generate_stream(params, n=80, seed=42)
    pi_ans, pi_esc = realized_profits(df, params)
    e_ans = df["e_answer"].to_numpy(dtype=float)
    e_esc = df["e_escalate"].to_numpy(dtype=float)
    for cap in (0, 1, 7, 40, None):
        oracle = policy_oracle(df, params, cap, seed=int(params["seed"]))
        milp_cap = len(df) if cap is None else int(cap)
        milp = _greedy_milp_fallback(df, milp_cap, e_ans, e_esc)
        assert _realized(oracle, pi_ans, pi_esc) >= _realized(milp, pi_ans, pi_esc) - 1e-9


def test_policy_5b_k0_matches_policy2(params):
    df = generate_stream(params, n=60, seed=3)
    pri = priority_profit(df, params)
    base = apply_capacity(
        np.where(pri > 0.0, "escalate", "answer"), pri, 12, seed=int(params["seed"])
    )
    actions, called, n_changed = policy_5b(
        df, params, 12, k_frac=0.0, seed=int(params["seed"])
    )
    assert int(called.sum()) == 0
    assert n_changed == 0
    assert np.array_equal(actions, base)
    assert np.array_equal(policy_profit(df, params)[pri <= 0.0], np.full((pri <= 0.0).sum(), "answer"))


def test_policy_4b_hits_target_rate(params):
    df = generate_stream(params, n=500, seed=42)
    q = float(params["policy4b"]["q_default"])
    actions, _tau, calib = policy_4b(df, params, q, seed=int(params["seed"]))
    share = float(np.mean(actions[calib] == "escalate"))
    assert abs(share - q) <= 0.01


def test_policy_4b_capacity_does_not_exceed_milp(params):
    df = generate_stream(params, n=200, seed=42)
    cap = 20
    actions, _tau, _calib = policy_4b(df, params, cap / len(df), seed=int(params["seed"]))
    capped = apply_capacity(actions, priority_conformal(df), cap, seed=int(params["seed"]))
    assert int((capped == "escalate").sum()) <= cap
    milp = _greedy_milp_fallback(
        df, cap, df["e_answer"].to_numpy(dtype=float), df["e_escalate"].to_numpy(dtype=float)
    )
    def ep(act: np.ndarray) -> float:
        e = np.where(act == "answer", df["e_answer"].to_numpy(), df["e_escalate"].to_numpy())
        return float(np.mean(e))

    assert ep(capped) <= ep(milp) + 1e-9
