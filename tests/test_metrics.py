"""Метрики кривых и ECE."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.run_experiment import per_risk_oracle_tau, profit_vs_chow_shift, profit_vs_tau
from src.economics import thresholds_by_risk
from src.metrics import auc_profit, aurc_risk, auroc, ece, risk_coverage_money
from src.policies import policy_milp, policy_profit
from src.policies import apply_overflow_penalty
from src.stream import generate_stream, realized_profit


def test_auroc_perfect_inverted_ties():
    y = np.array([0, 0, 1, 1])
    assert auroc(y, np.array([0.1, 0.2, 0.8, 0.9])) == pytest.approx(1.0)
    assert auroc(y, np.array([0.9, 0.8, 0.2, 0.1])) == pytest.approx(0.0)
    assert auroc(y, np.array([0.5, 0.5, 0.5, 0.5])) == pytest.approx(0.5)


def test_ece_perfect_calibration():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, 4000)
    y = rng.random(4000) < p
    assert ece(p, y) < 0.05


def test_curve_endpoints(params):
    df = generate_stream(params, n=80, seed=1)
    c = risk_coverage_money(df)
    assert c.iloc[0]["coverage"] == 0.0
    assert c.iloc[-1]["coverage"] == 1.0
    assert np.isfinite(auc_profit(c))
    assert np.isfinite(aurc_risk(c))


def test_tight_capacity_milp_beats_overtime(params):
    df = generate_stream(params, n=120, seed=3)
    a2 = policy_profit(df, params)
    cap = max(5, int((a2 == "escalate").sum() * 0.4))
    a3 = policy_milp(df, params, capacity=cap)
    assert int((a3 == "escalate").sum()) <= cap
    if int((a2 == "escalate").sum()) > cap:
        pi2 = apply_overflow_penalty(a2, df, cap).mean()
        pi3 = realized_profit(a3, df).mean()
        assert pi3 >= pi2 - 1e-6


def test_profit_vs_tau_realized_expected_gap(params):
    df = generate_stream(params, n=2000, seed=42)
    tau_df = profit_vs_tau(df, params)
    assert {"profit_realized_global", "profit_expected_global", "gap_calibration"}.issubset(tau_df.columns)
    assert (tau_df["profit"] == tau_df["profit_realized_global"]).all()
    assert np.isfinite(tau_df["profit_expected_global"]).all()
    # p_hat в среднем завышен относительно p_true (scale 0.95 + шум 0.08):
    # belief-решатель переоценивает прибыль на большинстве порогов
    assert (tau_df["gap_calibration"] < 0).mean() > 0.7
    # обратная совместимость: колонка profit и attrs политики 2
    assert float(tau_df.attrs["policy2_profit"]) == float(
        realized_profit(policy_profit(df, params), df).mean()
    )


def test_chow_shift_delta_zero_is_policy2(params):
    df = generate_stream(params, n=2000, seed=42)
    chow_df = profit_vs_chow_shift(df, params)
    a2 = policy_profit(df, params)
    pi2 = float(realized_profit(a2, df).mean())
    at_zero = chow_df.iloc[(chow_df["delta"]).abs().argmin()]["profit_realized"]
    assert at_zero == pi2
    # откалиброванный Чоу не хуже сырого Чоу
    assert float(chow_df["profit_realized"].max()) >= pi2 - 1e-9


def test_per_risk_oracle_bounds_global(params):
    df = generate_stream(params, n=2000, seed=42)
    oracle_df = per_risk_oracle_tau(df)
    assert set(oracle_df["risk"]) == set(df["risk"].unique())
    assert ((oracle_df["oracle_tau"] >= 0.05) & (oracle_df["oracle_tau"] <= 0.99)).all()
    # взвешенный per-risk oracle — верхняя граница семейства «порог на риск»
    w = oracle_df.set_index("risk")["oracle_profit"] * oracle_df.set_index("risk")["n"]
    pooled_oracle = float(w.sum() / oracle_df["n"].sum())
    tau_df = profit_vs_tau(df, params)
    assert pooled_oracle >= float(tau_df["profit"].max()) - 1e-9
    # oracle tau* растёт с риском: D/unknown строже A
    taus = dict(zip(oracle_df["risk"], oracle_df["oracle_tau"]))
    assert taus["A"] <= taus["D"] + 1e-9
    # Чоу близко к oracle по направлению (монотонность по риску та же)
    chow = thresholds_by_risk(params)
    assert chow["A"] < chow["D"]
