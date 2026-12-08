"""Инварианты модели прибыли (RESEARCH §7.5)."""

from __future__ import annotations

import numpy as np
import pytest

from src.economics import (
    answer_threshold,
    chow_threshold,
    expected_profit_answer,
)


def test_monotonicity_profit_in_p():
    ps = np.linspace(0.0, 1.0, 21)
    profits = [
        expected_profit_answer(p, s=80.0, r=0.0, c_err_net_val=90.0, c_answer=2.0)
        for p in ps
    ]
    assert all(profits[i] <= profits[i + 1] + 1e-12 for i in range(len(profits) - 1))


def test_chow_limit_is_indifference():
    s, c_h, c_err, c_ans, c_esc = 80.0, 52.0, 80.0, 2.0, 0.0
    tau = chow_threshold(
        s=s, c_human_t=c_h, c_err=c_err, c_answer=c_ans, c_escalate=c_esc
    )
    expected = (c_err + c_ans - c_h - c_esc) / (s + c_err)
    assert tau == pytest.approx(expected)
    assert 0.0 < tau < 1.0
    gap = expected_profit_answer(tau, s=s, r=0.0, c_err_net_val=c_err, c_answer=c_ans) - (
        -c_h - c_esc
    )
    assert abs(gap) < 1e-9


def test_s_equals_c_human_is_not_degenerate_one():
    """Старая формула при S = C_human·t давала порог 1. Точка безразличия — нет."""
    tau = chow_threshold(s=52.0, c_human_t=52.0, c_err=80.0, c_answer=0.0, c_escalate=0.0)
    assert tau == pytest.approx((80.0 - 52.0) / (52.0 + 80.0))
    assert tau < 1.0


def test_infinite_error_escalates():
    tau = answer_threshold(
        s=40.0, r=0.0, c_human_t=52.0, c_err_net_val=1e12, c_answer=0.0, c_escalate=0.0
    )
    assert tau == pytest.approx(1.0, abs=1e-6)


def test_params_s_not_equal_escalate_cost(params):
    s = float(params["savings"]["S_rub"])
    c_h = float(params["operator"]["escalate_cost_rub"])
    assert s != c_h


def test_milp_capacity_feasible():
    from scipy.optimize import milp, LinearConstraint, Bounds

    c = np.array([-3.0, -1.0, -4.0, -2.0])
    cons = LinearConstraint(np.ones((1, 4)), lb=0, ub=2)
    res = milp(
        c=c,
        constraints=cons,
        integrality=np.ones(4),
        bounds=Bounds(0, 1),
    )
    assert res.success
    assert res.x.sum() <= 2 + 1e-9


def test_choose_action_matches_threshold():
    from src.economics import choose_action, answer_threshold

    s, r, c_h, net = 120.0, 0.0, 52.0, 60.0
    tau = answer_threshold(
        s=s, r=r, c_human_t=c_h, c_err_net_val=net, c_answer=2.0, c_escalate=0.0
    )
    below = choose_action(max(tau - 0.05, 0.0), s=s, r=r, c_human_t=c_h, c_err_net_val=net, c_answer=2.0, c_escalate=0.0)
    above = choose_action(min(tau + 0.05, 1.0), s=s, r=r, c_human_t=c_h, c_err_net_val=net, c_answer=2.0, c_escalate=0.0)
    assert below == "escalate"
    assert above == "answer"
