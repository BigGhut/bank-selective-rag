"""Точка безразличия answer vs escalate совпадает с answer_threshold."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from src.economics import (
    answer_threshold,
    c_err_net,
    expected_profit_answer,
    expected_profit_escalate,
)


def _p_star(s, r, c_human_t, c_err_net_val, c_answer, c_escalate) -> float:
    return float(
        answer_threshold(
            s=s,
            r=r,
            c_human_t=c_human_t,
            c_err_net_val=c_err_net_val,
            c_answer=c_answer,
            c_escalate=c_escalate,
        )
    )


def _gap(p, *, s, r, c_human_t, net, c_answer, c_escalate) -> float:
    ep_a = expected_profit_answer(p, s=s, r=r, c_err_net_val=net, c_answer=c_answer)
    ep_e = expected_profit_escalate(c_human_t=c_human_t, c_escalate=c_escalate)
    return float(ep_a - ep_e)


def _yaml_cases(params):
    s = float(params["savings"]["S_rub"])
    r = float(params["savings"]["R_rub"])
    c_h = float(params["operator"]["escalate_cost_rub"])
    c_err = float(params["error"]["C_err_rub"])
    c_churn = float(params["error"]["C_churn_rub"])
    c_ans = float(params["compute"]["C_answer_rub"])
    c_esc = float(params["compute"]["C_escalate_rub"])
    cases = []
    for _risk, c_reg in params["error"]["C_reg_by_risk"].items():
        net = float(c_err_net(c_err, float(c_reg), c_churn))
        cases.append((s, r, c_h, net, c_ans, c_esc))
    return cases


def _random_interior_cases(params, n: int = 50):
    rng = np.random.default_rng(int(params["seed"]))
    out = []
    while len(out) < n:
        s = float(rng.uniform(40.0, 200.0))
        r = float(rng.uniform(0.0, 30.0))
        c_h = float(rng.uniform(0.0, 80.0))
        net = float(rng.uniform(5.0, 250.0))
        c_ans = float(rng.uniform(0.0, 15.0))
        c_esc = float(rng.uniform(0.0, 10.0))
        den = s + r + net
        raw = (net + c_ans - c_h - c_esc) / den
        if den > 0 and 0.02 < raw < 0.98:
            out.append((s, r, c_h, net, c_ans, c_esc))
    return out


def test_yaml_grid_is_indifference(params):
    for s, r, c_h, net, c_ans, c_esc in _yaml_cases(params):
        p_star = _p_star(s, r, c_h, net, c_ans, c_esc)
        assert 0.0 < p_star < 1.0
        assert abs(_gap(p_star, s=s, r=r, c_human_t=c_h, net=net, c_answer=c_ans, c_escalate=c_esc)) < 1e-9


def test_random_sets_are_indifference(params):
    for s, r, c_h, net, c_ans, c_esc in _random_interior_cases(params, n=50):
        p_star = _p_star(s, r, c_h, net, c_ans, c_esc)
        assert abs(_gap(p_star, s=s, r=r, c_human_t=c_h, net=net, c_answer=c_ans, c_escalate=c_esc)) < 1e-9


def test_above_threshold_answer_below_escalate(params):
    for s, r, c_h, net, c_ans, c_esc in _yaml_cases(params) + _random_interior_cases(params, n=50):
        p_star = _p_star(s, r, c_h, net, c_ans, c_esc)
        hi = min(1.0, p_star + 0.05)
        lo = max(0.0, p_star - 0.05)
        assert hi > p_star and lo < p_star
        assert _gap(hi, s=s, r=r, c_human_t=c_h, net=net, c_answer=c_ans, c_escalate=c_esc) > 0
        assert _gap(lo, s=s, r=r, c_human_t=c_h, net=net, c_answer=c_ans, c_escalate=c_esc) < 0


def test_c_human_zero_and_t_zero():
    # t свёрнут в escalate_cost_rub: оба края — это c_human_t = 0.
    s, r, net, c_ans, c_esc = 120.0, 0.0, 60.0, 2.0, 0.0
    for c_h in (0.0, 0.0):
        p_star = _p_star(s, r, c_h, net, c_ans, c_esc)
        assert p_star == pytest.approx((net + c_ans - c_esc) / (s + r + net))
        assert abs(_gap(p_star, s=s, r=r, c_human_t=c_h, net=net, c_answer=c_ans, c_escalate=c_esc)) < 1e-9


def test_p_star_below_zero_clips_and_warns():
    # Дорогая эскалация: сырой корень отрицательный, клип в 0.
    with pytest.warns(UserWarning, match="клипован"):
        p_star = _p_star(120.0, 0.0, 200.0, 10.0, 0.0, 0.0)
    assert p_star == 0.0
    assert _gap(0.0, s=120.0, r=0.0, c_human_t=200.0, net=10.0, c_answer=0.0, c_escalate=0.0) > 0


def test_p_star_above_one_clips_and_warns():
    with pytest.warns(UserWarning, match="клипован"):
        p_star = _p_star(10.0, 0.0, 0.0, 10.0, 100.0, 0.0)
    assert p_star == 1.0
    assert _gap(1.0, s=10.0, r=0.0, c_human_t=0.0, net=10.0, c_answer=100.0, c_escalate=0.0) < 0


def test_escalate_receives_s_raises_threshold():
    # S на эскалации делает ответ менее выгодным: p* выше, прибыли в точке равны.
    s, r, c_h, net, c_ans, c_esc = 120.0, 0.0, 52.0, 60.0, 2.0, 0.0
    p_star = answer_threshold(
        s=s,
        r=r,
        c_human_t=c_h,
        c_err_net_val=net,
        c_answer=c_ans,
        c_escalate=c_esc,
        s_escalate=s,
    )
    assert p_star == pytest.approx((net + c_ans - c_h - c_esc + s) / (s + r + net))
    assert p_star > _p_star(s, r, c_h, net, c_ans, c_esc)
    ep_e = expected_profit_escalate(c_human_t=c_h, c_escalate=c_esc, s_escalate=s)
    ep_a = expected_profit_answer(p_star, s=s, r=r, c_err_net_val=net, c_answer=c_ans)
    assert abs(ep_a - ep_e) < 1e-9


def test_vector_matches_scalar(params):
    cases = _yaml_cases(params)
    nets = np.array([c[3] for c in cases])
    s, r, c_h, _, c_ans, c_esc = cases[0]
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        vec = answer_threshold(
            s=s, r=r, c_human_t=c_h, c_err_net_val=nets, c_answer=c_ans, c_escalate=c_esc
        )
    for i, case in enumerate(cases):
        assert float(vec[i]) == pytest.approx(_p_star(*case))
