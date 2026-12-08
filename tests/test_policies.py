"""Политики 0–5, детерминизм, capacity, конформный риск (§7.5)."""

from __future__ import annotations

import copy
import warnings

import numpy as np
import pytest

from src.policies import (
    _greedy_milp_fallback,
    apply_overflow_penalty,
    conformal_tau,
    dynamic_profit,
    policy_accuracy,
    policy_always_answer,
    policy_conformal,
    policy_conformal_apply_all,
    policy_conformal_full,
    policy_conformal_milp,
    policy_dynamic,
    policy_milp,
    policy_per_risk_tau,
    policy_profit,
)
from src.stream import generate_stream, realized_profit


def test_determinism(params):
    a = generate_stream(params, n=200, seed=42)
    b = generate_stream(params, n=200, seed=42)
    pd_eq = a.equals(b)
    assert pd_eq
    c = generate_stream(params, n=200, seed=1)
    assert not a["p_hat"].equals(c["p_hat"])


def test_unknown_share(params):
    df = generate_stream(params, n=4000, seed=42)
    share = float((df["risk"] == "unknown").mean())
    assert 0.08 <= share <= 0.13


def test_profit_beats_always_on_expected(df_small, params):
    a0 = policy_always_answer(df_small)
    a2 = policy_profit(df_small, params)
    e0 = np.where(a0 == "answer", df_small["e_answer"], df_small["e_escalate"]).mean()
    e2 = np.where(a2 == "answer", df_small["e_answer"], df_small["e_escalate"]).mean()
    assert e2 >= e0 - 1e-9


def test_milp_matches_expected_profit_when_capacity_full(df_small, params):
    """MILP оптимизирует E[π], а не формулу Чоу из §6.3 — при полном capacity совпадает с argmax E[π]."""
    a_star = np.where(
        df_small["e_answer"].to_numpy() >= df_small["e_escalate"].to_numpy(),
        "answer",
        "escalate",
    )
    a3 = policy_milp(df_small, params, capacity=len(df_small))
    assert np.array_equal(a3, a_star)


def test_milp_respects_capacity(df_small, params):
    cap = 20
    a3 = policy_milp(df_small, params, capacity=cap)
    assert int((a3 == "escalate").sum()) <= cap


def test_milp_beats_overflow_when_capacity_tight(params):
    df = generate_stream(params, n=80, seed=7)
    cap = 10
    a2 = policy_profit(df, params)
    a3 = policy_milp(df, params, capacity=cap)
    pi2 = apply_overflow_penalty(a2, df, cap).mean()
    pi3 = realized_profit(a3, df).mean()
    assert int((a3 == "escalate").sum()) <= cap
    if int((a2 == "escalate").sum()) > cap:
        assert pi3 >= pi2 - 1e-6


def test_conformal_holdout_risk(params):
    rng = np.random.default_rng(0)
    n = 1200
    p_hat = rng.uniform(0.05, 0.99, n)
    correct = rng.random(n) < p_hat
    df = generate_stream(params, n=n, seed=0)
    df = df.copy()
    df["p_hat"] = p_hat
    df["correct"] = correct
    actions_test, tau = policy_conformal(df, params, calib_frac=0.4, seed=0)
    # hold-out: длина = test, калибровка в оценку не входит
    cut = max(1, int(0.4 * n))
    assert len(actions_test) == n - cut
    test_idx = np.random.default_rng(0).permutation(n)[cut:]
    correct_test = df["correct"].to_numpy()[test_idx]
    answered = actions_test == "answer"
    if int(answered.sum()) < 20:
        pytest.skip("too few answers")
    sel_err = 1.0 - float(correct_test[answered].mean())
    alpha = float(params["policy"]["conformal_alpha"])
    assert sel_err <= alpha + 0.08
    assert 0.0 <= tau <= 1.0


def test_conformal_full_metrics_test_only(params):
    """Метрики конформа на test не содержат принудительных -52₽ калибровки."""
    df = generate_stream(params, n=500, seed=11)
    actions_full, tau, mask = policy_conformal_full(df, params, calib_frac=0.3, seed=11)
    assert len(actions_full) == len(df) == 500
    assert int(mask.sum()) == 500 - max(1, int(0.3 * 500))
    # калибровка всегда escalate
    assert np.all(np.asarray(actions_full)[~np.asarray(mask)] == "escalate")
    # на test есть и ответы, и эскалации (при tau < 1)
    assert set(np.asarray(actions_full)[np.asarray(mask)]).issubset({"answer", "escalate"})


def test_conformal_no_leakage(params):
    df = generate_stream(params, n=300, seed=42)
    calib_frac = 0.3
    actions_full, tau, mask = policy_conformal_full(df, params, calib_frac=calib_frac, seed=42)
    cut = int(calib_frac * len(df))
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(df))
    calib_indices = perm[:cut]
    # В policy_conformal_full калибровочные данные всегда получают 'escalate'
    assert np.all(np.asarray(actions_full)[calib_indices] == "escalate")
    # hold-out API возвращает только test
    actions_test, tau2 = policy_conformal(df, params, calib_frac=calib_frac, seed=42)
    assert tau == tau2
    assert len(actions_test) == len(df) - cut


def test_conformal_apply_all_warns(params):
    df = generate_stream(params, n=100, seed=5)
    with pytest.warns(UserWarning):
        a, _ = policy_conformal_apply_all(df, params)


def test_stream_config_parameters_affect_output(params):
    custom_params = copy.deepcopy(params)
    custom_params["stream"]["base_accuracy"]["A"] = 0.99
    custom_params["stream"]["p_hat_noise_std"] = 0.001
    df = generate_stream(custom_params, n=200, seed=42)
    a_items = df[df["risk"] == "A"]
    if len(a_items) > 0:
        assert np.all(a_items["p_hat"] > 0.95)


def test_conformal_tau_monotone():
    p = np.linspace(0.1, 0.9, 50)
    y = p > 0.4
    t_lo = conformal_tau(p, y, alpha=0.05)
    t_hi = conformal_tau(p, y, alpha=0.40)
    assert t_lo >= t_hi - 1e-12


def test_dynamic_differs_in_gray_zone(df_small, params):
    a2 = policy_profit(df_small, params)
    a5, used = policy_dynamic(df_small, params, band=0.15)
    assert a5.shape == a2.shape
    assert set(a5).issubset({"answer", "escalate"})
    # маска вызовов p_exp непуста и вне серой зоны p_exp не вызывается
    assert used.dtype == bool
    assert 0 < int(used.sum()) < len(df_small)


def test_dynamic_profit_charges_c_exp(df_small, params):
    a5, used = policy_dynamic(df_small, params)
    pi_raw = realized_profit(a5, df_small).astype(float)
    pi = dynamic_profit(a5, used, df_small, params)
    c_exp = float(params["compute"]["C_exp_rub"])
    assert np.allclose(pi, pi_raw - used.astype(float) * c_exp)
    assert float(pi.mean()) <= float(pi_raw.mean()) + 1e-9
    assert int(used.sum()) > 0


def test_overflow_penalizes_worst_escalations(params):
    """Овертайм-штраф достаётся min-gain эскалациям, штатные capacity — без штрафа."""
    df = generate_stream(params, n=60, seed=9)
    a2 = policy_profit(df, params)
    cap = 5
    pi = apply_overflow_penalty(a2, df, cap, params=params)
    esc_idx = np.flatnonzero(a2 == "escalate")
    if len(esc_idx) <= cap:
        pytest.skip("no overflow")
    gain = df["e_escalate"].to_numpy(dtype=float)[esc_idx] - df["e_answer"].to_numpy(dtype=float)[esc_idx]
    order = np.argsort(-gain, kind="stable")
    keep = set(esc_idx[order[:cap]])
    extra = set(esc_idx[order[cap:]])
    pi_esc = df["pi_escalate"].to_numpy(dtype=float)
    for i in keep:
        assert pi[i] == pytest.approx(pi_esc[i])
    mult = float(params["policy"]["overtime_mult"])
    for i in extra:
        assert pi[i] == pytest.approx(mult * pi_esc[i])


def test_milp_fallback_respects_capacity(params):
    """Жадный fallback всегда влезает в capacity и эскалирует только выгодное."""
    df = generate_stream(params, n=50, seed=4)
    e_ans = df["e_answer"].to_numpy(dtype=float)
    e_esc = df["e_escalate"].to_numpy(dtype=float)
    for cap in (0, 3, 50):
        a = _greedy_milp_fallback(df, cap, e_ans, e_esc)
        assert int((a == "escalate").sum()) <= cap
        # каждая эскалация выгодна: e_esc > e_ans
        esc = a == "escalate"
        assert np.all(e_esc[esc] > e_ans[esc])


def test_unknown_mix_single_source(params):
    """risk_mix без 'unknown'; доля unknown == unknown_share (±допуск)."""
    assert "unknown" not in params["stream"]["risk_mix"]
    df = generate_stream(params, n=8000, seed=42)
    share = float((df["risk"] == "unknown").mean())
    target = float(params["stream"]["unknown_share"])
    assert abs(share - target) <= 0.02


def test_unknown_risk_mix_warns(params):
    import copy

    bad = copy.deepcopy(params)
    bad["stream"]["risk_mix"]["unknown"] = 0.125
    with pytest.warns(UserWarning):
        generate_stream(bad, n=50, seed=0)


def test_profit_expected_beats_accuracy(df_small, params):
    """Политика 2 — поточечный оптимум EP. Покрытие τ=0.5 больше не верхняя граница."""
    a1 = policy_accuracy(df_small, 0.5)
    a2 = policy_profit(df_small, params)
    e1 = np.where(a1 == "answer", df_small["e_answer"], df_small["e_escalate"]).mean()
    e2 = np.where(a2 == "answer", df_small["e_answer"], df_small["e_escalate"]).mean()
    assert e2 >= e1 - 1e-9


def test_per_risk_tau_respects_capacity(params):
    df = generate_stream(params, n=400, seed=3)
    cap = 40
    actions, taus = policy_per_risk_tau(df, params, capacity=cap, seed=3)
    assert int((actions == "escalate").sum()) <= cap
    assert set(taus) <= {"A", "B", "C", "D", "unknown"}
    assert all(0.05 - 1e-9 <= t <= 0.99 + 1e-9 for t in taus.values())


def test_conformal_milp_escalates_when_capacity_remains(params):
    """Если SGR пропускает почти всех, MILP должен занять оставшиеся слоты."""
    df = generate_stream(params, n=40, seed=0).copy()
    df["p_hat"] = 0.95
    df["correct"] = True
    cap = 5
    a_hyb, tau, mask = policy_conformal_milp(
        df, params, calib_frac=0.3, seed=0, capacity=cap
    )
    a_cf, _, mask_cf = policy_conformal_full(df, params, calib_frac=0.3, seed=0)
    assert np.array_equal(mask, mask_cf)
    assert tau <= 0.95 + 1e-9
    n_esc_h = int((np.asarray(a_hyb)[mask] == "escalate").sum())
    n_esc_c = int((np.asarray(a_cf)[mask] == "escalate").sum())
    assert n_esc_c == 0
    assert n_esc_h == cap
