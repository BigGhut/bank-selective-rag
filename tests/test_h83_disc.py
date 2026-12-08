from __future__ import annotations

import copy
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from src.disc import (
    disc_config,
    discounted_net,
    discounted_threshold,
    overtime_tier_profit,
    paired_bootstrap_delta,
    policy_profit_disc,
    realized_disc_profits,
    realized_tier_profit,
    tier_metrics,
)
from src.economics import (
    answer_threshold,
    c_err_net,
    escalate_receives_s,
    expected_profit_escalate,
    thresholds_by_risk,
)
from src.policies import policy_profit
from src.stream import generate_stream

ROOT = Path(__file__).resolve().parents[1]
FROZEN_BASE = {
    "n_answer": 1577,
    "n_escalate": 423,
    "coverage": 0.7885,
    "error_full": 0.2675967025998732,
    "profit_realized": 39.345,
    "overtime": 36.147,
}


def _e_disc(p, net, net_disc, params):
    cfg = disc_config(params)
    s = float(params["savings"]["S_rub"])
    r = float(params["savings"]["R_rub"])
    c_ans = float(params["compute"]["C_answer_rub"])
    return (
        p * (s - cfg.s_disc_rub + r)
        - (1.0 - p) * net_disc
        - c_ans
        - cfg.C_disc_rub
    )


def test_default_disclaimer_is_disabled_with_registered_point(params):
    assert params["disclaimer"]["enable"] is False
    cfg = disc_config(params)
    assert cfg.lambda_reg == 0.50
    assert cfg.s_disc_rub == 0.0
    assert cfg.C_disc_rub == 1.0


def test_lambda_zero_is_exact_policy2_control(params, df_small):
    local = copy.deepcopy(params)
    local["disclaimer"]["lambda_reg"] = 0.0
    base = policy_profit(df_small, params)
    control = policy_profit_disc(df_small, local)
    assert np.array_equal(base, control)
    assert not np.any(control == "answer_disc")


def test_full_answer_tier_is_unchanged(params, df_small):
    base = policy_profit(df_small, params)
    tier = policy_profit_disc(df_small, params)
    assert np.array_equal(base == "answer", tier == "answer")


def test_discounted_threshold_is_indifference(params):
    c_err = float(params["error"]["C_err_rub"])
    c_h = float(params["operator"]["escalate_cost_rub"])
    c_esc = float(params["compute"]["C_escalate_rub"])
    s_esc = escalate_receives_s(params)
    cfg = disc_config(params)
    for c_reg in params["error"]["C_reg_by_risk"].values():
        net = float(c_err_net(c_err, float(c_reg), float(params["error"]["C_churn_rub"])))
        net_disc = float(discounted_net(net, c_err, cfg.lambda_reg))
        tau = float(discounted_threshold(net, params))
        ep_esc = float(expected_profit_escalate(c_human_t=c_h, c_escalate=c_esc, s_escalate=s_esc))
        assert _e_disc(tau, net, net_disc, params) == pytest.approx(ep_esc, abs=1e-9)


def test_registered_band_lies_below_full_threshold(params):
    taus = thresholds_by_risk(params)
    for risk, c_reg in params["error"]["C_reg_by_risk"].items():
        net = float(c_err_net(
            float(params["error"]["C_err_rub"]),
            float(c_reg),
            float(params["error"]["C_churn_rub"]),
        ))
        tau_disc = float(discounted_threshold(net, params))
        assert 0.0 < tau_disc < taus[str(risk)]


def test_realized_disc_profit_pays_disclaimer_in_both_outcomes(params, df_small):
    cfg = disc_config(params)
    c_err = float(params["error"]["C_err_rub"])
    c_ans = float(params["compute"]["C_answer_rub"])
    s = float(params["savings"]["S_rub"])
    r = float(params["savings"]["R_rub"])
    pi = realized_disc_profits(df_small, params)
    nets = df_small["c_err_net"].to_numpy(dtype=float)
    net_disc = discounted_net(nets, c_err, cfg.lambda_reg)
    correct = df_small["correct"].to_numpy(dtype=bool)
    expect = np.where(
        correct,
        s - cfg.s_disc_rub + r - c_ans - cfg.C_disc_rub,
        -net_disc - c_ans - cfg.C_disc_rub,
    )
    assert np.allclose(pi, expect)


def test_tier_metrics_separate_full_and_hedged_errors(params, df_small):
    actions = policy_profit_disc(df_small, params)
    m = tier_metrics(actions, df_small)
    assert m["n_answer"] + m["n_answer_disc"] + m["n_escalate"] == m["n"]
    assert m["coverage_total"] == pytest.approx(
        (m["n_answer"] + m["n_answer_disc"]) / m["n"]
    )


def test_overtime_penalizes_only_escalation_tail(params, df_small):
    actions = policy_profit_disc(df_small, params)
    esc = np.flatnonzero(actions == "escalate")
    if len(esc) < 2:
        pytest.skip("в df_small слишком мало эскалаций")
    actions = np.asarray(actions, dtype=object).copy()
    actions[esc[-1]] = "answer_disc"
    actions[esc[0]] = "escalate"
    pi = realized_tier_profit(actions, df_small, params)
    ot = overtime_tier_profit(actions, df_small, capacity=0, params=params)
    non_esc = actions != "escalate"
    assert np.allclose(ot[non_esc], pi[non_esc])
    mult = float(params["policy"]["overtime_mult"])
    assert np.allclose(ot[~non_esc], mult * df_small["pi_escalate"].to_numpy()[~non_esc])


def test_paired_bootstrap_is_paired_and_deterministic(params, df_small):
    base = np.linspace(-10.0, 10.0, len(df_small))
    tier = base + 1.0
    a = paired_bootstrap_delta(base, tier, n_boot=50, seed=42)
    b = paired_bootstrap_delta(base, tier, n_boot=50, seed=42)
    assert a == b
    assert a["delta"] == pytest.approx(1.0)
    assert 0.0 <= a["p_delta_lt_zero"] <= 1.0


def test_baseline_policy2_is_frozen(params):
    df = generate_stream(params, n=int(params["stream"]["n_contacts"]), seed=int(params["seed"]))
    actions = policy_profit(df, params)
    m = tier_metrics(actions, df)
    pi = np.where(
        actions == "answer",
        df["pi_answer"].to_numpy(dtype=float),
        df["pi_escalate"].to_numpy(dtype=float),
    )
    cap = int(np.floor(float(params["policy"]["tight_capacity_share"]) * len(df)))
    from src.policies import apply_overflow_penalty

    ot = float(apply_overflow_penalty(actions, df, cap, params=params).mean())
    assert m["n_answer"] == FROZEN_BASE["n_answer"]
    assert m["n_escalate"] == FROZEN_BASE["n_escalate"]
    assert m["coverage_total"] == pytest.approx(FROZEN_BASE["coverage"])
    assert m["error_full"] == pytest.approx(FROZEN_BASE["error_full"])
    assert float(pi.mean()) == pytest.approx(FROZEN_BASE["profit_realized"])
    assert ot == pytest.approx(FROZEN_BASE["overtime"])


def test_h83_report_freezes_first_run_verdict():
    path = ROOT / "reports" / "h83_disc.json"
    if not path.exists():
        pytest.skip("H8.3 run ещё не выполнен")
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["protocol"] == "H8.3"
    assert report["protocol_ref"] == "RESEARCH.md §9i"
    assert set(report["criteria"]) == {
        "a_coverage",
        "b_full_tier_error",
        "c_disc_error",
        "d_profit",
        "e_escalations",
        "f_lambda_zero_control",
        "g_overtime",
    }
    assert report["accept"] is True
    assert report["failed"] == []
    assert report["hard_reject"] is False
    assert report["disclaimer"] == {
        "lambda_reg": 0.5,
        "s_disc_rub": 0.0,
        "C_disc_rub": 1.0,
        "enable_default": False,
    }
    assert report["tier"]["n_answer"] == 1577
    assert report["tier"]["n_answer_disc"] == 169
    assert report["tier"]["n_escalate"] == 254
    assert report["tier"]["coverage_total"] == pytest.approx(0.873)
    assert report["tier"]["error_full"] == pytest.approx(0.2675967025998732)
    assert report["tier"]["error_disc"] == pytest.approx(0.4970414201183432)
    assert report["tier"]["delta_profit"] == pytest.approx(2.9405)
    assert report["tier"]["bootstrap"]["ci_lo"] == pytest.approx(1.2332)
    assert report["tier"]["bootstrap"]["ci_hi"] == pytest.approx(4.6959375)
    assert report["control_lambda_zero"]["n_action_changes"] == 0


def test_h83_runner_refuses_to_overwrite_frozen_report():
    path = ROOT / "reports" / "h83_disc.json"
    if not path.exists():
        pytest.skip("H8.3 run ещё не выполнен")
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    proc = subprocess.run(
        [sys.executable, "scripts/run_h83.py"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode != 0
    assert "already exists" in (proc.stdout + proc.stderr)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before
