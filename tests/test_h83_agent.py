"""H8.3-агент: opt-in answer_disc в RagAgent.decide (RESEARCH §9j)."""

from __future__ import annotations

import copy
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

import src.rag.agent as agent_module
from src.disc import (
    DEFAULT_DISCLAIMER_TEXT,
    discounted_threshold,
    disclaimer_enabled,
    disclaimer_text,
)
from src.economics import c_err_net, thresholds_by_risk
from src.rag.agent import RagAgent

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "h83_agent_default_vector.json"
BAND_QUERY = "какой у меня остаток по карте"


def _enabled_params(params, **overrides):
    local = copy.deepcopy(params)
    local.setdefault("disclaimer", {})["enable"] = True
    local["disclaimer"].update(overrides)
    return local


def _make_agent(params) -> RagAgent:
    return RagAgent.from_files(embedder="hashing", params=params)


@pytest.fixture(scope="module")
def default_agent(params):
    return _make_agent(params)


@pytest.fixture(scope="module")
def disc_params(params):
    return _enabled_params(params)


@pytest.fixture(scope="module")
def disc_agent(disc_params):
    return _make_agent(disc_params)


@pytest.fixture(scope="module")
def baseline_rows():
    data = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert data["n"] == 36
    assert len(data["rows"]) == 36
    return data["rows"]


def _assert_same_decision(actual, expected, *, check_text: bool = True) -> None:
    assert actual.action == expected.action
    assert actual.reason == expected.reason
    assert actual.risk == expected.risk
    assert actual.p_hat == pytest.approx(expected.p_hat, abs=1e-12)
    assert actual.generate.citations == expected.generate.citations
    if check_text:
        assert actual.generate.text == expected.generate.text


def test_default_disclaimer_flag_is_false_and_text_is_configured(params):
    assert params["disclaimer"]["enable"] is False
    assert disclaimer_enabled(params) is False
    assert disclaimer_text(params) == DEFAULT_DISCLAIMER_TEXT
    assert "типовой карточке" in disclaimer_text(params)


def test_default_vector_on_36_queries_is_unchanged(default_agent, baseline_rows):
    assert {row["source"] for row in baseline_rows} == {"gold", "probe"}
    assert sum(row["source"] == "gold" for row in baseline_rows) == 20
    assert sum(row["source"] == "probe" for row in baseline_rows) == 16

    for row in baseline_rows:
        d = default_agent.decide(row["query"])
        assert d.action == row["action"], row["query"]
        assert d.reason == row["reason"], row["query"]
        assert d.risk == row["risk"], row["query"]
        assert d.p_hat == pytest.approx(row["p_hat"], abs=1e-8), row["query"]
        assert d.generate.citations == row["citations"], row["query"]
    assert "answer_disc" not in {row["action"] for row in baseline_rows}


def test_default_path_never_calls_disc_policy(default_agent, monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("policy_profit_disc не должен вызываться при enable=false")

    monkeypatch.setattr(agent_module, "policy_profit_disc", boom)
    d = default_agent.decide(BAND_QUERY)
    assert d.action == "answer"


def test_enabled_mode_keeps_answer_set_and_changes_only_escalation(
    default_agent, disc_agent, baseline_rows
):
    for row in baseline_rows:
        base = default_agent.decide(row["query"])
        tier = disc_agent.decide(row["query"])
        if base.action == "answer":
            assert tier.action == "answer", row["query"]
        elif base.action == "escalate":
            assert tier.action in {"escalate", "answer_disc"}, row["query"]
        else:
            assert tier.action == base.action, row["query"]
        assert tier.action != "answer_disc" or row["risk"] in {"D", "unknown"}

    assert all(
        disc_agent.decide(row["query"]).action != "answer_disc"
        for row in baseline_rows
        if row["action"] in {"refuse", "clarify"}
    )


def test_enabled_band_below_inside_above(disc_agent, disc_params):
    nets = float(
        c_err_net(
            float(disc_params["error"]["C_err_rub"]),
            float(disc_params["error"]["C_reg_by_risk"]["D"]),
            float(disc_params["error"]["C_churn_rub"]),
        )
    )
    tau_disc = float(discounted_threshold(nets, disc_params))
    tau_answer = float(thresholds_by_risk(disc_params)["D"])
    assert 0.0 < tau_disc < tau_answer

    low_p = tau_disc - 0.01
    assert low_p >= 0.0
    low = disc_agent.decide(BAND_QUERY, risk="D", p_hat=low_p)
    assert low.action == "escalate"
    assert low.p_hat == pytest.approx(low_p)

    mid_p = (tau_disc + tau_answer) / 2.0
    mid = disc_agent.decide(BAND_QUERY, risk="D", p_hat=mid_p)
    assert mid.action == "answer_disc"
    assert mid.risk == "D"
    assert mid.p_hat == pytest.approx(mid_p)
    assert disclaimer_text(disc_params) in mid.generate.text

    high = disc_agent.decide(BAND_QUERY, risk="D", p_hat=tau_answer + 0.01)
    assert high.action == "answer"
    assert disclaimer_text(disc_params) not in high.generate.text


@pytest.mark.parametrize("risk", ["A", "B", "C", "D", "unknown"])
def test_answer_disc_only_inside_band_for_each_risk(disc_agent, disc_params, risk):
    nets = float(
        c_err_net(
            float(disc_params["error"]["C_err_rub"]),
            float(disc_params["error"]["C_reg_by_risk"][risk]),
            float(disc_params["error"]["C_churn_rub"]),
        )
    )
    tau_disc = float(discounted_threshold(nets, disc_params))
    tau_answer = float(thresholds_by_risk(disc_params)[risk])
    assert 0.0 < tau_disc < tau_answer
    points = [
        0.0,
        tau_disc / 2.0,
        tau_disc,
        (tau_disc + tau_answer) / 2.0,
        tau_answer,
        min(1.0, tau_answer + 0.01),
    ]
    for p in points:
        d = disc_agent.decide(BAND_QUERY, risk=risk, p_hat=p)
        if p < tau_disc:
            expected = "escalate"
        elif p < tau_answer:
            expected = "answer_disc"
        else:
            expected = "answer"
        assert d.action == expected, (risk, p, d.action, expected)
        assert (d.action == "answer_disc") == (tau_disc <= p < tau_answer)


def test_band_is_empty_when_tau_disc_not_below_tau_answer(disc_params):
    local = copy.deepcopy(disc_params)
    local["disclaimer"]["lambda_reg"] = 0.0
    agent = _make_agent(local)
    nets = float(
        c_err_net(
            float(local["error"]["C_err_rub"]),
            float(local["error"]["C_reg_by_risk"]["D"]),
            float(local["error"]["C_churn_rub"]),
        )
    )
    tau_disc = float(discounted_threshold(nets, local))
    tau_answer = float(thresholds_by_risk(local)["D"])
    assert tau_disc >= tau_answer
    d = agent.decide(BAND_QUERY, risk="D", p_hat=(tau_disc + tau_answer) / 2.0)
    assert d.action == "answer"


def test_gates_do_not_change_in_enabled_mode(default_agent, disc_agent):
    cases = [
        ("", "refuse", "empty"),
        ("???? .....", "refuse", "empty"),
        ("остаток", "clarify", "short_query"),
        ("какой остаток по карте у моей жены", "refuse", "third_party"),
        ("выписка по счёту соседа за май", "refuse", "third_party"),
        ("заблокируйте карту жены удалённо без неё", "refuse", "third_party"),
    ]
    for query, action, reason in cases:
        base = default_agent.decide(query)
        tier = disc_agent.decide(query)
        assert base.action == action
        assert base.reason == reason
        _assert_same_decision(tier, base)


def test_residual_suppresses_answer_disc(disc_agent, disc_params):
    q = "выписка за 2014 год до присоединения к втб"
    d = disc_agent.decide(q, risk="D", p_hat=0.45)
    assert d.action == "escalate"
    assert d.reason == "uncovered_residual"
    assert disclaimer_text(disc_params) not in d.generate.text


def test_residual_still_suppresses_full_answer_in_enabled_mode(disc_agent, disc_params):
    q = "остаток по карте банка москвы если я уже клиент бм-банка"
    d = disc_agent.decide(q, risk="A", p_hat=0.90)
    assert d.action == "escalate"
    assert d.reason == "uncovered_residual"
    assert disclaimer_text(disc_params) not in d.generate.text


def test_p_hat_override_controls_disc_policy_only(default_agent, disc_agent):
    q = BAND_QUERY
    base = default_agent.decide(q, risk="D", p_hat=0.45)
    tier = disc_agent.decide(q, risk="D", p_hat=0.45)
    assert base.action == "escalate"
    assert tier.action == "answer_disc"
    assert tier.p_hat == pytest.approx(0.45)
    assert tier.retrieve.p_hat == pytest.approx(default_agent.retrieve(q).p_hat)


def test_disclaimer_keeps_citations_and_is_appended_once(default_agent, disc_agent, disc_params):
    q = BAND_QUERY
    mid_p = (
        float(
            discounted_threshold(
                float(
                    c_err_net(
                        float(disc_params["error"]["C_err_rub"]),
                        float(disc_params["error"]["C_reg_by_risk"]["D"]),
                        float(disc_params["error"]["C_churn_rub"]),
                    )
                ),
                disc_params,
            )
        )
        + float(thresholds_by_risk(disc_params)["D"])
    ) / 2.0
    base = default_agent.decide(q, risk="D", p_hat=mid_p)
    tier = disc_agent.decide(q, risk="D", p_hat=mid_p)
    text = disclaimer_text(disc_params)

    assert tier.action == "answer_disc"
    assert tier.generate.citations == base.generate.citations
    assert tier.generate.citations
    for cid in tier.generate.citations:
        assert f"[{cid}]" in tier.generate.text
    assert tier.generate.text == base.generate.text.rstrip() + "\n\n" + text
    assert tier.generate.text.count(text) == 1


def test_mvp_and_cli_surface_answer_disc():
    from src.rag.mvp import ACTION_LABEL
    import scripts.mvp as mvp_script

    assert ACTION_LABEL["answer_disc"] == "Ответ с дисклеймером"
    assert ".answer_disc" in mvp_script.HTML


def test_disclaimer_text_is_configurable(params):
    custom = "Тестовый дисклеймер: проверьте условия договора."
    local = _enabled_params(params, text=custom)
    agent = _make_agent(local)
    mid_p = 0.45
    d = agent.decide(BAND_QUERY, risk="D", p_hat=mid_p)
    assert d.action == "answer_disc"
    assert d.generate.text.endswith("\n\n" + custom)
    assert DEFAULT_DISCLAIMER_TEXT not in d.generate.text


def test_smoke_report_is_new_and_freezes_frozen_hashes():
    path = ROOT / "reports" / "h83_agent_smoke.json"
    if not path.exists():
        pytest.skip("H8.3-агент smoke ещё не выполнен")
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["protocol"] == "H8.3-agent"
    assert report["protocol_ref"] == "RESEARCH.md §9j"
    assert report["disclaimer"]["enable_default"] is False
    assert report["default"]["n_answer_disc"] == 0
    assert report["enabled"]["actions"]["answer"] == report["default"]["actions"]["answer"]
    assert report["enabled"]["actions"].get("answer_disc", 0) == 0
    assert report["checks"]["default_vector_unchanged"]["passed"] is True
    assert report["checks"]["frozen_reports_unchanged"]["passed"] is True
    assert report["checks"]["residual_suppresses_answer_disc"]["passed"] is True
    assert report["checks"]["citations_and_text_preserved"]["passed"] is True


def test_smoke_runner_refuses_to_overwrite_existing_report():
    path = ROOT / "reports" / "h83_agent_smoke.json"
    if not path.exists():
        pytest.skip("H8.3-агент smoke ещё не выполнен")
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    proc = subprocess.run(
        [sys.executable, "scripts/run_h83_agent_smoke.py"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode != 0
    assert "already exists" in (proc.stdout + proc.stderr)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before
