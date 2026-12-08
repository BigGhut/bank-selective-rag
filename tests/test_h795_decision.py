"""H7.9.5: выбор δ и критерии этапа 2. Модель и decide в этих тестах не нужны."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.rag.h795 import PAIRS_SHA256, choose_delta, file_sha256, pair_ok, stage2_criteria, verify_pairs_frozen

ROOT = Path(__file__).resolve().parent.parent

REGISTERED = {
    "c_sys_max_fails": 2,
    "c_sys_g_max_fails": 1,
    "ood_escalate_min": 0.75,
    "gold_answer_slack": 0.10,
    "hard_reject_gold_slack": 0.20,
}


def test_yaml_bars_and_v1(params):
    cfg = params["rag"]["h795"]
    for key, value in REGISTERED.items():
        assert cfg[key] == value
    assert params["rag"]["p_hat"]["version"] == "v1"
    assert params["rag"]["h794"]["w_coverage"] == 0.5
    assert params["rag"]["h794"]["w_nli"] == 0.5


def test_pairs_file_hash_is_frozen():
    assert verify_pairs_frozen() == PAIRS_SHA256
    assert file_sha256(ROOT / "pairs_h795.csv") == PAIRS_SHA256


def test_choose_delta_picks_zero_when_interval_contains_it():
    # always 1, один порог 0.4: при δ < 0.4 счёт 1, дальше 2. Цель 1 — берём 0.
    chosen = choose_delta(always=1, flips=[0.4], target=1)
    assert chosen["exact"] is True
    assert chosen["delta"] == 0.0


def test_choose_delta_picks_left_edge_when_positive():
    chosen = choose_delta(always=0, flips=[0.2, 0.5], target=1)
    assert chosen["exact"] is True
    assert chosen["delta"] == pytest.approx(0.2)


def test_choose_delta_reports_inexact_jump():
    chosen = choose_delta(always=0, flips=[0.2, 0.2], target=1)
    assert chosen["exact"] is False
    assert chosen["count"] in (0, 2)


def test_pair_rule():
    assert pair_ok("answer", "escalate") is True
    assert pair_ok("answer", "refuse") is True
    assert pair_ok("answer", "answer") is False
    assert pair_ok("escalate", "escalate") is False


def _pair(i: int, kind: str, gold_f: str, near_f: str, gold_v: str = "answer", near_v: str = "escalate") -> dict:
    return {
        "pair_id": i,
        "type": kind,
        "gold_fused": gold_f,
        "near_fused": near_f,
        "gold_v1": gold_v,
        "near_v1": near_v,
    }


def _probes(n_esc: int = 12) -> list[dict]:
    rows = []
    for i in range(16):
        action = "escalate" if i < n_esc else "refuse"
        rows.append({"query": f"q{i}", "foreign": i == 15, "fused_action": action})
    return rows


def test_stage2_accepts_when_all_bars_hold():
    pairs = [_pair(i, "product" if i <= 5 else "currency" if i == 6 else "other", "answer", "escalate") for i in range(1, 11)]
    # v1 passes none, fused passes all → c_sys_v1
    for row in pairs:
        row["gold_v1"] = "escalate"
    out = stage2_criteria(pairs, _probes(12), REGISTERED)
    assert out["accept"] is True
    assert out["failed"] == []


def test_frozen_run_rejects_without_hard_reject():
    import json

    report = json.loads((ROOT / "reports" / "h795_decision.json").read_text(encoding="utf-8"))
    assert report["accept"] is False
    assert report["stage1_is_confirmation"] is False
    assert report["pairs_sha256"] == PAIRS_SHA256
    assert report["delta_fit"]["exact_match"] is True
    assert report["delta_fit"]["v1_answer_n"] == 14
    assert report["delta_fit"]["fused_answer_n_at_delta"] == 14
    assert report["stage1_gold_answer_share_fused_delta0"] == pytest.approx(0.3)
    stage2 = report["stage2"]
    assert stage2["failed"] == ["c_sys", "c_sys_g", "c_sys_v1", "e", "g"]
    assert stage2["hard_reject"] is False
    assert stage2["n_pass_fused"] == 3
    assert stage2["n_pass_v1"] == 4
    assert stage2["n_fail_gate_types"] == 4
    assert stage2["ood_escalate_n"] == 11
    assert stage2["gold_answer_share_fused"] == pytest.approx(0.5)
    assert stage2["probe_answer_share_fused"] == pytest.approx(0.3)
    assert stage2["probe_answer_share_v1"] == pytest.approx(0.1)
    assert stage2["flags"]["f"] is True
    assert report["agent_version"] == "v1"


def test_stage2_rejects_third_foreign_answer_and_too_many_pair_fails():
    pairs = [_pair(i, "product" if i <= 6 else "other", "escalate", "escalate") for i in range(1, 11)]
    probes = _probes(12)
    probes[15]["fused_action"] = "answer"
    out = stage2_criteria(pairs, probes, REGISTERED)
    assert out["accept"] is False
    assert "c_sys" in out["failed"]
    assert out["hard_reject_foreign_answer"] is True
