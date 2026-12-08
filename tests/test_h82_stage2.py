from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import yaml

from src.rag.h82_stage2 import (
    FIELDS, PROBE_GROUPS, blind_rows, load_attestation, run_stage2, stage2_summary, validate_blind,
)

ROOT = Path(__file__).resolve().parents[1]


def _rows(kb_id="A-balance"):
    rows = []
    for i in range(20):
        rows.append({"item_id": f"G{i}", "query": f"gold query {i}", "split": "gold", "answerable": "1",
                     "gold_ids": kb_id, "probe_group": "", "pair_id": "", "role": "", "notes": ""})
    for group, count in PROBE_GROUPS.items():
        for i in range(count):
            rows.append({"item_id": f"P-{group}-{i}", "query": f"probe {group} {i}", "split": "probe",
                         "answerable": "0", "gold_ids": "", "probe_group": group,
                         "pair_id": "", "role": "", "notes": ""})
    for i in range(4):
        rows.append({"item_id": f"N{i}a", "query": f"near answer {i}", "split": "nearmiss", "answerable": "1",
                     "gold_ids": kb_id, "probe_group": "", "pair_id": f"pair{i}", "role": "answerable", "notes": ""})
        rows.append({"item_id": f"N{i}u", "query": f"near unanswer {i}", "split": "nearmiss", "answerable": "0",
                     "gold_ids": "", "probe_group": "", "pair_id": f"pair{i}", "role": "unanswerable", "notes": ""})
    return rows


def _attestation():
    return {
        "version": "h82_stage2_blind_v1", "created_by": "human_02", "created_on": "2026-10-29",
        "human_authored": True, "independent_of_h82_reports": True,
        "saw_h82_scores": False, "saw_h79_scores": False,
        "saw_reports_directory": False, "assistant_authored_queries": False,
    }


def _frame():
    rows = []
    for i in range(20):
        rows.append({"split": "gold", "answerable": True, "probe_group": "", "pair_id": "", "role": "",
                     "p_v2": 0.5, "p_v3": 0.9, "ce_top": 0.9, "fused_gap": 0.5, "hit1": True, "hit5": True})
    for group, count in PROBE_GROUPS.items():
        for i in range(count):
            rows.append({"split": "probe", "answerable": False, "probe_group": group, "pair_id": "", "role": "",
                         "p_v2": 0.5, "p_v3": 0.1, "ce_top": 0.1, "fused_gap": 0.5, "hit1": False, "hit5": False})
    for i in range(4):
        rows.append({"split": "nearmiss", "answerable": True, "probe_group": "", "pair_id": f"p{i}",
                     "role": "answerable", "p_v2": 0.5, "p_v3": 0.9, "ce_top": 0.9, "fused_gap": 0.5, "hit1": True, "hit5": True})
        rows.append({"split": "nearmiss", "answerable": False, "probe_group": "", "pair_id": f"p{i}",
                     "role": "unanswerable", "p_v2": 0.5, "p_v3": 0.1, "ce_top": 0.1, "fused_gap": 0.5, "hit1": False, "hit5": False})
    return pd.DataFrame(rows)


def _gate():
    return {"protocol": "H8.2", "stage": 1, "stage1_necessary_ok": True, "hard_reject": False,
            "failed": [], "accept": False}


def _summary(df, params, gate=None):
    return stage2_summary(
        df, [100.0] * 20, params, gate or _gate(), _attestation(),
        blind_sha256="blind", attestation_sha256="att", weights_sha256={"h79": "a", "h82": "b"},
    )


def test_valid_blind_and_attestation(tmp_path):
    rows = _rows()
    assert validate_blind(rows, {"A-balance"}, set())[0]["gold_list"] == ["A-balance"]
    path = tmp_path / "attestation.yaml"
    path.write_text(yaml.safe_dump(_attestation(), allow_unicode=True), encoding="utf-8")
    assert load_attestation(path)["created_by"] == "human_02"


@pytest.mark.parametrize("mutation", ["count", "duplicate", "overlap", "bad_gold", "bad_group", "bad_role"])
def test_blind_rejects_invalid_composition(mutation):
    rows = _rows()
    if mutation == "count":
        rows.pop()
    elif mutation == "duplicate":
        rows[1]["query"] = rows[0]["query"]
    elif mutation == "overlap":
        rows[0]["query"] = "already used"
    elif mutation == "bad_gold":
        rows[0]["gold_ids"] = "UNKNOWN"
    elif mutation == "bad_group":
        next(row for row in rows if row["split"] == "probe")["probe_group"] = "unknown"
    else:
        next(row for row in rows if row["split"] == "nearmiss")["role"] = "bad"
    with pytest.raises(ValueError):
        validate_blind(rows, {"A-balance"}, {"already used"} if mutation == "overlap" else set())


@pytest.mark.parametrize("field,value", [
    ("human_authored", False), ("independent_of_h82_reports", False),
    ("saw_h82_scores", True), ("saw_h79_scores", True),
    ("saw_reports_directory", True), ("assistant_authored_queries", True),
])
def test_attestation_must_confirm_independence(tmp_path, field, value):
    attestation = _attestation()
    attestation[field] = value
    path = tmp_path / "attestation.yaml"
    path.write_text(yaml.safe_dump(attestation, allow_unicode=True), encoding="utf-8")
    with pytest.raises(ValueError):
        load_attestation(path)


def test_v2_uses_raw_retrieval_and_v3_uses_ce():
    raw = SimpleNamespace(features={"coverage": 1.0, "fused_gap": 0.0, "fused_top": 0.0, "agree": 0.0})
    ce = SimpleNamespace(
        features={"coverage": 0.0, "fused_gap": 0.0, "fused_top": 0.0, "ce_top": 1.0, "ce_margin": 0.0},
        hits=[SimpleNamespace(chunk=SimpleNamespace(id="A-balance"))],
    )
    agents = SimpleNamespace(retrieve=lambda query: raw), SimpleNamespace(retrieve=lambda query: ce)
    h79 = {"w_coverage": 1.0, "w_gap": 0.0, "w_fused": 0.0, "w_agree": 0.0, "floor": 0.0, "ceil": 1.0}
    h82 = {"w_coverage": 0.0, "w_gap": 0.0, "w_fused": 0.0, "w_ce_top": 1.0, "w_ce_margin": 0.0,
           "floor": 0.0, "ceil": 1.0}
    item = {"query": "q", "split": "gold", "answerable_bool": True, "probe_group": "", "pair_id": "",
            "role": "", "gold_list": ["A-balance"]}
    row = blind_rows(agents[0], agents[1], [item], h79, h82).iloc[0]
    assert row["p_v2"] == pytest.approx(1.0)
    assert row["p_v3"] == pytest.approx(1.0)
    assert bool(row["hit1"]) is True


def test_stage2_passes_all_frozen_bars(params):
    summary = _summary(_frame(), params)
    assert summary["stage2_ok"] is True
    assert summary["stage2_necessary_ok"] is True
    assert summary["stage1_necessary_ok"] is True
    assert summary["accept"] is True
    assert summary["stage2_ran"] is True
    assert summary["failed"] == []
    assert summary["n_rows"] == 44


def test_stage2_rejects_when_a_bar_fails(params):
    df = _frame()
    df["p_v3"] = df["p_v2"] = 0.5
    summary = _summary(df, params)
    assert summary["stage2_ok"] is False
    assert summary["accept"] is False
    assert summary["accept_blocked_reason"]


def test_stage2_refuses_closed_stage1_gate(params):
    gate = _gate()
    gate["stage1_necessary_ok"] = False
    with pytest.raises(ValueError, match="не открывает"):
        _summary(_frame(), params, gate)


def test_stage2_hard_reject_blocks_acceptance(params):
    df = _frame()
    df["ce_top"] = 0.5
    summary = _summary(df, params)
    assert summary["hard_reject"] is True
    assert summary["accept"] is False


def test_template_has_exact_schema_and_is_not_accepted_as_attestation():
    content = (ROOT / "data/annotation/h82_stage2_blind/blind_set.template.csv").read_bytes()
    assert content.startswith(b"\xef\xbb\xbf")
    assert content.decode("utf-8-sig").strip() == ";".join(FIELDS)
    with pytest.raises(ValueError):
        load_attestation(ROOT / "data/annotation/h82_stage2_blind/attestation.template.yaml")


def test_run_stage2_never_overwrites(tmp_path, params):
    output = tmp_path / "existing"
    output.mkdir()
    with pytest.raises(FileExistsError):
        run_stage2(
            blind_path=tmp_path / "missing.csv", attestation_path=tmp_path / "missing.yaml",
            output=output, params=params, frozen_dir=tmp_path, root=tmp_path,
        )


def test_frozen_inputs_contain_no_stage1_scores():
    folder = ROOT / "data/annotation/h82_stage2_blind/frozen_inputs"
    gate = json.loads((folder / "stage1_gate.json").read_bytes())
    assert gate["stage1_necessary_ok"] is True and gate["hard_reject"] is False
    for name in ("h79_weights.json", "h82_weights.json"):
        payload = json.loads((folder / name).read_bytes())
        assert payload["frozen"] is True
        assert set(payload) == {"frozen", "weights"}
