"""H8.3-агент: диагностический отчёт §9k (qtype-метки)."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports" / "h83_agent_qtype.json"
CSV = ROOT / "reports" / "h83_agent_qtype_per_query.csv"


def test_qtype_report_is_diagnostic_and_frozen_checks():
    if not REPORT.exists():
        pytest.skip("§9k прогон ещё не выполнен")
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    assert report["protocol"] == "H8.3-agent-qtype"
    assert report["protocol_ref"] == "RESEARCH.md §9k"
    assert report["kind"] == "diagnostic_only_not_acceptance"
    assert report["accept"] is None
    assert report["labels_origin"] == "llm_draft"
    assert report["n"] == 48
    assert report["checks"]["base_matches_traces"]["passed"] is True
    assert report["checks"]["base_matches_traces"]["n"] == 48
    assert report["checks"]["default_has_no_answer_disc"]["passed"] is True
    assert report["checks"]["gates_unchanged"]["passed"] is True
    assert report["coverage"]["gold"] == 32
    assert report["coverage"]["base"] == 8
    assert report["coverage"]["tier"] == 8
    assert report["band"]["disc_hits"] == 0
    assert report["failed"] == []


def test_qtype_per_query_csv_exists_and_aligned():
    if not CSV.exists():
        pytest.skip("§9k прогон ещё не выполнен")
    import pandas as pd

    df = pd.read_csv(CSV, encoding="utf-8-sig")
    assert len(df) == 48
    assert set(df.columns) >= {
        "query_id",
        "gold_action",
        "base_action",
        "tier_action",
        "risk_gold",
        "question_type_manual",
    }
    assert not df["tier_action"].eq("answer_disc").any()


def test_qtype_runner_refuses_to_overwrite_existing_report():
    if not REPORT.exists():
        pytest.skip("§9k прогон ещё не выполнен")
    before = hashlib.sha256(REPORT.read_bytes()).hexdigest()
    proc = subprocess.run(
        [sys.executable, "scripts/run_h83_agent_qtype.py"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode != 0
    assert "already exists" in (proc.stdout + proc.stderr)
    assert hashlib.sha256(REPORT.read_bytes()).hexdigest() == before
