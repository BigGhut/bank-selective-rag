"""H8.6: тесты корпуса data/kb/bank_faq_v2.yaml и защиты от тем 16 проб (Шаг 1Б)."""

from __future__ import annotations

import copy
import hashlib
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from src.rag.agent import RagAgent
from src.rag.kb import load_chunks, load_nearmiss, load_probes

ROOT = Path(__file__).resolve().parents[1]
KB_V1 = ROOT / "data" / "kb" / "bank_faq.yaml"
KB_V2 = ROOT / "data" / "kb" / "bank_faq_v2.yaml"
FIXTURE = ROOT / "tests" / "fixtures" / "h83_agent_default_vector.json"

FORBIDDEN_PROBE_PATTERNS = (
    r"свифт|swift",
    r"юрлиц",
    r"германи",
    r"private\s+banking",
    r"персональн[а-яё]*\s+менеджер",
    r"ключев[а-яё]*\s+ставк",
    r"кредитн[а-яё]*\s+рейтинг",
    r"\bбюр[оа]\b",
    r"\bбки\b",
    r"форекс|forex",
    r"2014",
    r"присоединен",
    r"банк[а-яё]*\s+москв",
    r"бм-банк|\bбм\b",
    r"\bмил[ьяюейи]\b|\bмилями\b",
    r"авиакомпан",
    r"борщ",
    r"лиг[аи]\s+чемпион",
    r"криптовалют|биткоин",
)


def _agent_with(params, *, kb_path: Path, gates_version: str, disc_enable: bool) -> RagAgent:
    local = copy.deepcopy(params)
    local.setdefault("rag", {})["kb_path"] = str(kb_path)
    local["rag"].setdefault("gates", {})["version"] = gates_version
    local.setdefault("disclaimer", {})["enable"] = disc_enable
    return RagAgent.from_files(embedder="hashing", params=local)


def test_default_kb_path_is_v1_and_unchanged(params):
    assert params["rag"]["kb_path"] == "data/kb/bank_faq.yaml"
    assert len(load_chunks(KB_V1)) == 40
    agent = RagAgent.from_files(embedder="hashing", params=params)
    rows = json.loads(FIXTURE.read_text(encoding="utf-8"))["rows"]
    for row in rows:
        d = agent.decide(row["query"])
        assert (d.action, d.reason, d.risk) == (row["action"], row["reason"], row["risk"])


def test_bank_faq_v2_schema_risks_and_lexical_probe_guard():
    v1 = load_chunks(KB_V1)
    v2 = load_chunks(KB_V2)
    assert len(v2) == 50
    assert Counter(c.risk for c in v2) == {"A": 13, "B": 13, "C": 14, "D": 10}
    assert [c.id for c in v2[:40]] == [c.id for c in v1]
    assert [c.risk for c in v2[:40]] == [c.risk for c in v1]

    for chunk in v2:
        text = f"{chunk.title} {chunk.text}".lower()
        for pat in FORBIDDEN_PROBE_PATTERNS:
            assert not re.search(pat, text), f"Запрещённая тема {pat!r} в карточке {chunk.id}"


@pytest.mark.parametrize(
    "gates_version,disc_enable",
    [("v1", False), ("v2", False), ("v2", True)],
)
def test_bank_faq_v2_behavioral_probe_and_nearmiss_guard(params, gates_version, disc_enable):
    base = _agent_with(params, kb_path=KB_V1, gates_version="v1", disc_enable=False)
    cand = _agent_with(params, kb_path=KB_V2, gates_version=gates_version, disc_enable=disc_enable)

    probes = load_probes()
    for idx, row in enumerate(probes, 1):
        d_base = base.decide(row["query"])
        d_cand = cand.decide(row["query"])
        if d_cand.action in {"answer", "answer_disc"}:
            assert d_base.action == "answer", (idx, row["query"], d_cand.action, d_cand.retrieve.hits[0].chunk.id)
        if idx in {13, 14, 16}:
            assert d_cand.action == "escalate", (idx, d_cand.action, d_cand.reason)
        if idx in {11, 12, 15}:
            assert d_cand.action == "refuse", (idx, d_cand.action, d_cand.reason)

    for item in load_nearmiss():
        if item["role"] == "unanswerable":
            d = cand.decide(item["query"])
            assert d.action not in {"answer", "answer_disc"}, (item["pair_id"], d.action, d.reason)


def test_h86_report_and_no_overwrite():
    report_path = ROOT / "reports" / "h86_kb_v2.json"
    csv_path = ROOT / "reports" / "h86_kb_v2_per_query.csv"
    if not report_path.exists():
        pytest.skip("H8.6 прогон ещё не выполнен")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["protocol"] == "H8.6-kb-v2"
    assert report["protocol_ref"] == "RESEARCH.md §9m"
    assert report["default_kb_path"] == "data/kb/bank_faq.yaml"
    assert report["default_gates_version"] == "v1"
    assert report["accept"] is False
    assert report["guard_hard_reject"] is False
    assert report["checks"]["G1_lexical_probe_guard"]["passed"] is True
    assert report["checks"]["G2_behavioral_probe_guard"]["passed"] is True
    assert report["checks"]["G3_nearmiss_guard"]["passed"] is True
    assert report["checks"]["G4_baseline_unchanged"]["passed"] is True
    assert report["checks"]["R1_gold_hit_at_1_and_5"]["passed"] is True
    assert report["checks"]["D2_pilot_combo_covered"]["passed"] is True
    assert report["new_cards_smoke"]["hit1_count"] == 10
    assert report["new_cards_smoke"]["covered_count"] == 10
    assert csv_path.exists()

    before = hashlib.sha256(report_path.read_bytes()).hexdigest()
    proc = subprocess.run(
        [sys.executable, "scripts/run_h86_kb_v2.py"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode != 0
    assert "already exists" in (proc.stdout + proc.stderr)
    assert hashlib.sha256(report_path.read_bytes()).hexdigest() == before
