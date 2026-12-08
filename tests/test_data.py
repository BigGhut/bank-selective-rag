"""Проверка локальных датасетов."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def _unanswerable(df: pd.DataFrame) -> int:
    n = 0
    for x in df["answers"]:
        if not isinstance(x, dict):
            n += 1
            continue
        text = x.get("text")
        n += int(text is None or len(text) == 0)
    return n


def test_financebench_sample_size():
    df = pd.read_parquet(DATA / "financebench" / "financebench_sample.parquet")
    assert len(df) == 150
    assert {"question", "answer", "evidence"}.issubset(df.columns)


def test_sberquad_splits():
    tr = pd.read_parquet(DATA / "sberquad" / "train.parquet")
    va = pd.read_parquet(DATA / "sberquad" / "validation.parquet")
    assert len(tr) == 45328
    assert len(va) == 5036
    assert tr["question"].str.len().min() >= 1


def test_sberquad_byte_hash_integrity():
    """Проверка отсутствия mojibake и побайтовой целостности UTF-8 текстов."""
    import hashlib

    va = pd.read_parquet(DATA / "sberquad" / "validation.parquet")
    tr = pd.read_parquet(DATA / "sberquad" / "train.parquet")

    # Проверка отсутствия символов замены U+FFFD
    assert va["context"].str.contains("\ufffd").sum() == 0
    assert tr["context"].str.contains("\ufffd").sum() == 0

    # Проверка эталонных SHA-256 хэшей UTF-8 байтов, идентичных оригиналу HuggingFace
    val_ctx_hash = hashlib.sha256(b"".join(x.encode("utf-8") for x in va["context"])).hexdigest()
    val_q_hash = hashlib.sha256(b"".join(x.encode("utf-8") for x in va["question"])).hexdigest()
    tr_ctx_hash = hashlib.sha256(b"".join(x.encode("utf-8") for x in tr["context"])).hexdigest()
    tr_q_hash = hashlib.sha256(b"".join(x.encode("utf-8") for x in tr["question"])).hexdigest()

    assert val_ctx_hash == "3140b15ff6bea034b7c96bb4ec78cf209deac27fcb893fb0f67e14ce7d7f0634"
    assert val_q_hash == "f3285ecdc951aacd30d6c04414dbea636a632a6a4790c9f3195f2cbd6f11a01c"
    assert tr_ctx_hash == "6ef594a5a0c72efb9dde6f2b8b332732aea6be63842fca906eb58587369ac3a1"
    assert tr_q_hash == "04a80654071c2c9002ab80dab36fa75842770578424f78b89743e8a6ac7139c8"


def test_sberquad_hf_byte_parity():
    """Прямая побайтовая сверка с оригинальным датасетом HuggingFace (kuznetsoffandrey/sberquad)."""
    import pytest

    datasets = pytest.importorskip("datasets")
    ds_val = datasets.load_dataset("kuznetsoffandrey/sberquad", split="validation")
    df_val = pd.read_parquet(DATA / "sberquad" / "validation.parquet")

    assert len(df_val) == len(ds_val)
    for i in range(len(ds_val)):
        hf_row = ds_val[i]
        loc_row = df_val.iloc[i]
        assert hf_row["context"].encode("utf-8") == loc_row["context"].encode("utf-8"), f"Context mismatch at row {i}"
        assert hf_row["question"].encode("utf-8") == loc_row["question"].encode("utf-8"), f"Question mismatch at row {i}"
        assert hf_row["id"] == loc_row["id"], f"ID mismatch at row {i}"


def test_sberquad_console_proof(params):
    """Данные целы, ломалась только печать: кириллица переживает stdout-раундтрип."""
    import io
    import sys

    from src.console import ensure_utf8_stdout

    ensure_utf8_stdout()
    va = pd.read_parquet(DATA / "sberquad" / "validation.parquet")
    sample = str(va["context"].iloc[0])[:120]
    assert "�" not in sample  # нет mojibake в самих данных
    buf = io.StringIO()
    old, sys.stdout = sys.stdout, buf
    try:
        print(sample)
    finally:
        sys.stdout = old
    assert buf.getvalue().strip() == sample.strip()


def test_squad_v2_abstention_gold():
    va = pd.read_parquet(DATA / "squad_v2" / "validation.parquet")
    tr = pd.read_parquet(DATA / "squad_v2" / "train.parquet")
    assert len(tr) == 130319
    assert len(va) == 11873
    u = _unanswerable(va)
    assert u == 5945
    assert abs(u / len(va) - 0.5) < 0.02
