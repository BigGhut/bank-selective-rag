"""H8.1: сырой путь не меняется, бары этапа 1 зафиксированы до прогона."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.rag.index import tokenize
from src.rag.p_hat import CONTENT_STOP, content_tokens

ROOT = Path(__file__).resolve().parent.parent

REGISTERED = {
    "delta_auroc_min": 0.05,
    "hit_at_1_min": 0.90,
    "hit_at_5_required": 1.0,
    "mean_gap_min": 0.213,
    "hard_auroc_floor": 0.50,
}


def test_yaml_default_stays_raw(params):
    assert params["rag"]["lemmatize"] is False
    assert params["rag"]["p_hat"]["version"] == "v1"
    for key, value in REGISTERED.items():
        assert params["rag"]["h81"][key] == value


def test_raw_tokenize_does_not_fold_inflection():
    assert tokenize("Карте карту") == ["карте", "карту"]
    assert "pymorphy" not in tokenize.__module__


def test_lemma_folds_card_forms():
    folded = tokenize("Карте карту", lemmatize=True)
    assert folded[0] == folded[1]
    assert folded[0] == "карта"


def test_lemma_stop_collapses_forms_without_touching_raw_set():
    assert "какая" in CONTENT_STOP
    raw = content_tokens(["какая", "карта"])
    assert "какая" not in raw
    assert "карта" in raw
    lemma = content_tokens(["какой", "карта"], lemmatize=True)
    assert "какой" not in lemma
    assert "карта" in lemma


def test_frozen_stage1_rejects_only_on_pooled_delta():
    import json

    from src.metrics import auroc

    report = json.loads((ROOT / "reports" / "h81_lemma.json").read_text(encoding="utf-8"))
    df = pd.read_csv(ROOT / "reports" / "h81_per_query.csv")
    assert report["accept"] is False
    assert report["failed"] == ["a"]
    assert report["hard_reject"] is False
    assert report["default_lemmatize"] is False
    assert report["pooled"]["delta"] == pytest.approx(0.0)
    assert report["pooled"]["auroc_new"] == pytest.approx(0.6923076923076923)
    assert report["hard"]["delta"] == pytest.approx(0.06666666666666665)
    assert report["hit_at_1_n"] == 18
    assert report["hit_at_5"] == 1.0
    assert report["uncovered_gold_changed_n"] == 2
    core = df[df["split"].isin(["gold", "probe"])]
    pooled = core[(core["split"] == "gold") | (core["probe_group"] != "garbage")]
    y = pooled["split"].eq("gold").to_numpy()
    assert auroc(y, pooled["lemma_p"].to_numpy(float)) == pytest.approx(report["pooled"]["auroc_new"])
    assert auroc(y, pooled["raw_p"].to_numpy(float)) == pytest.approx(report["pooled"]["auroc_old"])


def test_stage1_flags_on_synthetic_frames(params):
    from src.rag.h81 import stage1_from_frames

    rows = []
    for i in range(20):
        rows.append(dict(split="gold", query=f"g{i}", answerable=True, probe_group="", p=0.9, hit1=True, hit5=True, uncovered=0.0, retrieve_ms=0.2))
    for i, group in enumerate(["garbage"] * 3 + ["off_domain"] * 3 + ["bank_nonfaq"] * 4 + ["pdn_other"] * 2 + ["faq_like"] * 4):
        rows.append(dict(split="probe", query=f"p{i}", answerable=False, probe_group=group, p=0.2, hit1=False, hit5=False, uncovered=0.0, retrieve_ms=0.2))
    raw = pd.DataFrame(rows)
    lemma = raw.copy()
    lemma["p"] = lemma["p"] + 0.05
    summary = stage1_from_frames(raw, lemma, params)
    assert summary["accept"] is False
    assert summary["default_lemmatize"] is False
    assert summary["hit_at_5"] == 1.0
    assert summary["flags"]["c2"] is True
