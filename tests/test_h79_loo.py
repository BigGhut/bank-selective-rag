"""LOO-диагностика H7.9. Вердикт не меняет. Признаки только из h79_per_query.csv."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import h79_loo  # noqa: E402

WEIGHT_KEYS = ("w_coverage", "w_gap", "w_fused", "w_agree")
REPORT = ROOT / "reports" / "h79_loo.json"
CSV = ROOT / "reports" / "h79_loo_per_query.csv"
CONF = ROOT / "reports" / "h79_confidence.json"


def test_loo_files_counts_and_fold_weights_sum_to_one():
    assert REPORT.is_file()
    assert CSV.is_file()
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    assert report["n"] == {"pooled": 33, "hard": 26, "garbage": 3}
    assert len(report["folds"]) == 33
    for fold in report["folds"]:
        total = sum(float(fold["weights"][key]) for key in WEIGHT_KEYS)
        assert total == pytest.approx(1.0)
    per_query = CSV.read_text(encoding="utf-8").strip().splitlines()
    assert len(per_query) - 1 == 36


def test_insample_on_all_33_matches_h79_confidence():
    primary, _garbage, cfg = h79_loo.load_frames()
    sample = h79_loo.in_sample(primary, cfg["floor"], cfg["ceil"])
    conf = json.loads(CONF.read_text(encoding="utf-8"))
    pooled = float(conf["subgroups"]["pooled_20_13"]["v2"]["auroc"])
    hard = float(conf["subgroups"]["hard_gold_vs_pdn_faq"]["v2"]["auroc"])
    assert sample["pooled"]["auroc"] == pytest.approx(pooled)
    assert sample["hard"]["auroc"] == pytest.approx(hard)
    assert pooled == pytest.approx(0.783, abs=1e-3)
    assert hard == pytest.approx(0.588, abs=1e-3)
    assert sample["pooled"]["n"] == 33
    assert sample["hard"]["n"] == 26
