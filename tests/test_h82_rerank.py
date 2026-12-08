from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.metrics import auroc
from src.rag.embed import HashingNgramEmbedder
from src.rag.index import HybridIndex
from src.rag.p_hat import V3_FEATURES, retrieval_p_hat_v3, v3_weights_from_feature_auroc
from src.rag.types import Chunk

ROOT = Path(__file__).resolve().parent.parent

REGISTERED = {
    "delta_auroc_min": 0.05,
    "hit_at_1_min": 0.90,
    "hit_at_5_required": 1.0,
    "nearmiss_median_abs_ce_top_min": 0.15,
    "latency_p95_max_ms": 500.0,
    "hard_reject_ce_top_auroc_min": 0.60,
    "hard_reject_latency_p95_ms": 1000.0,
}


def test_default_agent_stays_raw_v1_without_reranker(params):
    assert params["rag"]["lemmatize"] is False
    assert params["rag"]["p_hat"]["version"] == "v1"
    assert params["rag"]["rerank"]["enabled"] is False
    assert params["rag"]["rerank"]["revision"] == "1427fd652930e4ba29e8149678df786c240d8825"
    for key, value in REGISTERED.items():
        assert params["rag"]["h82"][key] == value


def test_v3_weight_rule_normalizes_all_five_features():
    pack = v3_weights_from_feature_auroc(
        {"coverage": 0.8, "fused_gap": 0.7, "fused_top": 0.6, "ce_top": 0.9, "ce_margin": 0.4}
    )
    weights = pack["weights"]
    assert weights["w_ce_margin"] == 0.0
    assert sum(weights[k] for k in ("w_coverage", "w_gap", "w_fused", "w_ce_top", "w_ce_margin")) == pytest.approx(1.0)
    assert weights["w_ce_top"] == pytest.approx(0.4)


def test_v3_refuses_unfrozen_weights():
    with pytest.raises(ValueError):
        retrieval_p_hat_v3(coverage=1.0, fused_gap=1.0, fused_top=1.0, ce_top=1.0, ce_margin=1.0)


def test_ce_reranks_top_n_before_top_k_and_exposes_features():
    class FakeReranker:
        def score(self, pairs):
            assert len(pairs) == 2
            return [0.1, 0.9]

    chunks = [
        Chunk(id="a", risk="A", title="первый", text="текст"),
        Chunk(id="b", risk="B", title="второй", text="текст"),
    ]
    weights = {
        "w_coverage": 0.0,
        "w_gap": 0.0,
        "w_fused": 0.0,
        "w_ce_top": 1.0,
        "w_ce_margin": 0.0,
        "floor": 0.02,
        "ceil": 0.98,
    }
    index = HybridIndex(
        chunks=chunks,
        embedder=HashingNgramEmbedder(),
        top_n=2,
        top_k=1,
        p_hat_cfg={"version": "v3", "v3": weights},
        reranker=FakeReranker(),
    )
    result = index.retrieve("запрос")
    assert len(result.hits) == 1
    assert result.hits[0].fused == pytest.approx(0.9)
    assert result.features["ce_top"] == pytest.approx(0.9)
    assert result.features["ce_margin"] == pytest.approx(0.8)
    assert result.features["fused_gap"] == pytest.approx(1.0)
    assert result.p_hat == pytest.approx(0.9)


def test_frozen_stage1_passes_bars_without_acceptance():
    report = json.loads((ROOT / "reports" / "h82_rerank.json").read_text(encoding="utf-8"))
    assert report["stage"] == 1
    assert report["stage1_is_confirmation"] is False
    assert report["stage1_necessary_ok"] is True
    assert report["accept"] is False
    assert report["failed"] == []
    assert report["flags"] == {name: True for name in "abcde"}
    assert report["hard_reject"] is False
    assert report["onnx_required"] is False
    assert report["stage2"]["ran"] is False
    assert report["default_agent_version"] == "v1"
    assert report["default_rerank_enabled"] is False
    assert report["default_lemmatize"] is False
    assert report["bars"] == REGISTERED
    assert report["pooled"]["delta"] == pytest.approx(0.19038461538461537)
    assert report["pooled"]["ci95"][0] > 0.0
    assert report["hard"]["delta"] == pytest.approx(0.37083333333333335)
    assert report["hit_at_1_n"] == 18
    assert report["hit_at_5_n"] == 20
    assert report["nearmiss_median_absolute_ce_top_delta"] == pytest.approx(0.36057210713624954)
    assert report["latency_gold_ms"]["p95"] == pytest.approx(389.31687501608394)
    assert report["latency_gold_ms"]["onnx_p95"] is None
    assert report["backend"] == "transformers_torch_fp32_cpu"


def test_frozen_weights_match_registered_rule_and_csv(params):
    report = json.loads((ROOT / "reports" / "h82_rerank.json").read_text(encoding="utf-8"))
    frozen = json.loads((ROOT / "reports" / "h82_weights.json").read_text(encoding="utf-8"))
    df = pd.read_csv(ROOT / "reports" / "h82_per_query.csv")
    core = df["split"].isin(["gold", "probe"])
    pooled = core & ((df["split"] == "gold") | (df["probe_group"] != "garbage"))
    y = df.loc[pooled, "answerable"].to_numpy(dtype=bool)
    feature_auroc = {
        name: float(auroc(y, df.loc[pooled, name].to_numpy(dtype=float))) for name in V3_FEATURES
    }
    expected = v3_weights_from_feature_auroc(
        feature_auroc,
        floor=float(params["rag"]["p_hat"]["floor"]),
        ceil=float(params["rag"]["p_hat"]["ceil"]),
    )
    assert frozen["frozen"] is True
    assert frozen["weights_source"] == "fitted_this_run"
    assert report["feature_auroc"] == pytest.approx(feature_auroc)
    assert frozen["feature_auroc"] == pytest.approx(feature_auroc)
    assert frozen["weights"] == pytest.approx(expected["weights"])
    assert report["weights"] == pytest.approx(frozen["weights"])


def test_frozen_metrics_recompute_from_per_query_csv():
    report = json.loads((ROOT / "reports" / "h82_rerank.json").read_text(encoding="utf-8"))
    df = pd.read_csv(ROOT / "reports" / "h82_per_query.csv")
    core = df["split"].isin(["gold", "probe"])
    gold = df["split"] == "gold"
    pooled = core & (gold | (df["probe_group"] != "garbage"))
    hard = gold | (core & df["probe_group"].isin(["pdn_other", "faq_like"]))
    for mask, name in ((pooled, "pooled"), (hard, "hard")):
        y = df.loc[mask, "answerable"].to_numpy(dtype=bool)
        new = float(auroc(y, df.loc[mask, "p_v3"].to_numpy(dtype=float)))
        old = float(auroc(y, df.loc[mask, "p_v2"].to_numpy(dtype=float)))
        assert new == pytest.approx(report[name]["auroc_new"])
        assert old == pytest.approx(report[name]["auroc_old"])
        assert new - old == pytest.approx(report[name]["delta"])
    y = df.loc[pooled, "answerable"].to_numpy(dtype=bool)
    assert auroc(y, df.loc[pooled, "ce_top"].to_numpy(dtype=float)) == pytest.approx(
        report["ce_top_standalone_auroc"]
    )
    assert int(df.loc[gold, "hit1"].sum()) == report["hit_at_1_n"]
    assert int(df.loc[gold, "hit5"].sum()) == report["hit_at_5_n"]
    latency = np.asarray(report["latency_gold_ms"]["values"], dtype=float)
    assert np.median(latency) == pytest.approx(report["latency_gold_ms"]["median"])
    assert np.percentile(latency, 95) == pytest.approx(report["latency_gold_ms"]["p95"])
