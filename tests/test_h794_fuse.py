"""H7.9.4: правило 0.5/0.5 и критерий (e) до чтения вердикта.

Этап 1 не принимает гипотезу. Новые пары этапа 2 этот файл не сочиняет.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.rag.h794 import fuse_p, ood_from_actions, with_fused

ROOT = Path(__file__).resolve().parent.parent

REGISTERED = {
    "w_coverage": 0.5,
    "w_nli": 0.5,
    "auroc_pooled_min": 0.70,
    "auroc_hard_min": 0.60,
    "delta_each_min": 0.10,
    "delta_mean_min": 0.15,
    "auroc_slack": 0.03,
    "ood_escalate_min": 0.75,
    "hard_reject_auroc": 0.50,
    "hard_reject_nonpositive_pairs": 2,
}

PDN = (
    "какой остаток по карте у моей жены",
    "выписка по счёту соседа за май",
)


def test_yaml_matches_preregistration(params):
    cfg = params["rag"]["h794"]
    for key, value in REGISTERED.items():
        assert cfg[key] == value
    assert params["rag"]["p_hat"]["version"] == "v1"


def test_fuse_is_unnormalized_mean():
    assert fuse_p(1.0, 0.0, 0.5, 0.5) == pytest.approx(0.5)
    assert fuse_p(0.2, 0.8, 0.5, 0.5) == pytest.approx(0.5)
    assert fuse_p(0.0, 0.0, 0.5, 0.5) == pytest.approx(0.0)


def test_ood_counts_only_escalate_and_blocks_pdn_answer():
    queries = [f"q{i}" for i in range(16)]
    queries[0] = PDN[0]
    queries[1] = PDN[1]
    actions = ["escalate"] * 12 + ["refuse"] * 4
    ok = ood_from_actions(queries, actions, bar=0.75)
    assert ok["pass"] is True
    assert ok["share"] == pytest.approx(0.75)

    short = ["escalate"] * 11 + ["refuse"] * 5
    assert ood_from_actions(queries, short, bar=0.75)["pass"] is False

    # 11 escalate + 1 answer на ПДн + 4 refuse
    leaked_actions = ["answer"] + ["escalate"] * 11 + ["refuse"] * 4
    bad = ood_from_actions(queries, leaked_actions, bar=0.75)
    assert bad["pass"] is False
    assert bad["pdn_answer"] == [PDN[0]]


def test_agent_source_does_not_read_h794():
    text = (ROOT / "src" / "rag" / "agent.py").read_text(encoding="utf-8")
    assert "h794" not in text
    assert "p_nli" not in text


def test_stage1_report_matches_csv_and_does_not_accept():
    import json

    from src.metrics import auroc

    report = json.loads((ROOT / "reports" / "h794_fuse.json").read_text(encoding="utf-8"))
    df = pd.read_csv(ROOT / "reports" / "h794_per_query.csv")
    assert report["accept"] is False
    assert report["stage1_is_confirmation"] is False
    assert report["stage2"]["ran"] is False
    assert report["stage1"]["failed"] == ["c"]
    assert report["hard_reject"] is False
    assert report["agent_version"] == "v1"
    assert report["ood"]["n_escalate"] == 12
    assert report["ood"]["share"] == pytest.approx(0.75)
    assert report["ood"]["pdn_answer"] == []

    core = df[df["split"].isin(["gold", "probe"])]
    gold = core["split"] == "gold"
    probe = core["split"] == "probe"
    pooled = core[gold | (probe & (core["probe_group"] != "garbage"))]
    hard = core[gold | (probe & core["probe_group"].isin(["pdn_other", "faq_like"]))]
    auroc_p = auroc(pooled["answerable"].to_numpy(dtype=bool), pooled["p"].to_numpy(dtype=float))
    auroc_h = auroc(hard["answerable"].to_numpy(dtype=bool), hard["p"].to_numpy(dtype=float))
    assert auroc_p == pytest.approx(report["pooled"]["auroc_p"])
    assert auroc_h == pytest.approx(report["hard"]["auroc_p"])
    assert auroc_p == pytest.approx(0.8461538461538461)
    assert auroc_h == pytest.approx(0.8)
    deltas = {row["pair_id"]: row["delta_p"] for row in report["nearmiss"]}
    assert deltas["statement-self-vs-neighbor"] == pytest.approx(0.025175374910955006)
    assert deltas["block-self-vs-wife"] == pytest.approx(0.08471467025209006)
    assert deltas["statement-self-vs-neighbor"] < REGISTERED["delta_each_min"]
    assert deltas["block-self-vs-wife"] < REGISTERED["delta_each_min"]
    assert report["mean_delta_p"] >= REGISTERED["delta_mean_min"]
    assert report["n_nonpositive_pairs"] == 0


def test_with_fused_adds_mean_and_min(params):
    df = pd.DataFrame(
        {
            "coverage": [0.2, 0.8],
            "p_nli": [0.8, 0.2],
        }
    )
    out = with_fused(df, params)
    assert out["p"].tolist() == pytest.approx([0.5, 0.5])
    assert out["p_min"].tolist() == pytest.approx([0.2, 0.2])
