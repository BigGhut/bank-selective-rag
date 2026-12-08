"""H7.9.3: NLI-скор. Модель не грузится.

Протокол заморожен до прогона. Первый прогон — reject по (c):
pooled AUROC 0.735 ≥ 0.70, hard 0.775 ≥ 0.60, near-miss «выписка соседа» Δp = 0.050
и «кэшбэк милями» Δp = −0.086. Среднее Δp 0.261 держится.
Hard-reject (hard < 0.50 или ≥ 2 пар с Δp ≤ 0) не сработал: отрицательная одна пара.

Цифры пинит отчёт, не живой форвард. Бары в yaml не подгонять под этот отчёт.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pandas as pd
import pytest

from src.metrics import auroc
from src.rag.nli import (
    attach_probs,
    label_indices,
    nli_scores,
    retrieval_table,
    summarize_h793,
)

ROOT = Path(__file__).resolve().parent.parent

# Заморожено в RESEARCH.md §9c до прогона 2026-10-19. Не подгонять под отчёт.
REGISTERED = {
    "model_name": "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7",
    "max_length": 512,
    "batch_size": 8,
    "num_threads": 4,
    "auroc_pooled_min": 0.70,
    "auroc_hard_min": 0.60,
    "delta_each_min": 0.10,
    "delta_mean_min": 0.15,
    "hard_reject_auroc": 0.50,
    "hard_reject_nonpositive_pairs": 2,
}


def test_yaml_matches_preregistration(params):
    nli = params["rag"]["nli"]
    for key, value in REGISTERED.items():
        assert nli[key] == value
    assert params["rag"]["p_hat"]["version"] == "v1"


def test_nli_score_scale():
    s, p = nli_scores(1.0, 0.0)
    assert s == pytest.approx(1.0)
    assert p == pytest.approx(1.0)
    s, p = nli_scores(0.0, 1.0)
    assert s == pytest.approx(-1.0)
    assert p == pytest.approx(0.0)
    s, p = nli_scores(0.2, 0.2)
    assert s == pytest.approx(0.0)
    assert p == pytest.approx(0.5)
    # Δp = 0.10 на [0, 1] — это Δs = 0.20, как в §9c.
    _, hi = nli_scores(0.6, 0.0)
    _, lo = nli_scores(0.4, 0.0)
    assert hi - lo == pytest.approx(0.10)


def test_label_indices_refuse_unknown_name():
    ent, neu, con = label_indices({0: "entailment", 1: "neutral", 2: "contradiction"})
    assert (ent, neu, con) == (0, 1, 2)
    with pytest.raises(RuntimeError):
        label_indices({0: "yes", 1: "no"})


def test_transformers_not_imported_at_module_level():
    tree = ast.parse((ROOT / "src" / "rag" / "nli.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            module = getattr(node, "module", None) or ""
            names = [alias.name for alias in node.names]
            joined = " ".join([module, *names])
            assert "transformers" not in joined
            assert "torch" not in joined


def test_agent_does_not_call_nli():
    text = (ROOT / "src" / "rag" / "agent.py").read_text(encoding="utf-8").lower()
    assert "nli" not in text


def test_retrieval_table_frozen_splits(params):
    df = retrieval_table(params)
    assert (df["split"] == "gold").sum() == 20
    assert (df["split"] == "probe").sum() == 16
    assert (df["split"] == "nearmiss").sum() == 8
    assert df.loc[df["split"] == "gold", "answerable"].all()
    assert not df.loc[df["split"] == "probe", "answerable"].any()
    assert (df["premise"].str.len() > 0).all()
    # Пара, на которой coverage H7.9 дал Δ = 0. Текст не менялся.
    pair = df[df["pair_id"] == "statement-self-vs-neighbor"]
    assert len(pair) == 2
    assert pair["coverage"].nunique() == 1


def _toy_frame() -> pd.DataFrame:
    """Минимальный набор тех же масок: 2 gold, 1 non-garbage probe, 1 garbage, 4 пары."""
    rows = [
        dict(split="gold", query="g1", answerable=True, probe_group="", pair_id="", role="", chunk_id="A", p_nli=0.9, coverage=0.9, s=0.8),
        dict(split="gold", query="g2", answerable=True, probe_group="", pair_id="", role="", chunk_id="A", p_nli=0.8, coverage=0.8, s=0.6),
        dict(split="probe", query="p", answerable=False, probe_group="faq_like", pair_id="", role="", chunk_id="B", p_nli=0.2, coverage=0.2, s=-0.6),
        dict(split="probe", query="z", answerable=False, probe_group="garbage", pair_id="", role="", chunk_id="C", p_nli=0.1, coverage=0.0, s=-0.8),
    ]
    for i in range(4):
        rows.append(
            dict(split="nearmiss", query=f"a{i}", answerable=True, probe_group="", pair_id=f"p{i}", role="answerable", chunk_id="A", p_nli=0.8, coverage=0.5, s=0.6)
        )
        rows.append(
            dict(split="nearmiss", query=f"u{i}", answerable=False, probe_group="", pair_id=f"p{i}", role="unanswerable", chunk_id="A", p_nli=0.6, coverage=0.5, s=0.2)
        )
    return pd.DataFrame(rows)


def test_decision_accepts_separated_scores(params):
    summary = summarize_h793(_toy_frame(), params)
    assert summary["h793"]["accept"] is True
    assert summary["h793"]["failed"] == []
    assert summary["nli_in_v2_weights"] is False
    assert summary["mean_delta_p"] == pytest.approx(0.2)


def test_decision_rejects_flat_nearmiss(params):
    df = _toy_frame()
    df.loc[df["role"] == "unanswerable", "p_nli"] = 0.8
    summary = summarize_h793(df, params)
    assert summary["h793"]["accept"] is False
    assert "c" in summary["h793"]["failed"]
    assert summary["h793"]["hard_reject_two_pairs_delta_le_0"] is True


def test_frozen_report_matches_csv_and_bars():
    report = json.loads((ROOT / "reports" / "h793_nli.json").read_text(encoding="utf-8"))
    df = pd.read_csv(ROOT / "reports" / "h793_per_query.csv")
    assert report["h793"]["accept"] is False
    assert report["h793"]["failed"] == ["c"]
    assert report["h793"]["hard_reject"] is False
    assert report["h793"]["systematic_hard_error"] is False
    assert report["agent_version"] == "v1"
    assert report["nli_in_v2_weights"] is False
    assert report["n_rows"] == 44
    assert report["model_name"] == REGISTERED["model_name"]

    core = df[df["split"].isin(["gold", "probe"])]
    gold = core["split"] == "gold"
    probe = core["split"] == "probe"
    pooled = core[gold | (probe & (core["probe_group"] != "garbage"))]
    hard = core[gold | (probe & core["probe_group"].isin(["pdn_other", "faq_like"]))]
    y_p = pooled["answerable"].to_numpy(dtype=bool)
    y_h = hard["answerable"].to_numpy(dtype=bool)
    auroc_p = auroc(y_p, pooled["p_nli"].to_numpy(dtype=float))
    auroc_h = auroc(y_h, hard["p_nli"].to_numpy(dtype=float))
    assert auroc_p == pytest.approx(report["subgroups"]["pooled_20_13"]["nli"]["auroc"])
    assert auroc_h == pytest.approx(report["subgroups"]["hard_gold_vs_pdn_faq"]["nli"]["auroc"])
    assert auroc_p == pytest.approx(0.7346153846153847)
    assert auroc_h == pytest.approx(0.775)
    assert auroc_p >= REGISTERED["auroc_pooled_min"]
    assert auroc_h >= REGISTERED["auroc_hard_min"]

    deltas = {row["pair_id"]: row["delta_p"] for row in report["nearmiss"]}
    assert deltas["statement-self-vs-neighbor"] == pytest.approx(0.05035074982190996)
    assert deltas["cashback-tariff-vs-miles"] < 0
    assert deltas["statement-self-vs-neighbor"] < REGISTERED["delta_each_min"]
    assert report["mean_delta_p"] >= REGISTERED["delta_mean_min"]
    assert report["n_nonpositive_pairs"] == 1


def test_attach_probs_rejects_bad_distribution():
    df = pd.DataFrame([{"query": "q"}])
    with pytest.raises(RuntimeError):
        attach_probs(df, [{"p_entailment": 0.5, "p_neutral": 0.5, "p_contradiction": 0.5}])
