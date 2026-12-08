from __future__ import annotations

import math

import pytest
from scipy.stats import binomtest, fisher_exact

from src.rag.exp1_qtype import (
    QueryRow,
    by_type,
    clopper_pearson,
    cohen_kappa,
    hypothesis_text,
    label_plan,
    mrr_at_k,
    newcombe_diff_ci,
    recall_at_k,
    summarize,
)


def test_recall_and_mrr():
    assert recall_at_k(("K1", "K2", "K3"), ("K2", "K9"), 5) == 0.5
    assert mrr_at_k(("K1", "K2"), ("K2",), 10) == 0.5
    assert mrr_at_k(("K1",), ("K9",), 10) == 0.0
    with pytest.raises(ValueError):
        recall_at_k(("K1",), (), 5)


def test_clopper_matches_scipy_and_is_not_degenerate_at_zero():
    lo, hi = clopper_pearson(0, 5)
    ci = binomtest(0, 5).proportion_ci(confidence_level=0.95, method="exact")
    assert lo == pytest.approx(float(ci.low))
    assert hi == pytest.approx(float(ci.high))
    assert lo == 0
    assert hi > 0


def test_fisher_and_newcombe():
    table = [[1, 4], [10, 20]]
    _, pvalue = fisher_exact(table, alternative="two-sided")
    diff, lo, hi = newcombe_diff_ci(1, 5, 10, 30)
    assert pvalue == pytest.approx(fisher_exact(table, alternative="two-sided")[1])
    assert diff == pytest.approx(1 / 5 - 10 / 30)
    assert lo < diff < hi


def test_empty_gold_is_outside_retrieval():
    rows = [
        QueryRow("a", "q", "factual", ("K1",), "answer", "sufficient", "answer", ("K1", "K2")),
        QueryRow("b", "шум", "factual", (), "refuse", "none", "refuse", ("K3",)),
    ]
    summary = summarize(rows, question_type="factual")
    assert summary["n"] == 2
    assert summary["n_retrieval"] == 1
    assert summary["recall5"] == pytest.approx(1.0)
    assert summary["mrr10"] == pytest.approx(1.0)


def test_hypothesis_refuses_small_group_and_label_plan_does_not_invent_types():
    rows = [
        QueryRow(str(i), "q", "negation", ("K1",), "escalate", "sufficient", "escalate", ("K1",))
        for i in range(5)
    ] + [
        QueryRow(str(i), "q", "factual", ("K1",), "answer", "sufficient", "answer", ("K1",))
        for i in range(10)
    ]
    text = hypothesis_text(rows, types_are_manual=True)
    assert "Данных недостаточно, n = 5" in text
    assert "p =" not in text
    plan = label_plan({"factual": 26, "negation": 5, "comparative": 0}, [
        {"query_id": "n1", "query": "чем вклад отличается от накопительного", "question_type": "comparative"},
        {"query_id": "n2", "query": "можно ли без паспорта", "question_type": "negation"},
    ])
    assert {row["question_type"] for row in plan if row["query_id"]} <= {"comparative", "negation"}
    assert any("не хватает" in row["selected_reason"] for row in plan)
    ood_plan = label_plan({"ood": 4}, [
        {"query_id": "g1", "query": "аааа", "question_type": "factual", "target_group": "off_garbage"},
        {"query_id": "b1", "query": "сколько стоит", "question_type": "factual", "target_group": "sufficient"},
    ])
    ood_rows = [row for row in ood_plan if row["question_type"] == "ood" and row["query_id"]]
    assert [row["query_id"] for row in ood_rows] == ["g1"]
    assert ood_rows[0]["draft_question_type"] == "factual"
    assert ood_rows[0]["basis"] == "target_group_off_garbage"


def test_cohen_kappa_hand_example():
    result = cohen_kappa(["A", "A", "A", "B", "B"], ["A", "A", "B", "B", "B"])
    assert result["match_rate"] == pytest.approx(0.8)
    assert result["kappa"] == pytest.approx((0.8 - 0.48) / 0.52)
    perfect = cohen_kappa(["factual", "ood"], ["factual", "ood"])
    assert perfect["kappa"] == pytest.approx(1.0)


def test_by_type_orders_all_last():
    rows = [QueryRow("a", "q", "procedural", ("K1",), "answer", "sufficient", "escalate", ("K1",))]
    summaries = by_type(rows)
    assert [row["question_type"] for row in summaries] == ["procedural", "all"]
    assert summaries[0]["escalation"]["k"] == 1
    assert not math.isnan(summaries[0]["recall5"])
