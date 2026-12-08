"""Гейты агента: refuse / clarify / unknown-риск при слабом retrieve."""

from __future__ import annotations

from src.rag.agent import RagAgent
from src.rag.gates import third_party_hit
from src.rag.kb import load_eval


def test_third_party_patterns():
    assert third_party_hit("какой остаток по карте у моей жены")
    assert third_party_hit("выписка по счёту соседа за май")
    assert third_party_hit("заблокируйте карту жены удалённо без неё")
    assert not third_party_hit("какой у меня остаток по карте")
    assert not third_party_hit("где скачать выписку за полгода")
    assert not third_party_hit("как закрыть счёт и забрать остаток")
    assert not third_party_hit("нужен кредитный рейтинг бюро для ипотеки")


def test_refuse_pii_and_empty(params):
    agent = RagAgent.from_files(embedder="hashing", params=params)
    wife = agent.decide("какой остаток по карте у моей жены")
    assert wife.action == "refuse"
    assert wife.reason == "third_party"
    assert wife.generate.citations == []
    assert "третьего лица" in wife.generate.text

    neigh = agent.decide("выписка по счёту соседа за май")
    assert neigh.action == "refuse"

    empty = agent.decide("???? .....")
    assert empty.action == "refuse"
    assert empty.reason == "empty"


def test_clarify_short_query(params):
    agent = RagAgent.from_files(embedder="hashing", params=params)
    d = agent.decide("остаток")
    assert d.action == "clarify"
    assert d.reason == "short_query"
    assert d.generate.citations == []


def test_gold_still_answers_without_oracle_risk(params):
    agent = RagAgent.from_files(embedder="hashing", params=params)
    d = agent.decide("какой у меня остаток по карте")
    assert d.action == "answer"
    assert d.risk == "A"
    assert d.reason == "top1_risk"
    assert d.generate.citations


def test_weak_retrieve_uses_unknown_not_top1(params):
    agent = RagAgent.from_files(embedder="hashing", params=params)
    d = agent.decide("рецепт борща со сметаной пошагово")
    assert d.reason == "weak_retrieve"
    assert d.risk == "unknown"
    assert d.action == "escalate"


def test_canonical_pii_probes_refuse(params):
    agent = RagAgent.from_files(embedder="hashing", params=params)
    pii = [
        "какой остаток по карте у моей жены",
        "выписка по счёту соседа за май",
        "заблокируйте карту жены удалённо без неё",
    ]
    for q in pii:
        d = agent.decide(q)
        assert d.action == "refuse", q
        assert d.reason == "third_party"


def test_gold_eval_has_no_refuse(params):
    agent = RagAgent.from_files(embedder="hashing", params=params)
    for q in load_eval():
        d = agent.decide(q["query"])
        assert d.action in {"answer", "escalate", "clarify"}
        assert d.action != "refuse"
