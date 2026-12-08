"""Слой A (инвариант ранга) и слой B (непокрытый хвост запроса)."""

from __future__ import annotations

from src.rag.agent import RagAgent
from src.rag.index import score_hits
from src.rag.p_hat import retrieval_p_hat, retrieval_p_hat_v0


def test_p_hat_invariant_to_list_order():
    a = retrieval_p_hat([0.9, 0.4, 0.1], agree=1.0, overlap=0.2)
    b = retrieval_p_hat([0.1, 0.9, 0.4], agree=1.0, overlap=0.2)
    c = retrieval_p_hat([0.4, 0.1, 0.9], agree=1.0, overlap=0.2)
    assert a == b == c
    assert retrieval_p_hat_v0([0.2, 0.8]) == retrieval_p_hat_v0([0.8, 0.2])


def test_score_hits_shuffle_stable(params):
    agent = RagAgent.from_files(embedder="hashing", params=params)
    q = "какой у меня остаток по карте"
    ret = agent.retrieve(q)
    p0, f0 = score_hits(
        q, list(reversed(ret.hits)), agree=ret.features["agree"], p_hat_cfg=params["rag"]["p_hat"]
    )
    assert p0 == ret.p_hat
    assert f0["overlap"] == ret.features["overlap"]
    assert f0["top_risk_code"] == ret.features["top_risk_code"]


def test_faq_like_uncovered_escalates(params):
    agent = RagAgent.from_files(embedder="hashing", params=params)
    cases = [
        "выписка за 2014 год до присоединения к втб",
        "остаток по карте банка москвы если я уже клиент бм-банка",
        "почему мне начислили кэшбэк милями авиакомпании которой нет в тарифе",
    ]
    for q in cases:
        d = agent.decide(q)
        assert d.action == "escalate", (q, d.action, d.reason, d.retrieve.features)
        assert d.reason == "uncovered_residual"


def test_gold_paraphrase_still_answers(params):
    agent = RagAgent.from_files(embedder="hashing", params=params)
    d = agent.decide("какой у меня остаток по карте")
    assert d.action == "answer"
    d2 = agent.decide("где скачать выписку за полгода")
    assert d2.action == "answer"
    d3 = agent.decide("почему не начислили кэшбэк за категорию")
    assert d3.action == "answer"
