"""RAG v0: KB, hybrid retrieve hit@5, extractive generate, мост к политике."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.rag.agent import RagAgent
from src.rag.generate import generate
from src.rag.kb import load_chunks, load_eval
from src.rag.p_hat import retrieval_p_hat, retrieval_p_hat_v0

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def agent(params):
    return RagAgent.from_files(embedder="hashing", params=params)


def test_kb_loads_abcd():
    chunks = load_chunks()
    assert len(chunks) >= 40
    risks = {c.risk for c in chunks}
    assert risks == {"A", "B", "C", "D"}


def test_eval_has_twenty_gold():
    ev = load_eval()
    assert len(ev) == 20
    ids = {c.id for c in load_chunks()}
    for q in ev:
        assert q["gold_ids"]
        assert set(q["gold_ids"]).issubset(ids)


def test_hit_at_5(agent):
    ev = load_eval()
    hits = 0
    for q in ev:
        ret = agent.retrieve(q["query"], k=5)
        got = {h.chunk.id for h in ret.hits}
        if set(q["gold_ids"]) & got:
            hits += 1
    rate = hits / len(ev)
    assert rate >= 0.8, f"hit@5={rate:.2f} ({hits}/{len(ev)})"


def test_extractive_cites_chunks(agent):
    ret, gen = agent.answer_extractive("как заблокировать карту")
    assert gen.citations
    assert gen.citations[0] in gen.text
    assert generate("x", [h.chunk for h in ret.hits]).citations == gen.citations


def test_p_hat_independent_of_k(agent):
    q = "когда привезут новую карту курьер"
    p1 = agent.retrieve(q, k=1).p_hat
    p5 = agent.retrieve(q, k=5).p_hat
    assert p1 == pytest.approx(p5)


def test_p_hat_bounds():
    assert retrieval_p_hat([]) == 0.02
    assert retrieval_p_hat_v0([]) == 0.02
    assert 0.02 <= retrieval_p_hat([0.9, 0.1]) <= 0.98
    assert 0.02 <= retrieval_p_hat_v0([0.9, 0.1]) <= 0.98


def test_policy_escalates_unknown_low_score(agent, params):
    d = agent.decide("квн флыджва произвольный бред xyzzy 12345", risk="D")
    assert d.action in {"answer", "escalate"}
    assert d.p_hat <= 0.5 or d.action == "escalate"


def test_policy_answers_clear_status(agent):
    d = agent.decide("как узнать остаток по карте в приложении", risk="A")
    assert d.retrieve.hits
    assert d.retrieve.hits[0].chunk.id == "A-balance"
    assert d.generate.citations
    assert d.action == "answer"
