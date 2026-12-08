from src.rag.agent import RagAgent
from src.rag.exp2_labels import condensed_ndcg, context_precision
from src.rag.embed import HashingNgramEmbedder
from src.rag.index import HybridIndex
from src.rag.types import Chunk


def test_prefix_changes_embedding_not_overlap():
    chunks = [Chunk(id="a", risk="A", title="вклад", text="ставка фиксируется в договоре")]
    raw = HybridIndex(chunks=chunks, embedder=HashingNgramEmbedder(), top_n=1, top_k=1)
    prefixed = HybridIndex(
        chunks=chunks,
        embedder=HashingNgramEmbedder(),
        top_n=1,
        top_k=1,
        embed_passages=["Валюта › погода борщ"],
    )
    query = "ставка вклада"
    assert raw._docs == prefixed._docs
    assert raw._passages == ["вклад. ставка фиксируется в договоре"]
    assert prefixed._passages == ["Валюта › погода борщ"]
    assert raw.retrieve(query).features["overlap"] == prefixed.retrieve(query).features["overlap"]
    assert raw.retrieve(query).features["coverage"] == prefixed.retrieve(query).features["coverage"]


def test_default_agent_embeds_raw_text():
    agent = RagAgent.from_files()
    chunk = agent.index.chunks[0]
    assert agent.index._passages[0] == f"{chunk.title}. {chunk.text}"


def test_unlabeled_chunk_is_not_counted_as_irrelevant():
    judgments = {"a": 2, "b": 0, "c": 1}
    assert condensed_ndcg(("a", "missing", "b"), judgments, k=3) == condensed_ndcg(("a", "b"), judgments, k=3)
    assert condensed_ndcg(("z",), {"z": 0}, k=10) is None
    assert context_precision(("b", "missing", "a"), judgments, k=5) == 0.5
    assert context_precision(("missing",), judgments, k=5) is None
