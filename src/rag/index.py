"""Гибридный retrieve: BM25 + dense cosine, min-max fusion."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi

from src.rag.embed import Embedder, HashingNgramEmbedder
from src.rag.p_hat import (
    _gap01,
    content_residual,
    content_tokens,
    coverage_overlap,
    jaccard_overlap,
    leftover_uncovered,
    retrieval_p_hat,
    retrieval_p_hat_v2,
    retrieval_p_hat_v3,
)
from src.rag.types import Chunk, RetrieveHit, RetrieveResult

TOKEN_RE = re.compile(r"[а-яёa-z0-9]+", re.IGNORECASE)


def tokenize(text: str, *, lemmatize: bool = False) -> list[str]:
    """Сырой путь (lemmatize=False) — прежний regex. Леммы только по явному флагу."""
    tokens = TOKEN_RE.findall(text.lower())
    if not lemmatize:
        return tokens
    from src.rag.lemma import lemmatize_tokens

    return lemmatize_tokens(tokens)


def _minmax(x: np.ndarray) -> np.ndarray:
    lo, hi = float(x.min()), float(x.max())
    if hi - lo < 1e-12:
        return np.zeros_like(x)
    return (x - lo) / (hi - lo)


@dataclass
class HybridIndex:
    chunks: list[Chunk]
    embedder: Embedder
    bm25_weight: float = 0.5
    dense_weight: float = 0.5
    top_n: int = 20
    top_k: int = 5
    p_hat_cfg: dict | None = None
    lemmatize: bool = False
    reranker: Any | None = None
    embed_passages: list[str] | None = None

    def __post_init__(self) -> None:
        self._docs = [tokenize(c.title + " " + c.text, lemmatize=self.lemmatize) for c in self.chunks]
        self._bm25 = BM25Okapi(self._docs)
        if self.embed_passages is None:
            passages = [f"{c.title}. {c.text}" for c in self.chunks]
        else:
            if len(self.embed_passages) != len(self.chunks):
                raise ValueError("embed_passages не совпадает с числом чанков")
            passages = [str(item) for item in self.embed_passages]
        self._passages = passages
        self._mat = self._encode(passages, is_query=False)

    def _encode(self, texts: list[str], *, is_query: bool) -> np.ndarray:
        enc = self.embedder.encode
        try:
            return enc(texts, is_query=is_query)
        except TypeError:
            return enc(texts)

    def _encode_query(self, query: str) -> np.ndarray:
        return self._encode([query], is_query=True)[0]

    def retrieve(self, query: str, k: int | None = None) -> RetrieveResult:
        k = int(self.top_k if k is None else k)
        bm = np.asarray(self._bm25.get_scores(tokenize(query, lemmatize=self.lemmatize)), dtype=np.float64)
        qv = self._encode_query(query)
        dense = self._mat @ qv
        fused = self.bm25_weight * _minmax(bm) + self.dense_weight * _minmax(dense)
        q_tok = tokenize(query, lemmatize=self.lemmatize)
        if len(self.chunks) == 0:
            return RetrieveResult(
                query=query,
                hits=[],
                p_hat=retrieval_p_hat([], weights=self.p_hat_cfg),
                features={"n_query_tokens": float(len(q_tok))},
            )
        bm_span = float(bm.max() - bm.min())
        dense_span = float(dense.max() - dense.min())
        bm_flat = bm_span < 1e-12
        dense_flat = dense_span < 1e-12
        # tie-break: argmax на константе = 0; флаг, чтобы agree не читали как сигнал
        agree = 1.0 if int(np.argmax(bm)) == int(np.argmax(dense)) else 0.0
        if bm_flat or dense_flat:
            agree_defined = 0.0
        else:
            agree_defined = 1.0
        n = min(int(self.top_n), len(self.chunks))
        order = np.argsort(-fused)[:n]
        hits = [
            RetrieveHit(
                chunk=self.chunks[int(i)],
                bm25=float(bm[int(i)]),
                dense=float(dense[int(i)]),
                fused=float(fused[int(i)]),
            )
            for i in order
        ]
        if self.reranker is not None:
            pairs = [(query, f"{h.chunk.title}. {h.chunk.text}") for h in hits]
            ce_scores = self.reranker.score(pairs)
            if len(ce_scores) != len(hits):
                raise RuntimeError("CE вернул другое число скоров")
            hits = [
                RetrieveHit(chunk=h.chunk, bm25=h.bm25, dense=h.dense, fused=float(score))
                for h, score in zip(hits, ce_scores, strict=True)
            ]
            hits.sort(key=lambda h: (h.fused, h.chunk.id), reverse=True)
        top = hits[:k]
        p_hat, features = score_hits(
            query,
            hits,
            agree=agree,
            p_hat_cfg=self.p_hat_cfg,
            lemmatize=self.lemmatize,
            ce_reranked=self.reranker is not None,
        )
        features["agree_defined"] = agree_defined
        features["bm25_degenerate"] = float(bm_flat)
        features["dense_degenerate"] = float(dense_flat)
        return RetrieveResult(query=query, hits=top, p_hat=p_hat, features=features)


def score_hits(
    query: str,
    hits: list[RetrieveHit],
    *,
    agree: float,
    p_hat_cfg: dict | None,
    lemmatize: bool = False,
    ce_reranked: bool = False,
) -> tuple[float, dict[str, float]]:
    """p_hat и признаки от ранга, не от порядка списка."""
    q_tok = tokenize(query, lemmatize=lemmatize)
    version = str((p_hat_cfg or {}).get("version", "v1"))
    if not hits:
        if version in {"v2", "v3"}:
            floor = float((p_hat_cfg or {}).get("floor", 0.02))
            return floor, {"n_query_tokens": float(len(q_tok))}
        return retrieval_p_hat([], weights=p_hat_cfg), {"n_query_tokens": float(len(q_tok))}
    best = max(hits, key=lambda h: (h.fused, h.chunk.id))
    doc_tok = tokenize(f"{best.chunk.title} {best.chunk.text}", lemmatize=lemmatize)
    overlap = jaccard_overlap(q_tok, doc_tok)
    cov = coverage_overlap(q_tok, doc_tok)
    q_c = content_tokens(q_tok, lemmatize=lemmatize)
    d_c = content_tokens(doc_tok, lemmatize=lemmatize)
    left = q_c - d_c
    fused = [float(h.fused) for h in hits]
    if version == "v2":
        v2w = dict((p_hat_cfg or {}).get("v2") or {})
        v2w.setdefault("floor", float((p_hat_cfg or {}).get("floor", 0.02)))
        v2w.setdefault("ceil", float((p_hat_cfg or {}).get("ceil", 0.98)))
        p_hat = retrieval_p_hat_v2(
            coverage=cov,
            fused_gap=_gap01(fused),
            fused_top=float(max(fused)),
            agree=float(agree),
            weights=v2w,
        )
    elif version == "v3":
        ranked = sorted(fused, reverse=True)
        ce_margin = ranked[0] - ranked[1] if len(ranked) > 1 else ranked[0]
        p_hat = retrieval_p_hat_v3(
            coverage=cov,
            fused_gap=_gap01(fused),
            fused_top=float(max(fused)),
            ce_top=float(max(fused)),
            ce_margin=ce_margin,
            weights=dict((p_hat_cfg or {}).get("v3") or {}),
        )
    else:
        p_hat = retrieval_p_hat(fused, agree=agree, overlap=overlap, weights=p_hat_cfg)
    risk_code = {"A": 0.0, "B": 1.0, "C": 2.0, "D": 3.0, "unknown": 4.0}
    features = {
        "fused_top": float(max(fused)),
        "fused_gap": _gap01(fused),
        "agree": float(agree),
        "overlap": float(overlap),
        "coverage": float(cov),
        "residual": float(content_residual(q_c, d_c)),
        "n_leftover": float(len(left)),
        "leftover_has_digit": float(any(any(ch.isdigit() for ch in t) for t in left)),
        "leftover_has_short": float(any(len(t) <= 2 for t in left)),
        "n_query_tokens": float(len(q_tok)),
        "top_risk_code": risk_code.get(best.chunk.risk, 4.0),
        "uncovered": float(leftover_uncovered(q_c, d_c)),
    }
    if ce_reranked:
        ranked = sorted(fused, reverse=True)
        features["ce_top"] = float(ranked[0])
        features["ce_margin"] = float(ranked[0] - ranked[1] if len(ranked) > 1 else ranked[0])
    return p_hat, features


def build_index(
    chunks: list[Chunk],
    embedder: Embedder | None = None,
    **kwargs,
) -> HybridIndex:
    return HybridIndex(chunks=chunks, embedder=embedder or HashingNgramEmbedder(), **kwargs)
