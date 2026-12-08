"""Эмбеддинги: hashing n-gram по умолчанию; e5 — опция."""

from __future__ import annotations

import hashlib
from typing import Protocol

import numpy as np


class Embedder(Protocol):
    def encode(self, texts: list[str]) -> np.ndarray: ...


class HashingNgramEmbedder:
    """Детерминированный bag-of-char-3grams. Офлайн, для тестов и v0 без весов."""

    def __init__(self, dim: int = 384, n: int = 3):
        self.dim = dim
        self.n = n

    def _one(self, text: str) -> np.ndarray:
        t = f" {text.lower()} "
        v = np.zeros(self.dim, dtype=np.float64)
        if len(t) < self.n:
            return v
        for i in range(len(t) - self.n + 1):
            gram = t[i : i + self.n]
            digest = hashlib.md5(gram.encode("utf-8")).digest()
            h = int.from_bytes(digest[:4], "little") % self.dim
            v[h] += 1.0
        nrm = np.linalg.norm(v)
        if nrm > 0:
            v /= nrm
        return v

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.stack([self._one(x) for x in texts], axis=0)


class E5Embedder:
    """intfloat/multilingual-e5-small. Query prefix 'query: ', passage 'passage: '."""

    def __init__(self, model_name: str = "intfloat/multilingual-e5-small"):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)
        self.model_name = model_name

    def encode(self, texts: list[str], *, is_query: bool = False) -> np.ndarray:
        prefix = "query: " if is_query else "passage: "
        tagged = [prefix + t for t in texts]
        vec = self.model.encode(tagged, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vec, dtype=np.float64)


def make_embedder(name: str = "hashing") -> Embedder:
    if name in {"hashing", "ngram", "offline"}:
        return HashingNgramEmbedder()
    if name in {"e5", "multilingual-e5-small"}:
        return E5Embedder()
    raise ValueError(f"unknown embedder {name}")
