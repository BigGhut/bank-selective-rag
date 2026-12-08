"""Контракты RAG v0. Смена генератора не меняет retrieve/selector."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Chunk:
    id: str
    risk: str
    title: str
    text: str


@dataclass(frozen=True)
class RetrieveHit:
    chunk: Chunk
    bm25: float
    dense: float
    fused: float


@dataclass
class RetrieveResult:
    query: str
    hits: list[RetrieveHit]
    p_hat: float
    features: dict[str, float] = field(default_factory=dict)


@dataclass
class GenerateResult:
    text: str
    citations: list[str] = field(default_factory=list)
    chunks: list[Chunk] = field(default_factory=list)
