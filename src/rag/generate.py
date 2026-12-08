"""Генераторы v0/v1: extractive по умолчанию; LLM — опция поверх контракта.

Контракт неизменен: generate(query, chunks) → {text, citations}.
LLM-режим: retrieve → build_prompt → LlmGenerator → текст + citations чанков.
Без весов/сети всегда доступен extractive fallback.
"""

from __future__ import annotations

from src.rag.llm import LlmConfig, LlmGenerator, build_prompt, llm_config_from_params
from src.rag.types import Chunk, GenerateResult, RetrieveResult


def generate(query: str, chunks: list[Chunk]) -> GenerateResult:
    """Контракт: generate(query, chunks) → {text, citations}. LLM втыкается сюда позже."""
    _ = query
    if not chunks:
        return GenerateResult(text="", citations=[], chunks=[])
    parts = [f"[{c.id}] {c.title}\n{c.text}" for c in chunks]
    return GenerateResult(
        text="\n\n".join(parts),
        citations=[c.id for c in chunks],
        chunks=list(chunks),
    )


def generate_extractive(retrieved: RetrieveResult) -> GenerateResult:
    return generate(retrieved.query, [h.chunk for h in retrieved.hits])


def generate_llm(
    retrieved: RetrieveResult,
    llm: LlmGenerator | None = None,
    *,
    risk: str = "unknown",
    params=None,
    max_new_tokens: int | None = None,
) -> GenerateResult:
    """LLM-генерация поверх retrieve. Пустой retrieve → пустой ответ (не галлюцинируем)."""
    chunks = [h.chunk for h in retrieved.hits]
    if not chunks:
        return GenerateResult(text="", citations=[], chunks=[])
    gen = llm or LlmGenerator(llm_config_from_params(params) if params is not None
                              else LlmConfig())
    blocks = [f"[{c.id}] {c.title}\n{c.text}" for c in chunks]
    prompt = build_prompt(retrieved.query, blocks, risk=risk)
    text = gen.generate_text(prompt, max_new_tokens=max_new_tokens).strip()
    if not text:
        # Пустой декод LLM — честный fallback на extractive, чинится citations.
        return generate(retrieved.query, chunks)
    return GenerateResult(text=text, citations=[c.id for c in chunks], chunks=list(chunks))

