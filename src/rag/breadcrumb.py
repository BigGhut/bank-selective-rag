"""Префикс категории для эмбеддинга. В скоринг и ответ клиенту не входит."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from src.rag.types import Chunk


def norm_text(value: str) -> str:
    return " ".join(value.split())


def embed_passages_for(chunks: list[Chunk], source: Path, id_map: Path) -> list[str]:
    mapping = json.loads(id_map.read_text(encoding="utf-8"))
    raw_to_k = {str(raw): str(k) for k, raw in mapping.items()}
    with source.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter=";"))
    by_k = {row["chunk_id"]: row for row in rows}
    if set(by_k) != set(raw_to_k.values()):
        raise ValueError("chunk_id префиксов и карты K не совпали")
    if len(by_k) != len(rows):
        raise ValueError("в файле префиксов повторяется chunk_id")
    passages: list[str] = []
    for chunk in chunks:
        try:
            k_id = raw_to_k[chunk.id]
        except KeyError as exc:
            raise ValueError(f"нет K-id для {chunk.id}") from exc
        row = by_k[k_id]
        if norm_text(row["title"]) != norm_text(chunk.title) or norm_text(row["text"]) != norm_text(chunk.text):
            raise ValueError(f"текст чанка разошёлся: {k_id}")
        passages.append(row["embed_text"])
    return passages
