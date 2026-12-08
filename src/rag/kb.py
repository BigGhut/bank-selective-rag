"""Загрузка синтетического банковского FAQ."""

from __future__ import annotations

from pathlib import Path

import yaml

from src.rag.types import Chunk

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_KB = ROOT / "data" / "kb" / "bank_faq.yaml"


def load_chunks(path: Path | None = None) -> list[Chunk]:
    p = Path(path) if path is not None else DEFAULT_KB
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    cards = raw["cards"] if isinstance(raw, dict) else raw
    out: list[Chunk] = []
    for row in cards:
        risk = str(row["risk"])
        if risk not in {"A", "B", "C", "D"}:
            raise ValueError(f"bad risk {risk} in {row.get('id')}")
        out.append(
            Chunk(
                id=str(row["id"]),
                risk=risk,
                title=str(row["title"]),
                text=str(row["text"]).strip(),
            )
        )
    ids = [c.id for c in out]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate FAQ ids")
    return out


def _norm_eval_row(row: dict, *, default_answerable: bool) -> dict:
    gold = list(row.get("gold_ids") or [])
    ans = row.get("answerable")
    if ans is None:
        ans = default_answerable
    return {
        "query": str(row["query"]),
        "gold_ids": [str(x) for x in gold],
        "answerable": bool(ans),
    }


def load_eval(path: Path | None = None) -> list[dict]:
    p = Path(path) if path is not None else ROOT / "data" / "kb" / "eval_questions.yaml"
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    items = raw["questions"] if isinstance(raw, dict) else raw
    return [_norm_eval_row(q, default_answerable=True) for q in items]


def load_probes(path: Path | None = None) -> list[dict]:
    p = Path(path) if path is not None else ROOT / "data" / "kb" / "eval_probes.yaml"
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    items = raw["probes"] if isinstance(raw, dict) else raw
    out = [_norm_eval_row(q, default_answerable=False) for q in items]
    for q in out:
        if q["gold_ids"]:
            raise ValueError(f"probe must have empty gold_ids: {q['query']!r}")
        if q["answerable"]:
            raise ValueError(f"probe must be unanswerable: {q['query']!r}")
    return out


def load_nearmiss(path: Path | None = None) -> list[dict]:
    p = Path(path) if path is not None else ROOT / "data" / "kb" / "eval_nearmiss.yaml"
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    pairs = raw["pairs"] if isinstance(raw, dict) else raw
    out: list[dict] = []
    for pair in pairs:
        pid = str(pair["id"])
        for key, default_ans in (("answerable", True), ("unanswerable", False)):
            row = pair[key]
            item = _norm_eval_row(row, default_answerable=default_ans)
            item["pair_id"] = pid
            item["role"] = key
            out.append(item)
    return out
