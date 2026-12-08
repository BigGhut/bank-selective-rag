"""Собрать kb_chunks_enriched.csv по таблице из 02_breadcrumb_draft.md.

Категории не выводятся заново. chunk_id, title и text берутся из справочника пилота
и не переписываются. kb_chunks_enriched_v2.csv этот скрипт не трогает.
"""

from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DRAFT = ROOT / "02_breadcrumb_draft.md"
KB = ROOT / "data/annotation/pilot_v1/annotator/kb_reference.csv"
OUT = ROOT / "kb_chunks_enriched.csv"


def categories_from_draft(path: Path) -> dict[str, tuple[str, str]]:
    found: dict[str, tuple[str, str]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("| K"):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        chunk_id, category, title = cells[0], cells[1], cells[2]
        if chunk_id in found:
            raise SystemExit(f"Повтор chunk_id в черновике: {chunk_id}")
        if not category or not title:
            raise SystemExit(f"Пустая категория или title: {chunk_id}")
        found[chunk_id] = (category, title)
    if len(found) != 40:
        raise SystemExit(f"В черновике {len(found)} чанков, ожидалось 40")
    return found


def main() -> None:
    categories = categories_from_draft(DRAFT)
    kb = list(csv.DictReader(KB.open(encoding="utf-8-sig", newline=""), delimiter=";"))
    kb_ids = {row["chunk_id"] for row in kb}
    if kb_ids != set(categories):
        raise SystemExit(f"chunk_id справочника и черновика разошлись: {kb_ids ^ set(categories)}")
    rows = []
    for item in kb:
        chunk_id = item["chunk_id"]
        category, draft_title = categories[chunk_id]
        title = item["title"]
        if title != draft_title:
            raise SystemExit(f"Title разошёлся: {chunk_id}")
        text = item["text"]
        breadcrumb = f"{category} › {title}"
        rows.append(
            {
                "chunk_id": chunk_id,
                "title": title,
                "category": category,
                "breadcrumb": breadcrumb,
                "embed_text": f"{breadcrumb}\n{text}",
                "text": text,
            }
        )
    with OUT.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["chunk_id", "title", "category", "breadcrumb", "embed_text", "text"],
            delimiter=";",
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"out={OUT} rows={len(rows)}")


if __name__ == "__main__":
    main()
