"""nDCG и context precision по неполной разметке слоя B.

Чанк без метки выпадает из списка, а не получает ноль. Ноль означал бы «нерелевантен».
"""

from __future__ import annotations

import math


def dcg(grades: list[int]) -> float:
    total = 0.0
    for rank, grade in enumerate(grades, start=1):
        total += (2 ** int(grade) - 1) / math.log2(rank + 1)
    return total


def condensed_ndcg(retrieved: tuple[str, ...], judgments: dict[str, int], k: int = 10) -> float | None:
    judged = [judgments[chunk_id] for chunk_id in retrieved[:k] if chunk_id in judgments]
    ideal = sorted(judgments.values(), reverse=True)[:k]
    ideal_dcg = dcg(ideal)
    if ideal_dcg == 0.0:
        return None
    return dcg(judged) / ideal_dcg


def context_precision(retrieved: tuple[str, ...], judgments: dict[str, int], k: int = 5) -> float | None:
    grades = [judgments[chunk_id] for chunk_id in retrieved[:k] if chunk_id in judgments]
    if not grades:
        return None
    relevant = [grade >= 1 for grade in grades]
    hits = 0
    weighted = 0.0
    for rank, flag in enumerate(relevant, start=1):
        if not flag:
            continue
        hits += 1
        weighted += hits / rank
    if hits == 0:
        return 0.0
    return weighted / hits
