"""p_hat retrieve: v0 (fused+gap), v1 (fused+gap+agree+Jaccard), v2 (правило AUROC)."""

from __future__ import annotations

from typing import Mapping

import numpy as np

DEFAULT_V1: dict[str, float] = {
    "w_fused": 0.40,
    "w_gap": 0.25,
    "w_agree": 0.20,
    "w_overlap": 0.15,
    "floor": 0.02,
    "ceil": 0.98,
}


def _ranked_fused(fused_scores: list[float] | np.ndarray) -> np.ndarray:
    s = np.asarray(fused_scores, dtype=np.float64)
    if s.size == 0:
        return s
    return np.sort(s)[::-1]


def _gap01(fused_scores: list[float] | np.ndarray) -> float:
    s = _ranked_fused(fused_scores)
    if s.size == 0:
        return 0.0
    gap = float(s[0] - s[1]) if s.size > 1 else float(s[0])
    return float(np.clip(gap * 2.0, 0.0, 1.0))


def jaccard_overlap(query_tokens: list[str], doc_tokens: list[str]) -> float:
    a, b = set(query_tokens), set(doc_tokens)
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def coverage_overlap(query_tokens: list[str], doc_tokens: list[str]) -> float:
    """|q ∩ d| / |q|; живая шкала, если запрос непустой."""
    a, b = set(query_tokens), set(doc_tokens)
    if not a:
        return 0.0
    return len(a & b) / len(a)


CONTENT_STOP = frozenset(
    {
        "я",
        "у",
        "меня",
        "мне",
        "мой",
        "моя",
        "мою",
        "мое",
        "моё",
        "мои",
        "по",
        "за",
        "как",
        "какой",
        "какая",
        "какие",
        "какую",
        "какое",
        "где",
        "что",
        "для",
        "в",
        "и",
        "не",
        "на",
        "от",
        "до",
        "к",
        "с",
        "без",
        "если",
        "уже",
        "или",
        "но",
        "а",
        "о",
        "об",
        "при",
        "про",
        "это",
        "то",
        "же",
        "бы",
        "ли",
        "ни",
        "да",
        "нет",
        "почему",
        "которой",
        "которого",
        "которые",
        "который",
        "ещё",
        "еще",
        "только",
        "там",
        "тут",
        "из",
        "со",
    }
)


def content_tokens(
    tokens: list[str],
    extra_stop: set[str] | None = None,
    *,
    lemmatize: bool = False,
) -> set[str]:
    stop = _lemma_stop() if lemmatize else CONTENT_STOP
    stop = stop | (extra_stop or set())
    return {t for t in tokens if t not in stop}


def _lemma_stop() -> frozenset[str]:
    from src.rag.lemma import lemmatize_token

    return frozenset(lemmatize_token(w) for w in CONTENT_STOP)


def leftover_uncovered(
    query_content: set[str],
    doc_content: set[str],
    *,
    leftover_many: int = 4,
    leftover_with_short: int = 3,
    short_len: int = 2,
) -> bool:
    """True, если в запросе есть факты вне top-чанка (год, акроним, длинный хвост)."""
    left = query_content - doc_content
    if any(any(ch.isdigit() for ch in t) for t in left):
        return True
    if len(left) >= int(leftover_many):
        return True
    if len(left) >= int(leftover_with_short) and any(len(t) <= int(short_len) for t in left):
        return True
    return False


def content_residual(query_content: set[str], doc_content: set[str]) -> float:
    if not query_content:
        return 1.0
    return 1.0 - len(query_content & doc_content) / len(query_content)


def score_from_features(
    fused_top: float,
    fused_gap: float,
    agree: float,
    overlap: float,
    weights: Mapping[str, float] | None = None,
) -> float:
    w = _weights(weights)
    raw = (
        w["w_fused"] * float(fused_top)
        + w["w_gap"] * float(fused_gap)
        + w["w_agree"] * float(agree)
        + w["w_overlap"] * float(overlap)
    )
    return float(np.clip(raw, w["floor"], w["ceil"]))


def retrieval_p_hat_v0(
    fused_scores: list[float], floor: float = 0.02, ceil: float = 0.98
) -> float:
    if not fused_scores:
        return float(floor)
    s = _ranked_fused(fused_scores)
    top = float(s[0])
    raw = 0.65 * top + 0.35 * _gap01(s)
    return float(np.clip(raw, floor, ceil))


def _weights(weights: Mapping[str, float] | None) -> dict[str, float]:
    out = dict(DEFAULT_V1)
    if weights:
        for k in DEFAULT_V1:
            if k in weights:
                out[k] = float(weights[k])
    return out


def retrieval_p_hat(
    fused_scores: list[float],
    *,
    agree: float = 0.0,
    overlap: float = 0.0,
    weights: Mapping[str, float] | None = None,
) -> float:
    w = _weights(weights)
    floor, ceil = w["floor"], w["ceil"]
    if not fused_scores:
        return float(floor)
    s = _ranked_fused(fused_scores)
    raw = (
        w["w_fused"] * float(s[0])
        + w["w_gap"] * _gap01(s)
        + w["w_agree"] * float(agree)
        + w["w_overlap"] * float(overlap)
    )
    return float(np.clip(raw, floor, ceil))


V2_FEATURES: tuple[str, ...] = ("coverage", "fused_gap", "fused_top", "agree")


def v2_weights_from_feature_auroc(
    feature_auroc: Mapping[str, float],
    *,
    floor: float = 0.02,
    ceil: float = 0.98,
) -> dict[str, object]:
    """Правило H7.9, зафиксированное до прогона. Не подгонять по гейту.

    w_i ∝ max(AUROC_i − 0.5, 0) на пуле 20+13, затем L1.
    agree входит только при AUROC > 0.70, иначе вес 0.
    """
    aurocs = {name: float(feature_auroc[name]) for name in V2_FEATURES}
    raw = {
        "coverage": max(aurocs["coverage"] - 0.5, 0.0),
        "fused_gap": max(aurocs["fused_gap"] - 0.5, 0.0),
        "fused_top": max(aurocs["fused_top"] - 0.5, 0.0),
    }
    agree_included = aurocs["agree"] > 0.70
    raw["agree"] = max(aurocs["agree"] - 0.5, 0.0) if agree_included else 0.0
    total = float(sum(raw.values()))
    if total <= 0.0:
        norm = {name: 0.0 for name in raw}
    else:
        norm = {name: float(raw[name]) / total for name in raw}
    return {
        "feature_auroc": aurocs,
        "raw_max_auroc_minus_half": raw,
        "agree_included": agree_included,
        "weights": {
            "w_coverage": norm["coverage"],
            "w_gap": norm["fused_gap"],
            "w_fused": norm["fused_top"],
            "w_agree": norm["agree"],
            "floor": float(floor),
            "ceil": float(ceil),
        },
    }


def retrieval_p_hat_v2(
    *,
    coverage: float,
    fused_gap: float,
    fused_top: float,
    agree: float = 0.0,
    weights: Mapping[str, float] | None = None,
) -> float:
    """Линейный v2. Веса — из правила, не из рукописной точки на симплексе."""
    if not weights or "w_coverage" not in weights:
        raise ValueError("retrieval_p_hat_v2 требует замороженные веса (w_coverage)")
    floor = float(weights.get("floor", 0.02))
    ceil = float(weights.get("ceil", 0.98))
    raw = (
        float(weights["w_coverage"]) * float(coverage)
        + float(weights["w_gap"]) * float(fused_gap)
        + float(weights["w_fused"]) * float(fused_top)
        + float(weights.get("w_agree", 0.0)) * float(agree)
    )
    return float(np.clip(raw, floor, ceil))


def shift_p_hat(p_hat: float, delta: float, *, floor: float = 0.02, ceil: float = 0.98) -> float:
    """Монотонный сдвиг шкалы для гейта (e). Один δ на весь набор."""
    return float(np.clip(float(p_hat) + float(delta), floor, ceil))


V3_FEATURES: tuple[str, ...] = ("coverage", "fused_gap", "fused_top", "ce_top", "ce_margin")


def v3_weights_from_feature_auroc(
    feature_auroc: Mapping[str, float],
    *,
    floor: float = 0.02,
    ceil: float = 0.98,
) -> dict[str, object]:
    aurocs = {name: float(feature_auroc[name]) for name in V3_FEATURES}
    raw = {name: max(aurocs[name] - 0.5, 0.0) for name in V3_FEATURES}
    total = float(sum(raw.values()))
    norm = {name: raw[name] / total if total > 0.0 else 0.0 for name in V3_FEATURES}
    return {
        "feature_auroc": aurocs,
        "raw_max_auroc_minus_half": raw,
        "weights": {
            "w_coverage": norm["coverage"],
            "w_gap": norm["fused_gap"],
            "w_fused": norm["fused_top"],
            "w_ce_top": norm["ce_top"],
            "w_ce_margin": norm["ce_margin"],
            "floor": float(floor),
            "ceil": float(ceil),
        },
    }


def retrieval_p_hat_v3(
    *,
    coverage: float,
    fused_gap: float,
    fused_top: float,
    ce_top: float,
    ce_margin: float,
    weights: Mapping[str, float] | None = None,
) -> float:
    if not weights or "w_ce_top" not in weights:
        raise ValueError("retrieval_p_hat_v3 требует замороженные веса H8.2")
    values = {
        "w_coverage": coverage,
        "w_gap": fused_gap,
        "w_fused": fused_top,
        "w_ce_top": ce_top,
        "w_ce_margin": ce_margin,
    }
    raw = sum(float(weights[name]) * float(value) for name, value in values.items())
    return float(np.clip(raw, float(weights.get("floor", 0.02)), float(weights.get("ceil", 0.98))))
