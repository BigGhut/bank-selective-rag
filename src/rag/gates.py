"""Селекторные гейты агента: refuse / clarify / риск unknown при слабом retrieve.

Чоу (политика 2) не меняется. Стоимости и пороги гейтов — в yaml."""

from __future__ import annotations

import re
from typing import Any, Mapping

DEFAULT_THIRD_PARTY = (
    r"жен[аыуе]",
    r"муж[ауе]?",
    r"сосед[а-яё]*",
    r"сын[ауе]?",
    r"доч[ьеи]",
    r"дочер",
    r"мат[ьеи]",
    r"отец|отц[ауе]",
    r"мам[аеуы]",
    r"пап[аеуы]",
    r"брат[ауе]?",
    r"сестр",
    r"друг[аиеу]",
    r"коллег",
    r"чуж(ой|ая|ого|ему)",
    r"треть(его|им|ему)",
)

REFUSE_EMPTY = (
    "Не могу разобрать запрос. Сформулируйте вопрос своими словами "
    "или дождитесь оператора."
)
REFUSE_THIRD_PARTY = (
    "Не могу ответить по данным третьего лица. Операции по чужому счёту "
    "или карте недоступны в чате. Обратитесь в отделение с паспортом "
    "или дождитесь оператора."
)
CLARIFY_TEXT = (
    "Уточните, пожалуйста, что именно нужно: остаток, выписка, статус карты, "
    "перевод или другой продукт — и по своему счёту или карте."
)


def _gate_cfg(params: Mapping[str, Any]) -> dict[str, Any]:
    rag = params.get("rag") if isinstance(params, Mapping) else None
    gates = (rag or {}).get("gates") if isinstance(rag, Mapping) else None
    return dict(gates or {})


def third_party_hit(query: str, patterns: list[str] | tuple[str, ...] | None = None) -> bool:
    pats = list(patterns) if patterns else list(DEFAULT_THIRD_PARTY)
    q = query.lower()
    for p in pats:
        wrapped = rf"(?<![а-яёa-z0-9])(?:{p})(?![а-яёa-z0-9])"
        if re.search(wrapped, q, flags=re.IGNORECASE):
            return True
    return False


def select_gate(
    query: str,
    features: Mapping[str, float] | None,
    params: Mapping[str, Any],
) -> tuple[str | None, str]:
    """Вернуть (action, reason) до Чоу, либо (None, '') если гейт не сработал."""
    cfg = _gate_cfg(params)
    feat = dict(features or {})
    n_tok = int(feat.get("n_query_tokens", 0))
    if not query.strip() or n_tok <= 0:
        return "refuse", "empty"
    pats = cfg.get("third_party_patterns")
    if third_party_hit(query, pats if pats else None):
        return "refuse", "third_party"
    max_tok = int(cfg.get("clarify_max_tokens", 2))
    if n_tok <= max_tok:
        return "clarify", "short_query"
    return None, ""


def top1_risk_from_features(features: Mapping[str, float] | None, fallback: str = "unknown") -> str:
    feat = dict(features or {})
    code = int(round(float(feat.get("top_risk_code", 4.0))))
    return {0: "A", 1: "B", 2: "C", 3: "D", 4: "unknown"}.get(code, fallback)


def uncovered_residual(features: Mapping[str, float] | None, params: Mapping[str, Any]) -> bool:
    """Слой B: в запросе есть факты вне top-чанка. Флаг считает retrieve."""
    cfg = _gate_cfg(params).get("residual") or {}
    if cfg.get("enable", True) is False:
        return False
    feat = dict(features or {})
    return float(feat.get("uncovered", 0.0)) >= 1.0


def weak_retrieve(features: Mapping[str, float] | None, params: Mapping[str, Any]) -> bool:
    cfg = _gate_cfg(params)
    feat = dict(features or {})
    cov_min = float(cfg.get("coverage_min_for_top1_risk", 0.20))
    if float(feat.get("bm25_degenerate", 0.0)) >= 1.0:
        return True
    if float(feat.get("n_query_tokens", 0.0)) <= 0:
        return True
    if float(feat.get("coverage", 0.0)) < cov_min:
        return True
    return False


def canned_text(reason: str, params: Mapping[str, Any]) -> str:
    cfg = _gate_cfg(params)
    if reason == "third_party":
        return str(cfg.get("refuse_third_party_text") or REFUSE_THIRD_PARTY)
    if reason == "empty":
        return str(cfg.get("refuse_empty_text") or REFUSE_EMPTY)
    if reason in {"short_query", "generic_short"}:
        return str(cfg.get("clarify_text") or CLARIFY_TEXT)
    return str(cfg.get("refuse_empty_text") or REFUSE_EMPTY)
