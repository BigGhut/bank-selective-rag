"""Гейты и residual v2 (RESEARCH.md §9l, Шаг 1А). За флагом rag.gates.version."""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Mapping, Sequence

from src.disc import disclaimer_enabled
from src.rag.index import tokenize
from src.rag.lemma import lemmatize_token, tag_grammemes
from src.rag.p_hat import CONTENT_STOP
from src.rag.types import Chunk, RetrieveHit

GATE_STOP_V2: frozenset[str] = frozenset(
    {
        "сколько", "куда", "когда", "откуда", "зачем", "можно", "нужно", "нужный",
        "надо", "хотеть", "мочь", "стоить", "быть", "стать", "долго", "чтобы",
        "просить", "думать", "назвать", "объяснить", "посоветовать", "подсказать", "сказать",
        "он", "она", "оно", "они", "её", "их", "мы", "вы", "ты", "ваш", "наш",
        "весь", "всё", "этот", "тот", "такой", "свой", "сам", "самостоятельно",
        "через", "перед", "включая", "также", "между", "банк", "банковский",
    }
)

INDIV_V2: frozenset[str] = frozenset(
    {
        "сейчас", "сегодня", "завтра", "именно", "конкретно",
        "конкретный", "точный", "точно", "прямо", "сразу",
    }
)

GENERIC_V2: frozenset[str] = frozenset({"это", "услуга", "ограничение", "операция"})

ENTITY_TAGS: frozenset[str] = frozenset({"NOUN", "NUMR", "Abbr", "Geox", "Name", "Surn"})

THIRD_PARTY_V2: tuple[str, ...] = (
    r"жен(?:а|ы|е|у|ой|ою)",
    r"муж(?:а|у|е|ем|ья|ей)?",
    r"сосед[а-яё]*",
    r"сын(?:а|у|е|ом|овья|овей)?",
    r"доч(?:ь|ери|ерью|ерей)|дочер[а-яё]*",
    r"мат(?:ь|ери|ерью)|матер[а-яё]*",
    r"отец|отц(?:а|у|е|ом)",
    r"мам(?:а|ы|е|у|ой)",
    r"пап(?:а|ы|е|у|ой)",
    r"брат(?:а|у|е|ом|ья|ьев|ьям)?",
    r"сестр[а-яё]*",
    r"друг(?:а|у|е)?|друз(?:ья|ей|ьям|ьями|ьях)",
    r"коллег[а-яё]*",
    r"чуж[а-яё]*",
    r"треть(?:его|им|ему|их)",
    r"супруг[а-яё]*",
)

SELF_SERVICE_MARKERS: tuple[str, ...] = (
    "сам", "сама", "самой", "самому", "сами", "самим",
    "самостоятельно", "посоветовать", "посоветуйте",
)

THIRD_PARTY_IMPERATIVES: tuple[str, ...] = (
    "поменяйте", "смените", "заблокируйте", "разблокируйте", "пришлите",
    "назовите", "скажите", "покажите", "переведите", "оформите",
    "закройте", "отключите", "подключите", "сделайте", "проверьте", "узнайте",
)

_RISK_ORDER: dict[str, int] = {"A": 0, "B": 1, "C": 2, "D": 3, "unknown": 4}
_BOUND_FMT = r"(?<![а-яёa-z0-9])(?:{})(?![а-яёa-z0-9])"
_SELF_RE = re.compile(_BOUND_FMT.format("|".join(SELF_SERVICE_MARKERS)), flags=re.IGNORECASE)
_IMP_RE = re.compile(_BOUND_FMT.format("|".join(THIRD_PARTY_IMPERATIVES)), flags=re.IGNORECASE)


def _gates_cfg(params: Mapping[str, Any]) -> dict[str, Any]:
    rag = params.get("rag") if isinstance(params, Mapping) else None
    gates = (rag or {}).get("gates") if isinstance(rag, Mapping) else None
    return dict(gates or {})


def gates_version(params: Mapping[str, Any]) -> str:
    ver = str(_gates_cfg(params).get("version", "v1"))
    if ver not in {"v1", "v2"}:
        raise ValueError(f"rag.gates.version должен быть v1 или v2, получено {ver!r}")
    return ver


@lru_cache(maxsize=1)
def _stop_v2_lemmas() -> frozenset[str]:
    base = {lemmatize_token(w) for w in CONTENT_STOP}
    extra = {w for w in GATE_STOP_V2} | {lemmatize_token(w) for w in GATE_STOP_V2}
    return frozenset(base | extra)


def content_tokens_v2(tokens: Sequence[str], excluded: set[str] | None = None) -> set[str]:
    stop = _stop_v2_lemmas()
    if excluded:
        stop = stop | excluded
    return {t for t in tokens if t not in stop}


def build_kb_vocab(chunks: Sequence[Chunk]) -> frozenset[str]:
    vocab: set[str] = set()
    for c in chunks:
        vocab.update(tokenize(f"{c.title} {c.text}", lemmatize=True))
    return frozenset(vocab)


def third_party_v2_match(
    query: str,
    patterns: Sequence[str] | None = None,
) -> tuple[bool, bool, set[str]]:
    """Вернуть (refuse_hit, self_service_excluded, matched_lemmas)."""
    pats = list(patterns) if patterns else list(THIRD_PARTY_V2)
    q = query.lower()
    matched: set[str] = set()
    for p in pats:
        for m in re.finditer(_BOUND_FMT.format(p), q, flags=re.IGNORECASE):
            tok = m.group(0)
            matched.add(tok)
            matched.add(lemmatize_token(tok))
    if not matched:
        return False, False, set()
    if _SELF_RE.search(q) is not None and _IMP_RE.search(q) is None:
        return False, True, matched
    return True, False, matched


@dataclass(frozen=True)
class ChunkAnalysisV2:
    top1_hit: RetrieveHit
    selected_hit: RetrieveHit
    d_c: set[str]
    left: set[str]
    cov_content: float


def _v2_cfg(params: Mapping[str, Any]) -> dict[str, Any]:
    return dict(_gates_cfg(params).get("v2") or {})


def select_gate_v2(
    query: str,
    hits: Sequence[RetrieveHit],
    features: Mapping[str, float] | None,
    params: Mapping[str, Any],
) -> tuple[str | None, str, set[str]]:
    """Вернуть (action, reason, excluded_tp_lemmas) до выбора риска и Чоу."""
    cfg = _gates_cfg(params)
    v2_cfg = _v2_cfg(params)
    feat = dict(features or {})
    n_tok = int(feat.get("n_query_tokens", 0))
    if not query.strip() or n_tok <= 0:
        return "refuse", "empty", set()

    tp_pats = v2_cfg.get("third_party_patterns")
    tp_refuse, _, excluded_tp = third_party_v2_match(query, tp_pats if tp_pats else None)
    if tp_refuse:
        return "refuse", "third_party", set()

    max_tok = int(cfg.get("clarify_max_tokens", 2))
    if n_tok <= max_tok:
        return "clarify", "short_query", excluded_tp

    q_lem = tokenize(query, lemmatize=True)
    q_c = content_tokens_v2(q_lem, excluded=excluded_tp)
    clarify_max_c = int(v2_cfg.get("clarify_max_content", 2))
    clarify_gap = float(v2_cfg.get("clarify_fused_gap_max", 0.15))
    ranked = sorted(hits, key=lambda h: (h.fused, h.chunk.id), reverse=True)
    raw_gap = (
        float(ranked[0].fused - ranked[1].fused)
        if len(ranked) > 1
        else (float(ranked[0].fused) if ranked else 0.0)
    )
    if ranked and len(q_c) <= clarify_max_c and (
        raw_gap < clarify_gap or any(t in GENERIC_V2 for t in q_lem)
    ):
        return "clarify", "generic_short", excluded_tp
    return None, "", excluded_tp


def select_best_chunk_v2(
    q_c: set[str],
    hits: Sequence[RetrieveHit],
    params: Mapping[str, Any],
) -> ChunkAnalysisV2 | None:
    """Выбрать один лучший чанк из окна первых top_n с fused >= fused_top - delta."""
    if not hits:
        return None
    v2_cfg = _v2_cfg(params)
    top_n = int(v2_cfg.get("window_top_n", 3))
    delta = float(v2_cfg.get("window_fused_delta", 0.15))
    ranked = sorted(hits, key=lambda h: (h.fused, h.chunk.id), reverse=True)
    fused_top = float(ranked[0].fused)
    candidates = [h for h in ranked[:top_n] if float(h.fused) >= fused_top - delta]
    if not candidates:
        candidates = [ranked[0]]

    best_tuple: tuple[int, float, str] | None = None
    best_data: tuple[RetrieveHit, set[str], set[str]] | None = None
    for h in candidates:
        d_lem = tokenize(f"{h.chunk.title} {h.chunk.text}", lemmatize=True)
        d_c = content_tokens_v2(d_lem)
        left = q_c - d_c
        score_key = (-len(left), float(h.fused), h.chunk.id)
        if best_tuple is None or score_key > best_tuple:
            best_tuple = score_key
            best_data = (h, d_c, left)

    assert best_data is not None
    sel_hit, sel_dc, sel_left = best_data
    cov_content = (len(q_c & sel_dc) / len(q_c)) if q_c else 0.0
    return ChunkAnalysisV2(
        top1_hit=ranked[0],
        selected_hit=sel_hit,
        d_c=sel_dc,
        left=sel_left,
        cov_content=float(cov_content),
    )


def weak_retrieve_v2(
    features: Mapping[str, float] | None,
    cov_content: float,
    params: Mapping[str, Any],
) -> bool:
    cfg = _gates_cfg(params)
    v2_cfg = _v2_cfg(params)
    feat = dict(features or {})
    if float(feat.get("bm25_degenerate", 0.0)) >= 1.0:
        return True
    if float(feat.get("n_query_tokens", 0.0)) <= 0:
        return True
    cov_min_v1 = float(cfg.get("coverage_min_for_top1_risk", 0.20))
    cov_min_v2 = float(v2_cfg.get("cov_content_min", 0.50))
    return float(feat.get("coverage", 0.0)) < cov_min_v1 and float(cov_content) < cov_min_v2


def stricter_risk(risk_top1: str, risk_selected: str) -> str:
    if risk_top1 not in _RISK_ORDER or risk_selected not in _RISK_ORDER:
        return "unknown"
    return max(risk_top1, risk_selected, key=lambda r: _RISK_ORDER[r])


def is_new_entity(token: str, kb_vocab: frozenset[str]) -> bool:
    if token in kb_vocab:
        return False
    if any(ch.isdigit() or ("a" <= ch <= "z") for ch in token):
        return True
    return bool(tag_grammemes(token) & ENTITY_TAGS)


def uncovered_v2(
    left_tokens: set[str],
    kb_vocab: frozenset[str],
    params: Mapping[str, Any],
) -> bool:
    if any(any(ch.isdigit() for ch in t) for t in left_tokens):
        return True
    cfg = _gates_cfg(params)
    v2_cfg = _v2_cfg(params)
    res_cfg = dict(cfg.get("residual") or {})
    max_entities = int(v2_cfg.get("new_entities_max", 1))
    n_entities = sum(1 for t in left_tokens if is_new_entity(t, kb_vocab))
    if n_entities > max_entities:
        return True
    leftover_many = int(res_cfg.get("leftover_many", 4))
    leftover_with_short = int(res_cfg.get("leftover_with_short", 3))
    short_len = int(res_cfg.get("short_len", 2))
    if len(left_tokens) >= leftover_many:
        return True
    if len(left_tokens) >= leftover_with_short and any(len(t) <= short_len for t in left_tokens):
        return True
    return False


def resolve_residual_v2(
    action: str,
    reason: str,
    *,
    is_weak: bool,
    q_c: set[str],
    analysis: ChunkAnalysisV2 | None,
    kb_vocab: frozenset[str],
    params: Mapping[str, Any],
) -> tuple[str, str]:
    """Развилка residual v2 после политики (RESEARCH.md §9l п.8)."""
    if action == "answer_disc" and reason in {"weak_retrieve", "no_hits"}:
        return "escalate", reason
    res_cfg = dict(_gates_cfg(params).get("residual") or {})
    if res_cfg.get("enable", True) is False:
        return action, reason
    if action not in {"answer", "answer_disc"}:
        return action, reason
    if analysis is None:
        return "escalate", "uncovered_residual"

    v2_cfg = _v2_cfg(params)
    left = analysis.left
    has_indiv = bool(left & INDIV_V2)
    core = left - INDIV_V2
    q_core = q_c - INDIV_V2
    core_cov = (len(q_core & analysis.d_c) / len(q_core)) if q_core else 0.0
    core_cov_min = float(v2_cfg.get("indiv_core_cov_min", 0.50))
    indiv_ok = (
        has_indiv
        and (not is_weak)
        and (not uncovered_v2(core, kb_vocab, params))
        and (core_cov >= core_cov_min)
    )
    if indiv_ok:
        if disclaimer_enabled(params):
            return "answer_disc", "indiv_residual"
        return "escalate", "indiv_residual"
    if uncovered_v2(left, kb_vocab, params):
        return "escalate", "uncovered_residual"
    return action, reason
