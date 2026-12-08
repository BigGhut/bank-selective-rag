"""Леммы pymorphy3 только для кириллицы. Сырой путь их не импортирует."""

from __future__ import annotations

import re
from functools import lru_cache

_CYR = re.compile(r"[а-яё]")
_MORPH = None


def _morph():
    global _MORPH
    if _MORPH is None:
        from pymorphy3 import MorphAnalyzer

        _MORPH = MorphAnalyzer()
    return _MORPH


@lru_cache(maxsize=100_000)
def lemmatize_token(token: str) -> str:
    if not token or _CYR.search(token) is None:
        return token
    parsed = _morph().parse(token)
    if not parsed:
        return token
    lemma = parsed[0].normal_form
    return lemma if lemma else token


def lemmatize_tokens(tokens: list[str]) -> list[str]:
    return [lemmatize_token(t) for t in tokens]


@lru_cache(maxsize=100_000)
def tag_grammemes(token: str) -> frozenset[str]:
    if not token or _CYR.search(token) is None:
        return frozenset()
    parsed = _morph().parse(token)
    if not parsed:
        return frozenset()
    return frozenset(parsed[0].tag.grammemes)
