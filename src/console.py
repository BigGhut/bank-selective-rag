"""Консольный UTF-8 для Windows (cp1251/cp866 не знают ₽/×/§/—).

Проблема: консоль Windows по умолчанию в cp1251, а скрипты печатают
₽, ×, §, —, что давало UnicodeEncodeError и «кракозябры» вида ��.
Данные (parquet) при этом целы — это чисто виндовое отображение.
Вызывать первой строкой в каждом entry-point скрипта.
"""

from __future__ import annotations

import sys


def ensure_utf8_stdout() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            reconfig = getattr(stream, "reconfigure", None)
            if reconfig is not None:
                reconfig(encoding="utf-8", errors="replace")
        except Exception:
            pass
