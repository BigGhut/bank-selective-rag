"""Модальный сдвиг: калибровка уверенности на реальных QA-датасетах (§7.6.6, §8.3).

Идея: p_hat синтетики откалиброван на SQuAD-стимуле (англ. QA, clean),
а целевой домен — русские банковские обращения. Здесь измеряем компоненты
сдвига БЕЗ обучения: строим прокси p_hat из наблюдаемых признаков текста
и смотрим ECE / overconfidence / abstention-gap на трёх реальных срезах:
SberQuAD (русский), SQuAD v2 answerable (англ. clean), SQuAD v2 unanswerable
(англ. adversarial — якорь отказа), FinanceBench (финансовый жаргон).

Прокси p_hat: rule-based score из длины вопроса/контекста и lexical overlap
вопроса с контекстом. Это НЕ модель уверенности продакшена, а детерминированный
измерительный щуп: одинаковая линейка ко всем трём корпусам, поэтому РАЗНОСТЬ
метрик между корпусами — это и есть модальный сдвиг.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

TOKEN_RE = re.compile(r"[а-яёa-z0-9]+", re.IGNORECASE)


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(str(text).lower())


@dataclass(frozen=True)
class ShiftSpec:
    name: str
    path: str
    max_rows: int
    unanswerable_only: bool = False
    answerable_only: bool = False


SPECS: tuple[ShiftSpec, ...] = (
    ShiftSpec("sberquad_ru", "sberquad/train.parquet", 3000),
    ShiftSpec("squad2_en_answerable", "squad_v2/validation.parquet", 3000, answerable_only=True),
    ShiftSpec("squad2_en_unanswerable", "squad_v2/validation.parquet", 3000, unanswerable_only=True),
    ShiftSpec("financebench_en", "financebench/financebench_sample.parquet", 150),
)


def _has_text(ans: object) -> bool:
    """Есть ли ответ (для SQuAD-стиля answers={'text': [...]})."""
    if not isinstance(ans, dict):
        return False
    text = ans.get("text")
    if text is None:
        return False
    try:
        return len(text) > 0
    except TypeError:
        return bool(text)


def proxy_p_hat(question: str, context: str) -> float:
    """Детерминированный щуп уверенности из наблюдаемого текста.

    Компоненты: lexical overlap (доля токенов вопроса, найденных в контексте),
    штраф за длинный вопрос, бонус за короткий контекст. Всё в [0.02, 0.98].
    """
    q = tokenize(question)
    c = set(tokenize(context))
    if not q:
        return 0.02
    overlap = sum(1 for t in q if t in c) / len(q)
    length_pen = min(len(q) / 40.0, 0.6)
    ctx_bonus = 0.1 if len(c) < 200 else 0.0
    return float(np.clip(0.15 + 0.7 * overlap - 0.3 * length_pen + ctx_bonus, 0.02, 0.98))


def build_slice(data_dir: Path, spec: ShiftSpec) -> pd.DataFrame:
    if spec.name.startswith("financebench"):
        df = pd.read_parquet(data_dir / spec.path)
        rows = pd.DataFrame(
            {
                "question": df["question"].astype(str),
                "context": df["evidence"].astype(str),
                "answerable": True,
            }
        )
    else:
        df = pd.read_parquet(data_dir / spec.path)
        answerable = df["answers"].apply(_has_text)
        rows = pd.DataFrame(
            {
                "question": df["question"].astype(str),
                "context": df["context"].astype(str),
                "answerable": answerable,
            }
        )
        if spec.unanswerable_only:
            rows = rows[~rows["answerable"]]
        elif spec.answerable_only:
            rows = rows[rows["answerable"]]
    rows = rows.head(spec.max_rows).reset_index(drop=True)
    rows["p_hat"] = [
        proxy_p_hat(q, c) for q, c in zip(rows["question"], rows["context"])
    ]
    return rows


def ece_vs_answerable(p_hat: np.ndarray, answerable: np.ndarray, n_bins: int = 10) -> float:
    """ECE, где 'correct' = answerable (есть ответ в корпусе)."""
    from src.metrics import ece

    return ece(np.asarray(p_hat, dtype=float), np.asarray(answerable, dtype=bool), n_bins=n_bins)


def summarize_slice(rows: pd.DataFrame) -> dict:
    p = rows["p_hat"].to_numpy(dtype=float)
    a = rows["answerable"].to_numpy(dtype=bool)
    return {
        "n": int(len(rows)),
        "mean_p_hat": round(float(p.mean()), 4),
        "answerable_rate": round(float(a.mean()), 4),
        "overconfidence": round(float(p.mean() - a.mean()), 4),
        "ece": round(ece_vs_answerable(p, a), 4),
        "mean_qlen": round(float(rows["question"].str.len().mean()), 1),
        "mean_ctxlen": round(float(rows["context"].str.len().mean()), 1),
    }
