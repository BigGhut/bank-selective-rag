"""Перенос p_hat скореров v0, v1 и NLI в синтетический поток.

Скоры берутся с 20 золотых + 13 проб без garbage. Для каждого контакта
потока с исходом y скор сэмплируется с возвращением из эмпирического
пула этого скорера с тем же y. AUROC тогда зависит только от двух
условных распределений и в ожидании совпадает с AUROC на 20+13.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SCORERS = ("v0", "v1", "nli")


def load_scorer_pools(root: Path) -> dict[str, dict[str, np.ndarray]]:
    h79 = pd.read_csv(root / "reports" / "h79_per_query.csv")
    h79 = h79[h79["split"].isin(["gold", "probe"])].copy()
    nli = pd.read_csv(root / "reports" / "h793_per_query.csv")
    nli = nli[nli["split"].isin(["gold", "probe"])][["query", "p_nli"]]
    if nli["query"].duplicated().any():
        raise ValueError("h793: повторяющийся query")
    df = h79.merge(nli, on="query", how="inner")
    pooled = (df["split"] == "gold") | (
        (df["split"] == "probe") & (df["probe_group"] != "garbage")
    )
    df = df.loc[pooled].copy()
    if len(df) != 33:
        raise ValueError(f"ожидалось 20+13 строк, получено {len(df)}")
    y = df["answerable"].to_numpy(dtype=bool)
    pools = {}
    for name, col in (("v0", "p_v0"), ("v1", "p_v1"), ("nli", "p_nli")):
        scores = df[col].to_numpy(dtype=float)
        pools[name] = {"pos": scores[y], "neg": scores[~y], "y": y, "score": scores}
    return pools


def sample_scores(
    correct: np.ndarray, pool: dict[str, np.ndarray], rng: np.random.Generator
) -> np.ndarray:
    """Скор из пула своего класса. Чужой класс в выборку не попадает."""
    y = np.asarray(correct, dtype=bool)
    out = np.empty(y.shape[0], dtype=float)
    n_pos = int(y.sum())
    n_neg = int((~y).sum())
    if n_pos:
        out[y] = rng.choice(pool["pos"], size=n_pos, replace=True)
    if n_neg:
        out[~y] = rng.choice(pool["neg"], size=n_neg, replace=True)
    return out
