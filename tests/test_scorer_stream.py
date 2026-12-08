"""Сэмпл p_hat v0/v1/NLI не смешивает классы."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.eval.scorer_stream import SCORERS, load_scorer_pools, sample_scores

ROOT = Path(__file__).resolve().parent.parent


def test_sample_scores_stay_inside_class_pool():
    pools = load_scorer_pools(ROOT)
    rng = np.random.default_rng(0)
    correct = np.array([True, True, False, False, True])
    for name in SCORERS:
        drawn = sample_scores(correct, pools[name], rng)
        assert set(drawn[correct]).issubset(set(pools[name]["pos"]))
        assert set(drawn[~correct]).issubset(set(pools[name]["neg"]))
        assert pools[name]["pos"].size == 20
        assert pools[name]["neg"].size == 13
