"""DeLong и стратифицированный бутстрап согласуются на синтетике."""

from __future__ import annotations

import numpy as np
import pytest

from src.eval.auroc_ci import (
    _placements,
    auroc_rank,
    bootstrap_auroc,
    ci_params,
    delong_auroc,
    delong_auroc_diff,
    placements_naive,
)
from src.metrics import auroc


def _synthetic(seed: int, n_pos: int = 400, n_neg: int = 400):
    rng = np.random.default_rng(seed)
    pos = rng.normal(1.0, 1.0, n_pos)
    neg = rng.normal(0.0, 1.0, n_neg)
    y = np.array([True] * n_pos + [False] * n_neg)
    scores = np.concatenate([pos, neg])
    return y, scores


def test_delong_point_matches_mann_whitney_with_ties():
    y = np.array([1, 1, 0, 0, 1, 0], dtype=bool)
    scores = np.array([0.5, 0.5, 0.5, 0.2, 0.9, 0.2])
    got = delong_auroc(y, scores, alpha=0.05)
    assert got["auroc"] == pytest.approx(auroc(y, scores))
    assert got["auroc"] == pytest.approx(auroc_rank(scores[y], scores[~y]))
    assert got["n_pos"] == 3
    assert got["n_neg"] == 3


def test_delong_and_bootstrap_agree(params):
    cfg = ci_params(params)
    y, scores = _synthetic(cfg["seed"])
    de = delong_auroc(y, scores, alpha=cfg["alpha"])
    boot = bootstrap_auroc(
        y, scores, n_boot=cfg["n_boot"], seed=cfg["seed"], alpha=cfg["alpha"]
    )
    tol = cfg["agree_tol"]
    assert abs(de["ci95"][0] - boot["ci95"][0]) <= tol
    assert abs(de["ci95"][1] - boot["ci95"][1]) <= tol
    assert de["n_pos"] == 400 and de["n_neg"] == 400
    assert boot["n_pos"] == 400 and boot["n_neg"] == 400
    assert de["auroc"] == pytest.approx(boot["auroc"])


def test_fast_placements_match_naive():
    rng = np.random.default_rng(0)
    pos = np.round(rng.normal(0.4, 1.0, 40), 1)
    neg = np.round(rng.normal(0.0, 1.0, 35), 1)
    v_pos, v_neg, theta = _placements(pos, neg)
    n_pos, n_neg, n_theta = placements_naive(pos, neg)
    assert v_pos == pytest.approx(n_pos)
    assert v_neg == pytest.approx(n_neg)
    assert theta == pytest.approx(n_theta)


def test_paired_diff_of_identical_scores_is_zero(params):
    cfg = ci_params(params)
    y, scores = _synthetic(cfg["seed"], n_pos=80, n_neg=60)
    diff = delong_auroc_diff(y, scores, scores, alpha=cfg["alpha"])
    assert diff["delta"] == pytest.approx(0.0, abs=1e-12)
    assert diff["ci95"][0] <= 0.0 <= diff["ci95"][1]
    assert diff["n_pos"] == 80 and diff["n_neg"] == 60
