"""Temperature scaling (H7.7.2): тождество T=1, сжатие T>1, пересчёт e_answer."""

from __future__ import annotations

import numpy as np

from src.calibrate import (
    apply_temperature,
    binary_nll,
    fit_temperature,
    temperature_scale,
)
from src.stream import generate_stream


def test_temperature_one_is_identity():
    p = np.array([0.1, 0.3, 0.5, 0.8, 0.97])
    out = np.asarray(temperature_scale(p, 1.0), dtype=float)
    assert np.allclose(out, p, atol=1e-6)


def test_temperature_gt_one_shrinks_to_half():
    p = np.array([0.1, 0.9])
    out = np.asarray(temperature_scale(p, 5.0), dtype=float)
    assert out[0] > p[0]
    assert out[1] < p[1]
    assert np.all(np.abs(out - 0.5) < np.abs(p - 0.5))


def test_fit_temperature_recovers_identity_when_labels_match():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.05, 0.95, 4000)
    y = rng.random(4000) < p
    t, nll = fit_temperature(p, y)
    assert 0.7 < t < 1.4
    assert nll <= binary_nll(p, y) + 1e-9


def test_apply_temperature_recomputes_e_answer(params):
    df = generate_stream(params, n=80, seed=1)
    cal = apply_temperature(df, 2.0, params)
    assert "p_hat_raw" in cal.columns
    assert not np.allclose(cal["p_hat"].to_numpy(), df["p_hat"].to_numpy())
    assert not np.allclose(cal["e_answer"].to_numpy(), df["e_answer"].to_numpy())
    # realized payoffs не зависят от скора
    assert np.allclose(cal["pi_answer"].to_numpy(), df["pi_answer"].to_numpy())
