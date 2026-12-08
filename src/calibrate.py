"""Temperature scaling для p_hat (H7.7.2).

p_hat в потоке уже вероятность, не логит: T-scaling = sigmoid(logit(p)/T).
T>1 сжимает к 0.5 (снижает самоуверенность); T=1 — тождество.
"""

from __future__ import annotations

from typing import Mapping

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from src.economics import expected_profit_answer

EPS = 1e-6


def logit(p: np.ndarray | float) -> np.ndarray | float:
    p_c = np.clip(p, EPS, 1.0 - EPS)
    return np.log(p_c) - np.log(1.0 - p_c)


def sigmoid(z: np.ndarray | float) -> np.ndarray | float:
    z_c = np.clip(z, -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-z_c))


def temperature_scale(p: np.ndarray | float, temperature: float) -> np.ndarray | float:
    t = max(float(temperature), EPS)
    return sigmoid(logit(p) / t)


def binary_nll(p: np.ndarray, y: np.ndarray) -> float:
    p_c = np.clip(np.asarray(p, dtype=float), EPS, 1.0 - EPS)
    y_c = np.asarray(y, dtype=float)
    return float(-np.mean(y_c * np.log(p_c) + (1.0 - y_c) * np.log(1.0 - p_c)))


def fit_temperature(
    p_hat: np.ndarray,
    correct: np.ndarray,
    *,
    t_bounds: tuple[float, float] = (0.05, 10.0),
) -> tuple[float, float]:
    """NLL-оптимум T на калибровке. Возвращает (T*, nll)."""
    p = np.asarray(p_hat, dtype=float)
    y = np.asarray(correct, dtype=float)

    def obj(t: float) -> float:
        return binary_nll(temperature_scale(p, t), y)

    res = minimize_scalar(obj, bounds=t_bounds, method="bounded")
    t_star = float(res.x)
    return t_star, float(obj(t_star))


def calib_test_indices(
    n: int, calib_frac: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(int(n))
    cut = max(1, int(float(calib_frac) * n))
    cut = min(cut, n - 1) if n > 1 else 1
    return perm[:cut], perm[cut:]


def apply_temperature(df: pd.DataFrame, temperature: float, params: Mapping) -> pd.DataFrame:
    """Новый df: p_hat ← T-scaled, e_answer пересчитан. Сырой скор в p_hat_raw."""
    out = df.copy()
    raw = out["p_hat"].to_numpy(dtype=float)
    if "p_hat_raw" not in out.columns:
        out["p_hat_raw"] = raw
    p_cal = np.asarray(temperature_scale(raw, temperature), dtype=float)
    out["p_hat"] = p_cal
    s = float(params["savings"]["S_rub"])
    r = float(params["savings"]["R_rub"])
    c_ans = float(params["compute"]["C_answer_rub"])
    nets = out["c_err_net"].to_numpy(dtype=float)
    out["e_answer"] = expected_profit_answer(
        p_cal, s=s, r=r, c_err_net_val=nets, c_answer=c_ans
    )
    return out
