"""Метрики эксперимента (§6.5, §7.3)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def selective_error(actions: np.ndarray, correct: np.ndarray) -> float:
    m = actions == "answer"
    if not np.any(m):
        return float("nan")
    return 1.0 - float(correct[m].mean())


def coverage(actions: np.ndarray) -> float:
    return float((actions == "answer").mean())


def ece(p_hat: np.ndarray, correct: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    total = 0.0
    n = len(p_hat)
    for i in range(n_bins):
        m = (p_hat >= bins[i]) & (p_hat < bins[i + 1] if i < n_bins - 1 else p_hat <= bins[i + 1])
        if not np.any(m):
            continue
        total += abs(float(correct[m].mean()) - float(p_hat[m].mean())) * (m.sum() / n)
    return float(total)


def risk_coverage_money(df: pd.DataFrame) -> pd.DataFrame:
    """Сортировка по p_hat ↓: отвечаем top-k, остальное эскалация.

    Векторизовано через cumsum — O(n log n), а не O(n²) циклом.
    """
    order = np.argsort(-df["p_hat"].to_numpy(), kind="stable")
    ans = df["pi_answer"].to_numpy(dtype=float)[order]
    esc = df["pi_escalate"].to_numpy(dtype=float)[order]
    corr = df["correct"].to_numpy(dtype=bool)[order]
    n = len(order)
    cum_ans = np.concatenate([[0.0], np.cumsum(ans)])
    cum_esc_total = float(np.sum(esc))
    cum_esc_prefix = np.concatenate([[0.0], np.cumsum(esc)])
    # profit(k) = sum(ans[:k]) + sum(esc[k:]) = cum_ans[k] + total_esc − cum_esc[k]
    k = np.arange(n + 1)
    profit_sum = cum_ans + (cum_esc_total - cum_esc_prefix)
    cum_correct = np.concatenate([[0], np.cumsum(corr.astype(np.int64))])
    selective_error = np.full(n + 1, np.nan)
    if n:
        selective_error[1:] = 1.0 - cum_correct[1:] / k[1:]
    return pd.DataFrame(
        {
            "k": k,
            "coverage": k / n if n else np.nan,
            "profit_per_contact": profit_sum / n if n else np.nan,
            "selective_error": selective_error,
        }
    )


def aurc_risk(curve: pd.DataFrame) -> float:
    c = curve.dropna(subset=["selective_error"])
    if len(c) < 2:
        return float("nan")
    trap = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    return float(trap(c["selective_error"].to_numpy(), c["coverage"].to_numpy()))


def auc_profit(curve: pd.DataFrame) -> float:
    trap = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    return float(trap(curve["profit_per_contact"].to_numpy(), curve["coverage"].to_numpy()))


def auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Mann–Whitney AUROC: P(pos>neg) + 0.5 P(eq). Без sklearn."""
    y = np.asarray(y_true, dtype=bool)
    s = np.asarray(scores, dtype=np.float64)
    pos, neg = s[y], s[~y]
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    gt = np.sum(pos[:, None] > neg[None, :])
    eq = np.sum(pos[:, None] == neg[None, :])
    return float((gt + 0.5 * eq) / (pos.size * neg.size))


def _json_safe(obj):
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def bootstrap_mean_ci(x: np.ndarray, n_boot: int = 200, seed: int = 42, alpha: float = 0.05) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    n = len(x)
    means = np.array([x[rng.integers(0, n, n)].mean() for _ in range(n_boot)])
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(x.mean()), float(lo), float(hi)


def proxy_csat(actions: np.ndarray, correct: np.ndarray) -> float:
    """🧩 суррогат: верный ответ 1.0, эскалация 0.7, ошибка 0.2."""
    score = np.where(actions == "escalate", 0.7, np.where(correct, 1.0, 0.2))
    return float(score.mean())
