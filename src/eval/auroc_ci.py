"""DeLong CI для AUROC и парной разности, плюс стратифицированный бутстрап.

Точечная AUROC — Mann–Whitney, как src.metrics.auroc: P(pos>neg) + 0.5 P(eq).
Дисперсия DeLong (1988): компоненты размещения V_pos / V_neg, затем
var = S_pos/n_pos + S_neg/n_neg. Парная разность — на тех же объектах,
cov = S_pos,ab/n_pos + S_neg,ab/n_neg.
"""

from __future__ import annotations

from typing import Mapping

import numpy as np
from scipy.stats import norm, rankdata


def _as_bool(y_true: np.ndarray) -> np.ndarray:
    return np.asarray(y_true, dtype=bool)


def _split(y_true: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y = _as_bool(y_true)
    s = np.asarray(scores, dtype=np.float64)
    if s.shape != y.shape:
        raise ValueError("y_true и scores разной длины")
    return s[y], s[~y]


def _midrank(x: np.ndarray) -> np.ndarray:
    """Средние ранги (1-based), порядок входа сохраняется."""
    order = np.argsort(x, kind="mergesort")
    sorted_x = x[order]
    n = int(x.size)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_x[j] == sorted_x[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j - 1) + 1.0
        i = j
    return ranks


def _placements(pos: np.ndarray, neg: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Компоненты DeLong за O(n log n). Эквивалентны среднему ψ(pos, neg)."""
    m = int(pos.size)
    n = int(neg.size)
    tx = _midrank(pos)
    ty = _midrank(neg)
    tz = _midrank(np.concatenate([pos, neg]))
    v_pos = (tz[:m] - tx) / n
    v_neg = 1.0 - (tz[m:] - ty) / m
    return v_pos, v_neg, float(v_pos.mean())


def placements_naive(pos: np.ndarray, neg: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Прямой DeLong, O(n_pos·n_neg). Нужен тестам эквивалентности."""
    diff = pos[:, None] - neg[None, :]
    comp = np.where(diff > 0.0, 1.0, np.where(diff < 0.0, 0.0, 0.5))
    v_pos = comp.mean(axis=1)
    v_neg = comp.mean(axis=0)
    return v_pos, v_neg, float(v_pos.mean())


def _component_var(v: np.ndarray, theta: float) -> float:
    if v.size < 2:
        return float("nan")
    return float(np.sum((v - theta) ** 2) / (v.size - 1))


def _z(alpha: float) -> float:
    return float(norm.ppf(1.0 - alpha / 2.0))


def _ci(theta: float, var: float, alpha: float) -> tuple[float, float, float]:
    if not np.isfinite(var) or var < 0:
        return theta, float("nan"), float("nan")
    se = float(np.sqrt(var))
    z = _z(alpha)
    return theta, theta - z * se, theta + z * se


def _pack(theta: float, lo: float, hi: float, var: float, n_pos: int, n_neg: int, method: str) -> dict:
    half = float("nan") if not np.isfinite(lo) else float((hi - lo) / 2.0)
    se = float("nan") if not np.isfinite(var) else float(np.sqrt(max(var, 0.0)))
    return {
        "auroc": theta,
        "se": se,
        "ci95": [lo, hi],
        "halfwidth": half,
        "n_pos": int(n_pos),
        "n_neg": int(n_neg),
        "method": method,
    }


def auroc_rank(pos: np.ndarray, neg: np.ndarray) -> float:
    """Mann–Whitney через средние ранги. Совпадает с src.metrics.auroc, включая ничьи."""
    m = int(pos.size)
    n = int(neg.size)
    if m == 0 or n == 0:
        return float("nan")
    ranks = rankdata(np.concatenate([pos, neg]), method="average")
    return float((ranks[:m].sum() - m * (m + 1) / 2.0) / (m * n))


def delong_auroc(y_true: np.ndarray, scores: np.ndarray, *, alpha: float = 0.05) -> dict:
    """95% CI DeLong для одной AUROC. alpha берётся из params, по умолчанию 0.05."""
    pos, neg = _split(y_true, scores)
    if pos.size == 0 or neg.size == 0:
        nan = float("nan")
        return _pack(nan, nan, nan, nan, int(pos.size), int(neg.size), "delong")
    v_pos, v_neg, theta = _placements(pos, neg)
    var = _component_var(v_pos, theta) / pos.size + _component_var(v_neg, theta) / neg.size
    theta, lo, hi = _ci(theta, var, alpha)
    return _pack(theta, lo, hi, var, int(pos.size), int(neg.size), "delong")


def delong_auroc_diff(
    y_true: np.ndarray,
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    *,
    alpha: float = 0.05,
) -> dict:
    """Парный DeLong для AUROC(a) − AUROC(b) на одних и тех же объектах."""
    y = _as_bool(y_true)
    pos_a, neg_a = _split(y, scores_a)
    pos_b, neg_b = _split(y, scores_b)
    n_pos, n_neg = int(pos_a.size), int(neg_a.size)
    empty = {
        "delta": float("nan"),
        "se": float("nan"),
        "ci95": [float("nan"), float("nan")],
        "halfwidth": float("nan"),
        "n_pos": n_pos,
        "n_neg": n_neg,
        "method": "delong_paired",
        "auroc_a": float("nan"),
        "auroc_b": float("nan"),
    }
    if n_pos < 2 or n_neg < 2:
        return empty
    v_pos_a, v_neg_a, theta_a = _placements(pos_a, neg_a)
    v_pos_b, v_neg_b, theta_b = _placements(pos_b, neg_b)
    var_a = _component_var(v_pos_a, theta_a) / n_pos + _component_var(v_neg_a, theta_a) / n_neg
    var_b = _component_var(v_pos_b, theta_b) / n_pos + _component_var(v_neg_b, theta_b) / n_neg
    s_pos = float(np.sum((v_pos_a - theta_a) * (v_pos_b - theta_b)) / (n_pos - 1))
    s_neg = float(np.sum((v_neg_a - theta_a) * (v_neg_b - theta_b)) / (n_neg - 1))
    cov = s_pos / n_pos + s_neg / n_neg
    var_d = var_a + var_b - 2.0 * cov
    # Численный шум ковариации не должен делать дисперсию отрицательной.
    var_d = float(max(var_d, 0.0))
    delta = theta_a - theta_b
    _, lo, hi = _ci(delta, var_d, alpha)
    half = float((hi - lo) / 2.0) if np.isfinite(lo) else float("nan")
    return {
        "delta": delta,
        "se": float(np.sqrt(var_d)),
        "ci95": [lo, hi],
        "halfwidth": half,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "method": "delong_paired",
        "auroc_a": theta_a,
        "auroc_b": theta_b,
    }


def _boot_indices(rng: np.random.Generator, n_pos: int, n_neg: int) -> tuple[np.ndarray, np.ndarray]:
    return rng.integers(0, n_pos, n_pos), rng.integers(0, n_neg, n_neg)


def bootstrap_auroc(
    y_true: np.ndarray,
    scores: np.ndarray,
    *,
    n_boot: int,
    seed: int,
    alpha: float = 0.05,
) -> dict:
    """Стратифицированный по классу бутстрап: n_pos и n_neg сохраняются."""
    pos, neg = _split(y_true, scores)
    point = auroc_rank(pos, neg)
    base = _pack(point, float("nan"), float("nan"), float("nan"), int(pos.size), int(neg.size), "bootstrap_stratified")
    base["n_boot"] = int(n_boot)
    base["seed"] = int(seed)
    if pos.size == 0 or neg.size == 0 or n_boot <= 0:
        return base
    rng = np.random.default_rng(int(seed))
    stats = np.empty(int(n_boot), dtype=np.float64)
    for i in range(int(n_boot)):
        ip, inn = _boot_indices(rng, pos.size, neg.size)
        stats[i] = auroc_rank(pos[ip], neg[inn])
    lo, hi = np.quantile(stats, [alpha / 2.0, 1.0 - alpha / 2.0])
    base["ci95"] = [float(lo), float(hi)]
    base["halfwidth"] = float((hi - lo) / 2.0)
    base["se"] = float(stats.std(ddof=1))
    return base


def bootstrap_auroc_diff(
    y_true: np.ndarray,
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    *,
    n_boot: int,
    seed: int,
    alpha: float = 0.05,
) -> dict:
    """Парный стратифицированный бутстрап разности AUROC(a) − AUROC(b)."""
    y = _as_bool(y_true)
    pos_a, neg_a = _split(y, scores_a)
    pos_b, neg_b = _split(y, scores_b)
    delta = auroc_rank(pos_a, neg_a) - auroc_rank(pos_b, neg_b)
    out = {
        "delta": delta,
        "se": float("nan"),
        "ci95": [float("nan"), float("nan")],
        "halfwidth": float("nan"),
        "n_pos": int(pos_a.size),
        "n_neg": int(neg_a.size),
        "method": "bootstrap_stratified_paired",
        "n_boot": int(n_boot),
        "seed": int(seed),
    }
    if pos_a.size == 0 or neg_a.size == 0 or n_boot <= 0:
        return out
    rng = np.random.default_rng(int(seed))
    stats = np.empty(int(n_boot), dtype=np.float64)
    for i in range(int(n_boot)):
        ip, inn = _boot_indices(rng, pos_a.size, neg_a.size)
        stats[i] = auroc_rank(pos_a[ip], neg_a[inn]) - auroc_rank(pos_b[ip], neg_b[inn])
    lo, hi = np.quantile(stats, [alpha / 2.0, 1.0 - alpha / 2.0])
    out["ci95"] = [float(lo), float(hi)]
    out["halfwidth"] = float((hi - lo) / 2.0)
    out["se"] = float(stats.std(ddof=1))
    return out


def ci_params(params: Mapping) -> dict:
    block = params.get("eval", {}).get("auroc_ci", {})
    return {
        "n_boot": int(block["n_boot"]),
        "alpha": float(block["alpha"]),
        "halfwidth_target": float(block["halfwidth_target"]),
        "agree_tol": float(block["agree_tol"]),
        "n_sim": int(block["n_sim"]),
        "n_max": int(block["n_max"]),
        "seed": int(params["seed"]),
    }


def _mean_halfwidth(mu: float, n_pos: int, n_neg: int, n_sim: int, seed: int, alpha: float) -> float:
    rng = np.random.default_rng(int(seed))
    widths = np.empty(n_sim, dtype=np.float64)
    y = np.concatenate([np.ones(n_pos, dtype=bool), np.zeros(n_neg, dtype=bool)])
    for i in range(n_sim):
        pos = rng.normal(mu, 1.0, n_pos)
        neg = rng.normal(0.0, 1.0, n_neg)
        scores = np.concatenate([pos, neg])
        widths[i] = delong_auroc(y, scores, alpha=alpha)["halfwidth"]
    return float(np.mean(widths))


def sample_size_for_halfwidth(
    auroc_hat: float,
    n_pos: int,
    n_neg: int,
    *,
    halfwidth: float,
    n_sim: int,
    n_max: int,
    seed: int,
    alpha: float = 0.05,
) -> dict:
    """Минимальное n, при котором средняя полуширина DeLong ≤ halfwidth.

    Симуляция бинормальной модели с тем же AUROC (Φ(μ/√2) = AUROC) и той же
    долей положительного класса. На каждом n — n_sim независимых выборок.
    """
    n_obs = int(n_pos + n_neg)
    out = {
        "auroc": float(auroc_hat),
        "n_pos_obs": int(n_pos),
        "n_neg_obs": int(n_neg),
        "class_balance_pos": float(n_pos / n_obs) if n_obs else float("nan"),
        "halfwidth_target": float(halfwidth),
        "n_sim": int(n_sim),
        "n_required": None,
        "halfwidth_at_required": None,
        "reached": False,
    }
    if n_pos < 1 or n_neg < 1 or not np.isfinite(auroc_hat):
        return out
    auc = float(np.clip(auroc_hat, 1e-4, 1.0 - 1e-4))
    mu = float(np.sqrt(2.0) * norm.ppf(auc))
    frac = n_pos / n_obs

    def widths_at(n_total: int) -> float:
        np_ = max(2, int(round(frac * n_total)))
        nn_ = max(2, n_total - np_)
        # Отдельный seed на n, чтобы сравнение соседних n не зависело от порядка обхода.
        return _mean_halfwidth(mu, np_, nn_, n_sim, seed + n_total * 1009, alpha)

    lo = 20
    hi = int(n_max)
    width_hi = widths_at(hi)
    out["halfwidth_at_nmax"] = width_hi
    if width_hi > halfwidth:
        out["n_required"] = hi
        out["halfwidth_at_required"] = width_hi
        return out
    best_n = hi
    best_w = width_hi
    left, right = lo, hi
    while left <= right:
        mid = (left + right) // 2
        w = widths_at(mid)
        if w <= halfwidth:
            best_n, best_w = mid, w
            right = mid - 1
        else:
            left = mid + 1
    # Шум симуляции может сделать оценку ширины немонотонной. Поднимаем n,
    # пока повторный замер не окажется не выше цели.
    n_cur, w_cur = int(best_n), float(best_w)
    while w_cur > halfwidth and n_cur < hi:
        n_cur = min(hi, n_cur + max(1, n_cur // 10))
        w_cur = widths_at(n_cur)
    out["n_required"] = n_cur
    out["halfwidth_at_required"] = float(w_cur)
    out["reached"] = bool(w_cur <= halfwidth)
    return out
