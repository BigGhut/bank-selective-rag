"""Политики 0–5 (RESEARCH §7.2) и H7.7 (per-risk τ, конформ+MILP)."""

from __future__ import annotations

import math
import warnings
from typing import Mapping

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

from src.economics import (
    answer_threshold,
    escalate_receives_s,
    expected_profit_answer,
    expected_profit_escalate,
)


def apply_capacity(
    decisions: np.ndarray,
    priority: np.ndarray,
    limit: int | None,
    *,
    seed: int = 0,
) -> np.ndarray:
    """Оставить не больше limit эскалаций с наибольшим priority.

    Лишние escalate становятся answer. Политики 0–5 не выпускают refuse:
    отказ — действие гейта, не политики. limit=None — не обрезать.
    Ничья: случайный порядок от seed (воспроизводимый), не выигрыш MILP.
    """
    out = np.array(decisions, dtype=object, copy=True)
    if limit is None:
        return out
    cap = int(limit)
    if cap < 0:
        raise ValueError("limit < 0")
    esc = np.flatnonzero(out == "escalate")
    if esc.size <= cap:
        return out
    pri = np.asarray(priority, dtype=float)
    if pri.shape[0] != out.shape[0]:
        raise ValueError("priority и decisions разной длины")
    tie = np.random.default_rng(int(seed)).random(esc.size)
    order = np.lexsort((tie, -pri[esc]))
    out[esc[order[cap:]]] = "answer"
    return out


def _belief_terms(df: pd.DataFrame, params: Mapping) -> tuple[np.ndarray, float]:
    """EP ответа и эскалации по p_hat и ценам yaml. Не использует pi_* и p_true."""
    s = float(params["savings"]["S_rub"])
    r = float(params["savings"]["R_rub"])
    c_h = float(params["operator"]["escalate_cost_rub"])
    c_ans = float(params["compute"]["C_answer_rub"])
    c_esc = float(params["compute"]["C_escalate_rub"])
    s_esc = escalate_receives_s(params)
    e_ans = np.asarray(
        expected_profit_answer(
            df["p_hat"].to_numpy(dtype=float),
            s=s,
            r=r,
            c_err_net_val=df["c_err_net"].to_numpy(dtype=float),
            c_answer=c_ans,
        ),
        dtype=float,
    )
    e_esc = float(
        expected_profit_escalate(c_human_t=c_h, c_escalate=c_esc, s_escalate=s_esc)
    )
    return e_ans, e_esc


def priority_accuracy(df: pd.DataFrame) -> np.ndarray:
    """Политика 1: чем ниже p_hat, тем раньше эскалация. Порог 0.5 в приоритет не входит."""
    return 1.0 - df["p_hat"].to_numpy(dtype=float)


def priority_profit(df: pd.DataFrame, params: Mapping) -> np.ndarray:
    """Политика 2: ожидаемый выигрыш эскалации по p_hat, не по истинному исходу."""
    e_ans, e_esc = _belief_terms(df, params)
    return e_esc - e_ans


def priority_conformal(df: pd.DataFrame) -> np.ndarray:
    """Политика 4: nonconformity = 1 − p_hat.

    Тот же ранг, которым SGR решает, кого не пускать в ответ.
    Калибровочные точки не получают отдельного бесконечного приоритета.
    """
    return 1.0 - df["p_hat"].to_numpy(dtype=float)


def priority_dynamic(df: pd.DataFrame, params: Mapping, band: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Политика 5: минус скор, по которому принято решение.

    В серой зоне скор — p_exp (вызов уже сделан), иначе p_hat.
    Возвращает (priority, used_exp).
    """
    if band is None:
        band = float(params.get("policy", {}).get("dynamic_band", 0.08))
    s = float(params["savings"]["S_rub"])
    r = float(params["savings"]["R_rub"])
    c_h = float(params["operator"]["escalate_cost_rub"])
    c_ans = float(params["compute"]["C_answer_rub"])
    c_esc = float(params["compute"]["C_escalate_rub"])
    s_esc = escalate_receives_s(params)
    p_hat = df["p_hat"].to_numpy(dtype=float)
    p_exp = df["p_exp"].to_numpy(dtype=float)
    nets = df["c_err_net"].to_numpy(dtype=float)
    taus = np.asarray(
        answer_threshold(
            s=s,
            r=r,
            c_human_t=c_h,
            c_err_net_val=nets,
            c_answer=c_ans,
            c_escalate=c_esc,
            s_escalate=s_esc,
        ),
        dtype=float,
    )
    in_gray = np.abs(p_hat - taus) <= band
    p_used = np.where(in_gray, p_exp, p_hat)
    return -p_used, in_gray


def _cost_tuple(params: Mapping) -> tuple[float, float, float, float, float, float]:
    return (
        float(params["savings"]["S_rub"]),
        float(params["savings"]["R_rub"]),
        float(params["operator"]["escalate_cost_rub"]),
        float(params["compute"]["C_answer_rub"]),
        float(params["compute"]["C_escalate_rub"]),
        escalate_receives_s(params),
    )


def gain_from_score(df: pd.DataFrame, params: Mapping, score: np.ndarray) -> np.ndarray:
    """Ожидаемый выигрыш эскалации, если уверенность равна score, а не истинному y."""
    s, r, c_h, c_ans, c_esc, s_esc = _cost_tuple(params)
    e_ans = np.asarray(
        expected_profit_answer(
            np.asarray(score, dtype=float),
            s=s,
            r=r,
            c_err_net_val=df["c_err_net"].to_numpy(dtype=float),
            c_answer=c_ans,
        ),
        dtype=float,
    )
    e_esc = float(expected_profit_escalate(c_human_t=c_h, c_escalate=c_esc, s_escalate=s_esc))
    return e_esc - e_ans


def realized_profits(df: pd.DataFrame, params: Mapping) -> tuple[np.ndarray, np.ndarray]:
    """Реализованная прибыль по истинному y. Эскалация без +S: −C_human·t − C_escalate."""
    s, r, c_h, c_ans, c_esc, _s_esc = _cost_tuple(params)
    y = df["correct"].to_numpy(dtype=float)
    nets = df["c_err_net"].to_numpy(dtype=float)
    pi_ans = y * (s + r) - (1.0 - y) * nets - c_ans
    pi_esc = np.full(len(df), -c_h - c_esc)
    return pi_ans, pi_esc


def priority_oracle(df: pd.DataFrame, params: Mapping) -> np.ndarray:
    """Политика 6: реализованный выигрыш эскалации. Знает y, не p_hat."""
    pi_ans, pi_esc = realized_profits(df, params)
    return pi_esc - pi_ans


def policy_oracle(
    df: pd.DataFrame, params: Mapping, limit: int | None, *, seed: int = 0
) -> np.ndarray:
    """Топ-limit по реализованному выигрышу среди контактов, где эскалация выгоднее."""
    pri = priority_oracle(df, params)
    decisions = np.where(pri > 0.0, "escalate", "answer")
    return apply_capacity(decisions, pri, limit, seed=seed)


def _rank_desc(priority: np.ndarray, seed: int) -> np.ndarray:
    tie = np.random.default_rng(int(seed)).random(priority.shape[0])
    order = np.lexsort((tie, -np.asarray(priority, dtype=float)))
    rank = np.empty(priority.shape[0], dtype=int)
    rank[order] = np.arange(priority.shape[0])
    return rank


def window_around_cutoff(priority: np.ndarray, limit: int, k_frac: float, seed: int) -> np.ndarray:
    """Контакты с рангом в [limit−w, limit+w). w = round(k_frac·limit). k=0 — пустое окно."""
    w = int(round(float(k_frac) * int(limit)))
    mask = np.zeros(priority.shape[0], dtype=bool)
    if w <= 0:
        return mask
    rank = _rank_desc(priority, seed)
    lo = max(0, int(limit) - w)
    hi = min(priority.shape[0], int(limit) + w)
    mask[(rank >= lo) & (rank < hi)] = True
    return mask


def policy_5b(
    df: pd.DataFrame,
    params: Mapping,
    limit: int | None,
    *,
    k_frac: float | None = None,
    epsilon: float | None = None,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Дорогой скорер только у границы отсечки.

    Шаг 1 — ранг политики 2. Шаг 2 — p_exp в окне. Шаг 3 — priority этих
    контактов считается по p_exp, отсечка заново. Возвращает
    (actions, called_mask, n_changed_vs_step1).
    """
    block = params.get("policy5b", {})
    pri2 = priority_profit(df, params)
    step1 = apply_capacity(np.where(pri2 > 0.0, "escalate", "answer"), pri2, limit, seed=seed)
    if limit is None:
        eps = float(block.get("epsilon_default", 0.05) if epsilon is None else epsilon)
        s, r, c_h, c_ans, c_esc, s_esc = _cost_tuple(params)
        taus = np.asarray(
            answer_threshold(
                s=s,
                r=r,
                c_human_t=c_h,
                c_err_net_val=df["c_err_net"].to_numpy(dtype=float),
                c_answer=c_ans,
                c_escalate=c_esc,
                s_escalate=s_esc,
            ),
            dtype=float,
        )
        window = np.abs(df["p_hat"].to_numpy(dtype=float) - taus) <= eps
    else:
        frac = float(block.get("k_frac_default", 0.1) if k_frac is None else k_frac)
        window = window_around_cutoff(pri2, int(limit), frac, seed)
    pri = pri2.copy()
    if np.any(window):
        pri[window] = gain_from_score(df, params, df["p_exp"].to_numpy(dtype=float))[window]
    step3 = apply_capacity(np.where(pri > 0.0, "escalate", "answer"), pri, limit, seed=seed)
    n_changed = int(np.sum(step1 != step3))
    return step3, window, n_changed


def fit_escalation_rate_tau(p_hat: np.ndarray, q: float) -> float:
    """Порог answer-if-p>=τ, при котором доля p<τ на этой выборке ближе всего к q."""
    p = np.asarray(p_hat, dtype=float)
    if p.size == 0:
        return 1.0
    candidates = np.unique(p)
    candidates = np.concatenate([candidates, [float(p.max()) + 1.0]])
    best_tau = float(candidates[0])
    best_gap = abs(float(np.mean(p < best_tau)) - float(q))
    for tau in candidates[1:]:
        gap = abs(float(np.mean(p < tau)) - float(q))
        if gap < best_gap - 1e-15:
            best_gap = gap
            best_tau = float(tau)
    return best_tau


def policy_4b(
    df: pd.DataFrame,
    params: Mapping,
    q: float,
    *,
    calib_frac: float | None = None,
    seed: int = 0,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Порог на калибровке под долю эскалаций q. Старую политику 4 не вызывает.

    Возвращает (actions на всём df, tau, calib_index).
    """
    if calib_frac is None:
        calib_frac = float(params["policy"]["calib_frac"])
    n = len(df)
    perm = np.random.default_rng(int(seed)).permutation(n)
    cut = max(1, int(float(calib_frac) * n))
    calib = perm[:cut]
    tau = fit_escalation_rate_tau(df["p_hat"].to_numpy(dtype=float)[calib], float(q))
    actions = np.where(df["p_hat"].to_numpy(dtype=float) >= tau, "answer", "escalate")
    return actions, float(tau), calib


def policy_always_answer(df: pd.DataFrame) -> np.ndarray:
    return np.full(len(df), "answer", dtype=object)


def policy_accuracy(df: pd.DataFrame, tau: float = 0.5) -> np.ndarray:
    return np.where(df["p_hat"].to_numpy() >= tau, "answer", "escalate")


def policy_profit(df: pd.DataFrame, params: Mapping) -> np.ndarray:
    s = float(params["savings"]["S_rub"])
    r = float(params["savings"]["R_rub"])
    c_h = float(params["operator"]["escalate_cost_rub"])
    c_ans = float(params["compute"]["C_answer_rub"])
    c_esc = float(params["compute"]["C_escalate_rub"])
    s_esc = escalate_receives_s(params)
    nets = df["c_err_net"].to_numpy(dtype=float)
    taus = answer_threshold(
        s=s,
        r=r,
        c_human_t=c_h,
        c_err_net_val=nets,
        c_answer=c_ans,
        c_escalate=c_esc,
        s_escalate=s_esc,
    )
    return np.where(df["p_hat"].to_numpy(dtype=float) >= taus, "answer", "escalate")


def _greedy_milp_fallback(
    df: pd.DataFrame, capacity: int, e_ans: np.ndarray, e_esc: np.ndarray
) -> np.ndarray:
    """Жадный fallback: эскалируем top-(gain) по выигрышу e_esc − e_ans.

    Соблюдает capacity всегда. Выигрыш эскалации i: gain_i = e_esc_i − e_ans_i.
    """
    n = len(df)
    capacity = max(0, min(int(capacity), n))
    gain = e_esc - e_ans
    order = np.argsort(-gain, kind="stable")
    y = np.zeros(n, dtype=int)
    # Эскалируем только там, где это выгодно (gain > 0), но не больше capacity.
    n_esc = 0
    for idx in order:
        if n_esc >= capacity:
            break
        if gain[idx] <= 0:
            break
        y[idx] = 1
        n_esc += 1
    return np.where(y == 1, "escalate", "answer")


def policy_milp(df: pd.DataFrame, params: Mapping, capacity: int | None = None) -> np.ndarray:
    """y_i=1 — эскалация; Σ y ≤ Capacity. Максимизируем ожидаемую прибыль."""
    n = len(df)
    if capacity is None:
        capacity = int(np.floor(float(params["policy"]["capacity_share"]) * n))
    capacity = max(0, min(int(capacity), n))
    e_ans = df["e_answer"].to_numpy(dtype=float)
    e_esc_arr = df["e_escalate"].to_numpy(dtype=float)
    # max e_ans + y*(e_esc - e_ans)  <=>  min y * (e_ans - e_esc)
    c = e_ans - e_esc_arr
    cons = LinearConstraint(np.ones((1, n)), lb=0, ub=float(capacity))
    res = milp(
        c=c,
        constraints=cons,
        integrality=np.ones(n),
        bounds=Bounds(0, 1),
        options={"time_limit": 30},
    )
    if not res.success or res.x is None:
        warnings.warn(
            "scipy milp не сошёлся — применён жадный fallback с соблюдением capacity.",
            UserWarning,
            stacklevel=2,
        )
        return _greedy_milp_fallback(df, capacity, e_ans, e_esc_arr)
    y = np.rint(res.x).astype(int)
    if int((y == 1).sum()) > capacity:
        warnings.warn(
            "milp вернул решение с нарушением capacity — применён жадный fallback.",
            UserWarning,
            stacklevel=2,
        )
        return _greedy_milp_fallback(df, capacity, e_ans, e_esc_arr)
    return np.where(y == 1, "escalate", "answer")


def conformal_tau(p_hat: np.ndarray, correct: np.ndarray, alpha: float) -> float:
    """Максимальное покрытие при selective error ≤ α на калибровке (SGR-порог)."""
    order = np.argsort(-p_hat)
    errors = (~correct.astype(bool)[order]).astype(float)
    answered = np.arange(1, len(order) + 1)
    sel_err = np.cumsum(errors) / answered
    ok = np.where(sel_err <= alpha)[0]
    if len(ok) == 0:
        return 1.0
    k = int(ok[-1])
    return float(p_hat[order[k]])


def policy_conformal(
    df: pd.DataFrame,
    params: Mapping,
    *,
    calib_frac: float = 0.3,
    seed: int = 42,
) -> tuple[np.ndarray, float]:
    """Hold-out: калибровка на calib, оценка — только на test.

    Возвращает (actions_test, tau), где actions_test — действия ТОЛЬКО
    на test-индексах (длина n_test), tau — порог с калибровки.
    Калибровочные точки в оценку не входят: их принудительная эскалация
    раньше смещала coverage и прибыль вниз на ~calib_frac.

    NOTE: tau — SGR-эвристика без finite-sample поправки
    (Clopper-Pearson), формальной гарантии P(err|answer) ≤ α нет.
    """
    rng = np.random.default_rng(seed)
    n = len(df)
    perm = rng.permutation(n)
    cut = max(1, int(calib_frac * n))
    calib, test = perm[:cut], perm[cut:]
    tau = conformal_tau(
        df["p_hat"].to_numpy()[calib],
        df["correct"].to_numpy()[calib],
        float(params["policy"]["conformal_alpha"]),
    )
    actions_test = np.where(df["p_hat"].to_numpy()[test] >= tau, "answer", "escalate")
    return actions_test, tau


def policy_conformal_full(
    df: pd.DataFrame,
    params: Mapping,
    *,
    calib_frac: float = 0.3,
    seed: int = 42,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Hold-out с полной разметкой: (actions_full, tau, test_mask).

    actions_full: 'escalate' на калибровке, решение по tau на test.
    Для честных метрик считайте их только на test_mask.
    """
    rng = np.random.default_rng(seed)
    n = len(df)
    perm = rng.permutation(n)
    cut = max(1, int(calib_frac * n))
    calib, test = perm[:cut], perm[cut:]
    tau = conformal_tau(
        df["p_hat"].to_numpy()[calib],
        df["correct"].to_numpy()[calib],
        float(params["policy"]["conformal_alpha"]),
    )
    actions = np.full(n, "escalate", dtype=object)
    actions[test] = np.where(df["p_hat"].to_numpy()[test] >= tau, "answer", "escalate")
    test_mask = np.zeros(n, dtype=bool)
    test_mask[test] = True
    return actions, tau, test_mask


def _policy_conformal_apply_all(
    df: pd.DataFrame,
    params: Mapping,
    *,
    calib_frac: float = 0.3,
    seed: int = 42,
) -> tuple[np.ndarray, float]:
    """ЗАКРЫТАЯ leaky-версия: порог с калибровки применяется ко всему df.

    Даёт data leakage при оценке ошибки. Оставлена только для
    воспроизводимости старых отчётов. Для честной оценки используйте
    policy_conformal (hold-out, только test).
    """
    rng = np.random.default_rng(seed)
    n = len(df)
    perm = rng.permutation(n)
    cut = max(1, int(calib_frac * n))
    calib = perm[:cut]
    tau = conformal_tau(
        df["p_hat"].to_numpy()[calib],
        df["correct"].to_numpy()[calib],
        float(params["policy"]["conformal_alpha"]),
    )
    actions = np.where(df["p_hat"].to_numpy() >= tau, "answer", "escalate")
    return actions, tau


def policy_conformal_apply_all(*args, **kwargs):  # noqa: D103
    warnings.warn(
        "policy_conformal_apply_all leaky (калибровка входит в оценку). "
        "Используйте policy_conformal (hold-out).",
        UserWarning,
        stacklevel=2,
    )
    return _policy_conformal_apply_all(*args, **kwargs)


def policy_dynamic(
    df: pd.DataFrame, params: Mapping, band: float | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Дешёвый скорер; в серой зоне вокруг порога — дорогой p_exp (векторизовано).

    Возвращает (actions, used_exp_mask). Каждый вызов p_exp стоит
    compute.C_exp_rub (oracle upper bound: p_exp знает p_true — см. stream.py).
    band по умолчанию берётся из policy.dynamic_band (yaml), а не из хардкода.
    """
    if band is None:
        band = float(params.get("policy", {}).get("dynamic_band", 0.08))
    s = float(params["savings"]["S_rub"])
    r = float(params["savings"]["R_rub"])
    c_h = float(params["operator"]["escalate_cost_rub"])
    p_hat = df["p_hat"].to_numpy(dtype=float)
    p_exp = df["p_exp"].to_numpy(dtype=float)
    c_ans = float(params["compute"]["C_answer_rub"])
    c_esc = float(params["compute"]["C_escalate_rub"])
    s_esc = escalate_receives_s(params)
    nets = df["c_err_net"].to_numpy(dtype=float)
    taus = answer_threshold(
        s=s,
        r=r,
        c_human_t=c_h,
        c_err_net_val=nets,
        c_answer=c_ans,
        c_escalate=c_esc,
        s_escalate=s_esc,
    )

    out = np.where(p_hat >= taus, "answer", "escalate")
    in_gray = np.abs(p_hat - taus) <= band
    out[in_gray] = np.where(p_exp[in_gray] >= taus[in_gray], "answer", "escalate")
    return out, in_gray


def _capacity_from_params(params: Mapping, n: int, *, tight: bool = False) -> int:
    share_key = "tight_capacity_share" if tight else "capacity_share"
    share = float(params["policy"][share_key])
    return int(math.floor(share * n))


def fit_per_risk_tau(df: pd.DataFrame, n_tau: int = 40) -> dict[str, float]:
    """τ_r = argmax realized прибыли на переданном df (hold-out calib, не полный поток)."""
    taus = np.linspace(0.05, 0.99, n_tau)
    out: dict[str, float] = {}
    for risk, sub in df.groupby("risk"):
        p_hat = sub["p_hat"].to_numpy(dtype=float)
        pi_ans = sub["pi_answer"].to_numpy(dtype=float)
        pi_esc = sub["pi_escalate"].to_numpy(dtype=float)
        best_tau, best_profit = 0.99, float("-inf")
        for t in taus:
            act = np.where(p_hat >= t, "answer", "escalate")
            profit = float(np.where(act == "answer", pi_ans, pi_esc).mean())
            if profit > best_profit:
                best_profit, best_tau = profit, float(t)
        out[str(risk)] = best_tau
    return out


def policy_per_risk_tau(
    df: pd.DataFrame,
    params: Mapping,
    *,
    capacity: int | None = None,
    calib_frac: float | None = None,
    seed: int = 42,
    taus: dict[str, float] | None = None,
    n_tau: int = 40,
) -> tuple[np.ndarray, dict[str, float]]:
    """Выученный τ по risk на calib, затем capacity-клип жадным gain.

    Не oracle на полном df (тот — H7.6.1(d)). Не Чоу-по-C_reg (политика 2).
    Если эскалаций ≤ capacity, слоты не добиваются.
    """
    n = len(df)
    if capacity is None:
        capacity = _capacity_from_params(params, n, tight=True)
    capacity = max(0, min(int(capacity), n))
    if taus is None:
        if calib_frac is None:
            calib_frac = float(params["policy"]["calib_frac"])
        from src.calibrate import calib_test_indices

        calib_idx, _ = calib_test_indices(n, float(calib_frac), seed)
        taus = fit_per_risk_tau(df.iloc[calib_idx], n_tau=n_tau)

    p_hat = df["p_hat"].to_numpy(dtype=float)
    risk = df["risk"].to_numpy()
    tau_arr = np.array([float(taus.get(str(r), 1.0)) for r in risk], dtype=float)
    actions = np.where(p_hat >= tau_arr, "answer", "escalate").astype(object)

    esc_idx = np.flatnonzero(actions == "escalate")
    if len(esc_idx) > capacity:
        e_ans = df["e_answer"].to_numpy(dtype=float)
        e_esc = df["e_escalate"].to_numpy(dtype=float)
        gain = e_esc[esc_idx] - e_ans[esc_idx]
        order = np.argsort(-gain, kind="stable")
        extra = esc_idx[order[capacity:]]
        actions[extra] = "answer"
    return actions, dict(taus)


def policy_conformal_milp(
    df: pd.DataFrame,
    params: Mapping,
    *,
    calib_frac: float | None = None,
    seed: int = 42,
    capacity: int | None = None,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Конформный пре-фильтр + MILP среди кандидатов (H7.7.3).

    Калибровка: τ_SGR. На test: p < τ → принудительная эскалация.
    Остаток слотов capacity − n_forced, если положительный, распределяет
    MILP среди кандидатов. Если фильтр уже съел слоты — кандидаты отвечаются,
    без дополнительной эскалации. Калибровочные точки — escalate (как
    policy_conformal_full). Метрики — только по test_mask. SGR, не PAC.
    """
    n = len(df)
    if calib_frac is None:
        calib_frac = float(params["policy"]["calib_frac"])
    from src.calibrate import calib_test_indices

    calib, test = calib_test_indices(n, float(calib_frac), seed)
    tau = conformal_tau(
        df["p_hat"].to_numpy()[calib],
        df["correct"].to_numpy()[calib],
        float(params["policy"]["conformal_alpha"]),
    )
    actions = np.full(n, "escalate", dtype=object)
    if len(test) == 0:
        test_mask = np.zeros(n, dtype=bool)
        return actions, tau, test_mask

    p_test = df["p_hat"].to_numpy(dtype=float)[test]
    forced = p_test < tau
    n_forced = int(forced.sum())
    if capacity is None:
        capacity = _capacity_from_params(params, len(test), tight=True)
    capacity = max(0, min(int(capacity), len(test)))
    remaining = max(0, capacity - n_forced)

    test_actions = np.where(forced, "escalate", "answer").astype(object)
    cand_local = np.flatnonzero(~forced)
    if remaining > 0 and len(cand_local) > 0:
        cand_idx = test[cand_local]
        sub = df.iloc[cand_idx].reset_index(drop=True)
        extra = policy_milp(sub, params, capacity=remaining)
        test_actions[cand_local] = extra
    actions[test] = test_actions
    test_mask = np.zeros(n, dtype=bool)
    test_mask[test] = True
    return actions, float(tau), test_mask


def dynamic_profit(
    actions: np.ndarray, used_exp: np.ndarray, df: pd.DataFrame, params: Mapping
) -> np.ndarray:
    """Реализованная прибыль политики 5 с вычетом C_exp за каждый вызов p_exp."""
    from src.stream import realized_profit

    c_exp = float(params.get("compute", {}).get("C_exp_rub", 0.0))
    pi = realized_profit(actions, df).astype(float)
    pi = pi - used_exp.astype(float) * c_exp
    return pi


def apply_overflow_penalty(
    actions: np.ndarray,
    df: pd.DataFrame,
    capacity: int,
    overtime_mult: float | None = None,
    *,
    params: Mapping | None = None,
) -> np.ndarray:
    """Эскалации сверх capacity стоят overtime_mult × |pi_escalate|.

    Штрафуются САМЫЕ НЕВЫГОДНЫЕ эскалации (min gain = e_esc − e_ans):
    в овертайм уходят те, кого дешевле было бы ответить. Раньше штрафовались
    «лишние по порядку генерации», что занижало/завышало штраф случайно.
    overtime_mult по умолчанию из yaml (policy.overtime_mult), а не хардкод.
    """
    if overtime_mult is None:
        if params is not None:
            overtime_mult = float(params.get("policy", {}).get("overtime_mult", 2.0))
        else:
            overtime_mult = 2.0
    pi = np.where(actions == "answer", df["pi_answer"].to_numpy(), df["pi_escalate"].to_numpy()).astype(float)
    esc_idx = np.flatnonzero(actions == "escalate")
    if len(esc_idx) <= capacity:
        return pi
    e_ans = df["e_answer"].to_numpy(dtype=float)[esc_idx]
    e_esc = df["e_escalate"].to_numpy(dtype=float)[esc_idx]
    gain = e_esc - e_ans  # выигрыш эскалации vs ответа
    # Сортируем эскалации по gain ↓: первые `capacity` — штатные,
    # хвост (min gain) — овертайм.
    order = np.argsort(-gain, kind="stable")
    n_keep = int(capacity)
    extra = esc_idx[order[n_keep:]]
    pi[extra] = overtime_mult * df["pi_escalate"].to_numpy()[extra]
    return pi
