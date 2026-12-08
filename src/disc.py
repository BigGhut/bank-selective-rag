"""H8.3: дисклеймерный ярус answer_disc (RESEARCH §9i).

Ярус не меняет замороженный порог полного ответа. Для хеджированного
действия используется та же точка безразличия answer/escalate с
дисконтированным C_err_net и дополнительной стоимостью дисклеймера.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
import pandas as pd

from src.economics import answer_threshold, escalate_receives_s
from src.policies import policy_profit

DEFAULT_DISCLAIMER_TEXT = (
    "Это предварительный ответ по типовой карточке: он может не учитывать "
    "индивидуальные условия вашего договора. Проверьте информацию в приложении "
    "банка или уточните у оператора."
)


@dataclass(frozen=True)
class DiscConfig:
    lambda_reg: float
    s_disc_rub: float
    C_disc_rub: float


def disclaimer_enabled(params: Mapping) -> bool:
    """Флаг opt-in интеграции §9j; отсутствие секции трактуется как false."""
    block = params.get("disclaimer")
    return bool(block.get("enable", False)) if isinstance(block, Mapping) else False


def disclaimer_text(params: Mapping) -> str:
    """Русский текст дисклеймера из yaml; пустое значение — зарегистрированный default."""
    block = params.get("disclaimer")
    if isinstance(block, Mapping):
        raw = block.get("text")
        if raw is not None and str(raw).strip():
            return str(raw).strip()
    return DEFAULT_DISCLAIMER_TEXT


def disc_config(params: Mapping) -> DiscConfig:
    block = params.get("disclaimer")
    if not isinstance(block, Mapping):
        raise KeyError("config/params.yaml: отсутствует секция disclaimer")
    cfg = DiscConfig(
        lambda_reg=float(block["lambda_reg"]),
        s_disc_rub=float(block["s_disc_rub"]),
        C_disc_rub=float(block["C_disc_rub"]),
    )
    if not 0.0 <= cfg.lambda_reg <= 1.0:
        raise ValueError("disclaimer.lambda_reg должен быть в [0, 1]")
    if cfg.s_disc_rub < 0.0 or cfg.C_disc_rub < 0.0:
        raise ValueError("disclaimer: s_disc_rub и C_disc_rub должны быть >= 0")
    return cfg


def discounted_net(
    c_err_net: np.ndarray | float,
    c_err: float,
    lambda_reg: float,
) -> np.ndarray | float:
    """C_net_disc = λ·C_err + (1−λ)·C_err_net."""
    net = np.asarray(c_err_net, dtype=float)
    out = float(lambda_reg) * float(c_err) + (1.0 - float(lambda_reg)) * net
    return float(out) if out.ndim == 0 else out


def discounted_threshold(
    c_err_net: np.ndarray | float,
    params: Mapping,
    *,
    cfg: DiscConfig | None = None,
) -> np.ndarray | float:
    """τ_disc из той же формулы безразличия, что и полный ответ."""
    cfg = disc_config(params) if cfg is None else cfg
    s = float(params["savings"]["S_rub"])
    r = float(params["savings"]["R_rub"])
    c_h = float(params["operator"]["escalate_cost_rub"])
    c_err = float(params["error"]["C_err_rub"])
    c_ans = float(params["compute"]["C_answer_rub"])
    c_esc = float(params["compute"]["C_escalate_rub"])
    s_esc = escalate_receives_s(params)
    net_disc = discounted_net(c_err_net, c_err, cfg.lambda_reg)
    return answer_threshold(
        s=s - cfg.s_disc_rub,
        r=r,
        c_human_t=c_h,
        c_err_net_val=net_disc,
        c_answer=c_ans + cfg.C_disc_rub,
        c_escalate=c_esc,
        s_escalate=s_esc,
    )


def policy_profit_disc(df: pd.DataFrame, params: Mapping) -> np.ndarray:
    """Политика 2 с полосой answer_disc: полный порог не сдвигается."""
    cfg = disc_config(params)
    s = float(params["savings"]["S_rub"])
    r = float(params["savings"]["R_rub"])
    c_h = float(params["operator"]["escalate_cost_rub"])
    c_ans = float(params["compute"]["C_answer_rub"])
    c_esc = float(params["compute"]["C_escalate_rub"])
    s_esc = escalate_receives_s(params)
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
    taus_disc = np.asarray(discounted_threshold(nets, params, cfg=cfg), dtype=float)
    p_hat = df["p_hat"].to_numpy(dtype=float)
    answer = p_hat >= taus
    # min(τ_disc, τ_answer) делает полосу пустой, если τ_disc >= τ_answer.
    band_lo = np.minimum(taus_disc, taus)
    answer_disc = (~answer) & (p_hat >= band_lo)
    return np.where(answer, "answer", np.where(answer_disc, "answer_disc", "escalate"))


def realized_disc_profits(df: pd.DataFrame, params: Mapping) -> np.ndarray:
    """Прибыль answer_disc по истинному y; хвост C_disc платится всегда."""
    cfg = disc_config(params)
    s = float(params["savings"]["S_rub"])
    r = float(params["savings"]["R_rub"])
    c_err = float(params["error"]["C_err_rub"])
    c_ans = float(params["compute"]["C_answer_rub"])
    c_disc = cfg.C_disc_rub
    correct = df["correct"].to_numpy(dtype=bool)
    nets = df["c_err_net"].to_numpy(dtype=float)
    net_disc = discounted_net(nets, c_err, cfg.lambda_reg)
    win = (s - cfg.s_disc_rub + r) - c_ans - c_disc
    loss = -np.asarray(net_disc, dtype=float) - c_ans - c_disc
    return np.where(correct, win, loss)


def realized_tier_profit(actions: np.ndarray, df: pd.DataFrame, params: Mapping) -> np.ndarray:
    """pi_answer / pi_disc / pi_escalate без overtime."""
    actions = np.asarray(actions, dtype=object)
    pi = np.where(
        actions == "answer",
        df["pi_answer"].to_numpy(dtype=float),
        np.where(
            actions == "answer_disc",
            realized_disc_profits(df, params),
            df["pi_escalate"].to_numpy(dtype=float),
        ),
    )
    return np.asarray(pi, dtype=float)


def overtime_tier_profit(
    actions: np.ndarray,
    df: pd.DataFrame,
    capacity: int,
    params: Mapping,
) -> np.ndarray:
    """Overtime H8.3: хвост min-gain штрафуется; answer_disc не штрафуется."""
    pi = realized_tier_profit(actions, df, params)
    actions = np.asarray(actions, dtype=object)
    esc_idx = np.flatnonzero(actions == "escalate")
    if len(esc_idx) <= int(capacity):
        return pi
    e_ans = df["e_answer"].to_numpy(dtype=float)[esc_idx]
    e_esc = df["e_escalate"].to_numpy(dtype=float)[esc_idx]
    order = np.argsort(-(e_esc - e_ans), kind="stable")
    extra = esc_idx[order[int(capacity) :]]
    mult = float(params["policy"]["overtime_mult"])
    pi[extra] = mult * df["pi_escalate"].to_numpy(dtype=float)[extra]
    return pi


def paired_bootstrap_delta(
    base_profit: np.ndarray,
    tier_profit: np.ndarray,
    *,
    n_boot: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Парный bootstrap: один и тот же индекс ресемплируется для обеих политик."""
    base = np.asarray(base_profit, dtype=float)
    tier = np.asarray(tier_profit, dtype=float)
    if base.shape != tier.shape or base.ndim != 1:
        raise ValueError("base_profit и tier_profit должны быть векторами одной длины")
    rng = np.random.default_rng(int(seed))
    n = len(base)
    deltas = np.empty(int(n_boot), dtype=float)
    for i in range(int(n_boot)):
        idx = rng.integers(0, n, n)
        deltas[i] = float(tier[idx].mean() - base[idx].mean())
    lo, hi = np.quantile(deltas, [alpha / 2.0, 1.0 - alpha / 2.0])
    return {
        "delta": float(tier.mean() - base.mean()),
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "p_delta_lt_zero": float(np.mean(deltas < 0.0)),
        "n_boot": int(n_boot),
        "seed": int(seed),
    }


def tier_metrics(actions: np.ndarray, df: pd.DataFrame) -> dict[str, float | int]:
    """Метрики яруса; ошибки считаются по истинному y."""
    actions = np.asarray(actions, dtype=object)
    if actions.shape[0] != len(df):
        raise ValueError("actions и df разной длины")
    correct = df["correct"].to_numpy(dtype=bool)
    answer = actions == "answer"
    disc = actions == "answer_disc"
    esc = actions == "escalate"
    answered = answer | disc
    return {
        "n": int(len(df)),
        "n_answer": int(answer.sum()),
        "n_answer_disc": int(disc.sum()),
        "n_escalate": int(esc.sum()),
        "coverage_total": float(answered.mean()),
        "error_full": float(1.0 - correct[answer].mean()) if answer.any() else float("nan"),
        "error_disc": float(1.0 - correct[disc].mean()) if disc.any() else float("nan"),
        "error_answered_raw": float(1.0 - correct[answered].mean()) if answered.any() else float("nan"),
    }
