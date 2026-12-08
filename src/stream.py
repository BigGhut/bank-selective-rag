"""Синтетический поток обращений (RESEARCH §7.1)."""

from __future__ import annotations

from typing import Mapping

import warnings

import numpy as np
import pandas as pd

from src.economics import (
    c_err_net,
    escalate_receives_s,
    expected_profit_answer,
    expected_profit_escalate,
)


def generate_stream(params: Mapping, n: int | None = None, seed: int | None = None) -> pd.DataFrame:
    rng = np.random.default_rng(int(params["seed"] if seed is None else seed))
    n = int(params["stream"]["n_contacts"] if n is None else n)
    unknown = float(params["stream"]["unknown_share"])
    mix = params["stream"]["risk_mix"]
    if "unknown" in mix:
        warnings.warn(
            "config risk_mix['unknown'] игнорируется: доля unknown задаётся "
            "только stream.unknown_share. Удалите ключ 'unknown' из risk_mix.",
            UserWarning,
            stacklevel=2,
        )
    labels = ["A", "B", "C", "D"]
    p = np.array([float(mix[k]) for k in labels], dtype=float)
    p = p / p.sum()

    is_unknown = rng.random(n) < unknown
    risk = rng.choice(labels, size=n, p=p)
    risk = np.where(is_unknown, "unknown", risk)

    stream_cfg = params.get("stream", {})
    base = stream_cfg.get(
        "base_accuracy",
        {"A": 0.82, "B": 0.70, "C": 0.58, "D": 0.40, "unknown": 0.28},
    )
    p_hat_noise_std = float(stream_cfg.get("p_hat_noise_std", 0.08))
    p_true_scale = float(stream_cfg.get("p_true_scale", 0.95))
    p_true_shift = float(stream_cfg.get("p_true_shift", 0.02))
    p_exp_noise_std = float(stream_cfg.get("p_exp_noise_std", 0.02))

    base_map = {str(k): float(v) for k, v in base.items()}
    base_vals = np.array([base_map[r] for r in risk], dtype=float)
    p_hat = np.clip(base_vals + rng.normal(0, p_hat_noise_std, n), 0.02, 0.98)
    p_true = np.clip(p_hat * p_true_scale + p_true_shift, 0.02, 0.98)
    correct = rng.random(n) < p_true
    # «дорогой» скорер: ORACLE UPPER BOUND — смешивает p_true, недоступную
    # реальному скореру. Политика 5 обязана вычитать C_exp за каждый вызов
    # (см. dynamic_profit) и интерпретироваться как верхняя граница.
    p_exp = np.clip(0.5 * p_hat + 0.5 * p_true + rng.normal(0, p_exp_noise_std, n), 0.02, 0.98)

    s = float(params["savings"]["S_rub"])
    r = float(params["savings"]["R_rub"])
    c_human = float(params["operator"]["escalate_cost_rub"])
    c_err = float(params["error"]["C_err_rub"])
    c_churn = float(params["error"]["C_churn_rub"])
    c_ans = float(params["compute"]["C_answer_rub"])
    c_esc = float(params["compute"]["C_escalate_rub"])
    c_reg_map = {str(k): float(v) for k, v in params["error"]["C_reg_by_risk"].items()}
    default_c_reg = float(c_reg_map.get("D", 200.0))

    c_regs = np.array([c_reg_map.get(str(rk), default_c_reg) for rk in risk], dtype=float)
    missing = sorted({str(rk) for rk in risk if str(rk) not in c_reg_map})
    if missing:
        warnings.warn(
            f"risk без явного C_reg {missing}: применён fallback D={default_c_reg}. "
            "Добавьте вес в error.C_reg_by_risk.",
            UserWarning,
            stacklevel=2,
        )
    nets = c_err_net(c_err, c_regs, c_churn)
    s_esc = escalate_receives_s(params)
    e_ans = expected_profit_answer(p_hat, s=s, r=r, c_err_net_val=nets, c_answer=c_ans)
    e_esc = expected_profit_escalate(c_human_t=c_human, c_escalate=c_esc, s_escalate=s_esc)
    realized_ans = np.where(correct, (s + r) - c_ans, -nets - c_ans)
    realized_esc = np.full(n, -c_human - c_esc + s_esc)

    return pd.DataFrame(
        {
            "risk": risk,
            "p_hat": p_hat,
            "p_exp": p_exp,
            "p_true": p_true,
            "correct": correct,
            "c_err_net": nets,
            "e_answer": e_ans,
            "e_escalate": e_esc,
            "pi_answer": realized_ans,
            "pi_escalate": realized_esc,
        }
    )


def realized_profit(actions: np.ndarray, df: pd.DataFrame) -> np.ndarray:
    return np.where(actions == "answer", df["pi_answer"].to_numpy(), df["pi_escalate"].to_numpy())
