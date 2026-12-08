"""Ожидаемая прибыль на обращение и порог answer vs escalate (§6.2–6.3)."""

from __future__ import annotations

import warnings
from typing import Mapping

import numpy as np


def c_err_net(c_err: float, c_reg: float | np.ndarray, c_churn: float) -> float | np.ndarray:
    return c_err + c_reg + c_churn


def answer_threshold(
    *,
    s: float,
    r: float,
    c_human_t: float,
    c_err_net_val: float | np.ndarray,
    c_answer: float,
    c_escalate: float,
    s_escalate: float = 0.0,
) -> float | np.ndarray:
    """Точка безразличия p*: EP_answer(p*) == EP_escalate.

    EP_answer(p) = p·(S+R) − (1−p)·C_err_net − C_answer
    EP_escalate  = −C_human·t − C_escalate + S_escalate

    S_escalate = 0 в текущей модели. S_escalate = S, если флаг
    savings.escalate_receives_S: оператор тоже закрывает обращение.

    p* = (C_err_net + C_answer − C_human·t − C_escalate + S_escalate)
         / (S + R + C_err_net)

    Знак при C_human·t в числителе — минус: дороже оператор, тем ниже
    уверенность, с которой ответ уже выгоднее эскалации. Правило
    «answer при p ≥ p*» предполагает положительный знаменатель
    (прибыль ответа растёт с p). Если p* вне [0, 1] или знаменатель ≤ 0,
    порог клипуется в [0, 1] и пишется предупреждение.
    """
    array_mode = isinstance(c_err_net_val, np.ndarray)
    net = np.asarray(c_err_net_val, dtype=float)
    num = net + c_answer - c_human_t - c_escalate + s_escalate
    den = s + r + net
    invalid = den <= 0
    with np.errstate(divide="ignore", invalid="ignore"):
        raw = np.where(invalid, 1.0, num / np.where(invalid, 1.0, den))
    outside = (~invalid) & ((raw < 0.0) | (raw > 1.0))
    clipped = np.clip(raw, 0.0, 1.0)
    if bool(np.any(invalid) or np.any(outside)):
        warnings.warn(
            "answer_threshold: p* вне [0, 1] или знаменатель S+R+C_err_net ≤ 0; "
            "порог клипован в [0, 1].",
            UserWarning,
            stacklevel=2,
        )
    if not array_mode:
        return float(np.asarray(clipped).reshape(-1)[0])
    return clipped


def chow_threshold(
    *,
    s: float,
    c_human_t: float,
    c_err: float,
    c_answer: float,
    c_escalate: float,
) -> float:
    """Предел C_reg = 0, R = 0: та же точка безразличия p*."""
    return float(
        answer_threshold(
            s=s,
            r=0.0,
            c_human_t=c_human_t,
            c_err_net_val=c_err,
            c_answer=c_answer,
            c_escalate=c_escalate,
        )
    )


def expected_profit_answer(
    p_correct: float | np.ndarray,
    *,
    s: float,
    r: float,
    c_err_net_val: float | np.ndarray,
    c_answer: float,
) -> float | np.ndarray:
    return p_correct * (s + r) - (1.0 - p_correct) * c_err_net_val - c_answer


def expected_profit_escalate(
    *, c_human_t: float, c_escalate: float, s_escalate: float = 0.0
) -> float:
    """Плата за оператора только здесь. S_escalate по умолчанию 0."""
    return -c_human_t - c_escalate + s_escalate


def choose_action(
    p_correct: float,
    *,
    s: float,
    r: float,
    c_human_t: float,
    c_err_net_val: float,
    c_answer: float,
    c_escalate: float,
    force_escalate: bool = False,
) -> str:
    if force_escalate:
        return "escalate"
    tau = answer_threshold(
        s=s,
        r=r,
        c_human_t=c_human_t,
        c_err_net_val=c_err_net_val,
        c_answer=c_answer,
        c_escalate=c_escalate,
    )
    return "answer" if p_correct >= tau else "escalate"


def profit_of_action(
    action: str,
    p_correct: float,
    *,
    s: float,
    r: float,
    c_human_t: float,
    c_err_net_val: float,
    c_answer: float,
    c_escalate: float,
) -> float:
    if action == "answer":
        return expected_profit_answer(
            p_correct,
            s=s,
            r=r,
            c_err_net_val=c_err_net_val,
            c_answer=c_answer,
        )
    return expected_profit_escalate(c_human_t=c_human_t, c_escalate=c_escalate)


def escalate_receives_s(params: Mapping) -> float:
    """S, которое добавляется к эскалации, либо 0, если флаг выключен."""
    if not bool(params.get("savings", {}).get("escalate_receives_S", False)):
        return 0.0
    return float(params["savings"]["S_rub"])


def thresholds_by_risk(
    params: Mapping,
) -> dict[str, float]:
    s = float(params["savings"]["S_rub"])
    r = float(params["savings"]["R_rub"])
    c_human_t = float(params["operator"]["escalate_cost_rub"])
    c_err = float(params["error"]["C_err_rub"])
    c_churn = float(params["error"]["C_churn_rub"])
    c_answer = float(params["compute"]["C_answer_rub"])
    c_escalate = float(params["compute"]["C_escalate_rub"])
    s_esc = escalate_receives_s(params)
    out: dict[str, float] = {}
    for risk, c_reg in params["error"]["C_reg_by_risk"].items():
        net = c_err_net(c_err, float(c_reg), c_churn)
        out[str(risk)] = float(
            answer_threshold(
                s=s,
                r=r,
                c_human_t=c_human_t,
                c_err_net_val=net,
                c_answer=c_answer,
                c_escalate=c_escalate,
                s_escalate=s_esc,
            )
        )
    return out
