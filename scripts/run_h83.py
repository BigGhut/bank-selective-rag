"""H8.3: дисклеймерный ярус на синтетическом потоке. Пишет только h83_*."""

from __future__ import annotations

import copy
import hashlib
import json
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.console import ensure_utf8_stdout  # noqa: E402
from src.disc import (  # noqa: E402
    discounted_threshold,
    overtime_tier_profit,
    paired_bootstrap_delta,
    policy_profit_disc,
    realized_tier_profit,
    tier_metrics,
)
from src.economics import thresholds_by_risk  # noqa: E402
from src.metrics import _json_safe  # noqa: E402
from src.policies import apply_overflow_penalty, policy_profit  # noqa: E402
from src.stream import generate_stream  # noqa: E402

ensure_utf8_stdout()

OUT_JSON = ROOT / "reports" / "h83_disc.json"
OUT_CSV = ROOT / "reports" / "h83_per_query.csv"
STATUS = ROOT / "reports" / "h83_disc.status"

# Заморожено в RESEARCH.md §9i до первого прогона.
BASE_FROZEN = {
    "n_answer": 1577,
    "n_escalate": 423,
    "coverage": 0.7885,
    "error_full": 0.2675967025998732,
    "profit_realized": 39.345,
    "overtime": 36.147,
}
CRITERIA = {
    "coverage_min": 0.8085,
    "error_full_max": 0.2675967025998732,
    "error_disc_max": 0.50,
    "escalate_max": 393,
    "overtime_min": 36.147,
    "control_changes_max": 0,
}
SENS_LAMBDAS = (0.25, 0.50, 0.75, 1.00)
SENS_S_DISC = (0.0, 10.0)


def _hash_params(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _base_profit(actions: np.ndarray, df: pd.DataFrame) -> np.ndarray:
    return np.where(
        np.asarray(actions, dtype=object) == "answer",
        df["pi_answer"].to_numpy(dtype=float),
        df["pi_escalate"].to_numpy(dtype=float),
    )


def _check_baseline(base: dict) -> None:
    for key, expected in BASE_FROZEN.items():
        actual = float(base[key])
        if not np.isclose(actual, float(expected), rtol=0.0, atol=1e-9):
            raise RuntimeError(
                f"H8.3 baseline drift: {key}={actual!r}, ожидалось {expected!r}. "
                "Протокол RESEARCH §9i не воспроизводится; отчёт не пишется."
            )


def _risk_table(df: pd.DataFrame, actions: np.ndarray, params: dict) -> list[dict]:
    p_hat = df["p_hat"].to_numpy(dtype=float)
    correct = df["correct"].to_numpy(dtype=bool)
    taus = thresholds_by_risk(params)
    taus_disc = np.asarray(discounted_threshold(df["c_err_net"].to_numpy(dtype=float), params))
    rows = []
    for risk, idx in df.groupby("risk", sort=True).groups.items():
        pos = np.asarray(list(idx), dtype=int)
        mask = np.asarray(actions, dtype=object)[pos] == "answer_disc"
        rows.append(
            {
                "risk": str(risk),
                "n": int(len(pos)),
                "n_answer_disc": int(mask.sum()),
                "tau_answer": float(taus[str(risk)]),
                "tau_disc": float(np.median(taus_disc[pos])),
                "p_hat_min": float(p_hat[pos].min()),
                "p_hat_max": float(p_hat[pos].max()),
                "error_disc": (
                    float(1.0 - correct[pos][mask].mean()) if bool(mask.any()) else None
                ),
            }
        )
    return rows


def _sensitivity(df: pd.DataFrame, params: dict, base_profit: np.ndarray) -> list[dict]:
    rows = []
    for lam in SENS_LAMBDAS:
        for s_disc in SENS_S_DISC:
            local = copy.deepcopy(params)
            local["disclaimer"]["lambda_reg"] = float(lam)
            local["disclaimer"]["s_disc_rub"] = float(s_disc)
            actions = policy_profit_disc(df, local)
            metrics = tier_metrics(actions, df)
            prof = realized_tier_profit(actions, df, local)
            rows.append(
                {
                    "lambda_reg": float(lam),
                    "s_disc_rub": float(s_disc),
                    "C_disc_rub": float(local["disclaimer"]["C_disc_rub"]),
                    "coverage_total": metrics["coverage_total"],
                    "n_answer_disc": metrics["n_answer_disc"],
                    "n_escalate": metrics["n_escalate"],
                    "delta_profit_point": float(prof.mean() - base_profit.mean()),
                }
            )
    return rows


def main() -> None:
    if OUT_JSON.exists() or OUT_CSV.exists():
        raise SystemExit(
            "H8.3 report already exists: h83_disc.json/h83_per_query.csv не перезаписываются."
        )
    STATUS.write_text("RUNNING\n", encoding="utf-8")
    params = yaml.safe_load((ROOT / "config" / "params.yaml").read_text(encoding="utf-8"))
    n = int(params["stream"]["n_contacts"])
    seed = int(params["seed"])
    cap = int(np.floor(float(params["policy"]["tight_capacity_share"]) * n))
    df = generate_stream(params, n=n, seed=seed)

    base_actions = policy_profit(df, params)
    tier_actions = policy_profit_disc(df, params)
    base_profit = _base_profit(base_actions, df)
    tier_profit = realized_tier_profit(tier_actions, df, params)
    base_metrics = tier_metrics(base_actions, df)
    tier_metrics_ = tier_metrics(tier_actions, df)
    base = {
        **base_metrics,
        "coverage": float(base_metrics["coverage_total"]),
        "profit_realized": float(base_profit.mean()),
        "profit_expected": float(
            np.where(base_actions == "answer", df["e_answer"], df["e_escalate"]).mean()
        ),
        "overtime": float(apply_overflow_penalty(base_actions, df, cap, params=params).mean()),
    }
    _check_baseline(base)

    boot = paired_bootstrap_delta(
        base_profit,
        tier_profit,
        n_boot=int(params["policy"]["n_boot"]),
        seed=seed,
    )
    tier_ot = float(overtime_tier_profit(tier_actions, df, cap, params).mean())
    base_ot = float(base["overtime"])

    control_params = copy.deepcopy(params)
    control_params["disclaimer"]["lambda_reg"] = 0.0
    control_actions = policy_profit_disc(df, control_params)
    control_changes = int((control_actions != base_actions).sum())

    answer_set_identical = bool(
        np.array_equal(base_actions == "answer", tier_actions == "answer")
    )
    checks = {
        "a_coverage": {
            "value": float(tier_metrics_["coverage_total"]),
            "threshold": CRITERIA["coverage_min"],
            "passed": bool(tier_metrics_["coverage_total"] >= CRITERIA["coverage_min"]),
        },
        "b_full_tier_error": {
            "value": float(tier_metrics_["error_full"]),
            "threshold": CRITERIA["error_full_max"],
            "answer_set_identical": answer_set_identical,
            "passed": bool(
                answer_set_identical
                and tier_metrics_["error_full"] <= CRITERIA["error_full_max"]
            ),
        },
        "c_disc_error": {
            "value": tier_metrics_["error_disc"],
            "threshold": CRITERIA["error_disc_max"],
            "passed": bool(
                tier_metrics_["n_answer_disc"] > 0
                and np.isfinite(tier_metrics_["error_disc"])
                and tier_metrics_["error_disc"] <= CRITERIA["error_disc_max"]
            ),
        },
        "d_profit": {
            "value": boot["delta"],
            "ci_lo": boot["ci_lo"],
            "ci_hi": boot["ci_hi"],
            "p_delta_lt_zero": boot["p_delta_lt_zero"],
            "passed": bool(boot["delta"] >= 0.0 and boot["ci_lo"] > 0.0),
        },
        "e_escalations": {
            "value": int(tier_metrics_["n_escalate"]),
            "threshold": CRITERIA["escalate_max"],
            "passed": bool(tier_metrics_["n_escalate"] <= CRITERIA["escalate_max"]),
        },
        "f_lambda_zero_control": {
            "value": int(control_changes),
            "threshold": CRITERIA["control_changes_max"],
            "passed": bool(control_changes == CRITERIA["control_changes_max"]),
        },
        "g_overtime": {
            "value": float(tier_ot),
            "threshold": CRITERIA["overtime_min"],
            "passed": bool(tier_ot >= CRITERIA["overtime_min"]),
        },
    }
    failed = [name for name, item in checks.items() if not item["passed"]]
    hard_reject = bool(
        not checks["a_coverage"]["passed"]
        or not checks["b_full_tier_error"]["passed"]
        or not checks["c_disc_error"]["passed"]
        or boot["delta"] < 0.0
        or control_changes > 0
    )
    accept = not failed

    report = {
        "protocol": "H8.3",
        "protocol_ref": "RESEARCH.md §9i",
        "registered_on": "2026-11-30",
        "stream": {"n": n, "seed": seed, "tight_capacity": cap},
        "disclaimer": {
            "lambda_reg": float(params["disclaimer"]["lambda_reg"]),
            "s_disc_rub": float(params["disclaimer"]["s_disc_rub"]),
            "C_disc_rub": float(params["disclaimer"]["C_disc_rub"]),
            "enable_default": bool(params["disclaimer"]["enable"]),
        },
        "params_sha256": _hash_params(ROOT / "config" / "params.yaml"),
        "baseline_policy2": {
            "n_answer": int(base["n_answer"]),
            "n_escalate": int(base["n_escalate"]),
            "coverage": float(base["coverage_total"]),
            "error_full": float(base["error_full"]),
            "profit_realized": float(base["profit_realized"]),
            "profit_expected": float(base["profit_expected"]),
            "overtime": base_ot,
        },
        "tier": {
            "n_answer": int(tier_metrics_["n_answer"]),
            "n_answer_disc": int(tier_metrics_["n_answer_disc"]),
            "n_escalate": int(tier_metrics_["n_escalate"]),
            "coverage_total": float(tier_metrics_["coverage_total"]),
            "error_full": float(tier_metrics_["error_full"]),
            "error_disc": tier_metrics_["error_disc"],
            "error_answered_raw": float(tier_metrics_["error_answered_raw"]),
            "profit_realized": float(tier_profit.mean()),
            "delta_profit": boot["delta"],
            "bootstrap": boot,
            "overtime": tier_ot,
        },
        "criteria": checks,
        "failed": failed,
        "hard_reject": hard_reject,
        "accept": bool(accept),
        "control_lambda_zero": {"n_action_changes": int(control_changes)},
        "per_risk": _risk_table(df, tier_actions, params),
        "sensitivity": _sensitivity(df, params, base_profit),
        "answer_thresholds": {k: float(v) for k, v in thresholds_by_risk(params).items()},
    }
    OUT_JSON.write_text(json.dumps(_json_safe(report), ensure_ascii=False, indent=2), encoding="utf-8")
    per_query = pd.DataFrame(
        {
            "row": np.arange(n, dtype=int),
            "risk": df["risk"].to_numpy(),
            "p_hat": df["p_hat"].to_numpy(dtype=float),
            "correct": df["correct"].to_numpy(dtype=bool),
            "base_action": np.asarray(base_actions, dtype=object),
            "tier_action": np.asarray(tier_actions, dtype=object),
            "changed": np.asarray(base_actions, dtype=object)
            != np.asarray(tier_actions, dtype=object),
            "pi_base": base_profit,
            "pi_tier": tier_profit,
        }
    )
    per_query.to_csv(OUT_CSV, index=False)
    STATUS.write_text("OK\n", encoding="utf-8")
    print(
        f"h83: coverage={report['tier']['coverage_total']:.4f} "
        f"disc={report['tier']['n_answer_disc']} escalations={report['tier']['n_escalate']} "
        f"delta={boot['delta']:+.3f} CI=[{boot['ci_lo']:.3f}; {boot['ci_hi']:.3f}] "
        f"failed={failed} hard_reject={hard_reject} accept={accept}",
        flush=True,
    )


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception:
        STATUS.write_text("FAIL\n" + traceback.format_exc(), encoding="utf-8")
        raise
