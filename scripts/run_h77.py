"""Этап 6: диагностика H7.7.1–3. Пишет reports/h77_*.json|csv, не трогает experiment.json."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
REPORTS = ROOT / "reports"

from src.console import ensure_utf8_stdout  # noqa: E402

ensure_utf8_stdout()

from scripts.run_experiment import profit_vs_tau  # noqa: E402
from src.calibrate import (  # noqa: E402
    apply_temperature,
    binary_nll,
    calib_test_indices,
    fit_temperature,
)
from src.economics import thresholds_by_risk  # noqa: E402
from src.metrics import bootstrap_mean_ci, coverage, ece, selective_error  # noqa: E402
from src.policies import (  # noqa: E402
    policy_conformal_full,
    policy_conformal_milp,
    policy_milp,
    policy_per_risk_tau,
)
from src.stream import generate_stream, realized_profit  # noqa: E402

TIGHT = 0.15
MULTISEED_N = 800
MULTISEED_SEEDS = (1, 7, 11, 99)


def load_params() -> dict:
    with (ROOT / "config" / "params.yaml").open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def tight_cap(n: int) -> int:
    return int(math.floor(TIGHT * n))


def gap_at_opt(tau_df: pd.DataFrame) -> tuple[float, float, float]:
    i = int(tau_df["profit"].idxmax())
    row = tau_df.iloc[i]
    return float(row["tau"]), float(row["profit"]), float(row["gap_calibration"])


def run_h772(params: dict, n: int = 2000, seed: int = 42) -> dict:
    df = generate_stream(params, n=n, seed=seed)
    calib_frac = float(params["policy"]["calib_frac"])
    calib, test = calib_test_indices(len(df), calib_frac, seed)
    t_star, nll_cal = fit_temperature(
        df["p_hat"].to_numpy()[calib], df["correct"].to_numpy()[calib]
    )
    df_cal = apply_temperature(df, t_star, params)
    y_test = df["correct"].to_numpy()[test]
    p_raw_test = df["p_hat"].to_numpy()[test]
    p_cal_test = df_cal["p_hat"].to_numpy()[test]
    tau_raw = profit_vs_tau(df, params)
    tau_cal = profit_vs_tau(df_cal, params)
    tau_r, profit_r, gap_r = gap_at_opt(tau_raw)
    tau_c, profit_c, gap_c = gap_at_opt(tau_cal)
    out = {
        "T": round(t_star, 6),
        "nll_calib": round(nll_cal, 6),
        "nll_test_raw": round(binary_nll(p_raw_test, y_test), 6),
        "nll_test_cal": round(binary_nll(p_cal_test, y_test), 6),
        "ece_full_raw": round(ece(df["p_hat"].to_numpy(), df["correct"].to_numpy()), 6),
        "ece_full_cal": round(ece(df_cal["p_hat"].to_numpy(), df_cal["correct"].to_numpy()), 6),
        "ece_test_raw": round(ece(p_raw_test, y_test), 6),
        "ece_test_cal": round(ece(p_cal_test, y_test), 6),
        "tau_raw": round(tau_r, 4),
        "profit_raw": round(profit_r, 4),
        "gap_raw": round(gap_r, 4),
        "tau_cal": round(tau_c, 4),
        "profit_cal": round(profit_c, 4),
        "gap_cal": round(gap_c, 4),
        "gap_abs_raw": round(abs(gap_r), 4),
        "gap_abs_cal": round(abs(gap_c), 4),
        "pass_ece": bool(ece(p_cal_test, y_test) < 0.01),
        "pass_gap": bool(abs(gap_c) <= 1.0),
        "pass_profit": bool(profit_c > 39.56),
    }
    # test-only gap at opt tau fitted on test curve
    tau_test_raw = profit_vs_tau(df.iloc[test].reset_index(drop=True), params)
    tau_test_cal = profit_vs_tau(df_cal.iloc[test].reset_index(drop=True), params)
    _, _, gap_tr = gap_at_opt(tau_test_raw)
    _, profit_tc, gap_tc = gap_at_opt(tau_test_cal)
    out["profit_test_cal"] = round(profit_tc, 4)
    out["gap_test_raw"] = round(gap_tr, 4)
    out["gap_test_cal"] = round(gap_tc, 4)

    multi = []
    for s in MULTISEED_SEEDS:
        d = generate_stream(params, n=MULTISEED_N, seed=s)
        c_idx, _ = calib_test_indices(len(d), calib_frac, s)
        t_s, _ = fit_temperature(d["p_hat"].to_numpy()[c_idx], d["correct"].to_numpy()[c_idx])
        d_cal = apply_temperature(d, t_s, params)
        pr = float(profit_vs_tau(d, params)["profit"].max())
        pc = float(profit_vs_tau(d_cal, params)["profit"].max())
        multi.append({"seed": s, "T": round(t_s, 4), "profit_raw": round(pr, 4), "profit_cal": round(pc, 4)})
    out["multiseed"] = multi
    out["multiseed_mean_raw"] = round(float(np.mean([m["profit_raw"] for m in multi])), 4)
    out["multiseed_mean_cal"] = round(float(np.mean([m["profit_cal"] for m in multi])), 4)
    out["pass_multiseed"] = bool(out["multiseed_mean_cal"] >= out["multiseed_mean_raw"])
    out["verdict"] = (
        "accept"
        if out["pass_ece"] and out["pass_gap"] and out["pass_profit"] and out["pass_multiseed"]
        else "reject"
    )
    return out


def _answer_share(actions: np.ndarray, risk: np.ndarray, labels: list[str]) -> float:
    m = np.isin(risk, labels)
    if not np.any(m):
        return float("nan")
    return float((actions[m] == "answer").mean())


def run_h771(params: dict, n: int = 2000, seed: int = 42, *, use_cal: bool = True) -> dict:
    df = generate_stream(params, n=n, seed=seed)
    calib_frac = float(params["policy"]["calib_frac"])
    if use_cal:
        calib, _ = calib_test_indices(len(df), calib_frac, seed)
        t_star, _ = fit_temperature(
            df["p_hat"].to_numpy()[calib], df["correct"].to_numpy()[calib]
        )
        df = apply_temperature(df, t_star, params)
    else:
        t_star = 1.0
    cap = tight_cap(len(df))
    a_pr, taus = policy_per_risk_tau(df, params, capacity=cap, calib_frac=calib_frac, seed=seed)
    a_milp = policy_milp(df, params, capacity=cap)
    pi_pr = realized_profit(a_pr, df)
    pi_m = realized_profit(a_milp, df)
    mean_pr, lo_pr, hi_pr = bootstrap_mean_ci(pi_pr, n_boot=1000, seed=42)
    mean_m, lo_m, hi_m = bootstrap_mean_ci(pi_m, n_boot=1000, seed=42)
    risk = df["risk"].to_numpy()
    chow = {k: round(v, 4) for k, v in thresholds_by_risk(params).items()}
    out = {
        "T": round(t_star, 6),
        "use_cal": use_cal,
        "taus": {k: round(v, 4) for k, v in taus.items()},
        "chow_tau": chow,
        "n_escalate_per_risk": int((a_pr == "escalate").sum()),
        "n_escalate_milp": int((a_milp == "escalate").sum()),
        "capacity": cap,
        "profit_per_risk": round(mean_pr, 4),
        "ci_per_risk": [round(lo_pr, 4), round(hi_pr, 4)],
        "profit_milp": round(mean_m, 4),
        "ci_milp": [round(lo_m, 4), round(hi_m, 4)],
        "gap_vs_milp": round(mean_pr - mean_m, 4),
        "ci_overlap": not (hi_pr < lo_m or hi_m < lo_pr),
        "answer_AB": round(_answer_share(a_pr, risk, ["A", "B"]), 4),
        "answer_Dunk": round(_answer_share(a_pr, risk, ["D", "unknown"]), 4),
        "pass_point_gap": bool(mean_pr >= 38.33 + 3.0),
        "pass_capacity": bool(int((a_pr == "escalate").sum()) <= cap),
        "pass_shares": bool(
            _answer_share(a_pr, risk, ["A", "B"]) >= 0.90
            and _answer_share(a_pr, risk, ["D", "unknown"]) <= 0.20
        ),
    }
    multi_gaps = []
    for s in MULTISEED_SEEDS:
        d = generate_stream(params, n=MULTISEED_N, seed=s)
        if use_cal:
            c_idx, _ = calib_test_indices(len(d), calib_frac, s)
            t_s, _ = fit_temperature(d["p_hat"].to_numpy()[c_idx], d["correct"].to_numpy()[c_idx])
            d = apply_temperature(d, t_s, params)
        cap_s = tight_cap(len(d))
        a_s, _ = policy_per_risk_tau(d, params, capacity=cap_s, calib_frac=calib_frac, seed=s)
        a_ms = policy_milp(d, params, capacity=cap_s)
        multi_gaps.append(
            float(realized_profit(a_s, d).mean()) - float(realized_profit(a_ms, d).mean())
        )
    out["multiseed_gaps"] = [round(g, 4) for g in multi_gaps]
    out["multiseed_mean_gap"] = round(float(np.mean(multi_gaps)), 4)
    out["pass_multiseed_gap"] = bool(float(np.mean(multi_gaps)) >= 1.5)
    out["verdict"] = (
        "accept"
        if out["pass_point_gap"]
        and out["pass_capacity"]
        and (not out["ci_overlap"] or out["pass_multiseed_gap"])
        else "reject"
    )
    return out


def run_h773(params: dict, n: int = 2000, seed: int = 42, *, use_cal: bool = True) -> dict:
    df = generate_stream(params, n=n, seed=seed)
    calib_frac = float(params["policy"]["calib_frac"])
    if use_cal:
        calib, _ = calib_test_indices(len(df), calib_frac, seed)
        t_star, _ = fit_temperature(
            df["p_hat"].to_numpy()[calib], df["correct"].to_numpy()[calib]
        )
        df = apply_temperature(df, t_star, params)
    else:
        t_star = 1.0
    cap_test = tight_cap(int(round((1.0 - calib_frac) * n)))
    a_hyb, tau_hyb, mask = policy_conformal_milp(
        df, params, calib_frac=calib_frac, seed=seed, capacity=cap_test
    )
    a_cf, tau_cf, mask_cf = policy_conformal_full(
        df, params, calib_frac=calib_frac, seed=seed
    )
    assert np.array_equal(mask, mask_cf)
    m = np.asarray(mask)
    a_h = np.asarray(a_hyb)[m]
    a_c = np.asarray(a_cf)[m]
    pi_h = realized_profit(a_hyb, df)[m]
    pi_c = realized_profit(a_cf, df)[m]
    y = df["correct"].to_numpy()[m]
    alpha = float(params["policy"]["conformal_alpha"])
    cov_h = coverage(a_h)
    cov_c = coverage(a_c)
    sel_h = selective_error(a_h, y)
    profit_h = float(pi_h.mean())
    profit_c = float(pi_c.mean())
    out = {
        "T": round(t_star, 6),
        "use_cal": use_cal,
        "tau_hybrid": round(tau_hyb, 4),
        "tau_conformal": round(tau_cf, 4),
        "n_test": int(m.sum()),
        "capacity_test": cap_test,
        "coverage_hybrid": round(cov_h, 4),
        "coverage_conformal": round(cov_c, 4),
        "sel_err_hybrid": None if np.isnan(sel_h) else round(sel_h, 4),
        "profit_hybrid": round(profit_h, 4),
        "profit_conformal": round(profit_c, 4),
        "n_escalate_test_hybrid": int((a_h == "escalate").sum()),
        "pass_sel_err": bool(not np.isnan(sel_h) and sel_h <= alpha),
        "pass_profit_pos": bool(profit_h > 0.0),
        "pass_vs_conformal": bool(profit_h > -47.66),
        "pass_coverage_band": bool(0.029 < cov_h < 0.85),
    }
    out["verdict"] = (
        "accept"
        if out["pass_sel_err"]
        and out["pass_profit_pos"]
        and out["pass_vs_conformal"]
        and out["pass_coverage_band"]
        else "reject"
    )
    return out


def main() -> None:
    params = load_params()
    REPORTS.mkdir(exist_ok=True)
    h772 = run_h772(params)
    h771 = run_h771(params, use_cal=True)
    h771_raw = run_h771(params, use_cal=False)
    h773 = run_h773(params, use_cal=True)
    h773_raw = run_h773(params, use_cal=False)
    payload = {
        "h772": h772,
        "h771": h771,
        "h771_raw_p_hat": h771_raw,
        "h773": h773,
        "h773_raw_p_hat": h773_raw,
    }
    (REPORTS / "h77_temperature.json").write_text(
        json.dumps(h772, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (REPORTS / "h77_hybrid.json").write_text(
        json.dumps({"cal": h773, "raw": h773_raw}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    rows = [{"risk": k, "tau_learned": v, "tau_chow": h771["chow_tau"].get(k)} for k, v in h771["taus"].items()]
    pd.DataFrame(rows).to_csv(REPORTS / "h77_per_risk.csv", index=False)
    (REPORTS / "h77_per_risk.json").write_text(
        json.dumps({"cal": h771, "raw": h771_raw}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (REPORTS / "h77_summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(
        {
            "h772": h772["verdict"],
            "h771": h771["verdict"],
            "h773": h773["verdict"],
            "T": h772["T"],
            "ece_test_cal": h772["ece_test_cal"],
            "gap_cal": h772["gap_cal"],
            "profit_cal": h772["profit_cal"],
            "profit_per_risk": h771["profit_per_risk"],
            "profit_milp": h771["profit_milp"],
            "profit_hybrid": h773["profit_hybrid"],
            "cov_hybrid": h773["coverage_hybrid"],
            "sel_err_hybrid": h773["sel_err_hybrid"],
        },
        ensure_ascii=False,
        indent=2,
    ))


if __name__ == "__main__":
    main()
