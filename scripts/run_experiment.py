"""Численный эксперимент §7.3–7.4: кривые, торнадо, дефицит мощности, CI."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
REPORTS = ROOT / "reports"

from src.console import ensure_utf8_stdout  # noqa: E402

ensure_utf8_stdout()

from src.economics import thresholds_by_risk  # noqa: E402
from src.metrics import (  # noqa: E402
    auc_profit,
    aurc_risk,
    bootstrap_mean_ci,
    ece,
    proxy_csat,
    risk_coverage_money,
)
from src.policies import (  # noqa: E402
    apply_overflow_penalty,
    dynamic_profit,
    policy_accuracy,
    policy_always_answer,
    policy_conformal_full,
    policy_dynamic,
    policy_milp,
    policy_profit,
)
from src.stream import generate_stream, realized_profit  # noqa: E402


def load_params() -> dict:
    with (ROOT / "config" / "params.yaml").open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def eval_policy(
    name: str,
    actions: np.ndarray,
    df: pd.DataFrame,
    pi: np.ndarray,
    *,
    params: dict | None = None,
    n_boot: int = 1000,
) -> dict:
    answered = actions == "answer"
    cov = float(answered.mean())
    sel = 1.0 - float(df.loc[answered, "correct"].mean()) if cov > 0 else float("nan")
    if params is not None:
        n_boot = int(params.get("policy", {}).get("n_boot", n_boot))
    mean, lo, hi = bootstrap_mean_ci(pi, n_boot=n_boot, seed=42)
    return {
        "policy": name,
        "profit_mean": round(mean, 3),
        "profit_ci95_lo": round(lo, 3),
        "profit_ci95_hi": round(hi, 3),
        "coverage": round(cov, 4),
        "selective_error": None if np.isnan(sel) else round(sel, 4),
        "n_escalate": int((actions == "escalate").sum()),
        "proxy_csat": round(proxy_csat(actions, df["correct"].to_numpy()), 4),
        "ece": round(ece(df["p_hat"].to_numpy(), df["correct"].to_numpy()), 4),
        "n_test": None,
        "eval_scope": "full",
        "n_escalate_test": None,
    }


def eval_policy_on_mask(
    name: str,
    actions_full: np.ndarray,
    df: pd.DataFrame,
    pi_full: np.ndarray,
    mask: np.ndarray,
    *,
    params: dict | None = None,
) -> dict:
    """Метрики только на подмножестве mask (для hold-out конформа — на test).

    n_escalate/n приводятся к масштабу всего потока, чтобы строки таблицы
    были сопоставимы: n_escalate_scaled = n_esc_test × (n / n_test).
    """
    sub = df.loc[mask].copy()
    a = np.asarray(actions_full)[np.asarray(mask)]
    pi = np.asarray(pi_full)[np.asarray(mask)]
    row = eval_policy(name, a, sub, pi, params=params)
    n, n_test = len(df), int(np.asarray(mask).sum())
    scale = (n / n_test) if n_test else float("nan")
    row["n_test"] = n_test
    row["eval_scope"] = f"test-only ({n_test}/{n})"
    esc_test = int((a == "escalate").sum())
    row["n_escalate_test"] = esc_test
    row["n_escalate"] = int(round(esc_test * scale)) if n_test else esc_test
    return row


def profit_vs_tau(df: pd.DataFrame, params: dict | None = None, n_tau: int = 40) -> pd.DataFrame:
    taus = np.linspace(0.05, 0.99, n_tau)
    p_hat = df["p_hat"].to_numpy(dtype=float)
    pi_ans = df["pi_answer"].to_numpy(dtype=float)
    pi_esc = df["pi_escalate"].to_numpy(dtype=float)
    e_ans = df["e_answer"].to_numpy(dtype=float)
    e_esc = df["e_escalate"].to_numpy(dtype=float)
    correct = df["correct"].to_numpy(dtype=bool)
    rows = []
    for t in taus:
        act = np.where(p_hat >= t, "answer", "escalate")
        pi = np.where(act == "answer", pi_ans, pi_esc)
        e_pi = np.where(act == "answer", e_ans, e_esc)
        rows.append(
            {
                "tau": float(t),
                "profit": float(pi.mean()),
                "profit_realized_global": float(pi.mean()),
                "profit_expected_global": float(e_pi.mean()),
                "gap_calibration": float(pi.mean() - e_pi.mean()),
                "coverage": float((act == "answer").mean()),
                "selective_error": (
                    float(1.0 - correct[act == "answer"].mean())
                    if (act == "answer").any()
                    else float("nan")
                ),
            }
        )
    out = pd.DataFrame(rows)
    if params is not None:
        from src.economics import answer_threshold as _tau

        s = float(params["savings"]["S_rub"])
        r = float(params["savings"]["R_rub"])
        c_h = float(params["operator"]["escalate_cost_rub"])
        c_ans = float(params["compute"]["C_answer_rub"])
        c_esc = float(params["compute"]["C_escalate_rub"])
        nets = df["c_err_net"].to_numpy(dtype=float)
        chow = np.asarray(
            _tau(
                s=s,
                r=r,
                c_human_t=c_h,
                c_err_net_val=nets,
                c_answer=c_ans,
                c_escalate=c_esc,
            ),
            dtype=float,
        )
        a2 = np.where(p_hat >= chow, "answer", "escalate")
        pi2 = np.where(a2 == "answer", pi_ans, pi_esc)
        out.attrs["policy2_profit"] = float(pi2.mean())
        out.attrs["policy2_coverage"] = float((a2 == "answer").mean())
    return out


def profit_vs_chow_shift(df: pd.DataFrame, params: dict, n_delta: int = 41) -> pd.DataFrame:
    deltas = np.linspace(-0.30, 0.30, n_delta)
    from src.economics import answer_threshold as _tau

    s = float(params["savings"]["S_rub"])
    r = float(params["savings"]["R_rub"])
    c_h = float(params["operator"]["escalate_cost_rub"])
    c_ans = float(params["compute"]["C_answer_rub"])
    c_esc = float(params["compute"]["C_escalate_rub"])
    nets = df["c_err_net"].to_numpy(dtype=float)
    chow = np.asarray(
        _tau(
            s=s,
            r=r,
            c_human_t=c_h,
            c_err_net_val=nets,
            c_answer=c_ans,
            c_escalate=c_esc,
        ),
        dtype=float,
    )
    p_hat = df["p_hat"].to_numpy(dtype=float)
    pi_ans = df["pi_answer"].to_numpy(dtype=float)
    pi_esc = df["pi_escalate"].to_numpy(dtype=float)
    e_ans = df["e_answer"].to_numpy(dtype=float)
    e_esc = df["e_escalate"].to_numpy(dtype=float)
    correct = df["correct"].to_numpy(dtype=bool)
    rows = []
    for d in deltas:
        thr = np.clip(chow + d, 0.0, 1.0)
        act = np.where(p_hat >= thr, "answer", "escalate")
        pi = np.where(act == "answer", pi_ans, pi_esc)
        e_pi = np.where(act == "answer", e_ans, e_esc)
        rows.append(
            {
                "delta": float(d),
                "profit_realized": float(pi.mean()),
                "profit_expected": float(e_pi.mean()),
                "coverage": float((act == "answer").mean()),
                "selective_error": (
                    float(1.0 - correct[act == "answer"].mean())
                    if (act == "answer").any()
                    else float("nan")
                ),
            }
        )
    return pd.DataFrame(rows)


def per_risk_oracle_tau(df: pd.DataFrame, n_tau: int = 40) -> pd.DataFrame:
    taus = np.linspace(0.05, 0.99, n_tau)
    out = []
    for risk, sub in df.groupby("risk"):
        p_hat = sub["p_hat"].to_numpy(dtype=float)
        pi_ans = sub["pi_answer"].to_numpy(dtype=float)
        pi_esc = sub["pi_escalate"].to_numpy(dtype=float)
        best_tau, best_profit, best_cov = float("nan"), float("-inf"), float("nan")
        for t in taus:
            act = np.where(p_hat >= t, "answer", "escalate")
            profit = float(np.where(act == "answer", pi_ans, pi_esc).mean())
            if profit > best_profit:
                best_profit, best_tau = profit, float(t)
                best_cov = float((act == "answer").mean())
        out.append(
            {
                "risk": str(risk),
                "n": int(len(sub)),
                "oracle_tau": best_tau,
                "oracle_profit": round(best_profit, 3),
                "oracle_coverage": round(best_cov, 4),
            }
        )
    return pd.DataFrame(out).sort_values("risk").reset_index(drop=True)


def tornado(params: dict, n: int) -> pd.DataFrame:
    specs = [
        ("C_human·t", "operator.escalate_cost_rub", 0.7, 1.3),
        ("C_err", "error.C_err_rub", 0.7, 1.3),
        ("C_reg_D", "error.C_reg_by_risk.D", 0.5, 1.5),
        ("S", "savings.S_rub", 0.8, 1.2),
        ("Capacity", "policy.tight_capacity_share", 0.5, 1.5),
        ("p_hat_noise", "stream.p_hat_noise_std", 0.5, 1.5),
        ("p_true_shift", "stream.p_true_shift", 0.0, 2.0),
        ("R", "savings.R_rub", None, None),
    ]

    def set_path(obj: dict, path: str, value: float) -> None:
        parts = path.split(".")
        cur = obj
        for p in parts[:-1]:
            cur = cur[p]
        cur[parts[-1]] = value

    def get_path(obj: dict, path: str) -> float:
        cur = obj
        for p in path.split("."):
            cur = cur[p]
        return float(cur)

    def profit_of(p: dict) -> float:
        d = generate_stream(p, n=n, seed=int(p["seed"]))
        # Торнадо — в дефицитном режиме эксперимента, как главная таблица.
        tight = float(p.get("policy", {}).get("tight_capacity_share", 0.15))
        cap = int(np.floor(tight * len(d)))
        act = policy_milp(d, p, capacity=cap)
        return float(realized_profit(act, d).mean())

    base = profit_of(params)
    rows = []
    for name, path, lo_m, hi_m in specs:
        if name == "R":
            p_lo = copy.deepcopy(params)
            p_hi = copy.deepcopy(params)
            p_lo["savings"]["R_rub"] = 0.0
            p_hi["savings"]["R_rub"] = 40.0
        else:
            p_lo = copy.deepcopy(params)
            p_hi = copy.deepcopy(params)
            v = get_path(params, path)
            set_path(p_lo, path, v * lo_m)
            set_path(p_hi, path, v * hi_m)
        rows.append(
            {
                "param": name,
                "low": round(profit_of(p_lo) - base, 3),
                "high": round(profit_of(p_hi) - base, 3),
                "base": round(base, 3),
            }
        )
    rows.sort(key=lambda r: abs(r["high"] - r["low"]), reverse=True)
    return pd.DataFrame(rows)


def sla_frontier(params: dict, df: pd.DataFrame) -> pd.DataFrame:
    shares = [0.08, 0.12, 0.18, 0.25, 0.35, 0.50]
    n = len(df)
    rows = []
    for sh in shares:
        cap = max(1, int(np.floor(sh * n)))
        a2 = policy_profit(df, params)
        a3 = policy_milp(df, params, capacity=cap)
        pi2 = apply_overflow_penalty(a2, df, cap, params=params)
        pi3 = realized_profit(a3, df)
        rows.append(
            {
                "capacity_share": sh,
                "capacity": cap,
                "profit_2_overtime": float(pi2.mean()),
                "profit_3_milp": float(pi3.mean()),
                "esc_2": int((a2 == "escalate").sum()),
                "esc_3": int((a3 == "escalate").sum()),
            }
        )
    return pd.DataFrame(rows)


def save_plots(
    curve: pd.DataFrame,
    tau_df: pd.DataFrame,
    chow_df: pd.DataFrame,
    oracle_df: pd.DataFrame,
    torn: pd.DataFrame,
    sla: pd.DataFrame,
    policies: pd.DataFrame,
) -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(curve["coverage"], curve["profit_per_contact"], color="#1f4e79")
    ax.set_xlabel("coverage")
    ax.set_ylabel("RUB / обращение")
    ax.set_title("Risk-coverage в деньгах (top-k по p_hat)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(REPORTS / "risk_coverage_money.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(
        tau_df["tau"],
        tau_df["profit_expected_global"],
        color="#7f8c8d",
        ls="--",
        label="expected (belief, p_hat)",
    )
    ax.plot(tau_df["tau"], tau_df["profit"], color="#1f4e79", label="realized (p_true)")
    i = int(tau_df["profit"].idxmax())
    ax.axvline(tau_df.loc[i, "tau"], color="#c0392b", ls=":", label=f"opt tau={tau_df.loc[i, 'tau']:.2f}")
    p2p = tau_df.attrs.get("policy2_profit")
    p2c = tau_df.attrs.get("policy2_coverage")
    if p2p is not None and p2c is not None:
        ax.scatter([p2c], [p2p], color="#c0392b", s=40, zorder=5, label="Чоу (пер-риск)")
    ax.set_xlabel("порог p_hat")
    ax.set_ylabel("RUB / обращение")
    ax.set_title("Прибыль vs порог: realized vs expected + Чоу")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(REPORTS / "profit_vs_tau.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(
        chow_df["delta"],
        chow_df["profit_expected"],
        color="#7f8c8d",
        ls="--",
        label="expected (belief)",
    )
    ax.plot(chow_df["delta"], chow_df["profit_realized"], color="#1f4e79", label="realized")
    j = int(chow_df["profit_realized"].idxmax())
    ax.axvline(chow_df.loc[j, "delta"], color="#c0392b", ls=":", label=f"opt delta={chow_df.loc[j, 'delta']:+.2f}")
    ax.axvline(0.0, color="black", lw=0.8, label="Чоу без сдвига")
    ax.set_xlabel("сдвиг порогов Чоу")
    ax.set_ylabel("RUB / обращение")
    ax.set_title("Чоу со сдвигом: плох или смещён?")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(REPORTS / "profit_vs_chow_shift.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    y = np.arange(len(torn))
    ax.barh(y, torn["low"], color="#7f8c8d", label="low")
    ax.barh(y, torn["high"], color="#1f4e79", label="high")
    ax.set_yticks(y)
    ax.set_yticklabels(torn["param"])
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Δ RUB/обращение vs база")
    ax.set_title("Торнадо чувствительности (политика 3)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(REPORTS / "tornado.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(sla["capacity_share"], sla["profit_2_overtime"], marker="o", label="2 + overtime")
    ax.plot(sla["capacity_share"], sla["profit_3_milp"], marker="s", label="3 MILP")
    ax.set_xlabel("capacity_share")
    ax.set_ylabel("RUB / обращение")
    ax.set_title("Фронтир SLA: прибыль vs мощность операторов")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(REPORTS / "sla_frontier.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(policies))
    yerr = np.vstack(
        [
            policies["profit_mean"] - policies["profit_ci95_lo"],
            policies["profit_ci95_hi"] - policies["profit_mean"],
        ]
    )
    ax.bar(x, policies["profit_mean"], yerr=yerr, color="#1f4e79", capsize=4)
    ax.set_xticks(x)
    ax.set_xticklabels(policies["policy"], rotation=25, ha="right")
    ax.set_ylabel("RUB / обращение")
    ax.set_title("Политики 0-5, 95% bootstrap CI")
    fig.tight_layout()
    fig.savefig(REPORTS / "policies_ci.png", dpi=120)
    plt.close(fig)


def main() -> int:
    print("== experiment §7.3–7.4 ==")
    params = load_params()
    n = int(params["stream"]["n_contacts"])
    df = generate_stream(params, n=n)
    # дефицит из yaml, а не хардкод: типично меньше эскалаций политики 2
    tight_share = float(params.get("policy", {}).get("tight_capacity_share", 0.15))
    cap = int(np.floor(tight_share * n))
    calib_frac = float(params.get("policy", {}).get("calib_frac", 0.3))
    print(f"n={n} tight_capacity={cap} ({tight_share})")
    print("Chow thresholds:", {k: round(v, 3) for k, v in thresholds_by_risk(params).items()})

    a0 = policy_always_answer(df)
    a1 = policy_accuracy(df, float(params["policy"]["accuracy_threshold"]))
    a2 = policy_profit(df, params)
    a3 = policy_milp(df, params, capacity=cap)
    a4_full, tau4, test_mask = policy_conformal_full(
        df, params, calib_frac=calib_frac, seed=int(params["seed"])
    )
    pi4_full = realized_profit(a4_full, df)
    a5, used_exp5 = policy_dynamic(df, params)
    pi5 = dynamic_profit(a5, used_exp5, df, params)

    rows = [
        eval_policy("0_always", a0, df, realized_profit(a0, df), params=params),
        eval_policy("1_acc_0.5", a1, df, realized_profit(a1, df), params=params),
        eval_policy("2_profit", a2, df, realized_profit(a2, df), params=params),
        eval_policy(
            "2_overtime",
            a2,
            df,
            apply_overflow_penalty(a2, df, cap, params=params),
            params=params,
        ),
        eval_policy("3_milp", a3, df, realized_profit(a3, df), params=params),
        eval_policy_on_mask(
            "4_conformal", a4_full, df, pi4_full, test_mask, params=params
        ),
        eval_policy("5_dynamic", a5, df, pi5, params=params),
    ]
    pol = pd.DataFrame(rows)
    print(pol.to_string(index=False))
    print(f"conformal tau={tau4:.3f} (SGR, test-only)")
    print(f"dynamic: p_exp calls={int(used_exp5.sum())}/{len(df)} x C_exp")

    esc2 = int((a2 == "escalate").sum())
    print(f"policy2 escalations={esc2} vs cap={cap} bind={esc2 > cap}")
    h2 = rows[3]["profit_mean"]
    h3 = rows[4]["profit_mean"]
    if esc2 > cap and h3 > h2:
        print("OK H7.6.2: MILP > 2+overtime при дефиците")
    elif esc2 <= cap:
        print("WARN: capacity не связала политику 2")
    else:
        print("WARN H7.6.2 не подтвердилась")

    curve = risk_coverage_money(df)
    tau_df = profit_vs_tau(df, params)
    chow_df = profit_vs_chow_shift(df, params)
    oracle_df = per_risk_oracle_tau(df)
    print(f"AURC_risk={aurc_risk(curve):.4f} AUC_profit={auc_profit(curve):.3f}")
    opt = tau_df.loc[tau_df["profit"].idxmax()]
    opt_e = tau_df.loc[tau_df["profit_expected_global"].idxmax()]
    opt_c = chow_df.loc[chow_df["profit_realized"].idxmax()]
    print(
        f"opt global realized tau={opt['tau']:.3f} profit={opt['profit']:.3f} "
        f"cov={opt['coverage']:.3f} gap_calib={opt['gap_calibration']:.3f}"
    )
    print(
        f"opt global expected tau={opt_e['tau']:.3f} profit={opt_e['profit_expected_global']:.3f} "
        f"(видит решатель по p_hat)"
    )
    print(
        f"opt chow shift delta={opt_c['delta']:+.3f} profit={opt_c['profit_realized']:.3f} "
        f"cov={opt_c['coverage']:.3f} (delta=0 это политика 2)"
    )
    print(
        f"acc tau=0.5 profit={tau_df.iloc[(tau_df['tau'] - 0.5).abs().argmin()]['profit']:.3f}"
    )
    print("per-risk oracle tau*:")
    print(oracle_df.to_string(index=False))

    print("tornado...")
    torn = tornado(params, n=min(n, 800))
    print(torn.to_string(index=False))
    print("SLA frontier...")
    sla = sla_frontier(params, df)
    print(sla.to_string(index=False))

    save_plots(curve, tau_df, chow_df, oracle_df, torn, sla, pol)
    opt_gap = float(opt["profit"]) - float(opt_c["profit_realized"])
    out = {
        "policies": rows,
        "aurc_risk": aurc_risk(curve),
        "auc_profit": auc_profit(curve),
        "opt_tau": float(opt["tau"]),
        "opt_tau_expected": float(opt_e["tau"]),
        "opt_tau_gap_calibration": float(opt["gap_calibration"]),
        "policy2_profit_on_tau_grid": float(tau_df.attrs.get("policy2_profit", float("nan"))),
        "policy2_coverage_on_tau_grid": float(tau_df.attrs.get("policy2_coverage", float("nan"))),
        "opt_chow_shift_delta": float(opt_c["delta"]),
        "opt_chow_shift_profit": float(opt_c["profit_realized"]),
        "gap_global_vs_chow_shift": round(opt_gap, 3),
        "per_risk_oracle": oracle_df.to_dict(orient="records"),
        "tight_capacity": cap,
        "policy2_escalations": esc2,
        "hypothesis_762": bool(esc2 > cap and h3 > h2),
    }
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "experiment.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    pol.to_csv(REPORTS / "policies.csv", index=False)
    tau_df.to_csv(REPORTS / "profit_vs_tau.csv", index=False)
    chow_df.to_csv(REPORTS / "profit_vs_chow_shift.csv", index=False)
    oracle_df.to_csv(REPORTS / "per_risk_oracle_tau.csv", index=False)
    torn.to_csv(REPORTS / "tornado.csv", index=False)
    sla.to_csv(REPORTS / "sla_frontier.csv", index=False)
    print(f"wrote {REPORTS}")
    print("experiment: DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
