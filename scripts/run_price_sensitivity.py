"""Чувствительность p* и прибыли к C_err_net и C_human·t.

Пишет reports/price_sensitivity.json и тепловую карту порога A.
Поток один (seed из yaml), цены масштабируются. Флаг escalate_receives_S
в yaml не включается: вариант «эскалация получает S» считается отдельно.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.economics import thresholds_by_risk  # noqa: E402
from src.metrics import _json_safe  # noqa: E402
from src.policies import (  # noqa: E402
    _greedy_milp_fallback,
    apply_capacity,
    policy_profit,
    priority_profit,
)
from src.stream import generate_stream  # noqa: E402

OUT_JSON = ROOT / "reports" / "price_sensitivity.json"
OUT_PNG = ROOT / "reports" / "price_sensitivity_tau_A.png"


def _scales(cfg: dict) -> list[float]:
    step = float(cfg["scale_step"])
    start = float(cfg["scale_min"])
    stop = float(cfg["scale_max"])
    n = int(round((stop - start) / step)) + 1
    return [round(start + i * step, 2) for i in range(n)]


def _scaled(params: dict, scale_err: float, scale_human: float, receives_s: bool) -> dict:
    out = copy.deepcopy(params)
    out["error"]["C_err_rub"] = float(out["error"]["C_err_rub"]) * scale_err
    out["error"]["C_churn_rub"] = float(out["error"]["C_churn_rub"]) * scale_err
    for key, val in out["error"]["C_reg_by_risk"].items():
        out["error"]["C_reg_by_risk"][key] = float(val) * scale_err
    out["operator"]["escalate_cost_rub"] = float(out["operator"]["escalate_cost_rub"]) * scale_human
    out["savings"]["escalate_receives_S"] = bool(receives_s)
    return out


def _with_prices(df, params: dict):
    """Тот же p_hat и correct, цены и ожидаемые прибыли пересчитаны."""
    from src.economics import c_err_net, escalate_receives_s, expected_profit_answer, expected_profit_escalate

    out = df.copy()
    c_err = float(params["error"]["C_err_rub"])
    c_churn = float(params["error"]["C_churn_rub"])
    reg = {str(k): float(v) for k, v in params["error"]["C_reg_by_risk"].items()}
    nets = np.array([c_err_net(c_err, reg[str(r)], c_churn) for r in out["risk"]], dtype=float)
    s = float(params["savings"]["S_rub"])
    r = float(params["savings"]["R_rub"])
    c_h = float(params["operator"]["escalate_cost_rub"])
    c_ans = float(params["compute"]["C_answer_rub"])
    c_esc = float(params["compute"]["C_escalate_rub"])
    s_esc = escalate_receives_s(params)
    p = out["p_hat"].to_numpy(dtype=float)
    correct = out["correct"].to_numpy(dtype=bool)
    out["c_err_net"] = nets
    out["e_answer"] = expected_profit_answer(p, s=s, r=r, c_err_net_val=nets, c_answer=c_ans)
    out["e_escalate"] = expected_profit_escalate(c_human_t=c_h, c_escalate=c_esc, s_escalate=s_esc)
    out["pi_answer"] = np.where(correct, (s + r) - c_ans, -nets - c_ans)
    out["pi_escalate"] = -c_h - c_esc + s_esc
    return out


def _profits(df, params: dict, cap: int) -> tuple[float, float]:
    native = policy_profit(df, params)
    clipped = apply_capacity(native, priority_profit(df, params), cap, seed=int(params["seed"]))
    milp = _greedy_milp_fallback(
        df, cap, df["e_answer"].to_numpy(dtype=float), df["e_escalate"].to_numpy(dtype=float)
    )
    def ep(actions) -> float:
        e = np.where(actions == "answer", df["e_answer"].to_numpy(), df["e_escalate"].to_numpy())
        return float(np.mean(e))
    return ep(milp), ep(clipped)


def main() -> None:
    params = yaml.safe_load((ROOT / "config" / "params.yaml").read_text(encoding="utf-8"))
    cfg = params["price_sensitivity"]
    scales = _scales(cfg)
    cap = int(cfg["capacity"])
    base_df = generate_stream(params, n=int(params["stream"]["n_contacts"]), seed=int(params["seed"]))
    rows = []
    heat = np.zeros((len(scales), len(scales)))
    for i, scale_h in enumerate(scales):
        for j, scale_e in enumerate(scales):
            for receives in (False, True):
                priced = _scaled(params, scale_e, scale_h, receives)
                df = _with_prices(base_df, priced)
                taus = thresholds_by_risk(priced)
                ep_m, ep_2 = _profits(df, priced, cap)
                rows.append(
                    {
                        "scale_err_net": scale_e,
                        "scale_human": scale_h,
                        "escalate_receives_S": receives,
                        "tau": taus,
                        "profit_milp": ep_m,
                        "profit_policy2": ep_2,
                        "regret": ep_m - ep_2,
                        "capacity": cap,
                    }
                )
                if not receives:
                    heat[i, j] = taus["A"]

    fig, ax = plt.subplots(figsize=(6.2, 5))
    im = ax.imshow(heat, origin="lower", cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(scales)))
    ax.set_yticks(range(len(scales)))
    ax.set_xticklabels([f"{s:.1f}" for s in scales])
    ax.set_yticklabels([f"{s:.1f}" for s in scales])
    ax.set_xlabel("множитель C_err_net")
    ax.set_ylabel("множитель C_human·t")
    ax.set_title("Порог p* риска A")
    fig.colorbar(im, ax=ax, label="p*")
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=120)
    plt.close(fig)

    off = [r for r in rows if not r["escalate_receives_S"]]
    on = [r for r in rows if r["escalate_receives_S"]]
    base_off = next(r for r in off if r["scale_err_net"] == 1.0 and r["scale_human"] == 1.0)
    base_on = next(r for r in on if r["scale_err_net"] == 1.0 and r["scale_human"] == 1.0)
    tau_a = [r["tau"]["A"] for r in off]
    report = {
        "scales": scales,
        "capacity": cap,
        "seed": int(params["seed"]),
        "n": int(params["stream"]["n_contacts"]),
        "tau_A_range_flag_off": {"min": min(tau_a), "max": max(tau_a)},
        "baseline_flag_off": base_off,
        "baseline_flag_on": base_on,
        "grid": rows,
        "note": (
            "Флаг escalate_receives_S в config/params.yaml остаётся false. "
            "Сетка flag_on — отдельный вариант: EP_escalate += S."
        ),
    }
    OUT_JSON.write_text(json.dumps(_json_safe(report), ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"tau_A off [{min(tau_a):.3f}; {max(tau_a):.3f}] "
        f"baseline {base_off['tau']['A']:.3f} → with S {base_on['tau']['A']:.3f}",
        flush=True,
    )
    print(f"wrote {OUT_JSON}", flush=True)
    print(f"wrote {OUT_PNG}", flush=True)


if __name__ == "__main__":
    main()
