"""Смоук: данные + политики 0–5 на синтетическом потоке."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.console import ensure_utf8_stdout  # noqa: E402

ensure_utf8_stdout()

from src.economics import thresholds_by_risk  # noqa: E402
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


def verify_datasets() -> dict:
    data = ROOT / "data"
    fb = pd.read_parquet(data / "financebench" / "financebench_sample.parquet")
    sb_tr = pd.read_parquet(data / "sberquad" / "train.parquet")
    sb_va = pd.read_parquet(data / "sberquad" / "validation.parquet")
    sq_tr = pd.read_parquet(data / "squad_v2" / "train.parquet")
    sq_va = pd.read_parquet(data / "squad_v2" / "validation.parquet")

    def unanswerable(df: pd.DataFrame) -> int:
        n = 0
        for x in df["answers"]:
            if not isinstance(x, dict):
                n += 1
                continue
            text = x.get("text")
            n += int(text is None or len(text) == 0)
        return n

    stats = {
        "financebench": len(fb),
        "sberquad_train": len(sb_tr),
        "sberquad_val": len(sb_va),
        "squad_v2_train": len(sq_tr),
        "squad_v2_val": len(sq_va),
        "squad_v2_val_unanswerable": unanswerable(sq_va),
    }
    expected = {
        "financebench": 150,
        "sberquad_train": 45328,
        "sberquad_val": 5036,
        "squad_v2_train": 130319,
        "squad_v2_val": 11873,
        "squad_v2_val_unanswerable": 5945,
    }
    mismatches = {k: (stats[k], expected[k]) for k in expected if stats[k] != expected[k]}
    return {"stats": stats, "ok": not mismatches, "mismatches": mismatches}


def summarize(name: str, actions: np.ndarray, df: pd.DataFrame, pi: np.ndarray) -> dict:
    answered = actions == "answer"
    cov = float(answered.mean())
    if cov > 0:
        sel_err = 1.0 - float(df.loc[answered, "correct"].mean())
    else:
        sel_err = float("nan")
    return {
        "policy": name,
        "profit_per_contact_rub": round(float(pi.mean()), 3),
        "coverage": round(cov, 4),
        "selective_error": None if np.isnan(sel_err) else round(sel_err, 4),
        "n_escalate": int((actions == "escalate").sum()),
        "total_profit_rub": round(float(pi.sum()), 1),
    }


def main() -> int:
    print("== Bank Selective RAG smoke v2 ==")
    print(f"root: {ROOT}")
    ds = verify_datasets()
    print("datasets:", ds["stats"])
    if not ds["ok"]:
        print("FAIL dataset counts:", ds["mismatches"])
        return 1
    print("datasets: OK")

    params = load_params()
    taus = thresholds_by_risk(params)
    print("thresholds by risk:", {k: round(v, 4) for k, v in taus.items()})

    df = generate_stream(params)
    n = len(df)
    cap = int(np.floor(float(params["policy"]["capacity_share"]) * n))
    print(f"n={n} capacity={cap}")

    a0 = policy_always_answer(df)
    a1 = policy_accuracy(df, float(params["policy"]["accuracy_threshold"]))
    a2 = policy_profit(df, params)
    a3 = policy_milp(df, params, capacity=cap)
    calib_frac = float(params.get("policy", {}).get("calib_frac", 0.3))
    a4_full, tau4, test_mask = policy_conformal_full(
        df, params, calib_frac=calib_frac, seed=int(params["seed"])
    )
    pi4_full = realized_profit(a4_full, df)
    a5, used_exp5 = policy_dynamic(df, params)
    pi5 = dynamic_profit(a5, used_exp5, df, params)

    rows = [
        summarize("0_always_answer", a0, df, realized_profit(a0, df)),
        summarize("1_accuracy_0.5", a1, df, realized_profit(a1, df)),
        summarize("2_profit_threshold", a2, df, realized_profit(a2, df)),
        summarize("2_profit+overtime", a2, df, apply_overflow_penalty(a2, df, cap, params=params)),
        summarize("3_milp_capacity", a3, df, realized_profit(a3, df)),
        summarize(
            "4_conformal(test-only)",
            np.asarray(a4_full)[np.asarray(test_mask)],
            df.loc[test_mask].copy(),
            np.asarray(pi4_full)[np.asarray(test_mask)],
        ),
        summarize("5_dynamic(C_exp)", a5, df, pi5),
    ]
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    print(f"conformal tau={tau4:.4f} alpha={params['policy']['conformal_alpha']}")
    print(f"MILP escalations={int((a3 == 'escalate').sum())} <= capacity {cap}")

    p0 = rows[0]["profit_per_contact_rub"]
    p2 = rows[2]["profit_per_contact_rub"]
    p3 = rows[4]["profit_per_contact_rub"]
    p2o = rows[3]["profit_per_contact_rub"]
    if p2 <= p0:
        print("WARN: политика 2 не обогнала 0")
    else:
        print("OK: 2 > 0 по прибыли")
    if rows[2]["n_escalate"] > cap:
        if p3 + 1e-6 >= p2o:
            print("OK: 3 >= 2 с overtime при дефиците мощности")
        else:
            print("WARN: 3 не лучше 2+overtime")
    print("smoke: DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
