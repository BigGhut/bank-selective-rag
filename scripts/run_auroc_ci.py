"""CI AUROC для v0, v1 и NLI. Пишет reports/auroc_ci.json и reports/auroc_ci.md.

Скоры читаются из уже посчитанных h79_per_query.csv и h793_per_query.csv.
Эти файлы не перезаписываются.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.eval.auroc_ci import (  # noqa: E402
    bootstrap_auroc,
    bootstrap_auroc_diff,
    ci_params,
    delong_auroc,
    delong_auroc_diff,
    sample_size_for_halfwidth,
)
from src.metrics import _json_safe  # noqa: E402

OUT_JSON = ROOT / "reports" / "auroc_ci.json"
OUT_MD = ROOT / "reports" / "auroc_ci.md"
HARD = ("pdn_other", "faq_like")


def _load() -> pd.DataFrame:
    h79 = pd.read_csv(ROOT / "reports" / "h79_per_query.csv")
    h79 = h79[h79["split"].isin(["gold", "probe"])].copy()
    nli = pd.read_csv(ROOT / "reports" / "h793_per_query.csv")
    nli = nli[nli["split"].isin(["gold", "probe"])][["query", "p_nli"]].copy()
    if nli["query"].duplicated().any():
        raise SystemExit("h793: повторяющиеся query на gold/probe")
    df = h79.merge(nli, on="query", how="left", validate="one_to_one")
    if df["p_nli"].isna().any():
        missing = df.loc[df["p_nli"].isna(), "query"].tolist()
        raise SystemExit(f"нет p_nli для {missing[:5]}")
    return df


def _subset(df: pd.DataFrame, name: str) -> pd.DataFrame:
    gold = df["split"] == "gold"
    probe = df["split"] == "probe"
    if name == "pooled_20_13":
        mask = gold | (probe & (df["probe_group"] != "garbage"))
    elif name == "hard":
        mask = gold | (probe & df["probe_group"].isin(HARD))
    else:
        raise KeyError(name)
    return df.loc[mask].copy()


def _fmt(x: float) -> str:
    if x is None or not np.isfinite(x):
        return "—"
    return f"{x:.3f}"


def _ci(pair) -> str:
    lo, hi = pair
    return f"[{_fmt(lo)}; {_fmt(hi)}]"


def main() -> None:
    params = yaml.safe_load((ROOT / "config" / "params.yaml").read_text(encoding="utf-8"))
    cfg = ci_params(params)
    df = _load()
    scorers = ("v0", "v1", "nli")
    rows = []
    deltas = []
    sizes = []
    for subset_name in ("pooled_20_13", "hard"):
        sub = _subset(df, subset_name)
        y = sub["answerable"].to_numpy(dtype=bool)
        cols = {
            "v0": sub["p_v0"].to_numpy(dtype=float),
            "v1": sub["p_v1"].to_numpy(dtype=float),
            "nli": sub["p_nli"].to_numpy(dtype=float),
        }
        packed = {}
        for name in scorers:
            de = delong_auroc(y, cols[name], alpha=cfg["alpha"])
            boot = bootstrap_auroc(
                y, cols[name], n_boot=cfg["n_boot"], seed=cfg["seed"], alpha=cfg["alpha"]
            )
            packed[name] = {"delong": de, "bootstrap": boot}
            size = sample_size_for_halfwidth(
                de["auroc"],
                de["n_pos"],
                de["n_neg"],
                halfwidth=cfg["halfwidth_target"],
                n_sim=cfg["n_sim"],
                n_max=cfg["n_max"],
                seed=cfg["seed"],
                alpha=cfg["alpha"],
            )
            size["subset"] = subset_name
            size["scorer"] = name
            sizes.append(size)
            rows.append(
                {
                    "subset": subset_name,
                    "scorer": name,
                    "n_pos": de["n_pos"],
                    "n_neg": de["n_neg"],
                    "auroc": de["auroc"],
                    "delong_ci95": de["ci95"],
                    "delong_halfwidth": de["halfwidth"],
                    "bootstrap_ci95": boot["ci95"],
                    "bootstrap_halfwidth": boot["halfwidth"],
                    "n_for_halfwidth_0_05": size["n_required"],
                    "n_search_reached": size["reached"],
                }
            )
        diff = delong_auroc_diff(y, cols["v1"], cols["v0"], alpha=cfg["alpha"])
        diff_b = bootstrap_auroc_diff(
            y, cols["v1"], cols["v0"], n_boot=cfg["n_boot"], seed=cfg["seed"], alpha=cfg["alpha"]
        )
        deltas.append(
            {
                "subset": subset_name,
                "contrast": "v1-v0",
                "delta": diff["delta"],
                "delong_ci95": diff["ci95"],
                "bootstrap_ci95": diff_b["ci95"],
                "n_pos": diff["n_pos"],
                "n_neg": diff["n_neg"],
                "covers_zero_delong": bool(diff["ci95"][0] <= 0.0 <= diff["ci95"][1]),
            }
        )

    headline = next(s for s in sizes if s["subset"] == "pooled_20_13" and s["scorer"] == "v1")
    if headline["reached"]:
        headline_line = (
            f"Оценка n, при котором полуширина CI ≤ {cfg['halfwidth_target']:.2f} "
            f"для v1 на 20+13 (AUROC {_fmt(headline['auroc'])}, "
            f"баланс {headline['n_pos_obs']}:{headline['n_neg_obs']}): "
            f"n ≈ {headline['n_required']} "
            f"(симуляция бинормали, {cfg['n_sim']} повторов, полуширина на этом n "
            f"{_fmt(headline['halfwidth_at_required'])})."
        )
    else:
        headline_line = (
            f"Для v1 на 20+13 полуширина ≤ {cfg['halfwidth_target']:.2f} "
            f"не достигнута до n={cfg['n_max']}."
        )

    report = {
        "source": ["reports/h79_per_query.csv", "reports/h793_per_query.csv"],
        "alpha": cfg["alpha"],
        "n_boot": cfg["n_boot"],
        "seed": cfg["seed"],
        "rows": rows,
        "delta_v1_minus_v0": deltas,
        "sample_size": sizes,
        "sample_size_line": headline_line,
    }
    OUT_JSON.write_text(json.dumps(_json_safe(report), ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# Доверительные интервалы AUROC",
        "",
        "DeLong 95% и стратифицированный по классу бутстрап "
        f"({cfg['n_boot']} повторов, seed {cfg['seed']}). "
        "Скоры v0/v1 из `h79_per_query.csv`, NLI из `h793_per_query.csv`.",
        "",
        "| Подвыборка | Скорер | n_pos | n_neg | AUROC | DeLong 95% | Бутстрап 95% | n для полуширины ≤ 0.05 |",
        "|---|---|---:|---:|---:|---|---|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['subset']} | {row['scorer']} | {row['n_pos']} | {row['n_neg']} | "
            f"{_fmt(row['auroc'])} | {_ci(row['delong_ci95'])} | {_ci(row['bootstrap_ci95'])} | "
            f"{row['n_for_halfwidth_0_05']} |"
        )
    lines.append("")
    lines.append("| Подвыборка | Контраст | ΔAUROC | Парный DeLong 95% | Парный бутстрап 95% | CI накрывает 0 |")
    lines.append("|---|---|---:|---|---|---|")
    for d in deltas:
        lines.append(
            f"| {d['subset']} | {d['contrast']} | {_fmt(d['delta'])} | {_ci(d['delong_ci95'])} | "
            f"{_ci(d['bootstrap_ci95'])} | {'да' if d['covers_zero_delong'] else 'нет'} |"
        )
    lines.append("")
    lines.append(headline_line)
    lines.append("")
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(headline_line)
    print(f"wrote {OUT_JSON}")
    print(f"wrote {OUT_MD}")


if __name__ == "__main__":
    main()
