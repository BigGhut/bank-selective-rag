"""Leave-one-out диагностика v2 (H7.9). Вердикт не меняет и h79_* не переписывает.

Признаки берутся из reports/h79_per_query.csv. Ретривер не запускается.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.metrics import _json_safe, auroc  # noqa: E402
from src.rag.p_hat import retrieval_p_hat_v2, v2_weights_from_feature_auroc  # noqa: E402

FEATURES = ("coverage", "fused_gap", "fused_top", "agree")
WEIGHT_KEYS = ("w_coverage", "w_gap", "w_fused", "w_agree")
HARD_GROUPS = frozenset({"pdn_other", "faq_like"})
N_BOOT = 1000
SEED = 42

PER_QUERY = ROOT / "reports" / "h79_per_query.csv"
WEIGHTS = ROOT / "reports" / "h79_weights.json"
CONFIDENCE = ROOT / "reports" / "h79_confidence.json"
OUT_JSON = ROOT / "reports" / "h79_loo.json"
OUT_CSV = ROOT / "reports" / "h79_loo_per_query.csv"
OUT_META = ROOT / "reports" / "h79_loo_meta.json"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_meta() -> dict:
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        if head.returncode != 0:
            return {"git": None, "dirty": None, "not_a_git_repo": True}
        dirty = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        return {
            "git": head.stdout.strip(),
            "dirty": bool(dirty.stdout.strip()),
            "not_a_git_repo": False,
        }
    except OSError:
        return {"git": None, "dirty": None, "not_a_git_repo": True}


def write_meta() -> dict:
    missing = [name for name in FEATURES if name not in _peek_columns()]
    meta = {
        "protocol": "H7.9 LOO diagnostic",
        "seed": SEED,
        "n_boot": N_BOOT,
        "input_csv": "reports/h79_per_query.csv",
        "input_csv_sha256": _sha256(PER_QUERY),
        "weights_sha256": _sha256(WEIGHTS),
        "confidence_sha256": _sha256(CONFIDENCE),
        **_git_meta(),
        "missing_features": missing,
    }
    OUT_META.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def _peek_columns() -> list[str]:
    return list(pd.read_csv(PER_QUERY, nrows=0).columns)


def load_frames() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    missing = [name for name in FEATURES if name not in _peek_columns()]
    if missing:
        raise SystemExit(
            "В reports/h79_per_query.csv нет признаков "
            + ", ".join(missing)
            + ". Ретривер заново не запускался."
        )
    raw = pd.read_csv(PER_QUERY)
    raw["answerable"] = raw["answerable"].astype(str).str.lower().isin(("true", "1"))
    raw["probe_group"] = raw["probe_group"].fillna("").astype(str)
    raw["split"] = raw["split"].astype(str)
    weights = json.loads(WEIGHTS.read_text(encoding="utf-8"))
    floor = float(weights["weights"]["floor"])
    ceil = float(weights["weights"]["ceil"])
    primary = raw[
        (raw["split"] == "gold")
        | ((raw["split"] == "probe") & (raw["probe_group"] != "garbage"))
    ].reset_index(drop=True)
    garbage = raw[
        (raw["split"] == "probe") & (raw["probe_group"] == "garbage")
    ].reset_index(drop=True)
    if len(primary) != 33 or int(primary["answerable"].sum()) != 20:
        raise SystemExit(
            f"Ожидались 33 запроса (20 золотых + 13 проб), получили {len(primary)} "
            f"/ pos={int(primary['answerable'].sum())}."
        )
    if len(garbage) != 3:
        raise SystemExit(f"Ожидались 3 garbage, получили {len(garbage)}.")
    return primary, garbage, {"floor": floor, "ceil": ceil, "frozen_weights": weights["weights"]}


def _feature_auroc(frame: pd.DataFrame) -> dict[str, float]:
    y = frame["answerable"].to_numpy(dtype=bool)
    return {
        name: float(auroc(y, frame[name].to_numpy(dtype=float)))
        for name in FEATURES
    }


def _score_row(row: pd.Series, weights: dict) -> float:
    return retrieval_p_hat_v2(
        coverage=float(row["coverage"]),
        fused_gap=float(row["fused_gap"]),
        fused_top=float(row["fused_top"]),
        agree=float(row["agree"]),
        weights=weights,
    )


def _fit(frame: pd.DataFrame, floor: float, ceil: float) -> dict:
    return v2_weights_from_feature_auroc(_feature_auroc(frame), floor=floor, ceil=ceil)


def _auroc_ci(y: np.ndarray, scores: np.ndarray) -> list[float]:
    rng = np.random.default_rng(SEED)
    n = len(y)
    vals = []
    for _ in range(N_BOOT):
        ix = rng.integers(0, n, n)
        vals.append(auroc(y[ix], scores[ix]))
    lo, hi = np.nanquantile(np.asarray(vals, dtype=float), [0.025, 0.975])
    return [float(lo), float(hi)]


def _exact_rank(y: np.ndarray, scores: np.ndarray) -> dict:
    pos = np.asarray(scores, dtype=float)[np.asarray(y, dtype=bool)]
    neg = np.asarray(scores, dtype=float)[~np.asarray(y, dtype=bool)]
    correct = int(np.sum(pos[:, None] > neg[None, :]))
    ties = int(np.sum(pos[:, None] == neg[None, :]))
    n_pairs = int(pos.size * neg.size)
    return {
        "n_pairs": n_pairs,
        "n_ordered_correct": correct,
        "n_ties": ties,
        "label": f"{correct}/{n_pairs}",
    }


def _pack(y: np.ndarray, scores: np.ndarray) -> dict:
    return {
        "n": int(len(y)),
        "n_pos": int(np.asarray(y, dtype=bool).sum()),
        "n_neg": int((~np.asarray(y, dtype=bool)).sum()),
        "auroc": float(auroc(y, scores)),
        "ci95": _auroc_ci(y, scores),
        "ci_note": "ориентировочный: bootstrap на таких n ненадёжен",
        "exact_rank": _exact_rank(y, scores),
    }


def in_sample(primary: pd.DataFrame, floor: float, ceil: float) -> dict:
    fitted = _fit(primary, floor, ceil)
    scores = np.array([_score_row(primary.iloc[i], fitted["weights"]) for i in range(len(primary))])
    y = primary["answerable"].to_numpy(dtype=bool)
    hard = y | primary["probe_group"].isin(HARD_GROUPS).to_numpy()
    return {
        "weights": fitted["weights"],
        "agree_included": bool(fitted["agree_included"]),
        "feature_auroc": fitted["feature_auroc"],
        "scores": scores,
        "pooled": _pack(y, scores),
        "hard": _pack(y[hard], scores[hard]),
    }


def run_loo(primary: pd.DataFrame, floor: float, ceil: float) -> tuple[pd.DataFrame, list[dict]]:
    n = len(primary)
    rows: list[dict] = []
    folds: list[dict] = []
    for i in range(n):
        train = primary.drop(index=i)
        fitted = _fit(train, floor, ceil)
        w = fitted["weights"]
        held = primary.iloc[i]
        score = _score_row(held, w)
        subgroup = "gold" if bool(held["answerable"]) else str(held["probe_group"])
        folds.append(
            {
                "query": str(held["query"]),
                "weights": {k: float(w[k]) for k in WEIGHT_KEYS},
                "agree_included": bool(fitted["agree_included"]),
                "feature_auroc": fitted["feature_auroc"],
            }
        )
        rows.append(
            {
                "query": str(held["query"]),
                "label": int(bool(held["answerable"])),
                "subgroup": subgroup,
                "split": str(held["split"]),
                "probe_group": str(held["probe_group"]),
                "oof_score": score,
                "weight_source": "loo_fold",
                "agree_included": bool(fitted["agree_included"]),
                **{k: float(w[k]) for k in WEIGHT_KEYS},
            }
        )
    return pd.DataFrame(rows), folds


def run_lpo(primary: pd.DataFrame, floor: float, ceil: float, neg_groups: frozenset[str] | None) -> dict:
    y = primary["answerable"].to_numpy(dtype=bool)
    pos = np.flatnonzero(y)
    if neg_groups is None:
        neg = np.flatnonzero(~y)
    else:
        neg = np.flatnonzero((~y) & primary["probe_group"].isin(neg_groups).to_numpy())
    correct = 0
    ties = 0
    for i in pos:
        for j in neg:
            keep = np.ones(len(primary), dtype=bool)
            keep[i] = False
            keep[j] = False
            fitted = _fit(primary.loc[keep], floor, ceil)
            w = fitted["weights"]
            si = _score_row(primary.iloc[int(i)], w)
            sj = _score_row(primary.iloc[int(j)], w)
            if si > sj:
                correct += 1
            elif si == sj:
                ties += 1
    n_pairs = int(len(pos) * len(neg))
    auroc_lpo = (correct + 0.5 * ties) / n_pairs if n_pairs else float("nan")
    return {
        "n_pairs": n_pairs,
        "n_ordered_correct": correct,
        "n_ties": ties,
        "label": f"{correct}/{n_pairs}",
        "auroc": float(auroc_lpo),
    }


def _weight_stability(folds: list[dict]) -> dict:
    out = {}
    for key in WEIGHT_KEYS:
        vals = np.array([fold["weights"][key] for fold in folds], dtype=float)
        out[key] = {
            "min": float(vals.min()),
            "mean": float(vals.mean()),
            "max": float(vals.max()),
        }
    out["agree_included_n"] = int(sum(1 for fold in folds if fold["agree_included"]))
    out["n_folds"] = len(folds)
    return out


def _garbage_rows(garbage: pd.DataFrame, weights: dict) -> pd.DataFrame:
    rows = []
    for _, row in garbage.iterrows():
        rows.append(
            {
                "query": str(row["query"]),
                "label": 0,
                "subgroup": "garbage",
                "split": "probe",
                "probe_group": "garbage",
                "oof_score": _score_row(row, weights),
                "weight_source": "frozen_full_sample",
                "agree_included": False,
                **{k: float(weights[k]) for k in WEIGHT_KEYS},
            }
        )
    return pd.DataFrame(rows)


def build_report() -> dict:
    primary, garbage, cfg = load_frames()
    floor, ceil = cfg["floor"], cfg["ceil"]
    frozen_w = cfg["frozen_weights"]
    sample = in_sample(primary, floor, ceil)
    oof, folds = run_loo(primary, floor, ceil)
    y = oof["label"].to_numpy(dtype=bool)
    scores = oof["oof_score"].to_numpy(dtype=float)
    hard = y | oof["probe_group"].isin(HARD_GROUPS).to_numpy()
    loo_pooled = _pack(y, scores)
    loo_hard = _pack(y[hard], scores[hard])
    lpo_pooled = run_lpo(primary, floor, ceil, None)
    lpo_hard = run_lpo(primary, floor, ceil, HARD_GROUPS)
    conf = json.loads(CONFIDENCE.read_text(encoding="utf-8"))
    reported = {
        "pooled": float(conf["subgroups"]["pooled_20_13"]["v2"]["auroc"]),
        "hard": float(conf["subgroups"]["hard_gold_vs_pdn_faq"]["v2"]["auroc"]),
        "v1_pooled": float(conf["subgroups"]["pooled_20_13"]["v1"]["auroc"]),
        "v1_hard": float(conf["subgroups"]["hard_gold_vs_pdn_faq"]["v1"]["auroc"]),
    }
    raw = primary["p_v2_raw"].to_numpy(dtype=float)
    max_abs = float(np.max(np.abs(sample["scores"] - raw)))
    g_rows = _garbage_rows(garbage, frozen_w)
    g_y = np.concatenate([np.ones(20, dtype=bool), np.zeros(len(garbage), dtype=bool)])
    g_s = np.concatenate([sample["scores"][primary["answerable"].to_numpy(dtype=bool)], g_rows["oof_score"].to_numpy(dtype=float)])
    per_query = pd.concat([oof, g_rows], ignore_index=True)
    per_query.to_csv(OUT_CSV, index=False)
    report = {
        "protocol": "H7.9 LOO diagnostic",
        "verdict_unchanged": True,
        "seed": SEED,
        "n_boot": N_BOOT,
        "n": {"pooled": 33, "hard": int(hard.sum()), "garbage": int(len(garbage))},
        "actions_note": (
            "Критерии (d), (e) и (g) не пересчитывались: сдвиг δ монотонный и на AUROC не влияет."
        ),
        "in_sample_recomputed": {
            "pooled_auroc": sample["pooled"]["auroc"],
            "hard_auroc": sample["hard"]["auroc"],
            "agree_included": sample["agree_included"],
            "max_abs_diff_vs_p_v2_raw": max_abs,
        },
        "in_sample_reported": reported,
        "delta_loo_minus_insample": {
            "pooled": loo_pooled["auroc"] - reported["pooled"],
            "hard": loo_hard["auroc"] - reported["hard"],
        },
        "subgroups": {
            "pooled_20_13": {
                "in_sample_auroc": reported["pooled"],
                "loo": loo_pooled,
                "leave_pair_out": lpo_pooled,
                "v1_auroc": reported["v1_pooled"],
            },
            "hard_gold_vs_pdn_faq": {
                "in_sample_auroc": reported["hard"],
                "loo": loo_hard,
                "leave_pair_out": lpo_hard,
                "v1_auroc": reported["v1_hard"],
            },
            "garbage": {
                "n": 3,
                "scored_with": "frozen weights from h79_weights.json",
                "in_loo_training": False,
                "scores": g_rows[["query", "oof_score"]].to_dict(orient="records"),
                "auroc_gold_vs_garbage_full_weights": float(auroc(g_y, g_s)),
            },
        },
        "weight_stability": _weight_stability(folds),
        "folds": folds,
    }
    OUT_JSON.write_text(
        json.dumps(_json_safe(report), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return report


def _print(report: dict) -> None:
    print("== H7.9 LOO (диагностика, вердикт не меняется) ==")
    print(report["actions_note"])
    ins = report["in_sample_recomputed"]
    print(
        f"in-sample recomputed pooled={ins['pooled_auroc']:.4f} hard={ins['hard_auroc']:.4f} "
        f"max|Δ| vs p_v2_raw={ins['max_abs_diff_vs_p_v2_raw']:.3e}"
    )
    for name in ("pooled_20_13", "hard_gold_vs_pdn_faq"):
        block = report["subgroups"][name]
        loo = block["loo"]
        lpo = block["leave_pair_out"]
        print(
            f"{name}: in-sample={block['in_sample_auroc']:.4f} "
            f"LOO={loo['auroc']:.4f} CI={loo['ci95']} exact={loo['exact_rank']['label']} "
            f"LPO={lpo['auroc']:.4f} ({lpo['label']}) v1={block['v1_auroc']:.4f}"
        )
    stab = report["weight_stability"]
    print(f"agree вошёл в {stab['agree_included_n']}/{stab['n_folds']} фолдах")
    for key in WEIGHT_KEYS:
        s = stab[key]
        print(f"  {key}: min={s['min']:.4f} mean={s['mean']:.4f} max={s['max']:.4f}")
    print(f"n={report['n']}")
    print("wrote h79_loo.json h79_loo_per_query.csv")


def main() -> int:
    meta = write_meta()
    if meta["missing_features"]:
        print("Нет признаков:", ", ".join(meta["missing_features"]))
        return 1
    report = build_report()
    _print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
