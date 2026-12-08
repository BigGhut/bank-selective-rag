"""H7.8 (по умолчанию) и H7.9 (--version v2). Не трогает experiment.json.

--version v2 пишет только reports/h79_*. h78_* не затирает.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.console import ensure_utf8_stdout  # noqa: E402

ensure_utf8_stdout()

from src.metrics import _json_safe  # noqa: E402
from src.rag.confidence import evaluate_h78, evaluate_h79  # noqa: E402

REPORTS = ROOT / "reports"


def _dump(obj):
    return json.dumps(_json_safe(obj), ensure_ascii=False, indent=2)


def _print_h79(summary: dict) -> None:
    h1, h2 = summary["h791"], summary["h792"]
    print("== H7.9 RAG confidence v2 ==")
    print(
        f"H7.9.1 accept={h1['accept']} failed={h1['failed']}  "
        f"H7.9.2 accept={h2['accept']} failed={h2['failed']}"
    )
    w = summary["weights"]
    print("feature → AUROC → weight")
    for feat, key in (
        ("coverage", "w_coverage"),
        ("fused_gap", "w_gap"),
        ("fused_top", "w_fused"),
        ("agree", "w_agree"),
    ):
        print(f"  {feat:12} {summary['feature_auroc'][feat]:.4f}  {float(w[key]):.4f}")
    print(f"agree_included={summary['agree_included']}  delta={summary['delta']:.4f}  weights_match_rule={summary['weights_match_rule']}")
    for name, block in summary["subgroups"].items():
        v2 = block["v2"]
        print(
            f"{name}: n={v2['n']} AUROC v2={v2['auroc']:.3f} CI={v2['ci95']} "
            f"exact={v2['exact_rank']['label']} ({v2['ci_note']})"
        )
    print(f"near-miss mean Δp={summary['nearmiss_mean_delta_p']:.3f}")
    for row in summary["nearmiss"]:
        print(f"  {row['pair_id']}: Δp={row['delta_p']:.3f} pass={row['pass_ge_0_10']}")
    print(
        f"deploy escalate={summary['probe_escalate_n']}/{summary['n_probes']} "
        f"pdn_answer={summary['pdn_11_12_answered']} gate_A_esc={summary['gate_A_escalate_n']} "
        f"hit@5={summary['hit_at_5']:.2f}"
    )
    print(
        f"₽/обр v1_deploy={summary['rub_per_contact_v1_deploy']:.2f} "
        f"v2_deploy={summary['rub_per_contact_v2_deploy']:.2f} "
        f"Δ={summary['rub_delta_v2_minus_v1']:.2f}"
    )
    print(f"NLI ran={summary['h793']['ran']} needed={summary['h793']['needed']}")
    if summary["hard_limit_note"]:
        print(summary["hard_limit_note"])
    print(f"agent stays on {summary['agent_version_recommendation']}")


def main_h79() -> int:
    df, summary = evaluate_h79()
    REPORTS.mkdir(exist_ok=True)
    csv_path = REPORTS / "h79_per_query.csv"
    prefer = [
        "query",
        "split",
        "probe_group",
        "pair_id",
        "role",
        "answerable",
        "gold_id",
        "p_v0",
        "p_v1",
        "p_v2_raw",
        "p_v2",
        "hit5",
        "action_v1_deploy",
        "action_v2_deploy",
        "action_v2_decide",
        "decide_reason",
        "decide_risk",
        "risk_deploy",
        "fused_top",
        "fused_gap",
        "agree",
        "overlap",
        "coverage",
        "n_query_tokens",
        "bm25_degenerate",
        "calib_A",
        "gate_A",
    ]
    cols = [c for c in prefer if c in df.columns]
    df[cols].to_csv(csv_path, index=False)
    conf_path = REPORTS / "h79_confidence.json"
    conf_path.write_text(_dump(summary), encoding="utf-8")
    _print_h79(summary)
    print(f"wrote {conf_path.name} {csv_path.name} h79_weights.json")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", choices=("v1", "v2"), default="v1")
    args = parser.parse_args()
    if args.version == "v2":
        return main_h79()
    df, summary = evaluate_h78()
    REPORTS.mkdir(exist_ok=True)
    csv_path = REPORTS / "h78_per_query.csv"
    out_cols = [
        "query",
        "split",
        "probe_group",
        "answerable",
        "p_v0",
        "p_v1",
        "hit5",
        "action",
        "risk",
        "risk_deploy",
        "action_v0_oracle",
        "action_v1_oracle",
        "action_v0_deploy",
        "action_v1_deploy",
        "fused_top",
        "fused_gap",
        "agree",
        "overlap",
        "coverage",
        "n_query_tokens",
        "bm25_degenerate",
    ]
    df[out_cols].to_csv(csv_path, index=False)

    conf_path = REPORTS / "h78_confidence.json"
    frozen = {k: v for k, v in summary.items() if k != "diagnostics"}
    conf_path.write_text(_dump(frozen), encoding="utf-8")
    (REPORTS / "h78_diagnostics.json").write_text(_dump(summary["diagnostics"]), encoding="utf-8")

    baseline = {
        "hit_at_5": summary["hit_at_5"],
        "auroc_v0": summary["auroc_v0"],
        "mean_p_v0_gold": summary["mean_p_v0_gold"],
        "mean_p_v0_probe": summary["mean_p_v0_probe"],
        "gold_actions": summary["gold_actions"],
        "probe_unknown_actions_if_v1_policy": summary["probe_unknown_actions"],
        "note": "v0 scores; policy actions in this file follow agent p_hat=v1",
    }
    (REPORTS / "h78_baseline.json").write_text(_dump(baseline), encoding="utf-8")

    print("== H7.8 RAG confidence ==")
    print(f"hit@5 gold={summary['hit_at_5']:.2f} ({summary['hit_n']}/{summary['n_gold']})")
    print(f"AUROC v0={summary['auroc_v0']:.3f}  v1={summary['auroc_v1']:.3f}")
    print(
        f"mean p_v1 gold={summary['mean_p_v1_gold']:.3f}  "
        f"probe={summary['mean_p_v1_probe']:.3f}  "
        f"gap={summary['mean_gap_v1']:.3f}  "
        f"CI={summary['mean_gap_v1_ci95']}"
    )
    print(
        f"probes escalate={summary['probe_escalate_n']}/{summary['n_probes']} "
        f"({summary['probe_escalate_share']:.3f})  "
        f"gold A={summary['gold_A_actions']}  gold D={summary['gold_D_actions']}"
    )
    print(f"H7.8.1 accept={summary['h781']['accept']}  H7.8.2 accept={summary['h782']['accept']}")
    d = summary["diagnostics"]
    print(
        f"deploy escalate v1={d['probe_escalate_deploy_v1']}/16  "
        f"excl-garbage AUROC v1={d['auroc_excl_garbage_v1']:.3f}  "
        f"hard AUROC v1={d['auroc_hard_pdn_faqlike_v1']:.3f}"
    )
    print(
        f"simplex AUROC>=0.80 & 0 gold-A-esc = {d['simplex']['n_auroc_ge_0_80_and_zero_gold_A_esc']}/"
        f"{d['simplex']['n_draws']}"
    )
    print(f"wrote {conf_path.name} {csv_path.name} h78_baseline.json h78_diagnostics.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
