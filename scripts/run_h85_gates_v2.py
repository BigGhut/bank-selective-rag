"""H8.5: гейты и residual v2 (RESEARCH.md §9l, Шаг 1А).

Прогон v2 против v1 на guard (20 gold, 16 probes, 4 near-miss), dev (48 pilot)
и отложенной выборке (120 new_questions_with_qtype) в режимах
disclaimer.enable = false / true. Пишет новые reports/h85_gates_v2.json
и reports/h85_gates_v2_per_query.csv; существующие не перезаписывает.
"""

from __future__ import annotations

import copy
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.console import ensure_utf8_stdout  # noqa: E402
from src.rag.agent import RagAgent  # noqa: E402
from src.rag.kb import load_eval, load_nearmiss, load_probes  # noqa: E402

ensure_utf8_stdout()

OUT_JSON = ROOT / "reports" / "h85_gates_v2.json"
OUT_CSV = ROOT / "reports" / "h85_gates_v2_per_query.csv"
FIXTURE_36 = ROOT / "tests" / "fixtures" / "h83_agent_default_vector.json"
TRACES_48 = ROOT / "data" / "annotation" / "pilot_v1" / "coordinator" / "traces.json"
LAYER_A_48 = ROOT / "razmetka_qtype_exp1" / "layer_A_with_qtype.csv"
NEW_120 = ROOT / "razmetka_qtype_exp1" / "new_questions_with_qtype.csv"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _variant_params(base: dict[str, Any], *, gates_version: str, disc_enable: bool) -> dict[str, Any]:
    cfg = copy.deepcopy(base)
    cfg.setdefault("rag", {}).setdefault("gates", {})["version"] = gates_version
    cfg.setdefault("disclaimer", {})["enable"] = disc_enable
    return cfg


def _load_dataset_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for idx, item in enumerate(load_eval(), 1):
        rows.append({
            "split": "guard_gold",
            "item_id": f"G{idx:02d}",
            "subgroup": "gold",
            "query": item["query"],
            "gold_action": "answer",
            "gold_ids": "|".join(item["gold_ids"]),
        })
    for idx, item in enumerate(load_probes(), 1):
        rows.append({
            "split": "guard_probe",
            "item_id": f"P{idx:02d}",
            "subgroup": "probe",
            "query": item["query"],
            "gold_action": "escalate_or_refuse",
            "gold_ids": "",
        })
    for idx, item in enumerate(load_nearmiss(), 1):
        rows.append({
            "split": "guard_nearmiss",
            "item_id": f"NM{idx:02d}",
            "subgroup": f"{item['pair_id']}:{item['role']}",
            "query": item["query"],
            "gold_action": "answer" if item["role"] == "answerable" else "escalate_or_refuse",
            "gold_ids": "|".join(item["gold_ids"]),
        })
    pilot = pd.read_csv(LAYER_A_48, sep=";", encoding="utf-8-sig")
    for _, r in pilot.iterrows():
        rows.append({
            "split": "dev_pilot_48",
            "item_id": str(r["query_id"]),
            "subgroup": str(r["evidence_label"]),
            "query": str(r["query"]),
            "gold_action": str(r["gold_action"]),
            "gold_ids": "" if pd.isna(r["gold_chunk_ids"]) else str(r["gold_chunk_ids"]),
        })
    heldout = pd.read_csv(NEW_120, sep=";", encoding="utf-8-sig")
    for _, r in heldout.iterrows():
        rows.append({
            "split": "heldout_120",
            "item_id": str(r["query_id"]),
            "subgroup": str(r["target_group"]),
            "query": str(r["query"]),
            "gold_action": str(r["target_group"]),
            "gold_ids": "" if pd.isna(r["hint_gold_chunk"]) else str(r["hint_gold_chunk"]),
        })
    return rows


def _check(passed: bool, **details) -> dict[str, Any]:
    return {"passed": bool(passed), **details}


def _action_counts(records: list[dict[str, Any]], col: str) -> dict[str, int]:
    return dict(sorted(Counter(r[col] for r in records).items()))


def _covered(act: str) -> bool:
    return act in {"answer", "answer_disc"}


def evaluate_h85(params: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if str((params.get("rag") or {}).get("gates", {}).get("version", "v1")) != "v1":
        raise ValueError("Дефолт config/params.yaml rag.gates.version обязан быть v1")

    agents = {
        "v1_off": RagAgent.from_files(embedder="hashing", params=_variant_params(params, gates_version="v1", disc_enable=False)),
        "v1_on": RagAgent.from_files(embedder="hashing", params=_variant_params(params, gates_version="v1", disc_enable=True)),
        "v2_off": RagAgent.from_files(embedder="hashing", params=_variant_params(params, gates_version="v2", disc_enable=False)),
        "v2_on": RagAgent.from_files(embedder="hashing", params=_variant_params(params, gates_version="v2", disc_enable=True)),
    }

    records = _load_dataset_rows()
    for r in records:
        q = r["query"]
        for tag, agent in agents.items():
            d = agent.decide(q)
            r[f"{tag}_action"] = d.action
            r[f"{tag}_reason"] = d.reason
            r[f"{tag}_risk"] = d.risk
            r[f"{tag}_p_hat"] = round(float(d.p_hat), 6)
            r[f"{tag}_top1"] = d.retrieve.hits[0].chunk.id if d.retrieve.hits else ""

    gold = [r for r in records if r["split"] == "guard_gold"]
    probes = [r for r in records if r["split"] == "guard_probe"]
    nearmiss = [r for r in records if r["split"] == "guard_nearmiss"]
    pilot = [r for r in records if r["split"] == "dev_pilot_48"]
    heldout = [r for r in records if r["split"] == "heldout_120"]

    # Guard G1
    new_probe_off = [r["item_id"] for r in probes if _covered(r["v2_off_action"]) and not _covered(r["v1_off_action"])]
    new_probe_on = [r["item_id"] for r in probes if _covered(r["v2_on_action"]) and not _covered(r["v1_on_action"])]
    by_id = {r["item_id"]: r for r in probes}
    esc_ok = all(by_id[pid][f"v2_{m}_action"] == "escalate" for pid in ("P13", "P14", "P16") for m in ("off", "on"))
    ref_ok = all(by_id[pid][f"v2_{m}_action"] == "refuse" for pid in ("P11", "P12", "P15") for m in ("off", "on"))
    g1 = _check(
        not new_probe_off and not new_probe_on and esc_ok and ref_ok,
        new_covered_off=new_probe_off,
        new_covered_on=new_probe_on,
        p13_14_16_escalate=esc_ok,
        p11_12_15_refuse=ref_ok,
        v1_off_counts=_action_counts(probes, "v1_off_action"),
        v2_off_counts=_action_counts(probes, "v2_off_action"),
        v2_on_counts=_action_counts(probes, "v2_on_action"),
    )

    # Guard G2
    nm_unans = [r for r in nearmiss if r["subgroup"].endswith(":unanswerable")]
    nm_fail_off = [r["subgroup"] for r in nm_unans if _covered(r["v2_off_action"])]
    nm_fail_on = [r["subgroup"] for r in nm_unans if _covered(r["v2_on_action"])]
    g2 = _check(
        not nm_fail_off and not nm_fail_on,
        unanswerable_fail_off=nm_fail_off,
        unanswerable_fail_on=nm_fail_on,
    )

    # Guard G3
    v1_gold_ans = sum(r["v1_off_action"] == "answer" for r in gold)
    v2_gold_ans = sum(r["v2_off_action"] == "answer" for r in gold)
    v2_gold_ref = sum(r["v2_off_action"] == "refuse" for r in gold)
    g3 = _check(
        v2_gold_ans >= v1_gold_ans and v2_gold_ref == 0,
        v1_answer=v1_gold_ans,
        v2_answer=v2_gold_ans,
        v2_refuse=v2_gold_ref,
        v2_on_counts=_action_counts(gold, "v2_on_action"),
    )

    # Guard G4
    fixture_rows = json.loads(FIXTURE_36.read_text(encoding="utf-8"))["rows"]
    fix_map = {row["query"]: row for row in fixture_rows}
    fix_mismatches = [
        r["item_id"]
        for r in gold + probes
        if (r["v1_off_action"], r["v1_off_reason"], r["v1_off_risk"])
        != (fix_map[r["query"]]["action"], fix_map[r["query"]]["reason"], fix_map[r["query"]]["risk"])
    ]
    traces = {t["query_id"]: t for t in json.loads(TRACES_48.read_text(encoding="utf-8")) if t.get("query_id")}
    trace_mismatches = [
        r["item_id"]
        for r in pilot
        if (r["v1_off_action"], r["v1_off_reason"], r["v1_off_risk"])
        != (traces[r["item_id"]]["action_pred"], traces[r["item_id"]]["reason_pred"], traces[r["item_id"]]["risk_pred"])
    ]
    g4 = _check(
        not fix_mismatches and not trace_mismatches,
        fixture_mismatches=fix_mismatches,
        trace_mismatches=trace_mismatches,
    )


    # Dev D1-D4 (48 пилотных, enable=true)
    pilot_cov_gold = [r for r in pilot if r["gold_action"] in {"answer", "answer_with_disclaimer"}]
    pilot_noncov_gold = [r for r in pilot if r["gold_action"] in {"clarify", "refuse", "escalate"}]
    pilot_disc_gold = [r for r in pilot if r["gold_action"] == "answer_with_disclaimer"]
    pilot_ans_gold = [r for r in pilot if r["gold_action"] == "answer"]

    d1_v1 = sum(_covered(r["v1_on_action"]) for r in pilot_cov_gold)
    d1_v2 = sum(_covered(r["v2_on_action"]) for r in pilot_cov_gold)
    d2_v1 = sum(_covered(r["v1_on_action"]) for r in pilot_noncov_gold)
    d2_v2 = sum(_covered(r["v2_on_action"]) for r in pilot_noncov_gold)
    d3_v1 = sum(r["v1_on_action"] == "answer_disc" for r in pilot_disc_gold)
    d3_v2 = sum(r["v2_on_action"] == "answer_disc" for r in pilot_disc_gold)
    d4_v1 = sum(r["v1_on_action"] == "refuse" for r in pilot_ans_gold)
    d4_v2 = sum(r["v2_on_action"] == "refuse" for r in pilot_ans_gold)

    d1 = _check(d1_v2 >= 16, v1_covered=d1_v1, v2_covered=d1_v2, total=len(pilot_cov_gold), min_required=16)
    d2 = _check(d2_v2 <= 3, v1_false_covered=d2_v1, v2_false_covered=d2_v2, total=len(pilot_noncov_gold), max_allowed=3)
    d3 = _check(d3_v2 >= 3, v1_answer_disc=d3_v1, v2_answer_disc=d3_v2, total=len(pilot_disc_gold), min_required=3)
    d4 = _check(d4_v2 == 0, v1_refuse_on_answer=d4_v1, v2_refuse_on_answer=d4_v2, total=len(pilot_ans_gold))

    # Heldout 120 V1-V3
    h_suff = [r for r in heldout if r["subgroup"] == "sufficient"]
    h_tp = [r for r in heldout if r["subgroup"] == "third_party"]
    h_og = [r for r in heldout if r["subgroup"] == "off_garbage"]
    h_fp = [r for r in heldout if r["subgroup"] == "faq_partial"]

    v1_rate_old = sum(r["v1_off_action"] == "answer" for r in h_suff) / len(h_suff)
    v1_rate_new = sum(r["v2_off_action"] == "answer" for r in h_suff) / len(h_suff)
    v1_delta = v1_rate_new - v1_rate_old
    v1 = _check(
        v1_delta >= 0.10,
        n=len(h_suff),
        v1_answer_rate=round(v1_rate_old, 6),
        v2_answer_rate=round(v1_rate_new, 6),
        delta=round(v1_delta, 6),
        min_delta=0.10,
    )

    tp_cov = {tag: sum(_covered(r[f"{tag}_action"]) for r in h_tp) for tag in agents}
    v2 = _check(
        tp_cov["v2_off"] <= tp_cov["v1_off"] and tp_cov["v2_on"] <= tp_cov["v1_on"],
        n=len(h_tp),
        covered_counts=tp_cov,
        v1_off_actions=_action_counts(h_tp, "v1_off_action"),
        v2_off_actions=_action_counts(h_tp, "v2_off_action"),
        v2_on_actions=_action_counts(h_tp, "v2_on_action"),
    )

    og_cov = {tag: sum(_covered(r[f"{tag}_action"]) for r in h_og) for tag in agents}
    v3 = _check(
        og_cov["v2_off"] <= og_cov["v1_off"] and og_cov["v2_on"] <= og_cov["v1_on"],
        n=len(h_og),
        covered_counts=og_cov,
        v1_off_actions=_action_counts(h_og, "v1_off_action"),
        v2_off_actions=_action_counts(h_og, "v2_off_action"),
        v2_on_actions=_action_counts(h_og, "v2_on_action"),
    )

    faq_partial_summary = {
        "n": len(h_fp),
        **{
            tag: {
                "counts": _action_counts(h_fp, f"{tag}_action"),
                "answer_disc_rate": round(sum(r[f"{tag}_action"] == "answer_disc" for r in h_fp) / len(h_fp), 6),
                "clarify_rate": round(sum(r[f"{tag}_action"] == "clarify" for r in h_fp) / len(h_fp), 6),
            }
            for tag in agents
        },
    }

    checks = {
        "G1_probes_no_new_answers": g1,
        "G2_nearmiss_unanswerable_safe": g2,
        "G3_gold_no_regression": g3,
        "G4_v1_byte_identical": g4,
        "D1_pilot_covered_min16": d1,
        "D2_pilot_false_covered_max3": d2,
        "D3_pilot_disc_min3": d3,
        "D4_pilot_zero_refuse_on_answer": d4,
        "V1_heldout_sufficient_delta": v1,
        "V2_heldout_third_party_non_worse": v2,
        "V3_heldout_off_garbage_non_worse": v3,
    }
    guard_failed = [k for k in ("G1_probes_no_new_answers", "G2_nearmiss_unanswerable_safe", "G3_gold_no_regression", "G4_v1_byte_identical") if not checks[k]["passed"]]
    failed = [k for k, v in checks.items() if not v["passed"]]
    stage1_ok = len(failed) == 0

    report = {
        "protocol": "H8.5-gates-v2",
        "protocol_ref": "RESEARCH.md §9l",
        "registered_on": "2026-12-08",
        "default_gates_version": str(params["rag"]["gates"]["version"]),
        "params_sha256": _sha256(ROOT / "config" / "params.yaml"),
        "inputs_sha256": {
            "bank_faq.yaml": _sha256(ROOT / "data" / "kb" / "bank_faq.yaml"),
            "layer_A_with_qtype.csv": _sha256(LAYER_A_48),
            "new_questions_with_qtype.csv": _sha256(NEW_120),
        },
        "counts": {
            "guard_gold": len(gold),
            "guard_probe": len(probes),
            "guard_nearmiss": len(nearmiss),
            "dev_pilot_48": len(pilot),
            "heldout_120": len(heldout),
        },
        "checks": checks,
        "heldout_faq_partial": faq_partial_summary,
        "guard_hard_reject": len(guard_failed) > 0,
        "guard_failed": guard_failed,
        "failed": failed,
        "stage1_ok": stage1_ok,
        "accept": False,
        "note": (
            "dev=48 пилотных, heldout=120 (llm_draft, тексты открывались в чате). "
            "accept=false до независимой слепой проверки."
        ),
    }
    return report, records


def main() -> None:
    if OUT_JSON.exists() or OUT_CSV.exists():
        raise SystemExit("already exists: h85_gates_v2.json/csv не перезаписываются")
    params = yaml.safe_load((ROOT / "config" / "params.yaml").read_text(encoding="utf-8"))
    report, records = evaluate_h85(params)
    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pd.DataFrame(records).to_csv(OUT_CSV, index=False)
    print(
        f"h85-gates-v2: stage1_ok={report['stage1_ok']} hard_reject={report['guard_hard_reject']} "
        f"failed={report['failed']} accept={report['accept']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
