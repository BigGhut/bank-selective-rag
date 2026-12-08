"""H8.3-агент: диагностика answer_disc на qtype-метках (RESEARCH §9k).

Метки gold_action — llm_draft, поэтому это диагностика, не принятие.
Пишет только новые reports/h83_agent_qtype*.json/.csv и отказывается
перезаписывать существующие.
"""

from __future__ import annotations

import copy
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.console import ensure_utf8_stdout  # noqa: E402
from src.disc import disclaimer_enabled, disclaimer_text  # noqa: E402
from src.rag.agent import RagAgent  # noqa: E402

ensure_utf8_stdout()

OUT_JSON = ROOT / "reports" / "h83_agent_qtype.json"
OUT_CSV = ROOT / "reports" / "h83_agent_qtype_per_query.csv"
LAYER_A = ROOT / "razmetka_qtype_exp1" / "layer_A_with_qtype.csv"
QTYPE_REVIEW = ROOT / "reports" / "2026-11-09_exp1_qtype" / "qtype_review.csv"
TRACES = ROOT / "data" / "annotation" / "pilot_v1" / "coordinator" / "traces.json"

AGENT_TO_GOLD = {
    "answer": "answer",
    "answer_disc": "answer_with_disclaimer",
    "escalate": "escalate",
    "refuse": "refuse",
    "clarify": "clarify",
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _norm(action: str) -> str:
    return AGENT_TO_GOLD.get(action, action)


def _confusion(gold: list[str], agent: list[str]) -> dict[str, dict[str, int]]:
    matrix: dict[str, dict[str, int]] = {}
    for g, a in zip(gold, agent, strict=True):
        matrix.setdefault(g, Counter())[a] += 1
    return {k: dict(v) for k, v in sorted(matrix.items())}


def _check(name: str, passed: bool, **details) -> dict:
    return {"passed": bool(passed), **details}


def main() -> None:
    if OUT_JSON.exists() or OUT_CSV.exists():
        raise SystemExit("already exists: h83_agent_qtype.json/csv не перезаписываются")

    params = yaml.safe_load((ROOT / "config" / "params.yaml").read_text(encoding="utf-8"))
    default_agent = RagAgent.from_files(embedder="hashing", params=params)

    enabled_params = copy.deepcopy(params)
    enabled_params.setdefault("disclaimer", {})["enable"] = True
    disc_agent = RagAgent.from_files(embedder="hashing", params=enabled_params)

    layer_a = pd.read_csv(LAYER_A, sep=";", encoding="utf-8-sig")
    review = pd.read_csv(QTYPE_REVIEW, sep=";", encoding="utf-8-sig")
    manual_type = dict(zip(review["query_id"], review["question_type_manual"], strict=True))
    traces = {
        t["query_id"]: t
        for t in json.loads(TRACES.read_text(encoding="utf-8"))
        if t.get("query_id")
    }

    if len(layer_a) != 48 or len(set(layer_a["query_id"])) != 48:
        raise RuntimeError("layer_A_with_qtype.csv должен содержать ровно 48 уникальных запросов")

    rows = []
    trace_mismatches = []
    for _, r in layer_a.iterrows():
        qid = str(r["query_id"])
        query = str(r["query"])
        gold_action = str(r["gold_action"])
        risk_gold = str(r["risk_gold"])
        qtype = str(manual_type.get(qid, "")) or None

        base = default_agent.decide(query)
        tier = disc_agent.decide(query)

        trace = traces.get(qid)
        if trace is None:
            trace_mismatches.append({"query_id": qid, "issue": "нет записи в traces.json"})
        elif (base.action, base.reason, base.risk) != (
            trace.get("action_pred"),
            trace.get("reason_pred"),
            trace.get("risk_pred"),
        ):
            trace_mismatches.append(
                {
                    "query_id": qid,
                    "query": query,
                    "base": (base.action, base.reason, base.risk),
                    "trace": (
                        trace.get("action_pred"),
                        trace.get("reason_pred"),
                        trace.get("risk_pred"),
                    ),
                }
            )

        disc_text = disclaimer_text(enabled_params)
        rows.append(
            {
                "query_id": qid,
                "query": query,
                "question_type_manual": qtype,
                "risk_gold": risk_gold,
                "gold_action": gold_action,
                "base_action": base.action,
                "base_reason": base.reason,
                "base_risk": base.risk,
                "base_p_hat": round(float(base.p_hat), 6),
                "tier_action": tier.action,
                "tier_reason": tier.reason,
                "tier_risk": tier.risk,
                "tier_p_hat": round(float(tier.p_hat), 6),
                "tier_citations": len(tier.generate.citations),
                "tier_text_has_disc": disc_text in tier.generate.text,
                "gold_covered": gold_action in {"answer", "answer_with_disclaimer"},
                "base_covered": base.action == "answer",
                "tier_covered": tier.action in {"answer", "answer_disc"},
            }
        )

    gold_actions = [r["gold_action"] for r in rows]
    base_actions = [r["base_action"] for r in rows]
    tier_actions = [r["tier_action"] for r in rows]

    base_agree = sum(1 for r in rows if _norm(r["base_action"]) == _norm(r["gold_action"]))
    tier_agree = sum(1 for r in rows if _norm(r["tier_action"]) == _norm(r["gold_action"]))

    gold_disc_rows = [r for r in rows if r["gold_action"] == "answer_with_disclaimer"]
    tier_disc_rows = [r for r in rows if r["tier_action"] == "answer_disc"]
    disc_hits = sum(
        1 for r in gold_disc_rows if r["tier_action"] == "answer_disc"
    )
    disc_recall = disc_hits / len(gold_disc_rows) if gold_disc_rows else None
    disc_precision = (
        sum(1 for r in tier_disc_rows if r["gold_action"] == "answer_with_disclaimer")
        / len(tier_disc_rows)
        if tier_disc_rows
        else None
    )

    gold_covered = sum(r["gold_covered"] for r in rows)
    base_covered = sum(r["base_covered"] for r in rows)
    tier_covered = sum(r["tier_covered"] for r in rows)

    changed = [
        {
            "query_id": r["query_id"],
            "query": r["query"],
            "base_action": r["base_action"],
            "tier_action": r["tier_action"],
            "gold_action": r["gold_action"],
        }
        for r in rows
        if r["base_action"] != r["tier_action"]
    ]
    only_escalate_to_disc = all(
        c["base_action"] == "escalate" and c["tier_action"] == "answer_disc" for c in changed
    )
    gates_unchanged = all(
        r["base_action"] == r["tier_action"]
        for r in rows
        if r["base_action"] in {"refuse", "clarify"}
    )
    disc_has_citations = all(r["tier_citations"] > 0 for r in tier_disc_rows)

    def _slice(key: str, value: str) -> dict:
        sub = [r for r in rows if r[key] == value]
        if not sub:
            return {}
        gd = sum(1 for r in sub if r["gold_action"] == "answer_with_disclaimer")
        td = sum(1 for r in sub if r["tier_action"] == "answer_disc")
        return {
            "n": len(sub),
            "gold_covered": sum(r["gold_covered"] for r in sub),
            "base_covered": sum(r["base_covered"] for r in sub),
            "tier_covered": sum(r["tier_covered"] for r in sub),
            "gold_answer_with_disclaimer": gd,
            "tier_answer_disc": td,
        }

    checks = {
        "base_matches_traces": _check(
            "base_matches_traces",
            not trace_mismatches,
            n=48,
            mismatches=trace_mismatches,
        ),
        "default_has_no_answer_disc": _check(
            "default_has_no_answer_disc",
            all(r["base_action"] != "answer_disc" for r in rows),
        ),
        "enabled_only_escalate_to_disc": _check(
            "enabled_only_escalate_to_disc",
            only_escalate_to_disc,
            n_changed=len(changed),
            changed=changed,
        ),
        "gates_unchanged": _check("gates_unchanged", gates_unchanged),
        "answer_disc_has_citations": _check(
            "answer_disc_has_citations", disc_has_citations, n=len(tier_disc_rows)
        ),
    }
    failed = [name for name, item in checks.items() if not item["passed"]]

    report = {
        "protocol": "H8.3-agent-qtype",
        "protocol_ref": "RESEARCH.md §9k",
        "registered_on": "2026-12-01",
        "kind": "diagnostic_only_not_acceptance",
        "labels_origin": "llm_draft",
        "params_sha256": _sha256(ROOT / "config" / "params.yaml"),
        "inputs_sha256": {
            "layer_A_with_qtype.csv": _sha256(LAYER_A),
            "qtype_review.csv": _sha256(QTYPE_REVIEW),
            "traces.json": _sha256(TRACES),
        },
        "disclaimer": {
            "enable_default": bool(params["disclaimer"]["enable"]),
            "text": disclaimer_text(enabled_params),
        },
        "n": len(rows),
        "agreement": {
            "base_vs_gold": {"n_agree": base_agree, "rate": base_agree / len(rows)},
            "tier_vs_gold": {"n_agree": tier_agree, "rate": tier_agree / len(rows)},
            "base_confusion": _confusion(gold_actions, base_actions),
            "tier_confusion": _confusion(gold_actions, tier_actions),
        },
        "coverage": {
            "gold": gold_covered,
            "base": base_covered,
            "tier": tier_covered,
            "delta_tier_minus_base": tier_covered - base_covered,
            "delta_tier_minus_gold": tier_covered - gold_covered,
        },
        "band": {
            "n_gold_answer_with_disclaimer": len(gold_disc_rows),
            "n_tier_answer_disc": len(tier_disc_rows),
            "disc_hits": disc_hits,
            "disc_recall": disc_recall,
            "disc_precision": disc_precision,
            "gold_disc_base_actions": Counter(
                r["base_action"] for r in gold_disc_rows
            ),
            "gold_disc_tier_actions": Counter(
                r["tier_action"] for r in gold_disc_rows
            ),
        },
        "changed": changed,
        "checks": checks,
        "failed": failed,
        "accept": None,
        "note": (
            "Диагностика на llm_draft-метках; не человеческое золото, не принятие, "
            "не экономическая оценка."
        ),
    }
    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pd.DataFrame(rows).to_csv(OUT_CSV, index=False)
    print(
        f"h83-agent-qtype: n={len(rows)} base_agree={base_agree} tier_agree={tier_agree} "
        f"coverage {base_covered}->{tier_covered} (gold {gold_covered}) "
        f"disc hits={disc_hits}/{len(gold_disc_rows)} changed={len(changed)} failed={failed}",
        flush=True,
    )
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
