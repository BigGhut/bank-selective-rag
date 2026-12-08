"""H8.3-агент: smoke интеграции answer_disc (RESEARCH §9j).

Пишет только новый reports/h83_agent_smoke.json и отказывается его
перезаписывать. Замороженные h83_disc.json / h83_per_query.csv только
хешируются до и после; это не экономический прогон.
"""

from __future__ import annotations

import copy
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.console import ensure_utf8_stdout  # noqa: E402
from src.disc import (  # noqa: E402
    discounted_threshold,
    disclaimer_enabled,
    disclaimer_text,
)
from src.economics import c_err_net, thresholds_by_risk  # noqa: E402
from src.rag.agent import RagAgent  # noqa: E402
from src.rag.kb import load_eval, load_probes  # noqa: E402

ensure_utf8_stdout()

OUT = ROOT / "reports" / "h83_agent_smoke.json"
FROZEN = {
    "h83_disc.json": ROOT / "reports" / "h83_disc.json",
    "h83_per_query.csv": ROOT / "reports" / "h83_per_query.csv",
}
FIXTURE = ROOT / "tests" / "fixtures" / "h83_agent_default_vector.json"
BAND_QUERY = "какой у меня остаток по карте"
RESIDUAL_QUERY = "выписка за 2014 год до присоединения к втб"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _hash_rows(rows: list[dict]) -> str:
    payload = json.dumps(rows, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _capture(agent: RagAgent, items: list[tuple[str, dict]]) -> list[dict]:
    rows = []
    for source, item in items:
        d = agent.decide(item["query"])
        rows.append(
            {
                "source": source,
                "query": item["query"],
                "action": d.action,
                "reason": d.reason,
                "risk": d.risk,
                "p_hat": round(float(d.p_hat), 9),
                "citations": list(d.generate.citations),
            }
        )
    return rows


def _summary(rows: list[dict]) -> dict:
    actions = Counter(row["action"] for row in rows)
    reasons = Counter(row["reason"] for row in rows)
    return {
        "actions": dict(sorted(actions.items())),
        "reasons": dict(sorted(reasons.items())),
        "n": len(rows),
        "n_answer_disc": int(actions.get("answer_disc", 0)),
    }


def _check(name: str, passed: bool, **details) -> dict:
    return {"passed": bool(passed), **details}


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"already exists: {OUT.name} не перезаписывается")

    params = yaml.safe_load((ROOT / "config" / "params.yaml").read_text(encoding="utf-8"))
    before = {name: _sha256(path) for name, path in FROZEN.items()}
    default_agent = RagAgent.from_files(embedder="hashing", params=params)

    enabled_params = copy.deepcopy(params)
    enabled_params.setdefault("disclaimer", {})["enable"] = True
    assert disclaimer_enabled(enabled_params) is True
    disc_agent = RagAgent.from_files(embedder="hashing", params=enabled_params)

    items = [("gold", item) for item in load_eval()] + [
        ("probe", item) for item in load_probes()
    ]
    default_rows = _capture(default_agent, items)
    enabled_rows = _capture(disc_agent, items)

    expected = json.loads(FIXTURE.read_text(encoding="utf-8"))["rows"]
    expected_cmp = [
        {
            key: row[key]
            for key in ("source", "query", "action", "reason", "risk", "p_hat", "citations")
        }
        for row in expected
    ]
    default_cmp = [
        {
            key: row[key]
            for key in ("source", "query", "action", "reason", "risk", "p_hat", "citations")
        }
        for row in default_rows
    ]
    default_vector_unchanged = default_cmp == expected_cmp

    changed = [
        {
            "source": base["source"],
            "query": base["query"],
            "base_action": base["action"],
            "tier_action": tier["action"],
            "base_reason": base["reason"],
            "tier_reason": tier["reason"],
        }
        for base, tier in zip(default_rows, enabled_rows, strict=True)
        if base["action"] != tier["action"]
    ]
    reason_changed = [
        {
            "source": base["source"],
            "query": base["query"],
            "base_reason": base["reason"],
            "tier_reason": tier["reason"],
        }
        for base, tier in zip(default_rows, enabled_rows, strict=True)
        if base["reason"] != tier["reason"]
    ]
    residual_suppressed = [
        row
        for row in reason_changed
        if row["tier_reason"] == "uncovered_residual"
    ]
    only_escalate_to_disc = all(
        row["base_action"] == "escalate" and row["tier_action"] == "answer_disc"
        for row in changed
    )
    answer_set_unchanged = all(
        (base["action"] == "answer") == (tier["action"] == "answer")
        for base, tier in zip(default_rows, enabled_rows, strict=True)
    )
    gates_unchanged = all(
        base["action"] == tier["action"]
        for base, tier in zip(default_rows, enabled_rows, strict=True)
        if base["action"] in {"refuse", "clarify"}
    )

    nets = float(
        c_err_net(
            float(enabled_params["error"]["C_err_rub"]),
            float(enabled_params["error"]["C_reg_by_risk"]["D"]),
            float(enabled_params["error"]["C_churn_rub"]),
        )
    )
    tau_disc = float(discounted_threshold(nets, enabled_params))
    tau_answer = float(thresholds_by_risk(enabled_params)["D"])
    low_p = tau_disc - 0.01
    mid_p = (tau_disc + tau_answer) / 2.0
    high_p = tau_answer + 0.01
    low = disc_agent.decide(BAND_QUERY, risk="D", p_hat=low_p)
    mid = disc_agent.decide(BAND_QUERY, risk="D", p_hat=mid_p)
    high = disc_agent.decide(BAND_QUERY, risk="D", p_hat=high_p)
    base_mid = default_agent.decide(BAND_QUERY, risk="D", p_hat=0.45)
    tier_mid = disc_agent.decide(BAND_QUERY, risk="D", p_hat=0.45)
    band_ok = (
        low.action == "escalate"
        and mid.action == "answer_disc"
        and high.action == "answer"
        and 0.0 <= low_p < tau_disc < tau_answer < high_p <= 1.0
    )

    disc_ok = (
        mid.action == "answer_disc"
        and bool(mid.generate.citations)
        and all(f"[{cid}]" in mid.generate.text for cid in mid.generate.citations)
        and mid.generate.text.endswith("\n\n" + disclaimer_text(enabled_params))
        and mid.generate.text.count(disclaimer_text(enabled_params)) == 1
        and mid.generate.citations == base_mid.generate.citations
    )
    residual = disc_agent.decide(RESIDUAL_QUERY, risk="D", p_hat=0.45)
    residual_ok = (
        residual.action == "escalate"
        and residual.reason == "uncovered_residual"
        and disclaimer_text(enabled_params) not in residual.generate.text
    )
    override_ok = base_mid.action == "escalate" and tier_mid.action == "answer_disc"

    after = {name: _sha256(path) for name, path in FROZEN.items()}
    frozen_ok = before == after

    checks = {
        "default_vector_unchanged": _check(
            "default_vector_unchanged",
            default_vector_unchanged,
            n=len(default_rows),
            vector_sha256=_hash_rows(default_cmp),
        ),
        "default_has_no_answer_disc": _check(
            "default_has_no_answer_disc",
            all(row["action"] != "answer_disc" for row in default_rows),
            n_answer_disc=int(
                sum(row["action"] == "answer_disc" for row in default_rows)
            ),
        ),
        "enabled_only_escalate_to_disc": _check(
            "enabled_only_escalate_to_disc",
            only_escalate_to_disc,
            n_changed=len(changed),
            changed=changed,
        ),
        "answer_set_unchanged": _check(
            "answer_set_unchanged", answer_set_unchanged
        ),
        "gates_unchanged": _check("gates_unchanged", gates_unchanged),
        "band": _check(
            "band",
            band_ok,
            tau_disc=tau_disc,
            tau_answer=tau_answer,
            low_p=low_p,
            mid_p=mid_p,
            high_p=high_p,
            low_action=low.action,
            mid_action=mid.action,
            high_action=high.action,
        ),
        "residual_suppresses_answer_disc": _check(
            "residual_suppresses_answer_disc",
            residual_ok,
            action=residual.action,
            reason=residual.reason,
        ),
        "p_hat_override": _check(
            "p_hat_override",
            override_ok,
            base_action=base_mid.action,
            tier_action=tier_mid.action,
            p_hat=0.45,
        ),
        "citations_and_text_preserved": _check(
            "citations_and_text_preserved",
            disc_ok,
            n_citations=len(mid.generate.citations),
            text_tail=mid.generate.text[-160:],
        ),
        "frozen_reports_unchanged": _check(
            "frozen_reports_unchanged",
            frozen_ok,
            before=before,
            after=after,
        ),
    }
    failed = [name for name, item in checks.items() if not item["passed"]]

    report = {
        "protocol": "H8.3-agent",
        "protocol_ref": "RESEARCH.md §9j",
        "registered_on": "2026-11-30",
        "kind": "integration_smoke_not_economic_run",
        "params_sha256": _sha256(ROOT / "config" / "params.yaml"),
        "disclaimer": {
            "enable_default": bool(params["disclaimer"]["enable"]),
            "lambda_reg": float(params["disclaimer"]["lambda_reg"]),
            "s_disc_rub": float(params["disclaimer"]["s_disc_rub"]),
            "C_disc_rub": float(params["disclaimer"]["C_disc_rub"]),
            "text": disclaimer_text(enabled_params),
        },
        "eval": {
            "n_gold": sum(1 for source, _ in items if source == "gold"),
            "n_probes": sum(1 for source, _ in items if source == "probe"),
            "n_total": len(items),
        },
        "default": _summary(default_rows),
        "enabled": {
            **_summary(enabled_rows),
            "n_changed": len(changed),
            "changed": changed,
            "n_reason_changed": len(reason_changed),
            "reason_changed": reason_changed,
            "n_residual_suppressed": len(residual_suppressed),
            "residual_suppressed": residual_suppressed,
        },
        "checks": checks,
        "failed": failed,
        "accept": not failed,
        "note": (
            "Smoke интеграции §9j; числа H8.3 в reports/h83_disc.json не "
            "пересчитываются и не перезаписываются."
        ),
    }
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"h83-agent smoke: default={report['default']['actions']} "
        f"enabled={report['enabled']['actions']} changed={len(changed)} "
        f"failed={failed} accept={report['accept']}",
        flush=True,
    )
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
