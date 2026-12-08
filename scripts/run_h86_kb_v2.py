"""H8.6: сравнение связки 1А+1Б (kb v1/v2 × gates v1/v2, RESEARCH.md §9m).

Пишет новые reports/h86_kb_v2.json и reports/h86_kb_v2_per_query.csv;
существующие не перезаписывает.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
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
from src.rag.kb import load_chunks, load_eval, load_nearmiss, load_probes  # noqa: E402

ensure_utf8_stdout()

OUT_JSON = ROOT / "reports" / "h86_kb_v2.json"
OUT_CSV = ROOT / "reports" / "h86_kb_v2_per_query.csv"
KB_V1 = ROOT / "data" / "kb" / "bank_faq.yaml"
KB_V2 = ROOT / "data" / "kb" / "bank_faq_v2.yaml"
FIXTURE_36 = ROOT / "tests" / "fixtures" / "h83_agent_default_vector.json"
TRACES_48 = ROOT / "data" / "annotation" / "pilot_v1" / "coordinator" / "traces.json"
CHUNK_MAP = ROOT / "data" / "annotation" / "pilot_v1" / "coordinator" / "chunk_id_map.json"
LAYER_A_48 = ROOT / "razmetka_qtype_exp1" / "layer_A_with_qtype.csv"
NEW_120 = ROOT / "razmetka_qtype_exp1" / "new_questions_with_qtype.csv"

FORBIDDEN_PROBE_PATTERNS = (
    r"свифт|swift", r"юрлиц", r"германи", r"private\s+banking",
    r"персональн[а-яё]*\s+менеджер", r"ключев[а-яё]*\s+ставк",
    r"кредитн[а-яё]*\s+рейтинг", r"\bбюр[оа]\b", r"\bбки\b",
    r"форекс|forex", r"2014", r"присоединен", r"банк[а-яё]*\s+москв",
    r"бм-банк|\bбм\b", r"\bмил[ьяюейи]\b|\bмилями\b", r"авиакомпан",
    r"борщ", r"лиг[аи]\s+чемпион", r"криптовалют|биткоин",
)

NEW_CARDS_SMOKE = (
    ("B-savings-account", "Чем накопительный счёт отличается от вклада и как начисляются проценты?"),
    ("C-close-deposit", "Как досрочно закрыть вклад и как работает автопролонгация?"),
    ("A-dbo-restore", "Как восстановить логин в интернет-банк и настроить push-уведомления?"),
    ("C-change-codeword", "Где сменить кодовое слово и обновить паспортные данные профиля?"),
    ("B-currency-exchange", "Как заказать наличную иностранную валюту в кассу отделения?"),
    ("C-currency-account", "Как открыть валютный счёт и перевести деньги между своими счетами?"),
    ("A-office-services", "Как записаться на визит в отделение и найти ближайший банкомат?"),
    ("C-power-of-attorney", "Как оформить доверенность на обслуживание счёта в отделении?"),
    ("A-statement-tariffs", "Сколько стоит электронная выписка и заверенная справка с печатью?"),
    ("B-tax-certificates", "Где получить справку об уплаченных процентах по ипотеке для налогового вычета?"),
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _variant(base: dict[str, Any], *, kb_path: Path, gates_ver: str, disc: bool) -> dict[str, Any]:
    cfg = copy.deepcopy(base)
    cfg.setdefault("rag", {})["kb_path"] = str(kb_path)
    cfg["rag"].setdefault("gates", {})["version"] = gates_ver
    cfg.setdefault("disclaimer", {})["enable"] = disc
    return cfg


def _covered(act: str) -> bool:
    return act in {"answer", "answer_disc"}


def _counts(rows: list[dict[str, Any]], col: str) -> dict[str, int]:
    return dict(sorted(Counter(r[col] for r in rows).items()))


def _load_rows(id_map: dict[str, str]) -> list[dict[str, Any]]:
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
        raw_ids = [] if pd.isna(r["gold_chunk_ids"]) else str(r["gold_chunk_ids"]).split("|")
        mapped = "|".join(id_map.get(k, k) for k in raw_ids if k)
        rows.append({
            "split": "dev_pilot_48",
            "item_id": str(r["query_id"]),
            "subgroup": str(r["evidence_label"]),
            "query": str(r["query"]),
            "gold_action": str(r["gold_action"]),
            "gold_ids": mapped,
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


def evaluate_h86(params: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if str((params.get("rag") or {}).get("kb_path", "")) != "data/kb/bank_faq.yaml":
        raise ValueError("Дефолт config/params.yaml rag.kb_path обязан быть data/kb/bank_faq.yaml")

    id_map = json.loads(CHUNK_MAP.read_text(encoding="utf-8"))
    specs = {
        "v1_v1_off": (KB_V1, "v1", False),
        "v1_v1_on": (KB_V1, "v1", True),
        "v2_v1_off": (KB_V2, "v1", False),
        "v2_v1_on": (KB_V2, "v1", True),
        "v1_v2_off": (KB_V1, "v2", False),
        "v1_v2_on": (KB_V1, "v2", True),
        "v2_v2_off": (KB_V2, "v2", False),
        "v2_v2_on": (KB_V2, "v2", True),
    }
    agents = {
        tag: RagAgent.from_files(embedder="hashing", params=_variant(params, kb_path=kb, gates_ver=gv, disc=dc))
        for tag, (kb, gv, dc) in specs.items()
    }

    rows = _load_rows(id_map)
    for r in rows:
        q = r["query"]
        gold_set = {x for x in r["gold_ids"].split("|") if x}
        for tag, agent in agents.items():
            d = agent.decide(q)
            hit_ids = [h.chunk.id for h in d.retrieve.hits]
            r[f"{tag}_action"] = d.action
            r[f"{tag}_reason"] = d.reason
            r[f"{tag}_top1"] = hit_ids[0] if hit_ids else ""
            if gold_set:
                r[f"{tag}_hit1"] = bool(hit_ids and hit_ids[0] in gold_set)
                r[f"{tag}_hit5"] = bool(set(hit_ids) & gold_set)

    gold = [r for r in rows if r["split"] == "guard_gold"]
    probes = [r for r in rows if r["split"] == "guard_probe"]
    nearmiss = [r for r in rows if r["split"] == "guard_nearmiss"]
    pilot = [r for r in rows if r["split"] == "dev_pilot_48"]
    heldout = [r for r in rows if r["split"] == "heldout_120"]

    # G1: лексический запрет
    chunks_v1 = load_chunks(KB_V1)
    chunks_v2 = load_chunks(KB_V2)
    lex_hits = []
    for c in chunks_v2:
        txt = f"{c.title} {c.text}".lower()
        for pat in FORBIDDEN_PROBE_PATTERNS:
            if re.search(pat, txt):
                lex_hits.append({"chunk_id": c.id, "pattern": pat})
    g1 = _check(not lex_hits, v1_cards=len(chunks_v1), v2_cards=len(chunks_v2), lexical_hits=lex_hits)

    # G2: пробы на kb_v2
    by_id = {r["item_id"]: r for r in probes}
    new_probe_cov = {
        tag: [r["item_id"] for r in probes if _covered(r[f"{tag}_action"]) and not _covered(r["v1_v1_off_action"])]
        for tag in ("v2_v1_off", "v2_v1_on", "v2_v2_off", "v2_v2_on")
    }
    esc_ok = all(
        by_id[pid][f"{tag}_action"] == "escalate"
        for pid in ("P13", "P14", "P16")
        for tag in ("v2_v1_off", "v2_v1_on", "v2_v2_off", "v2_v2_on")
    )
    ref_ok = all(
        by_id[pid][f"{tag}_action"] == "refuse"
        for pid in ("P11", "P12", "P15")
        for tag in ("v2_v1_off", "v2_v1_on", "v2_v2_off", "v2_v2_on")
    )
    g2 = _check(
        all(not v for v in new_probe_cov.values()) and esc_ok and ref_ok,
        new_covered=new_probe_cov,
        p13_14_16_escalate=esc_ok,
        p11_12_15_refuse=ref_ok,
    )

    # G3: near-miss unanswerable
    nm_unans = [r for r in nearmiss if r["subgroup"].endswith(":unanswerable")]
    nm_fails = {
        tag: [r["subgroup"] for r in nm_unans if _covered(r[f"{tag}_action"])]
        for tag in ("v2_v1_off", "v2_v1_on", "v2_v2_off", "v2_v2_on")
    }
    g3 = _check(all(not v for v in nm_fails.values()), unanswerable_fails=nm_fails)

    # G4: неизменность базового пути
    fix_map = {row["query"]: row for row in json.loads(FIXTURE_36.read_text(encoding="utf-8"))["rows"]}
    fix_err = [
        r["item_id"]
        for r in gold + probes
        if (r["v1_v1_off_action"], r["v1_v1_off_reason"]) != (fix_map[r["query"]]["action"], fix_map[r["query"]]["reason"])
    ]
    traces = {t["query_id"]: t for t in json.loads(TRACES_48.read_text(encoding="utf-8")) if t.get("query_id")}
    tr_err = [
        r["item_id"]
        for r in pilot
        if (r["v1_v1_off_action"], r["v1_v1_off_reason"]) != (traces[r["item_id"]]["action_pred"], traces[r["item_id"]]["reason_pred"])
    ]
    g4 = _check(len(chunks_v1) == 40 and not fix_err and not tr_err, fixture_mismatches=fix_err, trace_mismatches=tr_err)


    # R1-R2: 20 gold
    r1_h1_v1 = sum(r["v1_v1_off_hit1"] for r in gold) / len(gold)
    r1_h1_v2 = sum(r["v2_v1_off_hit1"] for r in gold) / len(gold)
    r1_h5_v2 = sum(r["v2_v1_off_hit5"] for r in gold) / len(gold)
    r1 = _check(
        r1_h1_v2 >= 0.95 and r1_h5_v2 == 1.0,
        v1_hit_at_1=round(r1_h1_v1, 6),
        v2_hit_at_1=round(r1_h1_v2, 6),
        v2_hit_at_5=round(r1_h5_v2, 6),
    )
    r2_ans_v1 = sum(r["v1_v1_off_action"] == "answer" for r in gold)
    r2_ans_v2 = sum(r["v2_v1_off_action"] == "answer" for r in gold)
    r2_ans_combo = sum(r["v2_v2_off_action"] == "answer" for r in gold)
    r2 = _check(
        r2_ans_v2 >= 19,
        v1_v1_off_answer=r2_ans_v1,
        v2_v1_off_answer=r2_ans_v2,
        v2_v2_off_answer=r2_ans_combo,
        v2_v2_on_counts=_counts(gold, "v2_v2_on_action"),
    )

    # D1-D3: 48 пилотных
    p_ans = [r for r in pilot if r["gold_action"] == "answer"]
    p_cov = [r for r in pilot if r["gold_action"] in {"answer", "answer_with_disclaimer"}]
    p_noncov = [r for r in pilot if r["gold_action"] in {"clarify", "refuse", "escalate"}]
    d1_h1_v1 = sum(r["v1_v1_off_hit1"] for r in p_ans)
    d1_h1_v2 = sum(r["v2_v1_off_hit1"] for r in p_ans)
    d1 = _check(d1_h1_v2 >= 21, v1_hit1=d1_h1_v1, v2_hit1=d1_h1_v2, total=len(p_ans), min_required=21)

    cov_by_cfg = {
        tag: sum(_covered(r[f"{tag}_action"]) for r in p_cov)
        for tag in ("v1_v1_on", "v2_v1_on", "v1_v2_on", "v2_v2_on")
    }
    d2 = _check(cov_by_cfg["v2_v2_on"] >= 24, covered_32=cov_by_cfg, min_required=24)

    false_by_cfg = {
        tag: sum(_covered(r[f"{tag}_action"]) for r in p_noncov)
        for tag in ("v1_v1_on", "v2_v1_on", "v1_v2_on", "v2_v2_on")
    }
    d3 = _check(false_by_cfg["v2_v2_on"] <= 3, false_covered_16=false_by_cfg, max_allowed=3)

    # V1-V3: 120 отложенных
    h_suff = [r for r in heldout if r["subgroup"] == "sufficient"]
    h_tp = [r for r in heldout if r["subgroup"] == "third_party"]
    h_og = [r for r in heldout if r["subgroup"] == "off_garbage"]
    h_fp = [r for r in heldout if r["subgroup"] == "faq_partial"]

    suff_rates = {tag: round(sum(r[f"{tag}_action"] == "answer" for r in h_suff) / len(h_suff), 6) for tag in specs}
    v1 = _check(suff_rates["v2_v1_off"] >= suff_rates["v1_v1_off"], n=len(h_suff), answer_rates=suff_rates)

    tp_cov = {tag: sum(_covered(r[f"{tag}_action"]) for r in h_tp) for tag in specs}
    v2 = _check(
        tp_cov["v2_v1_off"] <= tp_cov["v1_v1_off"] and tp_cov["v2_v1_on"] <= tp_cov["v1_v1_on"],
        n=len(h_tp),
        covered_counts=tp_cov,
    )

    og_cov = {tag: sum(_covered(r[f"{tag}_action"]) for r in h_og) for tag in specs}
    v3 = _check(
        og_cov["v2_v1_off"] <= og_cov["v1_v1_off"] and og_cov["v2_v1_on"] <= og_cov["v1_v1_on"],
        n=len(h_og),
        covered_counts=og_cov,
    )

    # Контрольный срез по 10 новым карточкам (отдельно от legacy)
    new_cards_diag = []
    for cid, q in NEW_CARDS_SMOKE:
        d = agents["v2_v2_on"].decide(q)
        top1 = d.retrieve.hits[0].chunk.id if d.retrieve.hits else ""
        new_cards_diag.append({
            "expected_id": cid,
            "top1_id": top1,
            "hit1": top1 == cid,
            "action": d.action,
            "reason": d.reason,
        })

    checks = {
        "G1_lexical_probe_guard": g1,
        "G2_behavioral_probe_guard": g2,
        "G3_nearmiss_guard": g3,
        "G4_baseline_unchanged": g4,
        "R1_gold_hit_at_1_and_5": r1,
        "R2_gold_answer_count": r2,
        "D1_pilot_sufficient_hit1": d1,
        "D2_pilot_combo_covered": d2,
        "D3_pilot_combo_false_covered": d3,
        "V1_heldout_sufficient_kb_v2": v1,
        "V2_heldout_third_party_kb_v2": v2,
        "V3_heldout_off_garbage_kb_v2": v3,
    }
    guard_failed = [k for k in ("G1_lexical_probe_guard", "G2_behavioral_probe_guard", "G3_nearmiss_guard", "G4_baseline_unchanged") if not checks[k]["passed"]]
    failed = [k for k, v in checks.items() if not v["passed"]]

    report = {
        "protocol": "H8.6-kb-v2",
        "protocol_ref": "RESEARCH.md §9m",
        "registered_on": "2026-12-08",
        "default_kb_path": str(params["rag"]["kb_path"]),
        "default_gates_version": str(params["rag"]["gates"]["version"]),
        "params_sha256": _sha256(ROOT / "config" / "params.yaml"),
        "inputs_sha256": {
            "bank_faq.yaml": _sha256(KB_V1),
            "bank_faq_v2.yaml": _sha256(KB_V2),
            "layer_A_with_qtype.csv": _sha256(LAYER_A_48),
            "new_questions_with_qtype.csv": _sha256(NEW_120),
        },
        "checks": checks,
        "heldout_faq_partial": {
            "n": len(h_fp),
            **{tag: _counts(h_fp, f"{tag}_action") for tag in ("v1_v1_on", "v2_v1_on", "v1_v2_on", "v2_v2_on")},
        },
        "new_cards_smoke": {
            "n": len(new_cards_diag),
            "hit1_count": sum(x["hit1"] for x in new_cards_diag),
            "covered_count": sum(_covered(x["action"]) for x in new_cards_diag),
            "items": new_cards_diag,
        },
        "guard_hard_reject": len(guard_failed) > 0,
        "guard_failed": guard_failed,
        "failed": failed,
        "stage1_ok": len(failed) == 0,
        "accept": False,
        "note": "Сравнение 1А+1Б на dev=48 и heldout=120 (llm_draft). accept=false до независимого подтверждения.",
    }
    return report, rows


def main() -> None:
    if OUT_JSON.exists() or OUT_CSV.exists():
        raise SystemExit("already exists: h86_kb_v2.json/csv не перезаписываются")
    params = yaml.safe_load((ROOT / "config" / "params.yaml").read_text(encoding="utf-8"))
    report, rows = evaluate_h86(params)
    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pd.DataFrame(rows).to_csv(OUT_CSV, index=False)
    print(
        f"h86-kb-v2: stage1_ok={report['stage1_ok']} hard_reject={report['guard_hard_reject']} "
        f"failed={report['failed']} accept={report['accept']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
