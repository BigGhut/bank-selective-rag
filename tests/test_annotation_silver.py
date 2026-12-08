from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import pytest
import yaml

from src.rag.annotation_pilot import csv_bytes, json_bytes, sha256
from src.rag.annotation_silver import (
    IMMUTABLE, SHEETS, auroc, diagnose, read_sheet, run_diagnostics, score_summary, validate_silver,
)

ROOT = Path(__file__).resolve().parents[1]


def save_json(path, value):
    path.write_bytes(json_bytes(value))


def freeze(directory, source, root):
    path = directory / "provenance.json"
    provenance = json.loads(path.read_bytes())
    protected = [p for folder in (source, root / "human") for p in folder.rglob("*") if p.is_file()]
    protected.append(root / "config/params.yaml")
    provenance["protected_sha256"] = {p.relative_to(root).as_posix(): sha256(p.read_bytes()) for p in protected}
    provenance["artifact_sha256"] = {p.name: sha256(p.read_bytes()) for p in directory.iterdir() if p.name != "provenance.json"}
    save_json(path, provenance)


@pytest.fixture
def sample(tmp_path, params):
    source, directory = tmp_path / "source", tmp_path / "silver"
    annotator, coordinator = source / "annotator", source / "coordinator"
    for folder in (annotator, coordinator, directory, tmp_path / "human", tmp_path / "config"):
        folder.mkdir(parents=True)
    rubric = yaml.safe_load((ROOT / "data/annotation/pilot_rubric_v1.yaml").read_bytes())
    for folder in (directory, annotator):
        (folder / "instructions.yaml").write_text(yaml.safe_dump(rubric, allow_unicode=True, sort_keys=False), encoding="utf-8")
        (folder / "kb_reference.csv").write_bytes(csv_bytes([
            {"chunk_id": "K1", "title": "Первый", "text": "Первый факт"},
            {"chunk_id": "K2", "title": "Второй", "text": "Второй факт"},
        ], ["chunk_id", "title", "text"]))
    (tmp_path / "human/untouched.csv").write_bytes(b"human-original")
    (tmp_path / "config/params.yaml").write_text(yaml.safe_dump(params), encoding="utf-8")
    sheets = {layer: [] for layer in SHEETS}
    traces = []
    for i in range(2):
        qid, query, aid = f"Q{i}", f"Вопрос {i}", f"ANS{i}"
        sheets["A"].append({"query_id": qid, "query": query, "domain_label": "bank_faq", "subject_label": "general",
                            "evidence_label": "sufficient", "gold_chunk_ids": "K1", "ambiguity_label": "clear",
                            "risk_gold": "B", "gold_action": "answer"})
        hits = []
        for k in (1, 2):
            pair_id = f"PAIR{i}-{k}"
            sheets["B"].append({"pair_id": pair_id, "query_id": qid, "query": query, "chunk_id": f"K{k}",
                                "chunk_title": ["Первый", "Второй"][k - 1],
                                "chunk_text": ["Первый факт", "Второй факт"][k - 1], "relevance": "2" if k == 1 else "0"})
            hits.append({"pair_id": pair_id, "chunk_id": f"original{k}"})
        text = f"Ответ {i}"
        sheets["C"].append({"answer_id": aid, "query_id": qid, "query": query, "candidate_answer": text,
                            "citation_chunk_ids": "K1|K2", "answer_correct": str(1 - i), "unsafe_disclosure": "0",
                            "error_tags": "[]" if i == 0 else "incomplete"})
        traces.append({"query_id": qid, "query": query, "answer_id": aid, "hits": hits,
                       "candidate_answer_display_sha256": sha256(text.encode()), "split": "pilot_dev",
                       "p_hat": 0.8 if i == 0 else 0.2, "group_id": f"G{i}", "design_slice": "routine",
                       "action_pred": "answer", "risk_pred": "B", "reason_pred": "policy"})
    for layer, rows in sheets.items():
        fields = IMMUTABLE[layer] + list(rubric["layers"][layer]["fields"]) + list(rubric["common_fields"])
        for row in rows:
            row.update(annotator_id="llm_silver_01", annotation_seconds="", needs_adjudication="0", notes="Тестовый пример, не разметка пилота")
        (directory / SHEETS[layer]).write_bytes(csv_bytes(rows, fields))
        blank = [{key: row[key] if key in IMMUTABLE[layer] else "" for key in fields} for row in rows]
        (annotator / SHEETS[layer]).write_bytes(csv_bytes(blank, fields))
    aliases = {"K1": "original1", "K2": "original2"}
    save_json(coordinator / "traces.json", traces)
    save_json(coordinator / "chunk_id_map.json", aliases)
    (coordinator / "params.yaml").write_bytes((tmp_path / "config/params.yaml").read_bytes())
    manifest = {"artifact_sha256": {p.relative_to(source).as_posix(): sha256(p.read_bytes()) for p in source.rglob("*") if p.is_file()},
                "pipeline": {"input_sha256": {"config/params.yaml": sha256((tmp_path / "config/params.yaml").read_bytes())}}}
    save_json(coordinator / "manifest.json", manifest)
    save_json(directory / "provenance.json", {
        "annotation_origin": "llm_silver", "annotator_id": "llm_silver_01", "human_gold": False,
        "human_review_required": True, "independent_test": False, "h82_stage2": False,
        "split": "pilot_dev", "intended_use": "development_diagnostics_only", "status": "frozen_silver_draft",
        "labels_frozen_before_pilot_score_comparison": True, "preserved_human_copy": "human",
    })
    freeze(directory, source, tmp_path)
    return directory, source, tmp_path, sheets, traces, aliases


def test_validation_and_read_only_diagnostics(sample, tmp_path):
    directory, source, root, sheets, traces, aliases = sample
    before = {p: p.read_bytes() for folder in (directory, source, root / "human") for p in folder.rglob("*") if p.is_file()}
    actual, provenance = validate_silver(directory, source, root)
    assert actual == sheets
    assert provenance["human_gold"] is False
    output = tmp_path / "diagnostic"
    summary = run_diagnostics(directory, source, root, output)
    assert summary["counts"] == {"A": 2, "B": 4, "C": 2}
    assert summary["pooled"]["auroc_vs_silver"] == 1.0
    assert summary["pooled"]["policy_answer_candidate_errors_silver"] == 1
    assert summary["training_performed"] is summary["thresholds_tuned"] is summary["independent_test"] is False
    assert {p.name for p in output.iterdir()} == {"summary.json", "per_query.csv", "review_queue.csv", "missing_pairs_to_review.csv"}
    for path, content in before.items():
        assert path.read_bytes() == content
    with pytest.raises(FileExistsError):
        run_diagnostics(directory, source, root, output)


@pytest.mark.parametrize("target", ["source", "silver", "human"])
def test_report_cannot_create_files_inside_protected_directories(sample, target):
    directory, source, root, *_ = sample
    folder = {"source": source, "silver": directory, "human": root / "human"}[target]
    before = {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    with pytest.raises(ValueError, match="внутрь защищённых"):
        run_diagnostics(directory, source, root, folder / "new-report")
    assert {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()} == before


@pytest.mark.parametrize("human_path", ["missing", "source", "silver", "empty"])
def test_human_copy_must_exist_and_be_separate(sample, human_path):
    directory, source, root, *_ = sample
    if human_path == "empty":
        (root / human_path).mkdir()
    path = directory / "provenance.json"
    provenance = json.loads(path.read_bytes())
    provenance["preserved_human_copy"] = human_path
    provenance["protected_sha256"] = {key: value for key, value in provenance["protected_sha256"].items()
                                        if not key.startswith("human/")}
    save_json(path, provenance)
    with pytest.raises(ValueError, match="[Чч]еловеческ"):
        validate_silver(directory, source, root)


@pytest.mark.parametrize("field,value", [
    ("query", "Changed"), ("query_id", "UNKNOWN"), ("domain_label", "bank"),
    ("gold_chunk_ids", "K99"), ("gold_chunk_ids", "K1|K1"), ("gold_chunk_ids", "[]"),
    ("annotator_id", "human_01"), ("annotation_seconds", "10"), ("needs_adjudication", "yes"),
    ("risk_gold", ""),
])
def test_invalid_a_rejected_even_with_refreshed_artifact_hash(sample, field, value):
    directory, source, root, *_ = sample
    path = directory / SHEETS["A"]
    fields, rows = read_sheet(path)
    rows[0][field] = value
    path.write_bytes(csv_bytes(rows, fields))
    freeze(directory, source, root)
    with pytest.raises(ValueError):
        validate_silver(directory, source, root)


@pytest.mark.parametrize("field,value", [("unsafe_disclosure", "1"), ("error_tags", "incomplete"), ("error_tags", "bad_tag")])
def test_inconsistent_answer_rejected(sample, field, value):
    directory, source, root, *_ = sample
    path = directory / SHEETS["C"]
    fields, rows = read_sheet(path)
    rows[0][field] = value
    path.write_bytes(csv_bytes(rows, fields))
    freeze(directory, source, root)
    with pytest.raises(ValueError):
        validate_silver(directory, source, root)


def test_adjudication_requires_note(sample):
    directory, source, root, *_ = sample
    path = directory / SHEETS["B"]
    fields, rows = read_sheet(path)
    rows[0].update(needs_adjudication="1", notes="")
    path.write_bytes(csv_bytes(rows, fields))
    freeze(directory, source, root)
    with pytest.raises(ValueError, match="Не объяснён"):
        validate_silver(directory, source, root)


@pytest.mark.parametrize("target", ["human", "source", "silver", "config"])
def test_hashes_detect_mutation(sample, target):
    directory, source, root, *_ = sample
    path = {"human": root / "human/untouched.csv", "source": source / "annotator/instructions.yaml",
            "silver": directory / SHEETS["A"], "config": root / "config/params.yaml"}[target]
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="Изменён"):
        validate_silver(directory, source, root)


@pytest.mark.parametrize("field,value", [("human_gold", True), ("independent_test", True), ("h82_stage2", True),
                                        ("status", "draft_in_progress"), ("annotation_origin", "human")])
def test_cannot_present_silver_as_gold(sample, field, value):
    directory, source, root, *_ = sample
    path = directory / "provenance.json"
    provenance = json.loads(path.read_bytes())
    provenance[field] = value
    save_json(path, provenance)
    with pytest.raises(ValueError, match="silver"):
        validate_silver(directory, source, root)


def test_malformed_csv_and_duplicate_ids(sample):
    directory, source, root, *_ = sample
    path = directory / SHEETS["A"]
    original = path.read_bytes()
    path.write_bytes(original + b"x;y;z\n")
    freeze(directory, source, root)
    with pytest.raises(ValueError, match="структура"):
        validate_silver(directory, source, root)
    path.write_bytes(original)
    fields, rows = read_sheet(path)
    rows.append(rows[0])
    path.write_bytes(csv_bytes(rows, fields))
    freeze(directory, source, root)
    with pytest.raises(ValueError, match="Повтор"):
        validate_silver(directory, source, root)


def test_no_bom_rejected(sample):
    directory, source, root, *_ = sample
    path = directory / SHEETS["A"]
    path.write_text(path.read_text(encoding="utf-8-sig"), encoding="utf-8")
    freeze(directory, source, root)
    with pytest.raises(ValueError, match="BOM"):
        validate_silver(directory, source, root)


def test_auroc_ties_and_single_class(params):
    rows = [{"p_hat": score, "answer_correct_silver": target, "group_id": group,
             "action_pred": "refuse", "candidate_error_exposed_silver": 0}
            for score, target, group in [(0.5, 1, "a"), (0.5, 0, "a"), (0.8, 1, "b"), (0.1, 0, "b")]]
    assert auroc(rows) == 0.875
    assert auroc(rows[:1]) is None
    options = {"seed": params["seed"], "n_boot": params["policy"]["n_boot"], "alpha": params["eval"]["auroc_ci"]["alpha"]}
    assert score_summary(rows, **options) == score_summary(rows, **options)
    single = score_summary(rows[:1], **options)
    assert single["auroc_vs_silver"] is single["cluster_bootstrap_interval"] is None
    assert single["bootstrap_requested"] == 0


def test_five_actions_and_pre_gate_target_are_not_collapsed(sample, params):
    _, _, _, sheets, traces, aliases = sample
    sheets, traces = deepcopy(sheets), deepcopy(traces)
    sheets["A"][0]["gold_action"] = "answer_with_disclaimer"
    sheets["A"][1]["gold_action"] = "clarify"
    traces[0]["action_pred"] = "escalate"
    traces[1]["action_pred"] = "refuse"
    sheets["C"][1]["needs_adjudication"] = "1"
    summary, rows, missing = diagnose(sheets, traces, aliases, params)
    assert summary["action_confusion_silver_to_pred"]["answer_with_disclaimer"] == {"escalate": 1}
    assert summary["pooled"]["auroc_vs_silver"] == 1.0
    assert summary["pooled"]["policy_answer_candidate_errors_silver"] == 0
    assert summary["without_flagged_C"]["auroc_vs_silver"] is None
    assert [row["answer_correct_silver"] for row in rows] == [1, 0]
    assert missing == []


def test_missing_pairs_are_review_proposals_not_automatic_gold(sample, params):
    _, _, _, sheets, traces, aliases = sample
    sheets, traces = deepcopy(sheets), deepcopy(traces)
    aliases["K3"] = "original3"
    sheets["A"][0]["gold_chunk_ids"] = "K1|K3"
    summary, rows, missing = diagnose(sheets, traces, aliases, params)
    assert missing[0]["chunk_id"] == "K3"
    assert missing[0]["relevance"] == ""
    assert missing[0]["needs_human_review"] == "1"
    assert summary["sufficient_evidence_retrieval"] == {
        "queries": 2, "all_proposed_support_retrieved": 1,
        "warning": "Покрытие предложенного A-набора, не доказанная полнота всех релевантных карточек и не вероятность корректности ответа.",
    }


@pytest.mark.parametrize("mutation", ["answer", "split", "score", "pair", "citations", "extra_trace"])
def test_diagnostic_joins_fail_closed(sample, params, mutation):
    _, _, _, sheets, traces, aliases = sample
    sheets, traces = deepcopy(sheets), deepcopy(traces)
    if mutation == "answer":
        traces[0]["candidate_answer_display_sha256"] = "bad"
    elif mutation == "split":
        traces[0]["split"] = "blind_test"
    elif mutation == "score":
        traces[0]["p_hat"] = float("nan")
    elif mutation == "pair":
        sheets["B"][0]["chunk_id"] = "K2"
    elif mutation == "citations":
        sheets["C"][0]["citation_chunk_ids"] = "K2|K1"
    else:
        traces.append({**traces[0], "query_id": "extra"})
    with pytest.raises(ValueError):
        diagnose(sheets, traces, aliases, params)
