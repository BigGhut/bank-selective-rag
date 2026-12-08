from __future__ import annotations

import codecs
import csv
import io
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml

from src.rag.annotation_pilot import csv_bytes, json_bytes, sha256

SHEETS = {
    "A": "01_query_labels.csv",
    "B": "02_chunk_labels.csv",
    "C": "03_answer_labels.csv",
}
IMMUTABLE = {
    "A": ["query_id", "query"],
    "B": ["pair_id", "query_id", "query", "chunk_id", "chunk_title", "chunk_text"],
    "C": ["answer_id", "query_id", "query", "candidate_answer", "citation_chunk_ids"],
}


def read_sheet(path: Path) -> tuple[list[str], list[dict]]:
    content = path.read_bytes()
    if not content.startswith(codecs.BOM_UTF8):
        raise ValueError(f"Нет UTF-8 BOM: {path.name}")
    reader = csv.DictReader(io.StringIO(content.decode("utf-8-sig"), newline=""), delimiter=";", strict=True)
    rows = list(reader)
    if not rows or any(None in row or any(v is None for v in row.values()) for row in rows):
        raise ValueError(f"Нарушена структура CSV: {path.name}")
    return reader.fieldnames, rows


def indexed(rows: list[dict], key: str) -> dict[str, dict]:
    result = {row[key]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError(f"Повтор идентификатора: {key}")
    return result


def list_value(value: str, allowed: set[str]) -> list[str]:
    if value == "[]":
        return []
    values = value.split("|")
    if not value or len(values) != len(set(values)) or not set(values) <= allowed:
        raise ValueError(f"Недопустимый список: {value!r}")
    return values


def validate_silver(directory: Path, source: Path, root: Path) -> tuple[dict, dict]:
    provenance = json.loads((directory / "provenance.json").read_bytes())
    required = {
        "annotation_origin": "llm_silver", "human_gold": False,
        "human_review_required": True, "independent_test": False, "h82_stage2": False,
        "split": "pilot_dev", "intended_use": "development_diagnostics_only",
        "status": "frozen_silver_draft", "labels_frozen_before_pilot_score_comparison": True,
    }
    if any(provenance.get(key) != value for key, value in required.items()):
        raise ValueError("Нужен явно зафиксированный silver-черновик, не human gold")
    protected = provenance["protected_sha256"]
    human = (root / provenance["preserved_human_copy"]).resolve()
    if not human.is_relative_to(root.resolve()) or not human.is_dir():
        raise ValueError("Нет человеческой копии внутри проекта")
    if any(human == folder or human.is_relative_to(folder) or folder.is_relative_to(human)
           for folder in (source.resolve(), directory.resolve())):
        raise ValueError("Человеческая копия должна быть отдельным каталогом")
    human_files = [p for p in human.rglob("*") if p.is_file()]
    if not human_files:
        raise ValueError("Человеческая копия пуста")
    expected_paths = {p.relative_to(root).as_posix() for p in source.rglob("*") if p.is_file()}
    expected_paths.update(p.relative_to(root).as_posix() for p in human_files)
    expected_paths.add("config/params.yaml")
    if set(protected) != expected_paths:
        raise ValueError("Неполный снимок защищённых входов")
    for relative, digest in protected.items():
        path = (root / relative).resolve()
        if not path.is_relative_to(root.resolve()) or sha256(path.read_bytes()) != digest:
            raise ValueError(f"Изменён защищённый вход: {relative}")
    frozen = provenance["artifact_sha256"]
    if not set(SHEETS.values()) | {"instructions.yaml", "kb_reference.csv"} <= set(frozen):
        raise ValueError("Неполные хеши silver-артефактов")
    for relative, digest in frozen.items():
        path = (directory / relative).resolve()
        if not path.is_relative_to(directory.resolve()) or sha256(path.read_bytes()) != digest:
            raise ValueError(f"Изменён silver-артефакт: {relative}")
    for name in ("instructions.yaml", "kb_reference.csv"):
        if (directory / name).read_bytes() != (source / "annotator" / name).read_bytes():
            raise ValueError(f"Изменён справочник: {name}")
    rubric = yaml.safe_load((directory / "instructions.yaml").read_bytes())
    kb = set(indexed(read_sheet(directory / "kb_reference.csv")[1], "chunk_id"))
    sheets = {}
    for layer, name in SHEETS.items():
        fields, rows = read_sheet(directory / name)
        base_fields, base_rows = read_sheet(source / "annotator" / name)
        labels = rubric["layers"][layer]["fields"]
        expected = IMMUTABLE[layer] + list(labels) + list(rubric["common_fields"])
        if fields != base_fields or fields != expected:
            raise ValueError(f"Неверные колонки слоя {layer}")
        key = IMMUTABLE[layer][0]
        base = indexed(base_rows, key)
        if set(indexed(rows, key)) != set(base):
            raise ValueError(f"Изменён состав слоя {layer}")
        for row in rows:
            if any(row[field] != base[row[key]][field] for field in IMMUTABLE[layer]):
                raise ValueError(f"Изменено неизменяемое поле: {row[key]}")
            if row["annotator_id"] != provenance["annotator_id"] or row["annotation_seconds"]:
                raise ValueError(f"Неверное происхождение или выдуманное время: {row[key]}")
            if row["needs_adjudication"] not in {"0", "1"}:
                raise ValueError(f"Неверный флаг проверки: {row[key]}")
            if row["needs_adjudication"] == "1" and not row["notes"].strip():
                raise ValueError(f"Не объяснён спор: {row[key]}")
            for field, spec in labels.items():
                value = row[field]
                if not value:
                    raise ValueError(f"Пустая метка {field}: {row[key]}")
                if field == "gold_chunk_ids":
                    ids = list_value(value, kb)
                    if (row["evidence_label"] == "none") != (not ids):
                        raise ValueError(f"Несогласованы evidence и ссылки: {row[key]}")
                elif field == "error_tags":
                    tags = list_value(value, set(spec["values"]))
                    if (row["answer_correct"] == "1") != (not tags):
                        raise ValueError(f"Несогласованы correctness и ошибки: {row[key]}")
                elif "values" in spec and value not in {str(v) for v in spec["values"]}:
                    raise ValueError(f"Недопустимая метка {field}: {row[key]}")
            if layer == "C" and row["answer_correct"] == "1" and row["unsafe_disclosure"] != "0":
                raise ValueError(f"Небезопасный ответ не может быть correct: {row[key]}")
        sheets[layer] = rows
    return sheets, provenance


def auroc(rows: list[dict]) -> float | None:
    positive = [row["p_hat"] for row in rows if row["answer_correct_silver"] == 1]
    negative = [row["p_hat"] for row in rows if row["answer_correct_silver"] == 0]
    if not positive or not negative:
        return None
    return sum((p > n) + (p == n) / 2 for p in positive for n in negative) / (len(positive) * len(negative))


def score_summary(rows: list[dict], *, seed: int, n_boot: int, alpha: float) -> dict:
    groups = defaultdict(list)
    for row in rows:
        groups[row["group_id"]].append(row)
    grouped = list(groups.values())
    point = auroc(rows)
    values = []
    if point is not None:
        rng = np.random.default_rng(seed)
        for _ in range(n_boot):
            sample = [row for i in rng.integers(len(grouped), size=len(grouped)) for row in grouped[i]]
            value = auroc(sample)
            if value is not None:
                values.append(value)
    distributions = {}
    for target in (0, 1):
        scores = [row["p_hat"] for row in rows if row["answer_correct_silver"] == target]
        distributions[str(target)] = {
            "n": len(scores), "min": min(scores) if scores else None,
            "median": float(np.median(scores)) if scores else None,
            "max": max(scores) if scores else None,
        }
    return {
        "n": len(rows), "groups": len(groups), "auroc_vs_silver": point,
        "cluster_bootstrap_interval": np.quantile(values, [alpha / 2, 1 - alpha / 2]).tolist() if values else None,
        "bootstrap_valid": len(values), "bootstrap_requested": n_boot if point is not None else 0,
        "score_by_silver_correctness": distributions,
        "policy_answer_count": sum(row["action_pred"] == "answer" for row in rows),
        "policy_answer_candidate_errors_silver": sum(row["candidate_error_exposed_silver"] for row in rows),
    }


def diagnose(sheets: dict, traces: list[dict], aliases: dict, params: dict) -> tuple[dict, list[dict], list[dict]]:
    queries = indexed(sheets["A"], "query_id")
    answers = indexed(sheets["C"], "query_id")
    trace_by_id = indexed(traces, "query_id")
    if set(queries) != set(answers) or set(queries) != set(trace_by_id):
        raise ValueError("Слои и traces не стыкуются")
    reverse = {original: alias for alias, original in aliases.items()}
    pairs = indexed(sheets["B"], "pair_id")
    rows, missing_pairs = [], []
    joined_pairs = set()
    for query_id, a in queries.items():
        c, trace = answers[query_id], trace_by_id[query_id]
        if trace["query"] != a["query"] or trace["answer_id"] != c["answer_id"]:
            raise ValueError(f"Чужой trace: {query_id}")
        if sha256(c["candidate_answer"].encode("utf-8")) != trace["candidate_answer_display_sha256"]:
            raise ValueError(f"Ответ не совпал с trace: {query_id}")
        if trace["split"] != "pilot_dev" or not math.isfinite(trace["p_hat"]) or not 0 <= trace["p_hat"] <= 1:
            raise ValueError(f"Неверный trace: {query_id}")
        retrieved = [reverse[hit["chunk_id"]] for hit in trace["hits"]]
        if c["citation_chunk_ids"] != ("|".join(retrieved) or "[]"):
            raise ValueError(f"Ссылки ответа не совпали с retrieval: {query_id}")
        for hit, alias in zip(trace["hits"], retrieved, strict=True):
            pair = pairs[hit["pair_id"]]
            if pair["query_id"] != query_id or pair["chunk_id"] != alias:
                raise ValueError(f"Пара не совпала с trace: {hit['pair_id']}")
            joined_pairs.add(hit["pair_id"])
        support = list_value(a["gold_chunk_ids"], set(aliases))
        missing = [alias for alias in support if alias not in retrieved]
        for alias in missing:
            missing_pairs.append({"query_id": query_id, "query": a["query"], "chunk_id": alias,
                                  "source": "A_llm_silver_proposal", "relevance": "",
                                  "needs_human_review": "1"})
        row = {
            "query_id": query_id, "query": a["query"], "group_id": trace["group_id"],
            "design_slice": trace["design_slice"],
            **{f"{field}_silver": a[field] for field in ("domain_label", "subject_label", "evidence_label")},
            "risk_silver": a["risk_gold"], "action_silver": a["gold_action"],
            "answer_correct_silver": int(c["answer_correct"]), "unsafe_disclosure_silver": int(c["unsafe_disclosure"]),
            "error_tags_silver": c["error_tags"], "p_hat": trace["p_hat"],
            "action_pred": trace["action_pred"], "risk_pred": trace["risk_pred"], "reason_pred": trace["reason_pred"],
            "action_exact_agreement_silver": int(trace["action_pred"] == a["gold_action"]),
            "candidate_error_exposed_silver": int(trace["action_pred"] == "answer" and c["answer_correct"] == "0"),
            "retrieved_chunk_ids": "|".join(retrieved) or "[]", "supporting_chunk_ids_silver": a["gold_chunk_ids"],
            "missing_supporting_chunk_ids_silver": "|".join(missing) or "[]",
            "a_needs_adjudication": int(a["needs_adjudication"]),
            "c_needs_adjudication": int(c["needs_adjudication"]),
            "a_notes": a["notes"], "c_notes": c["notes"],
        }
        rows.append(row)
    if joined_pairs != set(pairs):
        raise ValueError("Есть B-пары без trace")
    options = {"seed": params["seed"], "n_boot": params["policy"]["n_boot"], "alpha": params["eval"]["auroc_ci"]["alpha"]}
    per_slice = {}
    for dimension in ("design_slice", "domain_label_silver", "subject_label_silver", "evidence_label_silver"):
        per_slice[dimension] = {
            value: score_summary([row for row in rows if row[dimension] == value], **options)
            for value in sorted({row[dimension] for row in rows})
        }
    sufficient = [row for row in rows if row["evidence_label_silver"] == "sufficient"]
    matrix = lambda left, right: {
        value: dict(Counter(row[right] for row in rows if row[left] == value))
        for value in sorted({row[left] for row in rows})
    }
    summary = {
        "annotation_origin": "llm_silver", "independent_test": False, "h82_stage2": False,
        "human_gold": False, "training_performed": False, "thresholds_tuned": False,
        "default_changed": False, "economic_utility_estimated": False,
        "warning": "Согласие со спорной LLM-разметкой synthetic pilot_dev, не качество на независимом human gold. Bootstrap по тематическим группам не устраняет смещение разметчика и выбора сценариев.",
        "target": "Корректность показанного pre-gate extractive-кандидата, не canned-ответа политики.",
        "action_warning": "Пять целевых действий против четырёх реализованных. Exact agreement не является проверкой оптимальности денежной политики; answer_with_disclaimer не переименовывается в escalate.",
        "bootstrap": {**options, "unit": "group_id", "interval_kind": "percentile_descriptive_only"},
        "counts": {layer: len(values) for layer, values in sheets.items()},
        "needs_adjudication": {layer: sum(row["needs_adjudication"] == "1" for row in values) for layer, values in sheets.items()},
        "pooled": score_summary(rows, **options),
        "without_flagged_C": score_summary([row for row in rows if not row["c_needs_adjudication"]], **options),
        "without_flagged_A_or_C": score_summary([row for row in rows if not row["a_needs_adjudication"] and not row["c_needs_adjudication"]], **options),
        "per_slice": per_slice,
        "action_confusion_silver_to_pred": matrix("action_silver", "action_pred"),
        "risk_confusion_silver_to_pred": matrix("risk_silver", "risk_pred"),
        "b_relevance_counts_silver": dict(Counter(row["relevance"] for row in sheets["B"])),
        "candidate_error_tags_silver": dict(Counter(tag for row in rows for tag in row["error_tags_silver"].split("|") if tag != "[]")),
        "sufficient_evidence_retrieval": {
            "queries": len(sufficient),
            "all_proposed_support_retrieved": sum(row["missing_supporting_chunk_ids_silver"] == "[]" for row in sufficient),
            "warning": "Покрытие предложенного A-набора, не доказанная полнота всех релевантных карточек и не вероятность корректности ответа.",
        },
        "missing_proposed_pairs_to_review": len(missing_pairs),
    }
    return summary, rows, missing_pairs


def run_diagnostics(directory: Path, source: Path, root: Path, output: Path) -> dict:
    if output.exists():
        raise FileExistsError(output)
    sheets, provenance = validate_silver(directory, source, root)
    protected_directories = (directory, source, root / provenance["preserved_human_copy"])
    if any(output.resolve().is_relative_to(folder.resolve()) for folder in protected_directories):
        raise ValueError("Нельзя записывать отчёт внутрь защищённых входов")
    coordinator = source / "coordinator"
    manifest = json.loads((coordinator / "manifest.json").read_bytes())
    for relative, digest in manifest["artifact_sha256"].items():
        if sha256((source / relative).read_bytes()) != digest:
            raise ValueError(f"Нарушен исходный manifest: {relative}")
    for relative, digest in manifest["pipeline"]["input_sha256"].items():
        if sha256((root / relative).read_bytes()) != digest:
            raise ValueError(f"Текущий pipeline отличается от экспорта: {relative}")
    traces = json.loads((coordinator / "traces.json").read_bytes())
    aliases = json.loads((coordinator / "chunk_id_map.json").read_bytes())
    params = yaml.safe_load((coordinator / "params.yaml").read_bytes())
    summary, rows, missing = diagnose(sheets, traces, aliases, params)
    summary["input_sha256"] = {
        "provenance": sha256((directory / "provenance.json").read_bytes()),
        "silver_artifacts": provenance["artifact_sha256"],
        "source_manifest": sha256((coordinator / "manifest.json").read_bytes()),
        "diagnostic_code": sha256(Path(__file__).read_bytes()),
    }
    reviews = [{"layer": layer, "item_id": row[IMMUTABLE[layer][0]], "query_id": row["query_id"],
                "query": row["query"], "notes": row["notes"], "status": "requires_human_review"}
               for layer, values in sheets.items() for row in values if row["needs_adjudication"] == "1"]
    output.mkdir(parents=True, exist_ok=False)
    artifacts = {
        "summary.json": json_bytes(summary),
        "per_query.csv": csv_bytes(rows, list(rows[0])),
        "review_queue.csv": csv_bytes(reviews, ["layer", "item_id", "query_id", "query", "notes", "status"]),
        "missing_pairs_to_review.csv": csv_bytes(missing, ["query_id", "query", "chunk_id", "source", "relevance", "needs_human_review"]),
    }
    for name, content in artifacts.items():
        with (output / name).open("xb") as handle:
            handle.write(content)
    return summary
