"""Срез эксперимента 1. Исходный zip и чужие CSV не изменяет.

question_type_source в новых файлах пишется как heuristic_draft.
question_type_manual не заполняется.
"""

from __future__ import annotations

import argparse
import csv
import io
import zipfile
from collections import Counter
from pathlib import Path

from src.rag.exp1_qtype import (
    TYPE_ORDER,
    QueryRow,
    agreement_markdown,
    by_type,
    cohen_kappa,
    flat_row,
    hypothesis_text,
    label_plan,
    markdown_table,
    parse_ids,
)

ROOT = Path(__file__).resolve().parents[1]
ZIP_PATH = ROOT / "razmetka_qtype_exp1.zip"
PRED_PATH = ROOT / "reports/2026-11-09_exp1_qtype/baseline_predictions.csv"
OUT = ROOT / "reports/2026-11-09_exp1_qtype"
SUMMARY = ROOT / "reports/summary.md"


def read_zip_csv(archive: zipfile.ZipFile, name: str) -> list[dict[str, str]]:
    text = archive.read(name).decode("utf-8-sig")
    return list(csv.DictReader(io.StringIO(text), delimiter=";"))


def write_csv(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter=";", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def retag(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    copied = []
    for row in rows:
        item = dict(row)
        if "question_type_source" in item:
            item["question_type_source"] = "heuristic_draft"
        copied.append(item)
    return copied


def load_rows(
    layer: list[dict[str, str]],
    predictions: dict[str, dict[str, str]],
    manual_by_id: dict[str, str] | None = None,
) -> list[QueryRow]:
    rows = []
    for item in layer:
        pred = predictions[item["query_id"]]
        if pred["query"] != item["query"]:
            raise SystemExit(f"Текст запроса разошёлся: {item['query_id']}")
        question_type = (item.get("question_type") or "").strip()
        if manual_by_id is not None:
            question_type = manual_by_id[item["query_id"]]
            if question_type not in TYPE_ORDER:
                raise SystemExit(f"Недопустимый question_type_manual: {question_type}")
        rows.append(
            QueryRow(
                query_id=item["query_id"],
                query=item["query"],
                question_type=question_type,
                gold_chunk_ids=parse_ids(item.get("gold_chunk_ids")),
                gold_action=(item.get("gold_action") or "").strip(),
                evidence_label=(item.get("evidence_label") or "").strip(),
                action_pred=pred["action_pred"],
                retrieved_k=parse_ids(pred["retrieved_ids_k"]),
            )
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--review", type=Path, default=OUT / "qtype_review.csv")
    parser.add_argument("--summary", type=Path, default=SUMMARY)
    parser.add_argument("--write-summary", action="store_true")
    args = parser.parse_args()
    out = args.out
    review_path = args.review
    existing: list[dict[str, str]] = []
    if review_path.exists():
        with review_path.open(encoding="utf-8-sig", newline="") as handle:
            existing = list(csv.DictReader(handle, delimiter=";"))
    manual_filled = sum(1 for row in existing if (row.get("question_type_manual") or "").strip())

    with zipfile.ZipFile(ZIP_PATH) as archive:
        layer = read_zip_csv(archive, "layer_A_with_qtype.csv")
        new_rows = read_zip_csv(archive, "new_questions_with_qtype.csv")
        check_rows = read_zip_csv(archive, "qtype_check.csv")
    if len(layer) != 48 or len(new_rows) != 120 or len(check_rows) != 30:
        raise SystemExit("Неожиданное число строк в zip")

    tagged_layer = retag(layer)
    tagged_new = retag(new_rows)
    tagged_check = retag(check_rows)
    write_csv(out / "layer_A_heuristic_draft.csv", tagged_layer, list(tagged_layer[0]))
    write_csv(out / "new_questions_heuristic_draft.csv", tagged_new, list(tagged_new[0]))
    write_csv(out / "qtype_check_heuristic_draft.csv", tagged_check, list(tagged_check[0]))

    manual_by_id = None
    types_are_manual = manual_filled == len(layer) and manual_filled > 0
    if types_are_manual:
        if {row["query_id"] for row in existing} != {row["query_id"] for row in layer}:
            raise SystemExit("query_id ручного листа не совпали со слоем A")
        for row in existing:
            source = next(item for item in layer if item["query_id"] == row["query_id"])
            if row["query"] != source["query"]:
                raise SystemExit(f"Текст запроса в ручном листе изменён: {row['query_id']}")
        manual_by_id = {row["query_id"]: row["question_type_manual"].strip() for row in existing}
        draft = [row["question_type"].strip() for row in existing]
        manual = [row["question_type_manual"].strip() for row in existing]
        agreement = cohen_kappa(draft, manual)
        (out / "agreement.md").write_text(agreement_markdown(agreement), encoding="utf-8")
    elif manual_filled:
        raise SystemExit(f"question_type_manual заполнен частично: {manual_filled}, лист не трогаю")
    elif review_path.parent == out:
        review = [
            {
                "query_id": row["query_id"],
                "query": row["query"],
                "question_type": row["question_type"],
                "question_type_manual": "",
                "comment": "",
            }
            for row in layer
        ]
        write_csv(review_path, review, ["query_id", "query", "question_type", "question_type_manual", "comment"])

    predictions = {
        row["query_id"]: row
        for row in csv.DictReader(PRED_PATH.open(encoding="utf-8-sig", newline=""), delimiter=";")
    }
    rows = load_rows(layer, predictions, manual_by_id)
    summaries = by_type(rows)
    flat = [flat_row(item, types_are_manual=types_are_manual) for item in summaries]
    write_csv(out / "metrics_by_type.csv", flat, list(flat[0]))
    counts = Counter(row.question_type for row in rows)
    source_line = (
        "Типы в таблице — `question_type_manual`. Черновик в метрики не входил и по ним не правился."
        if types_are_manual
        else "Типы взяты из черновика `question_type`. Колонка `question_type_manual` пустая."
    )
    note = (
        "# Метрики по типам\n\n"
        f"{source_line}\n\n"
        "`annotator_id` gold-полей в zip — `llm_draft`. Это не независимый human gold; "
        "слой C (`answer_correct`, `unsafe_disclosure`) в поставке нет. "
        "Доли ответа и неверных ответов клиенту оставлены пустыми.\n\n"
        "Пустой `gold_chunk_ids` (11 запросов, evidence = none) не входит в Recall и MRR: "
        "релевантного чанка нет, это не промах поиска.\n\n"
        "Поиск и порог не менялись. Предсказания — бейзлайн v1, сверка с traces 48/48.\n\n"
        "Доли: Клоппер — Пирсон 95%. Recall@5 и MRR@10: bootstrap по запросам, 1000, seed=42.\n\n"
        + markdown_table(summaries)
        + "\n\nЧастоты: "
        + ", ".join(f"{name} = {counts[name]}" for name in sorted(counts))
        + ".\n"
    )
    (out / "metrics_by_type.md").write_text(note, encoding="utf-8")
    (out / "hypothesis.md").write_text(hypothesis_text(rows, types_are_manual=types_are_manual), encoding="utf-8")
    count_source = "question_type_manual" if types_are_manual else "question_type"
    plan = label_plan(dict(counts), tagged_new, count_source=count_source)
    write_csv(out / "to_label_qtype.csv", plan, list(plan[0]))
    n_group = counts["comparative"] + counts["negation"]
    group_line = (
        f"comparative = {counts['comparative']}, negation = {counts['negation']}, вместе n = {n_group}: "
        + ("данных недостаточно, вывод по гипотезе не делается. " if n_group < 10 else "результат предварительный. ")
    )
    section = (
        "## 2. Метрики по типам вопросов\n\n"
        "Срез бейзлайна v1/raw без реранкера и без LLM, 2026-11-09. "
        + ("Типы — `question_type_manual`. " if types_are_manual else "Типы — черновик, не `question_type_manual`. ")
        + group_line
        + "Слоя C в поставке нет, доли `answer_correct` и неверного ответа клиенту не считались. "
        "Подробности: `reports/2026-11-09_exp1_qtype/`.\n"
    )
    if args.write_summary:
        previous = args.summary.read_text(encoding="utf-8") if args.summary.exists() else "# Сводка экспериментов RAG\n\n"
        if "## 2. Метрики по типам вопросов" in previous:
            head, _, tail = previous.partition("## 2. Метрики по типам вопросов")
            rest = tail.split("\n## ", 1)
            previous = head + section + ("\n## " + rest[1] if len(rest) > 1 else "")
        else:
            previous = previous.rstrip() + "\n\n" + section
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        args.summary.write_text(previous, encoding="utf-8")
    print(f"out={out} types={dict(counts)} plan={len(plan)}")


if __name__ == "__main__":
    main()
