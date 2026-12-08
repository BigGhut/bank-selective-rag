"""Подготовка эксперимента 1 «Типы вопросов».

Типы не назначает и gold не подставляет. Исходные CSV не меняет.
Бейзлайн — текущий агент (hashing, v1, без лемматизации, без реранкера, без LLM).
Решения сверяются с замороженными traces пилота; при расхождении файл не подменяет traces.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from src.rag.agent import RagAgent

ROOT = Path(__file__).resolve().parents[1]
LAYER_A = ROOT / "data/annotation/pilot_v1/annotator/01_query_labels.csv"
LAYER_B = ROOT / "data/annotation/pilot_v1/annotator/02_chunk_labels.csv"
LAYER_C = ROOT / "data/annotation/pilot_v1/annotator/03_answer_labels.csv"
KB = ROOT / "data/annotation/pilot_v1/annotator/kb_reference.csv"
HUMAN_A = ROOT / "data/annotation/pilot_v1_human_01/01_query_labels.csv"
HUMAN_B = ROOT / "data/annotation/pilot_v1_human_01/02_chunk_labels.csv"
HUMAN_C = ROOT / "data/annotation/pilot_v1_human_01/03_answer_labels.csv"
SILVER_A = ROOT / "data/annotation/pilot_v1_llm_silver_01/01_query_labels.csv"
TRACES = ROOT / "data/annotation/pilot_v1/coordinator/traces.json"
CHUNK_MAP = ROOT / "data/annotation/pilot_v1/coordinator/chunk_id_map.json"
DEFAULT_OUT = ROOT / "reports/2026-11-09_exp1_qtype"
DEFAULT_BASELINE = ROOT / "results/baseline"

MISSING_INPUTS = (
    "reports/layer_A_with_qtype.csv",
    "reports/new_questions_with_qtype.csv",
    "reports/qtype_check.csv",
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle, delimiter=";"))


def write_csv(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter=";", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def filled(rows: list[dict[str, str]], key: str) -> int:
    return sum(1 for row in rows if (row.get(key) or "").strip())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    args = parser.parse_args()
    out = args.out
    baseline = args.baseline
    review_path = out / "qtype_review.csv"
    if review_path.exists():
        existing = read_csv(review_path)
        if any((row.get("question_type_manual") or "").strip() for row in existing):
            raise SystemExit(f"Не перезаписываю {review_path}: в question_type_manual уже есть метки")

    layer_a = read_csv(LAYER_A)
    if len(layer_a) != 48:
        raise SystemExit(f"Ожидались 48 запросов слоя A, получено {len(layer_a)}")

    missing = [name for name in MISSING_INPUTS if not (ROOT / name).exists()]
    human_a = read_csv(HUMAN_A)
    human_b = read_csv(HUMAN_B)
    human_c = read_csv(HUMAN_C)
    kb = read_csv(KB)
    kb_ids = {row["chunk_id"] for row in kb}
    layer_b = read_csv(LAYER_B)
    layer_c = read_csv(LAYER_C)
    bad_b = sorted({row["chunk_id"] for row in layer_b} - kb_ids)
    if bad_b:
        raise SystemExit(f"chunk_id слоя B нет в справочнике: {bad_b[:5]}")

    k_to_raw = json.loads(CHUNK_MAP.read_text(encoding="utf-8"))
    raw_to_k = {raw: k for k, raw in k_to_raw.items()}
    traces = {row["query_id"]: row for row in json.loads(TRACES.read_text(encoding="utf-8"))}
    if set(traces) != {row["query_id"] for row in layer_a}:
        raise SystemExit("traces.json не совпадает с 48 query_id слоя A")

    agent = RagAgent.from_files()
    rag = agent.params["rag"]
    if rag["embedder"] != "hashing" or rag["lemmatize"] or rag["rerank"]["enabled"] or rag["p_hat"]["version"] != "v1":
        raise SystemExit("Конфиг агента не является бейзлайном v1/raw/без реранкера; прогон остановлен")

    predictions: list[dict[str, str]] = []
    mismatches: list[str] = []
    for row in layer_a:
        query_id = row["query_id"]
        query = row["query"]
        trace = traces[query_id]
        if trace["query"] != query:
            mismatches.append(f"{query_id}: текст запроса разошёлся с traces")
        decision = agent.decide(query, use_llm=False)
        retrieved = agent.retrieve(query, k=10)
        top5 = [hit.chunk.id for hit in retrieved.hits[:5]]
        top10 = [hit.chunk.id for hit in retrieved.hits[:10]]
        trace_top5 = [hit["chunk_id"] for hit in trace["hits"]]
        if top5 != trace_top5:
            mismatches.append(f"{query_id}: top-5 {top5} != traces {trace_top5}")
        if decision.action != trace["action_pred"] or decision.reason != trace["reason_pred"]:
            mismatches.append(
                f"{query_id}: decide {decision.action}/{decision.reason} != traces {trace['action_pred']}/{trace['reason_pred']}"
            )
        if abs(float(decision.p_hat) - float(trace["p_hat"])) > 1e-9:
            mismatches.append(f"{query_id}: p_hat {decision.p_hat} != traces {trace['p_hat']}")
        predictions.append(
            {
                "query_id": query_id,
                "query": query,
                "action_pred": decision.action,
                "reason_pred": decision.reason,
                "p_hat": f"{float(decision.p_hat):.10f}",
                "risk_pred": decision.risk,
                "retrieved_ids_raw": "|".join(top10),
                "retrieved_ids_k": "|".join(raw_to_k[item] for item in top10),
                "trace_action_pred": trace["action_pred"],
                "trace_match": "1" if not any(item.startswith(query_id) for item in mismatches) else "0",
            }
        )

    review = [
        {
            "query_id": row["query_id"],
            "query": row["query"],
            "question_type": "",
            "question_type_manual": "",
            "comment": "",
        }
        for row in layer_a
    ]
    write_csv(
        review_path,
        review,
        ["query_id", "query", "question_type", "question_type_manual", "comment"],
    )
    pred_fields = list(predictions[0])
    write_csv(out / "baseline_predictions.csv", predictions, pred_fields)
    write_csv(baseline / "predictions.csv", predictions, pred_fields)

    meta = {
        "status": "predictions_only",
        "metrics_computed": False,
        "reason": "Нет question_type_manual и нет человеческой gold-разметки слоёв A/B/C. Silver не используется.",
        "config": {
            "embedder": rag["embedder"],
            "lemmatize": bool(rag["lemmatize"]),
            "rerank_enabled": bool(rag["rerank"]["enabled"]),
            "p_hat_version": rag["p_hat"]["version"],
            "top_k": int(rag["top_k"]),
            "top_n": int(rag["top_n"]),
            "bm25_weight": rag["bm25_weight"],
            "dense_weight": rag["dense_weight"],
            "use_llm": False,
            "seed": int(agent.params["seed"]),
        },
        "n_queries": 48,
        "trace_mismatches": mismatches,
        "missing_named_inputs": missing,
        "human_gold_filled": {
            "A_domain_label": filled(human_a, "domain_label"),
            "A_gold_chunk_ids": filled(human_a, "gold_chunk_ids"),
            "A_gold_action": filled(human_a, "gold_action"),
            "B_relevance": filled(human_b, "relevance"),
            "C_answer_correct": filled(human_c, "answer_correct"),
        },
        "template_rows": {"A": len(layer_a), "B": len(layer_b), "C": len(layer_c), "kb": len(kb)},
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "baseline_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    baseline.mkdir(parents=True, exist_ok=True)
    (baseline / "metrics.json").write_text(
        json.dumps(
            {
                "status": "not_computed",
                "reason": meta["reason"],
                "n_queries": 48,
                "trace_mismatch_count": len(mismatches),
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    silver_n = len(read_csv(SILVER_A))
    lines = [
        "# Проверка данных эксперимента 1",
        "",
        "Поиск, генерация и порог не менялись. Это не новая конфигурация.",
        "",
        "## Именованные входы задания",
        "",
    ]
    for name in MISSING_INPUTS:
        lines.append(f"- `{name}`: нет в репозитории.")
    lines += [
        "",
        "Черновик `question_type` не найден, поэтому колонка в листе проверки оставлена пустой.",
        "`question_type_source` не переписывался: исходных файлов с этой колонкой нет.",
        "Типы агент не назначал.",
        "",
        "## Что есть вместо именованных CSV",
        "",
        f"- Слой A, пустой шаблон: `{LAYER_A.relative_to(ROOT).as_posix()}`, строк {len(layer_a)}.",
        f"- Слой B: {len(layer_b)} пар, заполненных relevance в шаблоне: {filled(layer_b, 'relevance')}.",
        f"- Слой C: {len(layer_c)} ответов (многострочные поля; это не 672 отдельных ответа).",
        f"- Справочник: {len(kb)} чанков, все chunk_id слоя B входят в него.",
        f"- Человеческая копия: gold_action заполнен у {filled(human_a, 'gold_action')} из 48, relevance у {filled(human_b, 'relevance')} из 240, answer_correct у {filled(human_c, 'answer_correct')} из 48.",
        f"- LLM-silver заполнен ({silver_n} запросов), но в метрики не берётся: это не human gold.",
        "- `new_questions` на 120 вопросов в репозитории нет, в метрики и в список доразметки не включались.",
        "",
        "## Бейзлайн",
        "",
        f"- Конфиг: hashing, lemmatize=false, rerank=false, p_hat v1, top_k={rag['top_k']}, без LLM, seed={agent.params['seed']}.",
        f"- Сверка top-5, action, reason и p_hat с `{TRACES.relative_to(ROOT).as_posix()}`: расхождений {len(mismatches)}.",
        "- В предсказаниях сохранён top-10 того же индекса (для будущего MRR@10). Решения считались при штатном top_k.",
        "",
        "## Что не посчитано",
        "",
        "Метрики по типам, тест Фишера и `to_label_qtype.csv` ждут ручную колонку `question_type_manual` и человеческую gold-разметку.",
        "Шумные запросы (жжщщ, фикус, перевод на испанский) в тип `ood` агент сам не ставил.",
        "",
    ]
    if mismatches:
        lines.append("## Расхождения с traces")
        lines.append("")
        lines.extend(f"- {item}" for item in mismatches)
        lines.append("")
    (out / "data_check.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"review={review_path}")
    print(f"predictions={len(predictions)} mismatches={len(mismatches)}")


if __name__ == "__main__":
    main()
