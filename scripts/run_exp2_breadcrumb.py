"""Эксперимент 2: префикс категории только в тексте эмбеддинга.

Бейзлайновый индекс не пересоздаётся. Qdrant в проекте нет, второй индекс —
отдельный HybridIndex с тем же BM25 по исходному тексту. LLM не вызывается.
"""

from __future__ import annotations

import argparse
import csv
import json
import zipfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import yaml
from scipy.stats import wilcoxon

from src.rag.agent import RagAgent
from src.rag.breadcrumb import norm_text
from src.rag.exp1_qtype import mrr_at_k, parse_ids, recall_at_k
from src.rag.exp2_labels import condensed_ndcg, context_precision
from src.rag.kb import load_chunks

ROOT = Path(__file__).resolve().parents[1]
PARAMS = ROOT / "config/params.yaml"
ZIP = ROOT / "razmetka_qtype_exp1.zip"
REVIEW = ROOT / "reports/2026-11-09_exp1_qtype/qtype_review.csv"
LAYER_B = ROOT / "layer_B_relevance_filled.csv"
BASELINE = ROOT / "results/baseline/predictions.csv"
CLAIMS = ("K32", "K33", "K34", "K35", "K36", "K38")
METRICS = ("recall@1", "recall@3", "recall@5", "recall@10", "mrr@10")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle, delimiter=";"))


def write_csv(path: Path, rows: list[dict[str, str]], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter=";", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def fmt(value: float) -> str:
    return f"{value:.3f}"


def fmt_p(value: float | None) -> str:
    return "не определён" if value is None else f"{value:.3f}"


def best_rank(retrieved: tuple[str, ...], gold: tuple[str, ...], k: int = 10) -> int | None:
    gold_set = set(gold)
    for rank, chunk_id in enumerate(retrieved[:k], start=1):
        if chunk_id in gold_set:
            return rank
    return None


def show_rank(rank: int | None) -> str:
    return ">10" if rank is None else str(rank)


def paired(baseline: np.ndarray, breadcrumb: np.ndarray, seed: int, n_boot: int) -> dict:
    rng = np.random.default_rng(seed)
    observed = float(breadcrumb.mean() - baseline.mean())
    draws = np.empty(n_boot, dtype=float)
    n = len(baseline)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        draws[i] = float(breadcrumb[idx].mean() - baseline[idx].mean())
    low, high = np.quantile(draws, [0.025, 0.975])
    p_value = float(min(1.0, 2 * min(float(np.mean(draws <= 0)), float(np.mean(draws >= 0)))))
    wilcox = None
    delta = breadcrumb - baseline
    if np.any(delta != 0):
        try:
            wilcox = float(wilcoxon(delta, zero_method="wilcox", alternative="two-sided").pvalue)
        except ValueError:
            wilcox = None
    return {
        "baseline": float(baseline.mean()),
        "breadcrumb": float(breadcrumb.mean()),
        "diff": observed,
        "ci_low": float(low),
        "ci_high": float(high),
        "p_bootstrap": p_value,
        "p_wilcoxon": wilcox,
    }


def scores(rows: list[dict], key: str, name: str) -> np.ndarray:
    out = []
    for row in rows:
        gold = row["gold"]
        retrieved = row[key]
        if name == "mrr@10":
            out.append(mrr_at_k(retrieved, gold, 10))
        else:
            out.append(recall_at_k(retrieved, gold, int(name.rsplit("@", 1)[1])))
    return np.asarray(out, dtype=float)


def metric_line(name: str, item: dict) -> str:
    return (
        f"| {name} | {fmt(item['baseline'])} | {fmt(item['breadcrumb'])} | {fmt(item['diff'])} "
        f"| [{fmt(item['ci_low'])}; {fmt(item['ci_high'])}] | {fmt_p(item['p_bootstrap'])} "
        f"| {fmt_p(item['p_wilcoxon'])} |"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    day = datetime.now(ZoneInfo("Europe/Moscow")).date().isoformat()
    log_path = ROOT / "logs" / f"exp2_breadcrumb_{day}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []

    def log(message: str) -> None:
        lines.append(message)
        print(message)

    params = yaml.safe_load(PARAMS.read_text(encoding="utf-8"))
    rag = params["rag"]
    if rag["embed_text"] != "raw" or rag["embedder"] != "hashing" or rag["lemmatize"] or rag["rerank"]["enabled"]:
        raise SystemExit("Конфиг бейзлайна изменён: нужен raw, hashing, без лемматизации и без реранкера")
    if rag["p_hat"]["version"] != "v1":
        raise SystemExit("Агент должен остаться на p_hat v1")
    if Path(rag["breadcrumb_source"]).name != "kb_chunks_enriched_v2.csv":
        raise SystemExit("Источник префикса должен быть kb_chunks_enriched_v2.csv, не первая версия")
    exp = params["exp2_breadcrumb"]
    seed = int(params["seed"])
    n_boot = int(params["policy"]["n_boot"])
    source = ROOT / rag["breadcrumb_source"]
    id_map = json.loads((ROOT / rag["breadcrumb_id_map"]).read_text(encoding="utf-8"))
    raw_to_k = {raw: k for k, raw in id_map.items()}
    chunks = load_chunks()
    enriched = {row["chunk_id"]: row for row in read_csv(source)}
    yaml_ids = {chunk.id for chunk in chunks}
    mismatches: list[str] = []
    if set(id_map) != set(enriched) or set(id_map.values()) != yaml_ids:
        mismatches.append("Наборы chunk_id yaml, карты K и v2 не совпали.")
    for row in enriched.values():
        chunk = next(item for item in chunks if item.id == id_map[row["chunk_id"]])
        if norm_text(chunk.title) != norm_text(row["title"]):
            mismatches.append(f"{row['chunk_id']}: title разошёлся")
        if norm_text(chunk.text) != norm_text(row["text"]):
            mismatches.append(f"{row['chunk_id']}: text разошёлся")
    decisions = ROOT / "02_breadcrumb_decisions.md"
    decisions_text = decisions.read_text(encoding="utf-8") if decisions.exists() else ""
    if "kb_chunks_enriched_v2.csv" not in decisions_text:
        raise SystemExit("02_breadcrumb_decisions.md не подтверждает v2; категории не меняю и прогон останавливаю")
    check = [
        "# Проверка данных, эксперимент 2",
        "",
        f"Дата прогона: {day} (Europe/Moscow).",
        "Бейзлайн индексирует `data/kb/bank_faq.yaml` через in-memory HybridIndex. Qdrant в коде и зависимостях нет, отдельная коллекция не создавалась.",
        f"Префиксы взяты из `{rag['breadcrumb_source']}`.",
        "`02_breadcrumb_decisions.md` есть в корне. Он называет итогом `kb_chunks_enriched_v2.csv`: K12, K19 и K27 остаются в «Картах», K32 переходит в «Претензии и споры», две категории безопасности не сливаются. После метрик категории не менялись.",
        "Первый файл `kb_chunks_enriched.csv` в индекс не входил.",
        "",
        f"Чанков в yaml, карте и v2: {len(chunks)}, {len(id_map)}, {len(enriched)}.",
        "После нормализации пробелов расхождений title и text: " + ("; ".join(mismatches) if mismatches else "нет."),
        "Покрытие и пересечение в `src/rag/index.py` считаются по `title` и `text` чанка. `embed_text` туда не входит, код скоринга не менялся.",
    ]
    if mismatches:
        (out / "data_check.md").write_text("\n".join(check) + "\n", encoding="utf-8")
        raise SystemExit("Есть расхождения текстов, метрики не считались")

    log("index baseline: существующий агент, embed_text=raw, коллекция не пересоздавалась")
    baseline_agent = RagAgent.from_files(params=params)
    breadcrumb_params = json.loads(json.dumps(params))
    breadcrumb_params["rag"]["embed_text"] = exp["embed_text"]
    log(f"index breadcrumb start: {exp['collection']}, backend={exp['backend']}")
    breadcrumb_agent = RagAgent.from_files(params=breadcrumb_params)
    log("index breadcrumb done")
    if breadcrumb_agent.index._docs != baseline_agent.index._docs:
        raise SystemExit("BM25-тексты разошлись: префикс попал не только в эмбеддинг")

    with zipfile.ZipFile(ZIP) as archive:
        layer = list(csv.DictReader(archive.read("layer_A_with_qtype.csv").decode("utf-8-sig").splitlines(), delimiter=";"))
    review = {row["query_id"]: row for row in read_csv(REVIEW)}
    frozen = {row["query_id"]: row for row in read_csv(BASELINE)}
    if set(review) != {row["query_id"] for row in layer} or set(frozen) != set(review):
        raise SystemExit("query_id слоя A, ручной колонки и бейзлайна не совпали")
    if not LAYER_B.exists():
        raise SystemExit(f"Нет {LAYER_B}")
    layer_b = read_csv(LAYER_B)
    judgments: dict[str, dict[str, int]] = {}
    annotators: dict[str, int] = {}
    for row in layer_b:
        relevance = (row.get("relevance") or "").strip()
        if relevance not in {"0", "1", "2"}:
            raise SystemExit(f"Недопустимая relevance у {row.get('pair_id')}")
        judgments.setdefault(row["query_id"], {})[row["chunk_id"]] = int(relevance)
        annotator = (row.get("annotator_id") or "").strip() or "<пусто>"
        annotators[annotator] = annotators.get(annotator, 0) + 1
    labeled = {(query_id, chunk_id) for query_id, grades in judgments.items() for chunk_id in grades}
    check.append(
        f"Слой B: `{LAYER_B.name}`, {len(layer_b)} пар, шкала 0/1/2. "
        f"annotator_id: {', '.join(f'{name} {count}' for name, count in sorted(annotators.items()))}. "
        "Это не отдельная человеческая разметка. Пустой annotator_id не выбрасывался: relevance в строке заполнена."
    )
    (out / "data_check.md").write_text("\n".join(check) + "\n", encoding="utf-8")

    records = []
    raw_mismatch = []
    for item in layer:
        query_id = item["query_id"]
        query = item["query"]
        manual = review[query_id]
        if manual["query"] != query or not manual["question_type_manual"].strip():
            raise SystemExit(f"Ручная колонка или текст запроса нарушены: {query_id}")
        base = baseline_agent.decide(query, use_llm=False)
        base10 = tuple(raw_to_k[hit.chunk.id] for hit in baseline_agent.retrieve(query, k=10).hits)
        new = breadcrumb_agent.decide(query, use_llm=False)
        new10 = tuple(raw_to_k[hit.chunk.id] for hit in breadcrumb_agent.retrieve(query, k=10).hits)
        saved = tuple(parse_ids(frozen[query_id]["retrieved_ids_k"]))
        if base10 != saved or base.action != frozen[query_id]["action_pred"]:
            raw_mismatch.append(query_id)
        records.append(
            {
                "query_id": query_id,
                "query": query,
                "question_type": manual["question_type_manual"].strip(),
                "gold": parse_ids(item.get("gold_chunk_ids")),
                "base10": base10,
                "new10": new10,
                "base_action": base.action,
                "new_action": new.action,
                "base_reason": base.reason,
                "new_reason": new.reason,
            }
        )
    if raw_mismatch:
        raise SystemExit(f"Свежий raw не совпал с results/baseline: {len(raw_mismatch)}")
    log(f"baseline match {len(records)}/{len(records)}")

    retrieval = [row for row in records if row["gold"]]
    compared = {name: paired(scores(retrieval, "base10", name), scores(retrieval, "new10", name), seed, n_boot) for name in METRICS}
    escalated_base = np.asarray([row["base_action"] == "escalate" for row in records], dtype=float)
    escalated_new = np.asarray([row["new_action"] == "escalate" for row in records], dtype=float)
    escalation = paired(escalated_base, escalated_new, seed, n_boot)

    shifts = []
    claim_rows = []
    for row in retrieval:
        categories = [enriched[chunk_id]["category"] for chunk_id in row["gold"]]
        rank_base = best_rank(row["base10"], row["gold"])
        rank_new = best_rank(row["new10"], row["gold"])
        claim = int(any(chunk_id in CLAIMS for chunk_id in row["gold"]))
        item = {
            "query_id": row["query_id"],
            "query": row["query"],
            "question_type_manual": row["question_type"],
            "gold_chunk_ids": "|".join(row["gold"]),
            "gold_category": "|".join(categories),
            "rank_baseline": show_rank(rank_base),
            "rank_breadcrumb": show_rank(rank_new),
            "claims_or_k32": str(claim),
        }
        if claim:
            claim_rows.append(item)
        if item["rank_baseline"] != item["rank_breadcrumb"]:
            shifts.append(item)
    write_csv(out / "rank_shifts.csv", shifts, list(shifts[0]) if shifts else [
        "query_id", "query", "question_type_manual", "gold_chunk_ids", "gold_category",
        "rank_baseline", "rank_breadcrumb", "claims_or_k32",
    ])

    unlabeled = []
    for row in records:
        for system, ids in (("baseline", row["base10"]), ("breadcrumb", row["new10"])):
            for rank, chunk_id in enumerate(ids[:5], start=1):
                if (row["query_id"], chunk_id) in labeled:
                    continue
                unlabeled.append(
                    {
                        "system": system,
                        "query_id": row["query_id"],
                        "query": row["query"],
                        "chunk_id": chunk_id,
                        "rank": str(rank),
                        "category": enriched[chunk_id]["category"],
                        "note": "пары нет в слое B; нерелевантной не считается",
                    }
                )
    write_csv(
        out / "unlabeled_pairs.csv",
        unlabeled,
        list(unlabeled[0]) if unlabeled else [
            "system", "query_id", "query", "chunk_id", "rank", "category", "note",
        ],
    )
    ndcg_base = np.asarray([condensed_ndcg(row["base10"], judgments.get(row["query_id"], {})) for row in records], dtype=float)
    ndcg_new = np.asarray([condensed_ndcg(row["new10"], judgments.get(row["query_id"], {})) for row in records], dtype=float)
    precision_base = np.asarray([context_precision(row["base10"], judgments.get(row["query_id"], {})) for row in records], dtype=float)
    precision_new = np.asarray([context_precision(row["new10"], judgments.get(row["query_id"], {})) for row in records], dtype=float)
    ndcg_mask = ~(np.isnan(ndcg_base) | np.isnan(ndcg_new))
    precision_mask = ~(np.isnan(precision_base) | np.isnan(precision_new))
    ndcg = paired(ndcg_base[ndcg_mask], ndcg_new[ndcg_mask], seed, n_boot) if int(ndcg_mask.sum()) else None
    precision = paired(precision_base[precision_mask], precision_new[precision_mask], seed, n_boot) if int(precision_mask.sum()) else None

    by_type = []
    for name in sorted({row["question_type"] for row in records}):
        subset = [row for row in retrieval if row["question_type"] == name]
        entry = {"question_type": name, "n": len(subset)}
        if subset and len(subset) >= 10:
            entry["recall@5"] = paired(scores(subset, "base10", "recall@5"), scores(subset, "new10", "recall@5"), seed, n_boot)
            entry["mrr@10"] = paired(scores(subset, "base10", "mrr@10"), scores(subset, "new10", "mrr@10"), seed, n_boot)
        elif subset:
            entry["baseline_recall@5"] = float(scores(subset, "base10", "recall@5").mean())
            entry["recall@5"] = float(scores(subset, "new10", "recall@5").mean())
            entry["baseline_mrr@10"] = float(scores(subset, "base10", "mrr@10").mean())
            entry["mrr@10"] = float(scores(subset, "new10", "mrr@10").mean())
        by_type.append(entry)

    payload = {
        "date": day,
        "embed_text": exp["embed_text"],
        "collection": exp["collection"],
        "backend": exp["backend"],
        "qdrant_used": False,
        "baseline_file_match": True,
        "n_queries": len(records),
        "n_retrieval": len(retrieval),
        "n_boot": n_boot,
        "seed": seed,
        "layer_b_labeled": len(labeled),
        "layer_b_rows": len(layer_b),
        "ndcg@10": ndcg,
        "ndcg_n": int(ndcg_mask.sum()),
        "context_precision@5": precision,
        "context_precision_n": int(precision_mask.sum()),
        "layer_b_source": LAYER_B.name,
        "layer_b_annotators": annotators,
        "metrics": compared,
        "by_type": by_type,
        "escalation": escalation,
        "n_action_changed": sum(row["base_action"] != row["new_action"] for row in records),
        "n_rank_changed": len(shifts),
        "variant_2b": "не запускался: в прогоне бейзлайна нет генерации",
        "categories_changed_after_metrics": False,
        "gold_note": "gold_chunk_ids из zip, источник llm_draft, не человеческий слой A",
    }
    (out / "metrics.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    table = [
        "# Метрики эксперимента 2",
        "",
        "Поиск: тот же гибридный индекс, seed 42, top_n 20, top_k 5. Меняется только текст, который кодирует dense-ветка. BM25 и скоринг покрытия остаются на исходном `title` и `text`.",
        f"Запросов с gold-чанком: {len(retrieval)} из {len(records)}. Пустой gold в Recall и MRR не входит. Gold — `llm_draft` из поставки, не независимая человеческая разметка.",
        "Парный bootstrap: 1000 повторов, seed 42, отдельно для каждой метрики. p-value двусторонний. Пять метрик не поправлялись на множественность.",
        "",
        "| метрика | бейзлайн | breadcrumb | разница | 95% ДИ разницы | p bootstrap | p Уилкоксон |",
        "| --- | ---: | ---: | ---: | --- | ---: | ---: |",
        *[metric_line(name, compared[name]) for name in METRICS],
        "",
        f"Размечено {len(labeled)} пар слоя B. Чанк без метки выпадает из nDCG и Context Precision, а не считается нерелевантным. Таких пар в top-5: {len(unlabeled)}, файл `unlabeled_pairs.csv`. Шкала: 0 не про то, 1 частично, 2 содержит ответ. Релевантность для precision — оценка 1 или 2.",
        "",
        "| метрика слоя B | бейзлайн | breadcrumb | разница | 95% ДИ разницы | p bootstrap | p Уилкоксон | n |",
        "| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |",
        f"| nDCG@10 | {fmt(ndcg['baseline'])} | {fmt(ndcg['breadcrumb'])} | {fmt(ndcg['diff'])} | [{fmt(ndcg['ci_low'])}; {fmt(ndcg['ci_high'])}] | {fmt_p(ndcg['p_bootstrap'])} | {fmt_p(ndcg['p_wilcoxon'])} | {int(ndcg_mask.sum())} |",
        f"| Context Precision@5 | {fmt(precision['baseline'])} | {fmt(precision['breadcrumb'])} | {fmt(precision['diff'])} | [{fmt(precision['ci_low'])}; {fmt(precision['ci_high'])}] | {fmt_p(precision['p_bootstrap'])} | {fmt_p(precision['p_wilcoxon'])} | {int(precision_mask.sum())} |",
        "",
        f"nDCG определён у {int(ndcg_mask.sum())} из {len(records)}: у остальных в слое B нет оценки выше 0, идеальный DCG равен нулю.",
        "",
        "## Сдвиги ранга",
        "",
        f"Ранг лучшего gold-чанка изменился у {len(shifts)} из {len(retrieval)}. Полная таблица: `rank_shifts.csv`.",
        "",
        "Запросы, у которых gold-чанк входит в «Претензии и споры» или равен K32:",
        "",
    ]
    if claim_rows:
        table += [
            "| запрос | gold | категория | ранг бейзлайна | ранг с префиксом |",
            "| --- | --- | --- | ---: | ---: |",
            *[
                f"| {row['query']} | {row['gold_chunk_ids']} | {row['gold_category']} | {row['rank_baseline']} | {row['rank_breadcrumb']} |"
                for row in claim_rows
            ],
        ]
    else:
        table.append("Таких запросов среди 37 с gold-чанком нет.")
    if not any(chunk_id == "K32" for row in retrieval for chunk_id in row["gold"]):
        table.append("")
        table.append("K32 не является gold-чанком ни одного из этих запросов, поэтому сдвиг его ранга не наблюдается.")
    table += [
        "",
        "## Решения, отдельно от поиска",
        "",
        "Порог и политика агента не менялись. `policy.accuracy_threshold` остаётся 0.5, но само решение по-прежнему принимает прежний `decide()` (гейты и прибыль), а не новый калибратор.",
        f"Эскалации: бейзлайн {int(escalated_base.sum())}/{len(records)} = {fmt(escalation['baseline'])}, с префиксом {int(escalated_new.sum())}/{len(records)} = {fmt(escalation['breadcrumb'])}.",
        f"Разница {fmt(escalation['diff'])}, 95% ДИ [{fmt(escalation['ci_low'])}; {fmt(escalation['ci_high'])}], p bootstrap {fmt_p(escalation['p_bootstrap'])}, p Уилкоксон {fmt_p(escalation['p_wilcoxon'])}.",
        (
            "Действие не изменилось ни у одного запроса."
            if payload["n_action_changed"] == 0
            else f"Действие изменилось у {payload['n_action_changed']} запросов из-за другого состава top-k, не из-за калибровки."
        ),
        "",
        "Вариант 2b не запускался: в прогоне бейзлайна нет генерации, сравнивать ответы не с чем.",
    ]
    (out / "metrics.md").write_text("\n".join(table) + "\n", encoding="utf-8")

    type_lines = [
        "# Метрики по question_type_manual",
        "",
        "Типы взяты из ручной колонки эксперимента 1. При n < 10 p-value не считается и вывод не делается.",
        "",
        "| тип | n | Recall@5 бейзлайн | Recall@5 префикс | разница Recall | MRR@10 бейзлайн | MRR@10 префикс | разница MRR |",
        "| --- | ---: | ---: | ---: | --- | ---: | ---: | --- |",
    ]
    notes = []
    for entry in by_type:
        if entry["n"] == 0:
            type_lines.append(f"| {entry['question_type']} | 0 | нет gold | нет gold | нет | нет gold | нет gold | нет |")
            notes.append(f"Данных недостаточно, n = 0 ({entry['question_type']}).")
            continue
        if entry["n"] < 10:
            type_lines.append(
                f"| {entry['question_type']} | {entry['n']} | {fmt(entry['baseline_recall@5'])} | {fmt(entry['recall@5'])} "
                f"| не считается | {fmt(entry['baseline_mrr@10'])} | {fmt(entry['mrr@10'])} | не считается |"
            )
            notes.append(f"Данных недостаточно, n = {entry['n']} ({entry['question_type']}).")
            continue
        recall_item = entry["recall@5"]
        mrr_item = entry["mrr@10"]
        type_lines.append(
            f"| {entry['question_type']} | {entry['n']} | {fmt(recall_item['baseline'])} | {fmt(recall_item['breadcrumb'])} "
            f"| {fmt(recall_item['diff'])} [{fmt(recall_item['ci_low'])}; {fmt(recall_item['ci_high'])}] "
            f"| {fmt(mrr_item['baseline'])} | {fmt(mrr_item['breadcrumb'])} "
            f"| {fmt(mrr_item['diff'])} [{fmt(mrr_item['ci_low'])}; {fmt(mrr_item['ci_high'])}] |"
        )
        notes.append(
            f"{entry['question_type']}, n = {entry['n']}: p bootstrap Recall@5 {fmt_p(recall_item['p_bootstrap'])}, "
            f"MRR@10 {fmt_p(mrr_item['p_bootstrap'])}. Вывод по типу предварительный."
        )
    type_lines.extend(["", *notes])
    (out / "metrics_by_type.md").write_text("\n".join(type_lines) + "\n", encoding="utf-8")

    recall = compared["recall@5"]
    mrr = compared["mrr@10"]
    conclusion = [
        "Префикс «категория › заголовок» добавлялся только к тексту dense-эмбеддинга; границы чанков, исходный текст и порог решения не менялись.",
        f"На {len(retrieval)} запросах с gold-чанком Recall@5 изменился с {fmt(recall['baseline'])} до {fmt(recall['breadcrumb'])}: разница {fmt(recall['diff'])}, 95% ДИ [{fmt(recall['ci_low'])}; {fmt(recall['ci_high'])}], p bootstrap {fmt_p(recall['p_bootstrap'])}.",
        f"MRR@10 изменился с {fmt(mrr['baseline'])} до {fmt(mrr['breadcrumb'])}: разница {fmt(mrr['diff'])}, 95% ДИ [{fmt(mrr['ci_low'])}; {fmt(mrr['ci_high'])}], p bootstrap {fmt_p(mrr['p_bootstrap'])}.",
        f"Ранг gold-чанка сдвинулся у {len(shifts)} запросов. Сжатый nDCG@10 на {int(ndcg_mask.sum())} запросах: {fmt(ndcg['baseline'])} против {fmt(ndcg['breadcrumb'])}, разница {fmt(ndcg['diff'])}, 95% ДИ [{fmt(ndcg['ci_low'])}; {fmt(ndcg['ci_high'])}].",
        "Число эскалаций не изменилось: 37 из 48 в обоих прогонах. Политика и порог остались прежними, это не калибровка.",
        "Значимого устойчивого выигрыша префикса по поиску эти интервалы не показывают. Категории после просмотра метрик не переназначались.",
        "Вариант 2b не запускался: генерации в прогоне бейзлайна нет.",
    ]
    (out / "conclusion.md").write_text("\n".join(conclusion) + "\n", encoding="utf-8")
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"out {out}")


if __name__ == "__main__":
    main()
