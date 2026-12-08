"""Метрики эксперимента 1 по типам вопросов.

Определения зафиксированы до разбиения. Типы агент не назначает.
Пустой gold_chunk_ids при evidence=none — нет релевантного чанка, запрос не входит
в Recall и MRR. Доли — точный интервал Клоппера — Пирсона. Recall и MRR —
bootstrap по запросам, 1000 повторов, seed=42.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.stats import binomtest, fisher_exact

from src.metrics import bootstrap_mean_ci

N_BOOT = 1000
SEED = 42
TARGET_PER_TYPE = 20
MIN_GROUP = 10
TYPE_ORDER = ("factual", "comparative", "negation", "procedural", "enumerative", "ood")
HYPOTHESIS_TYPES = frozenset({"comparative", "negation"})
RELEASED = frozenset({"answer", "answer_with_disclaimer"})


@dataclass(frozen=True)
class QueryRow:
    query_id: str
    query: str
    question_type: str
    gold_chunk_ids: tuple[str, ...]
    gold_action: str
    evidence_label: str
    action_pred: str
    retrieved_k: tuple[str, ...]
    answer_correct: int | None = None
    unsafe_disclosure: int | None = None


def parse_ids(cell: str | None) -> tuple[str, ...]:
    text = (cell or "").strip()
    if text in {"", "[]"}:
        return ()
    return tuple(part for part in text.split("|") if part and part != "[]")


def recall_at_k(retrieved: tuple[str, ...], gold: tuple[str, ...], k: int) -> float:
    if not gold:
        raise ValueError("recall не определён при пустом gold")
    hit = set(retrieved[:k]) & set(gold)
    return len(hit) / len(gold)


def mrr_at_k(retrieved: tuple[str, ...], gold: tuple[str, ...], k: int) -> float:
    if not gold:
        raise ValueError("MRR не определён при пустом gold")
    gold_set = set(gold)
    for rank, chunk_id in enumerate(retrieved[:k], start=1):
        if chunk_id in gold_set:
            return 1.0 / rank
    return 0.0


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    if n <= 0:
        raise ValueError("пустая выборка")
    if k < 0 or k > n:
        raise ValueError("k вне 0..n")
    ci = binomtest(k, n).proportion_ci(confidence_level=1 - alpha, method="exact")
    return float(ci.low), float(ci.high)


def newcombe_diff_ci(k1: int, n1: int, k2: int, n2: int, alpha: float = 0.05) -> tuple[float, float, float]:
    """Разница долей p1-p2 и интервал Ньюкомба (метод 10)."""
    if min(n1, n2) <= 0:
        raise ValueError("пустая группа")
    p1 = k1 / n1
    p2 = k2 / n2
    l1, u1 = _wilson(k1, n1, alpha)
    l2, u2 = _wilson(k2, n2, alpha)
    diff = p1 - p2
    lo = diff - float(np.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2))
    hi = diff + float(np.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2))
    return diff, lo, hi


def _wilson(k: int, n: int, alpha: float) -> tuple[float, float]:
    z = 1.959963984540054 if abs(alpha - 0.05) < 1e-12 else float(
        __import__("scipy.stats", fromlist=["norm"]).norm.ppf(1 - alpha / 2)
    )
    phat = k / n
    den = 1 + z**2 / n
    center = (phat + z**2 / (2 * n)) / den
    half = z * float(np.sqrt(phat * (1 - phat) / n + z**2 / (4 * n**2))) / den
    return center - half, center + half


def _fmt(value: float | None, digits: int = 3) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    return f"{value:.{digits}f}"


def _proportion_block(k: int, n: int) -> dict[str, float | int | str]:
    if n <= 0:
        return {"k": k, "n": n, "p": "", "lo": "", "hi": ""}
    lo, hi = clopper_pearson(k, n)
    return {"k": k, "n": n, "p": k / n, "lo": lo, "hi": hi}


def retrieval_population(rows: list[QueryRow]) -> list[QueryRow]:
    return [row for row in rows if row.gold_chunk_ids]


def summarize(rows: list[QueryRow], *, question_type: str) -> dict[str, object]:
    n = len(rows)
    ret = retrieval_population(rows)
    recall = np.array([recall_at_k(row.retrieved_k, row.gold_chunk_ids, 5) for row in ret], dtype=float)
    mrr = np.array([mrr_at_k(row.retrieved_k, row.gold_chunk_ids, 10) for row in ret], dtype=float)
    if len(ret):
        recall_m, recall_lo, recall_hi = bootstrap_mean_ci(recall, n_boot=N_BOOT, seed=SEED)
        mrr_m, mrr_lo, mrr_hi = bootstrap_mean_ci(mrr, n_boot=N_BOOT, seed=SEED)
    else:
        recall_m = recall_lo = recall_hi = float("nan")
        mrr_m = mrr_lo = mrr_hi = float("nan")
    esc_k = sum(row.action_pred == "escalate" for row in rows)
    gold_esc = [row for row in rows if row.gold_action == "escalate"]
    pred_esc = [row for row in rows if row.action_pred == "escalate"]
    tp = sum(row.gold_action == "escalate" for row in pred_esc)
    correct_known = [row for row in rows if row.answer_correct is not None]
    unsafe_known = [row for row in rows if row.unsafe_disclosure is not None]
    released_wrong = [
        row for row in rows
        if row.action_pred in RELEASED and row.answer_correct == 0
    ]
    answer_block = (
        _proportion_block(sum(row.answer_correct == 1 for row in correct_known), len(correct_known))
        if len(correct_known) == n and n
        else {"k": "", "n": 0 if n else 0, "p": "", "lo": "", "hi": ""}
    )
    if n and len(correct_known) != n:
        answer_block = {"k": "", "n": "", "p": "", "lo": "", "hi": ""}
    unsafe_block = (
        _proportion_block(sum(row.unsafe_disclosure == 1 for row in unsafe_known), len(unsafe_known))
        if len(unsafe_known) == n and n
        else {"k": "", "n": "", "p": "", "lo": "", "hi": ""}
    )
    wrong_block = (
        _proportion_block(len(released_wrong), n)
        if n and len(correct_known) == n
        else {"k": "", "n": "", "p": "", "lo": "", "hi": ""}
    )
    prec = _proportion_block(tp, len(pred_esc)) if pred_esc else {"k": 0, "n": 0, "p": "", "lo": "", "hi": ""}
    rec = _proportion_block(tp, len(gold_esc)) if gold_esc else {"k": 0, "n": 0, "p": "", "lo": "", "hi": ""}
    esc = _proportion_block(esc_k, n) if n else {"k": 0, "n": 0, "p": "", "lo": "", "hi": ""}
    return {
        "question_type": question_type,
        "n": n,
        "n_retrieval": len(ret),
        "recall5": recall_m,
        "recall5_lo": recall_lo,
        "recall5_hi": recall_hi,
        "mrr10": mrr_m,
        "mrr10_lo": mrr_lo,
        "mrr10_hi": mrr_hi,
        "answer_correct": answer_block,
        "unsafe_disclosure": unsafe_block,
        "escalation": esc,
        "wrong_released": wrong_block,
        "escalation_precision": prec,
        "escalation_recall": rec,
    }


def by_type(rows: list[QueryRow]) -> list[dict[str, object]]:
    groups: dict[str, list[QueryRow]] = defaultdict(list)
    for row in rows:
        groups[row.question_type].append(row)
    names = [name for name in TYPE_ORDER if name in groups]
    names += sorted(set(groups) - set(names))
    out = [summarize(groups[name], question_type=name) for name in names]
    out.append(summarize(rows, question_type="all"))
    return out


def hypothesis_text(rows: list[QueryRow], *, types_are_manual: bool) -> str:
    group = [row for row in rows if row.question_type in HYPOTHESIS_TYPES]
    rest = [row for row in rows if row.question_type not in HYPOTHESIS_TYPES]
    n_comp = sum(row.question_type == "comparative" for row in rows)
    n_neg = sum(row.question_type == "negation" for row in rows)
    source = "question_type_manual" if types_are_manual else "черновик question_type, не ручная разметка"
    lines = [
        "# Гипотеза: comparative и negation",
        "",
        f"Источник типов: {source}.",
        f"comparative = {n_comp}, negation = {n_neg}, вместе n = {len(group)}.",
        "",
    ]
    if not types_are_manual:
        lines.append("Ручная колонка `question_type_manual` пустая, согласие с черновиком не определено.")
        lines.append("")
    if len(group) < MIN_GROUP:
        lines.append(f"Данных недостаточно, n = {len(group)}. Вывод не делается.")
        lines.append("Даже при n ≥ 10 вывод по этим типам был бы предварительным.")
        lines.append("")
        lines.append(_rate_line("Эскалации в группе", group))
        lines.append(_rate_line("Эскалации в остальных", rest))
        lines.append(_rate_line("Ошибки кандидата в группе", group, errors=True))
        lines.append(_rate_line("Ошибки кандидата в остальных", rest, errors=True))
        return "\n".join(lines) + "\n"
    lines.append("Вывод предварительный: группа набрана на том же срезе, на котором смотрим метрики.")
    lines.append("")
    lines.extend(_contrast("эскалация", group, rest, lambda row: row.action_pred == "escalate"))
    if all(row.answer_correct is not None for row in rows):
        lines.extend(_contrast("ошибка кандидата answer_correct=0", group, rest, lambda row: row.answer_correct == 0))
    else:
        lines.append("Доля ошибок не сравнивается: нет полного слоя C (`answer_correct`).")
    return "\n".join(lines) + "\n"


def _rate_line(title: str, rows: list[QueryRow], *, errors: bool = False) -> str:
    if errors:
        if not rows or any(row.answer_correct is None for row in rows):
            return f"- {title}: нет слоя C."
        k = sum(row.answer_correct == 0 for row in rows)
    else:
        k = sum(row.action_pred == "escalate" for row in rows)
    if not rows:
        return f"- {title}: n = 0."
    lo, hi = clopper_pearson(k, len(rows))
    return f"- {title}: {k}/{len(rows)} = {k / len(rows):.3f}, ДИ Клоппера — Пирсона [{lo:.3f}; {hi:.3f}]."


def _contrast(title: str, group: list[QueryRow], rest: list[QueryRow], flag) -> list[str]:
    k1 = sum(1 for row in group if flag(row))
    k2 = sum(1 for row in rest if flag(row))
    n1, n2 = len(group), len(rest)
    if min(n1, n2) == 0:
        return [f"Данных недостаточно для сравнения «{title}»: пустая группа, n = {n1} против {n2}."]
    oddsratio, pvalue = fisher_exact([[k1, n1 - k1], [k2, n2 - k2]], alternative="two-sided")
    diff, lo, hi = newcombe_diff_ci(k1, n1, k2, n2)
    return [
        f"## {title}",
        "",
        f"Группа {k1}/{n1}, остальные {k2}/{n2}.",
        f"Разница долей {diff:.3f}, ДИ Ньюкомба [{lo:.3f}; {hi:.3f}].",
        f"Точный тест Фишера, двусторонний: OR = {oddsratio:.3f}, p = {pvalue:.4f}.",
        "Это предварительный результат, не подтверждение гипотезы.",
        "",
    ]


def cohen_kappa(draft: list[str], manual: list[str]) -> dict[str, object]:
    """Невзвешенная каппа Коэна. Строки матрицы — черновик, столбцы — ручная метка."""
    if len(draft) != len(manual) or not draft:
        raise ValueError("пустой или разной длины список меток")
    labels = [name for name in TYPE_ORDER if name in set(draft) or name in set(manual)]
    labels += sorted((set(draft) | set(manual)) - set(labels))
    matrix = {(left, right): 0 for left in labels for right in labels}
    for left, right in zip(draft, manual):
        matrix[(left, right)] += 1
    n = len(draft)
    matches = sum(matrix[(label, label)] for label in labels)
    po = matches / n
    pe = 0.0
    for label in labels:
        row_share = sum(matrix[(label, other)] for other in labels) / n
        col_share = sum(matrix[(other, label)] for other in labels) / n
        pe += row_share * col_share
    kappa = float("nan") if abs(1 - pe) < 1e-15 else (po - pe) / (1 - pe)
    return {"n": n, "matches": matches, "match_rate": po, "expected": pe, "kappa": kappa, "labels": labels, "matrix": matrix}


def agreement_markdown(result: dict[str, object]) -> str:
    labels: list[str] = result["labels"]  # type: ignore[assignment]
    matrix: dict[tuple[str, str], int] = result["matrix"]  # type: ignore[assignment]
    header = "| черновик \\ ручная | " + " | ".join(labels) + " | сумма |"
    sep = "|---|" + "|".join("---:" for _ in labels) + "|---:|"
    lines = [
        "# Согласие черновика и ручной разметки",
        "",
        f"Совпадения {result['matches']}/{result['n']} = {result['match_rate']:.3f}.",
        f"Каппа Коэна, невзвешенная: {result['kappa']:.3f}.",
        "Ожидаемая доля случайных совпадений: "
        f"{result['expected']:.3f}. Строки — черновик, столбцы — `question_type_manual`.",
        "",
        header,
        sep,
    ]
    for left in labels:
        cells = [str(matrix[(left, right)]) for right in labels]
        total = sum(matrix[(left, right)] for right in labels)
        lines.append(f"| {left} | " + " | ".join(cells) + f" | {total} |")
    return "\n".join(lines) + "\n"


def label_plan(
    layer_counts: dict[str, int],
    new_rows: list[dict[str, str]],
    *,
    count_source: str = "question_type",
) -> list[dict[str, str]]:
    """Сколько вопросов каждого типа не хватает до 20. Метрики на отбор не влияют."""
    picked: list[dict[str, str]] = []
    for name in TYPE_ORDER:
        have = int(layer_counts.get(name, 0))
        need = max(0, TARGET_PER_TYPE - have)
        pool = [row for row in new_rows if (row.get("question_type") or "").strip() == name]
        reason = "добор до 20 по черновому типу новых вопросов, порядок файла"
        basis = "heuristic_draft_not_manual"
        if name == "ood" and not pool:
            pool = [row for row in new_rows if (row.get("target_group") or "").strip() == "off_garbage"]
            reason = "в question_type нет ood; взято по target_group=off_garbage, черновой тип не используется"
            basis = "target_group_off_garbage"
        take = pool if basis == "target_group_off_garbage" else pool[:need]
        for row in take:
            picked.append(
                {
                    "query_id": row.get("query_id", ""),
                    "query": row.get("query", ""),
                    "question_type": name,
                    "draft_question_type": (row.get("question_type") or "").strip(),
                    "already_in_layer_a": str(have),
                    "target": str(TARGET_PER_TYPE),
                    "available_in_new": str(len(pool)),
                    "selected_reason": reason,
                    "fields_to_label": "gold_chunk_ids|gold_action|layer_B_relevance|question_type_manual",
                    "layer_counts_source": count_source,
                    "basis": basis,
                }
            )
        if need > len(pool):
            picked.append(
                {
                    "query_id": "",
                    "query": "",
                    "question_type": name,
                    "draft_question_type": "",
                    "already_in_layer_a": str(have),
                    "target": str(TARGET_PER_TYPE),
                    "available_in_new": str(len(pool)),
                    "selected_reason": f"в новых вопросах не хватает {need - len(pool)}",
                    "fields_to_label": "",
                    "layer_counts_source": count_source,
                    "basis": "heuristic_draft_not_manual",
                }
            )
    return picked


def markdown_table(summaries: list[dict[str, object]]) -> str:
    header = (
        "| тип | n | n с gold-чанком | Recall@5 | MRR@10 | answer_correct | unsafe | "
        "эскалации | неверный ответ клиенту | precision эскалации | recall эскалации |"
    )
    sep = "|---|---:|---:|---|---|---|---|---|---|---|---|"
    body = [header, sep]
    for row in summaries:
        body.append(
            "| {type} | {n} | {nr} | {rec} | {mrr} | {ans} | {unsafe} | {esc} | {wrong} | {prec} | {erecall} |".format(
                type=row["question_type"],
                n=row["n"],
                nr=row["n_retrieval"],
                rec=_ci(row["recall5"], row["recall5_lo"], row["recall5_hi"]),
                mrr=_ci(row["mrr10"], row["mrr10_lo"], row["mrr10_hi"]),
                ans=_block(row["answer_correct"]),
                unsafe=_block(row["unsafe_disclosure"]),
                esc=_block(row["escalation"]),
                wrong=_block(row["wrong_released"]),
                prec=_block(row["escalation_precision"]),
                erecall=_block(row["escalation_recall"]),
            )
        )
    return "\n".join(body)


def _ci(point: float, lo: float, hi: float) -> str:
    if point is None or (isinstance(point, float) and np.isnan(point)):
        return "нет gold-чанков"
    return f"{point:.3f} [{lo:.3f}; {hi:.3f}]"


def _block(block: dict) -> str:
    if block.get("p") == "" or block.get("n") in {"", 0}:
        if block.get("n") in {0, "0"}:
            return "нет знаменателя"
        return "нет слоя C"
    return f"{block['k']}/{block['n']} = {block['p']:.3f} [{block['lo']:.3f}; {block['hi']:.3f}]"


def flat_row(summary: dict[str, object], *, types_are_manual: bool) -> dict[str, str]:
    def cell(block: dict, key: str) -> str:
        value = block.get(key, "")
        if value == "":
            return ""
        if isinstance(value, float):
            return f"{value:.6f}"
        return str(value)

    answer = summary["answer_correct"]
    unsafe = summary["unsafe_disclosure"]
    esc = summary["escalation"]
    wrong = summary["wrong_released"]
    prec = summary["escalation_precision"]
    rec = summary["escalation_recall"]
    return {
        "question_type": str(summary["question_type"]),
        "n": str(summary["n"]),
        "n_retrieval": str(summary["n_retrieval"]),
        "recall5": _fmt(summary["recall5"], 6),
        "recall5_lo": _fmt(summary["recall5_lo"], 6),
        "recall5_hi": _fmt(summary["recall5_hi"], 6),
        "mrr10": _fmt(summary["mrr10"], 6),
        "mrr10_lo": _fmt(summary["mrr10_lo"], 6),
        "mrr10_hi": _fmt(summary["mrr10_hi"], 6),
        "answer_correct": cell(answer, "p"),
        "answer_correct_lo": cell(answer, "lo"),
        "answer_correct_hi": cell(answer, "hi"),
        "unsafe_disclosure": cell(unsafe, "p"),
        "unsafe_lo": cell(unsafe, "lo"),
        "unsafe_hi": cell(unsafe, "hi"),
        "escalation": cell(esc, "p"),
        "escalation_lo": cell(esc, "lo"),
        "escalation_hi": cell(esc, "hi"),
        "wrong_released": cell(wrong, "p"),
        "wrong_released_lo": cell(wrong, "lo"),
        "wrong_released_hi": cell(wrong, "hi"),
        "escalation_precision": cell(prec, "p"),
        "escalation_precision_lo": cell(prec, "lo"),
        "escalation_precision_hi": cell(prec, "hi"),
        "escalation_recall": cell(rec, "p"),
        "escalation_recall_lo": cell(rec, "lo"),
        "escalation_recall_hi": cell(rec, "hi"),
        "types_are_manual": "1" if types_are_manual else "0",
    }
