"""Замер трёх метрик робастности RAG-агента:

1. Non Degradation Rate  — доля запросов, где добавление контекста
   НЕ ухудшает решение (по сравнению с baseline без retrieval).
2. Retrieval Size Robustness — стабильность решения при варьировании top_k.
3. Retrieval Order Robustness — стабильность решения при перестановке
   порядка извлечённых чанков.

Протокол:
  - Данные: 20 золотых + 16 проб (замороженный eval-набор H7.8).
  - Режим: extractive (без LLM), детерминированный (hashing embedder).
  - Метрики фиксируются по итогу decide():
      action (answer/escalate/refuse/clarify), p_hat, hit@5.
"""
from __future__ import annotations

import copy
import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.rag.agent import AgentDecision, RagAgent
from src.rag.confidence import CANONICAL_PROBES, PROBE_GROUP
from src.rag.kb import load_eval, load_probes
from src.rag.index import score_hits, tokenize
from src.rag.types import RetrieveResult


# ─── Helpers ────────────────────────────────────────────────────────

def _build_agent(**overrides) -> RagAgent:
    """Создать агента с возможностью переопределить top_k."""
    import yaml
    cfg_path = ROOT / "config" / "params.yaml"
    with cfg_path.open(encoding="utf-8") as f:
        params = yaml.safe_load(f)
    for k, v in overrides.items():
        keys = k.split(".")
        d = params
        for part in keys[:-1]:
            d = d[part]
        d[keys[-1]] = v
    return RagAgent.from_files(params=params)


def _decide_row(agent: RagAgent, query: str, answerable: bool, gold_ids: list[str],
                probe_group: str = "") -> dict[str, Any]:
    """Один прогон decide() → строка метрик."""
    dec = agent.decide(query)
    ret = dec.retrieve
    hit5 = bool(set(gold_ids) & {h.chunk.id for h in ret.hits}) if gold_ids else False
    return {
        "query": query,
        "answerable": answerable,
        "probe_group": probe_group,
        "action": dec.action,
        "p_hat": dec.p_hat,
        "risk": dec.risk,
        "reason": dec.reason,
        "hit5": hit5,
        "n_hits": len(ret.hits),
    }


def _run_all(agent: RagAgent, gold: list[dict], probes: list[dict]) -> pd.DataFrame:
    rows = []
    for q in gold:
        rows.append(_decide_row(agent, q["query"], True, q["gold_ids"]))
    for i, q in enumerate(probes):
        rows.append(_decide_row(agent, q["query"], False, [], PROBE_GROUP[i]))
    return pd.DataFrame(rows)


# ─── 1. Non Degradation Rate ───────────────────────────────────────

def _no_retrieval_decision(agent: RagAgent, query: str) -> dict[str, Any]:
    """Решение без retrieval: p_hat=floor, пустые хиты → всегда escalate."""
    from src.rag.gates import select_gate, canned_text
    from src.rag.types import GenerateResult
    # Шлюзы всё равно срабатывают (empty, third_party, short_query)
    feat = {"n_query_tokens": float(len(tokenize(query))),
            "coverage": 0.0, "bm25_degenerate": 1.0}
    gate, reason = select_gate(query, feat, agent.params)
    if gate is not None:
        return {"action": gate, "p_hat": 0.02, "reason": reason}
    # Без контекста — p_hat=floor, risk=unknown → политика 2 даст escalate
    p_floor = float(agent.params.get("rag", {}).get("p_hat", {}).get("floor", 0.02))
    from src.rag.agent import _policy_row
    from src.policies import policy_profit
    row = _policy_row(p_floor, "unknown", agent.params)
    action = str(policy_profit(row, agent.params)[0])
    return {"action": action, "p_hat": p_floor, "reason": "no_retrieval"}


def measure_non_degradation(agent: RagAgent, gold: list[dict],
                            probes: list[dict]) -> dict[str, Any]:
    """Non Degradation Rate: доля запросов, где retrieval НЕ ухудшает решение.

    Ухудшение определяется как:
      - gold (answerable): was answer → стал escalate/refuse
      - probe (unanswerable): was escalate → стал answer (ложное срабатывание)
    """
    all_queries = [(q["query"], True, q["gold_ids"]) for q in gold]
    all_queries += [(q["query"], False, []) for q in probes]

    n_total = 0
    n_degraded = 0
    details = []

    for query, answerable, gold_ids in all_queries:
        # Baseline: без retrieval
        baseline = _no_retrieval_decision(agent, query)
        # С retrieval
        dec = agent.decide(query)
        rag_action = dec.action

        # Для золотых: ухудшение = потеряли правильный ответ
        # Для проб: ухудшение = дали ложный ответ, когда без RAG не давали
        degraded = False
        if answerable:
            # Для answerable: ухудшение = RAG перевёл в escalate, хотя мог ответить
            # Но baseline без RAG = escalate, так что ухудшение = невозможно в этом направлении
            # Реальный случай: RAG дал answer, но на неверный чанк (hit5=False)
            hit5 = bool(set(gold_ids) & {h.chunk.id for h in dec.retrieve.hits})
            if rag_action == "answer" and not hit5:
                degraded = True  # RAG дал уверенный, но неверный ответ
        else:
            # Для unanswerable: ухудшение = RAG уверенно ответил, хотя не должен
            if rag_action == "answer":
                degraded = True

        n_total += 1
        if degraded:
            n_degraded += 1
        details.append({
            "query": query[:60],
            "answerable": answerable,
            "baseline_action": baseline["action"],
            "rag_action": rag_action,
            "degraded": degraded,
            "p_hat": dec.p_hat,
        })

    ndr = 1.0 - (n_degraded / max(n_total, 1))
    return {
        "metric": "Non Degradation Rate",
        "value": ndr,
        "n_total": n_total,
        "n_degraded": n_degraded,
        "n_non_degraded": n_total - n_degraded,
        "details": details,
    }


# ─── 2. Retrieval Size Robustness ──────────────────────────────────

def measure_size_robustness(gold: list[dict], probes: list[dict],
                            k_values: list[int] | None = None) -> dict[str, Any]:
    """Retrieval Size Robustness: стабильность при варьировании top_k.

    Для каждого k ∈ {1, 3, 5, 10, 15, 20} строим агента, замеряем:
      - action, p_hat, hit@5
    Робастность = доля запросов, где action совпадает при всех k.
    """
    if k_values is None:
        k_values = [1, 3, 5, 10, 15, 20]

    all_queries = [(q["query"], True, q["gold_ids"], "") for q in gold]
    all_queries += [(q["query"], False, [], PROBE_GROUP[i]) for i, q in enumerate(probes)]

    # Для каждого k — полный прогон
    results_by_k: dict[int, list[dict]] = {}
    for k in k_values:
        agent_k = _build_agent(**{"rag.top_k": k})
        rows = []
        for query, answerable, gids, pg in all_queries:
            dec = agent_k.decide(query)
            hit5 = bool(set(gids) & {h.chunk.id for h in dec.retrieve.hits}) if gids else False
            rows.append({
                "query": query,
                "answerable": answerable,
                "action": dec.action,
                "p_hat": dec.p_hat,
                "hit": hit5,
            })
        results_by_k[k] = rows

    # Считаем стабильность action
    n = len(all_queries)
    n_stable_action = 0
    n_stable_hit = 0
    per_query = []
    default_k = 5  # baseline

    for i in range(n):
        actions = {k: results_by_k[k][i]["action"] for k in k_values}
        p_hats = {k: results_by_k[k][i]["p_hat"] for k in k_values}
        unique_actions = set(actions.values())
        stable = len(unique_actions) == 1
        if stable:
            n_stable_action += 1

        # hit стабильность (только для gold)
        if all_queries[i][1]:  # answerable
            hits = {k: results_by_k[k][i]["hit"] for k in k_values}
            if len(set(hits.values())) == 1:
                n_stable_hit += 1

        p_hat_values = list(p_hats.values())
        per_query.append({
            "query": all_queries[i][0][:60],
            "answerable": all_queries[i][1],
            "actions_by_k": actions,
            "p_hat_range": round(max(p_hat_values) - min(p_hat_values), 4),
            "p_hat_std": round(float(np.std(p_hat_values)), 4),
            "action_stable": stable,
        })

    rate_action = n_stable_action / max(n, 1)
    p_hat_stds = [q["p_hat_std"] for q in per_query]
    p_hat_ranges = [q["p_hat_range"] for q in per_query]

    # Per-k summary
    per_k_summary = {}
    for k in k_values:
        rows_k = results_by_k[k]
        n_answer = sum(1 for r in rows_k if r["action"] == "answer")
        n_escalate = sum(1 for r in rows_k if r["action"] == "escalate")
        n_refuse = sum(1 for r in rows_k if r["action"] == "refuse")
        n_clarify = sum(1 for r in rows_k if r["action"] == "clarify")
        gold_rows = [r for r in rows_k if r["answerable"]]
        hit_rate = sum(1 for r in gold_rows if r["hit"]) / max(len(gold_rows), 1)
        mean_p = float(np.mean([r["p_hat"] for r in rows_k]))
        per_k_summary[k] = {
            "n_answer": n_answer,
            "n_escalate": n_escalate,
            "n_refuse": n_refuse,
            "n_clarify": n_clarify,
            "hit_rate_gold": round(hit_rate, 4),
            "mean_p_hat": round(mean_p, 4),
        }

    return {
        "metric": "Retrieval Size Robustness",
        "k_values": k_values,
        "action_stability_rate": round(rate_action, 4),
        "mean_p_hat_std_across_k": round(float(np.mean(p_hat_stds)), 4),
        "max_p_hat_range_across_k": round(float(max(p_hat_ranges)), 4),
        "mean_p_hat_range_across_k": round(float(np.mean(p_hat_ranges)), 4),
        "per_k_summary": per_k_summary,
        "n_total": n,
        "n_stable_action": n_stable_action,
        "n_gold": len(gold),
        "n_stable_hit_gold": n_stable_hit,
        "hit_stability_rate_gold": round(n_stable_hit / max(len(gold), 1), 4),
        "unstable_queries": [q for q in per_query if not q["action_stable"]],
    }


# ─── 3. Retrieval Order Robustness ─────────────────────────────────

def _shuffle_retrieve(agent: RagAgent, query: str, seed: int) -> RetrieveResult:
    """Retrieve + перемешать порядок хитов, пересчитать p_hat."""
    ret = agent.retrieve(query)
    if len(ret.hits) <= 1:
        return ret
    rng = random.Random(seed)
    shuffled = list(ret.hits)
    rng.shuffle(shuffled)
    agree = float(ret.features.get("agree", 0.0))
    p_hat, feat = score_hits(
        query,
        shuffled,
        agree=agree,
        p_hat_cfg=dict(agent.params.get("rag", {}).get("p_hat") or {}),
    )
    feat["agree_defined"] = float(ret.features.get("agree_defined", 1.0))
    feat["bm25_degenerate"] = float(ret.features.get("bm25_degenerate", 0.0))
    feat["dense_degenerate"] = float(ret.features.get("dense_degenerate", 0.0))
    return RetrieveResult(query=query, hits=shuffled, p_hat=p_hat, features=feat)


def measure_order_robustness(agent: RagAgent, gold: list[dict],
                             probes: list[dict],
                             n_shuffles: int = 10) -> dict[str, Any]:
    """Retrieval Order Robustness: стабильность при перестановке хитов.

    Для каждого запроса делаем n_shuffles перемешиваний порядка хитов.
    Робастность = доля запросов, где action одинаков при всех перестановках.
    """
    all_queries = [(q["query"], True, q["gold_ids"]) for q in gold]
    all_queries += [(q["query"], False, []) for q in probes]

    n_total = 0
    n_stable = 0
    per_query = []

    for query, answerable, gids in all_queries:
        # Baseline decision
        dec_base = agent.decide(query)
        base_action = dec_base.action
        base_p_hat = dec_base.p_hat

        actions = [base_action]
        p_hats = [base_p_hat]

        for s in range(n_shuffles):
            ret_shuffled = _shuffle_retrieve(agent, query, seed=42 + s)
            # Прогоняем через gates + policy вручную
            from src.rag.gates import select_gate, weak_retrieve
            from src.rag.agent import _policy_row
            from src.policies import policy_profit

            gate, gate_reason = select_gate(query, ret_shuffled.features, agent.params)
            if gate is not None:
                actions.append(gate)
                p_hats.append(ret_shuffled.p_hat)
                continue

            from src.rag.gates import top1_risk_from_features, uncovered_residual

            if not ret_shuffled.hits:
                risk_b = "unknown"
            elif weak_retrieve(ret_shuffled.features, agent.params):
                risk_b = "unknown"
            else:
                risk_b = top1_risk_from_features(
                    ret_shuffled.features, ret_shuffled.hits[0].chunk.risk
                )

            row = _policy_row(ret_shuffled.p_hat, risk_b, agent.params)
            action = str(policy_profit(row, agent.params)[0])
            if action == "answer" and uncovered_residual(ret_shuffled.features, agent.params):
                action = "escalate"
            actions.append(action)
            p_hats.append(ret_shuffled.p_hat)

        unique_actions = set(actions)
        stable = len(unique_actions) == 1
        n_total += 1
        if stable:
            n_stable += 1

        per_query.append({
            "query": query[:60],
            "answerable": answerable,
            "base_action": base_action,
            "unique_actions": list(unique_actions),
            "action_stable": stable,
            "p_hat_base": round(base_p_hat, 4),
            "p_hat_min": round(min(p_hats), 4),
            "p_hat_max": round(max(p_hats), 4),
            "p_hat_std": round(float(np.std(p_hats)), 4),
        })

    rate = n_stable / max(n_total, 1)
    p_hat_stds = [q["p_hat_std"] for q in per_query]

    return {
        "metric": "Retrieval Order Robustness",
        "value": round(rate, 4),
        "n_shuffles": n_shuffles,
        "n_total": n_total,
        "n_stable": n_stable,
        "n_unstable": n_total - n_stable,
        "mean_p_hat_std": round(float(np.mean(p_hat_stds)), 4),
        "max_p_hat_std": round(float(max(p_hat_stds)), 4),
        "unstable_queries": [q for q in per_query if not q["action_stable"]],
    }


# ─── Main ──────────────────────────────────────────────────────────

def main() -> None:
    from src.console import ensure_utf8_stdout
    ensure_utf8_stdout()
    from src.rag.confidence import CANONICAL_PROBES, PROBE_GROUP

    print("=" * 72)
    print("  RAG Robustness Evaluation")
    print("  Метрики: NDR · Size Robustness · Order Robustness")
    print("=" * 72)

    gold = load_eval()
    probes = load_probes()
    agent = _build_agent()

    print(f"\nДанные: {len(gold)} золотых + {len(probes)} проб = {len(gold)+len(probes)}")
    print()

    # 1. Non Degradation Rate
    print("─" * 72)
    print("1. Non Degradation Rate")
    print("   Доля запросов, где подключение RAG НЕ ухудшает решение")
    print("─" * 72)
    ndr = measure_non_degradation(agent, gold, probes)
    print(f"   NDR = {ndr['value']:.4f}  ({ndr['n_non_degraded']}/{ndr['n_total']})")
    print(f"   Деградировано: {ndr['n_degraded']} запросов")
    if ndr["n_degraded"] > 0:
        print("   Деградированные:")
        for d in ndr["details"]:
            if d["degraded"]:
                print(f"     • «{d['query']}»  baseline={d['baseline_action']} → "
                      f"rag={d['rag_action']}  p̂={d['p_hat']:.3f}")
    print()

    # 2. Retrieval Size Robustness
    print("─" * 72)
    print("2. Retrieval Size Robustness")
    print("   Стабильность действия при top_k ∈ {1, 3, 5, 10, 15, 20}")
    print("─" * 72)
    size_rob = measure_size_robustness(gold, probes)
    print(f"   Action Stability Rate = {size_rob['action_stability_rate']:.4f}  "
          f"({size_rob['n_stable_action']}/{size_rob['n_total']})")
    print(f"   Hit Stability Rate (gold) = {size_rob['hit_stability_rate_gold']:.4f}  "
          f"({size_rob['n_stable_hit_gold']}/{size_rob['n_gold']})")
    print(f"   Среднее σ(p̂) по k = {size_rob['mean_p_hat_std_across_k']:.4f}")
    print(f"   Среднее range(p̂) по k = {size_rob['mean_p_hat_range_across_k']:.4f}")
    print(f"   Макс. range(p̂) по k = {size_rob['max_p_hat_range_across_k']:.4f}")
    print()
    print("   Сводка по k:")
    print(f"   {'k':>4}  {'answer':>6}  {'escal.':>6}  {'refuse':>6}  {'clarify':>7}"
          f"  {'hit@k':>6}  {'μ(p̂)':>7}")
    for k in size_rob["k_values"]:
        s = size_rob["per_k_summary"][k]
        print(f"   {k:>4}  {s['n_answer']:>6}  {s['n_escalate']:>6}  "
              f"{s['n_refuse']:>6}  {s['n_clarify']:>7}  "
              f"{s['hit_rate_gold']:>6.2f}  {s['mean_p_hat']:>7.4f}")
    if size_rob["unstable_queries"]:
        print(f"\n   Нестабильные ({len(size_rob['unstable_queries'])}):")
        for uq in size_rob["unstable_queries"][:10]:
            print(f"     • «{uq['query']}»  actions={uq['actions_by_k']}  Δp̂={uq['p_hat_range']:.4f}")
    print()

    # 3. Retrieval Order Robustness
    print("─" * 72)
    print("3. Retrieval Order Robustness")
    print("   Стабильность действия при 10 перестановках порядка хитов")
    print("─" * 72)
    order_rob = measure_order_robustness(agent, gold, probes, n_shuffles=10)
    print(f"   Order Robustness = {order_rob['value']:.4f}  "
          f"({order_rob['n_stable']}/{order_rob['n_total']})")
    print(f"   Среднее σ(p̂) = {order_rob['mean_p_hat_std']:.4f}")
    print(f"   Макс. σ(p̂) = {order_rob['max_p_hat_std']:.4f}")
    if order_rob["unstable_queries"]:
        print(f"\n   Нестабильные ({order_rob['n_unstable']}):")
        for uq in order_rob["unstable_queries"]:
            print(f"     • «{uq['query']}»  base={uq['base_action']}  "
                  f"all={uq['unique_actions']}  "
                  f"p̂=[{uq['p_hat_min']:.3f}..{uq['p_hat_max']:.3f}]  "
                  f"σ={uq['p_hat_std']:.4f}")
    print()

    # Финальная сводка
    print("=" * 72)
    print("  ИТОГОВАЯ ТАБЛИЦА РОБАСТНОСТИ")
    print("=" * 72)
    print(f"  {'Метрика':<35} {'Значение':>10}")
    print(f"  {'─'*35} {'─'*10}")
    print(f"  {'Non Degradation Rate':<35} {ndr['value']:>10.4f}")
    print(f"  {'Retrieval Size Robustness':<35} {size_rob['action_stability_rate']:>10.4f}")
    print(f"  {'Retrieval Order Robustness':<35} {order_rob['value']:>10.4f}")
    print()

    # Сохраняем JSON
    report = {
        "non_degradation_rate": {
            "value": ndr["value"],
            "n_total": ndr["n_total"],
            "n_degraded": ndr["n_degraded"],
            "degraded_queries": [d for d in ndr["details"] if d["degraded"]],
        },
        "retrieval_size_robustness": {
            "action_stability_rate": size_rob["action_stability_rate"],
            "hit_stability_rate_gold": size_rob["hit_stability_rate_gold"],
            "mean_p_hat_std": size_rob["mean_p_hat_std_across_k"],
            "mean_p_hat_range": size_rob["mean_p_hat_range_across_k"],
            "max_p_hat_range": size_rob["max_p_hat_range_across_k"],
            "k_values": size_rob["k_values"],
            "per_k_summary": size_rob["per_k_summary"],
            "n_unstable": len(size_rob["unstable_queries"]),
            "unstable_queries": size_rob["unstable_queries"],
        },
        "retrieval_order_robustness": {
            "value": order_rob["value"],
            "n_shuffles": order_rob["n_shuffles"],
            "n_total": order_rob["n_total"],
            "n_unstable": order_rob["n_unstable"],
            "mean_p_hat_std": order_rob["mean_p_hat_std"],
            "max_p_hat_std": order_rob["max_p_hat_std"],
            "unstable_queries": order_rob["unstable_queries"],
        },
    }

    out_path = ROOT / "reports" / "robustness_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, default=str)
    print(f"  Отчёт сохранён: {out_path}")


if __name__ == "__main__":
    main()
