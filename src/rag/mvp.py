"""MVP: один вопрос → решение агента. Без сессии, без ПДн, FAQ синтетический."""

from __future__ import annotations

from typing import Any

from src.rag.agent import AgentDecision, RagAgent

ACTION_LABEL = {
    "answer": "Ответ из базы",
    "answer_disc": "Ответ с дисклеймером",
    "escalate": "Передать оператору",
    "refuse": "Отказ",
    "clarify": "Нужно уточнение",
}

REASON_LABEL = {
    "third_party": "Вопрос про чужой счёт или карту",
    "empty": "Запрос не разобран",
    "short_query": "Слишком короткий вопрос",
    "generic_short": "Нужно уточнить тему вопроса",
    "weak_retrieve": "В базе нет достаточно похожей карточки",
    "uncovered_residual": "Похожая карточка есть, но в вопросе есть факты вне неё",
    "indiv_residual": "Ответ по типовой карточке: индивидуальные детали требуют уточнения",
    "top1_risk": "Поиск уверен, риск взят из карточки",
    "chow": "Порог прибыли (Чоу)",
    "no_hits": "Ничего не найдено",
}

EXAMPLES = (
    "какой у меня остаток по карте",
    "где скачать выписку за полгода",
    "какой остаток по карте у моей жены",
    "выписка за 2014 год до присоединения к втб",
    "остаток",
    "рецепт борща со сметаной пошагово",
)


def decision_payload(d: AgentDecision) -> dict[str, Any]:
    return {
        "query": d.query,
        "action": d.action,
        "action_label": ACTION_LABEL.get(d.action, d.action),
        "reason": d.reason,
        "reason_label": REASON_LABEL.get(d.reason, d.reason),
        "p_hat": round(float(d.p_hat), 4),
        "risk": d.risk,
        "citations": list(d.generate.citations),
        "text": d.generate.text,
        "demo": True,
    }


def ask(agent: RagAgent, query: str, *, use_llm: bool = False) -> dict[str, Any]:
    q = (query or "").strip()
    d = agent.decide(q, use_llm=use_llm and agent.llm is not None)
    return decision_payload(d)
