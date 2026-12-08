"""Сборка: retrieve → extractive/LLM generate → политика 2 (Чоу).

LLM опционален (поле `llm`, по умолчанию None): ленивая загрузка весов
ai-sage/GigaChat3-10B-A1.8B int8 только при use_llm=True. from_files веса
не тянет, чтобы pytest/extractive smoke оставались лёгкими."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import pandas as pd
import yaml

from src.disc import disclaimer_enabled, disclaimer_text, policy_profit_disc
from src.economics import c_err_net, expected_profit_answer, expected_profit_escalate
from src.policies import policy_profit
from src.rag.breadcrumb import embed_passages_for
from src.rag.embed import make_embedder
from src.rag.gates import canned_text, select_gate, top1_risk_from_features, uncovered_residual, weak_retrieve
from src.rag.gates_v2 import (
    build_kb_vocab,
    content_tokens_v2,
    gates_version,
    resolve_residual_v2,
    select_best_chunk_v2,
    select_gate_v2,
    stricter_risk,
    weak_retrieve_v2,
)
from src.rag.generate import generate_extractive, generate_llm
from src.rag.index import HybridIndex, build_index, tokenize
from src.rag.kb import load_chunks
from src.rag.llm import LlmConfig, LlmGenerator, llm_config_from_params
from src.rag.types import Chunk, GenerateResult, RetrieveResult

def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _resolve_repo(path: str) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else _repo_root() / candidate


def _embed_passages(chunks: list[Chunk], rag_cfg: Mapping) -> list[str] | None:
    mode = str(rag_cfg.get("embed_text", "raw"))
    if mode == "raw":
        return None
    if mode != "breadcrumb":
        raise ValueError(f"rag.embed_text должен быть raw или breadcrumb, получено {mode}")
    return embed_passages_for(
        chunks,
        _resolve_repo(str(rag_cfg["breadcrumb_source"])),
        _resolve_repo(str(rag_cfg["breadcrumb_id_map"])),
    )


def _load_params(params: Mapping | None) -> dict:
    if params is not None:
        return dict(params)
    from pathlib import Path

    p = Path(__file__).resolve().parents[2] / "config" / "params.yaml"
    with p.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


@dataclass
class AgentDecision:
    query: str
    action: str
    p_hat: float
    risk: str
    retrieve: RetrieveResult
    generate: GenerateResult
    reason: str = "chow"


class RagAgent:
    def __init__(
        self,
        index: HybridIndex,
        params: Mapping[str, Any],
        llm: LlmGenerator | None = None,
    ):
        self.index = index
        self.params = dict(params)
        self.llm = llm
        self._kb_vocab_v2: frozenset[str] | None = None

    def _get_kb_vocab_v2(self) -> frozenset[str]:
        if self._kb_vocab_v2 is None:
            self._kb_vocab_v2 = build_kb_vocab(self.index.chunks)
        return self._kb_vocab_v2

    @classmethod
    def from_files(
        cls,
        *,
        kb_path=None,
        params: Mapping | None = None,
        embedder: str = "hashing",
        top_k: int = 5,
    ) -> "RagAgent":
        cfg = _load_params(params)
        rag_cfg = cfg.get("rag", {})
        resolved_kb = kb_path
        if resolved_kb is None and rag_cfg.get("kb_path"):
            resolved_kb = _resolve_repo(str(rag_cfg["kb_path"]))
        chunks = load_chunks(resolved_kb)
        embed_passages = _embed_passages(chunks, rag_cfg)
        reranker = None
        rerank_cfg = dict(rag_cfg.get("rerank") or {})
        if bool(rerank_cfg.get("enabled", False)):
            from src.rag.rerank import CrossEncoderReranker

            reranker = CrossEncoderReranker(rerank_cfg, seed=int(cfg["seed"]))
        idx = build_index(
            chunks,
            embedder=make_embedder(str(rag_cfg.get("embedder", embedder))),
            bm25_weight=float(rag_cfg.get("bm25_weight", 0.5)),
            dense_weight=float(rag_cfg.get("dense_weight", 0.5)),
            top_n=int(rag_cfg.get("top_n", 20)),
            top_k=int(rag_cfg.get("top_k", top_k)),
            p_hat_cfg=dict(rag_cfg.get("p_hat") or {}),
            lemmatize=bool(rag_cfg.get("lemmatize", False)),
            reranker=reranker,
            embed_passages=embed_passages,
        )
        return cls(idx, cfg)

    def retrieve(self, query: str, k: int | None = None) -> RetrieveResult:
        return self.index.retrieve(query, k=k)

    def answer(
        self, query: str, k: int | None = None, use_llm: bool = False
    ) -> tuple[RetrieveResult, GenerateResult]:
        ret = self.retrieve(query, k=k)
        if use_llm and self.llm is not None:
            risk = ret.hits[0].chunk.risk if ret.hits else "unknown"
            return ret, generate_llm(ret, self.llm, risk=risk, params=self.params)
        return ret, generate_extractive(ret)

    def answer_extractive(self, query: str, k: int | None = None) -> tuple[RetrieveResult, GenerateResult]:
        return self.answer(query, k=k, use_llm=False)

    def decide(
        self,
        query: str,
        risk: str | None = None,
        use_llm: bool = False,
        *,
        p_hat: float | None = None,
    ) -> AgentDecision:
        ret = self.retrieve(query)
        # p_hat= подменяет только аргумент Чоу (сдвиг H7.9). Гейты смотрят на признаки retrieve.
        p_used = float(ret.p_hat if p_hat is None else p_hat)
        use_v2 = gates_version(self.params) == "v2"
        if use_v2:
            gate, gate_reason, excluded_tp = select_gate_v2(query, ret.hits, ret.features, self.params)
        else:
            gate, gate_reason = select_gate(query, ret.features, self.params)
            excluded_tp = set()
        if gate is not None:
            gen = GenerateResult(text=canned_text(gate_reason, self.params), citations=[], chunks=[])
            risk_b = "unknown" if risk is None else risk
            return AgentDecision(
                query=query,
                action=gate,
                p_hat=ret.p_hat,
                risk=risk_b,
                retrieve=ret,
                generate=gen,
                reason=gate_reason,
            )
        if use_v2:
            q_c = content_tokens_v2(tokenize(query, lemmatize=True), excluded=excluded_tp)
            analysis = select_best_chunk_v2(q_c, ret.hits, self.params)
            is_weak = (not ret.hits) or weak_retrieve_v2(
                ret.features, analysis.cov_content if analysis else 0.0, self.params
            )
        else:
            q_c = set()
            analysis = None
            is_weak = False
        if risk is not None:
            risk_b = risk
            reason = "chow"
        elif not ret.hits:
            risk_b = "unknown"
            reason = "no_hits"
        elif (is_weak if use_v2 else weak_retrieve(ret.features, self.params)):
            risk_b = "unknown"
            reason = "weak_retrieve"
        else:
            r_top1 = top1_risk_from_features(ret.features, ret.hits[0].chunk.risk)
            if use_v2 and analysis is not None:
                risk_b = stricter_risk(r_top1, analysis.selected_hit.chunk.risk)
            else:
                risk_b = r_top1
            reason = "top1_risk"
        if use_llm and self.llm is not None:
            gen = generate_llm(ret, self.llm, risk=risk_b, params=self.params)
        else:
            gen = generate_extractive(ret)
        row = _policy_row(p_used, risk_b, self.params)
        policy = policy_profit_disc if disclaimer_enabled(self.params) else policy_profit
        action = str(policy(row, self.params)[0])
        if use_v2:
            action, reason = resolve_residual_v2(
                action,
                reason,
                is_weak=is_weak,
                q_c=q_c,
                analysis=analysis,
                kb_vocab=self._get_kb_vocab_v2(),
                params=self.params,
            )
        elif action in {"answer", "answer_disc"} and uncovered_residual(ret.features, self.params):
            # Residual сильнее любого ответа: хедж не должен обходить непокрытый факт.
            action = "escalate"
            reason = "uncovered_residual"
        if action == "answer_disc":
            body = gen.text.rstrip()
            text = disclaimer_text(self.params)
            gen = GenerateResult(
                text=f"{body}\n\n{text}" if body else text,
                citations=list(gen.citations),
                chunks=list(gen.chunks),
            )
        return AgentDecision(
            query=query,
            action=action,
            p_hat=p_used,
            risk=risk_b,
            retrieve=ret,
            generate=gen,
            reason=reason,
        )


def _policy_row(p_hat: float, risk: str, params: Mapping) -> pd.DataFrame:
    s = float(params["savings"]["S_rub"])
    r = float(params["savings"]["R_rub"])
    c_human = float(params["operator"]["escalate_cost_rub"])
    c_err = float(params["error"]["C_err_rub"])
    c_churn = float(params["error"]["C_churn_rub"])
    c_ans = float(params["compute"]["C_answer_rub"])
    c_esc = float(params["compute"]["C_escalate_rub"])
    c_reg_map = {str(k): float(v) for k, v in params["error"]["C_reg_by_risk"].items()}
    net = float(c_err_net(c_err, c_reg_map.get(risk, c_reg_map["unknown"]), c_churn))
    e_ans = float(expected_profit_answer(p_hat, s=s, r=r, c_err_net_val=net, c_answer=c_ans))
    e_esc = float(expected_profit_escalate(c_human_t=c_human, c_escalate=c_esc))
    return pd.DataFrame(
        {
            "p_hat": [p_hat],
            "c_err_net": [net],
            "e_answer": [e_ans],
            "e_escalate": [e_esc],
            "risk": [risk],
        }
    )
