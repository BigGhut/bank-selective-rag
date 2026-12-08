"""LLM baseline без весов: конфиг, промпт, generate_llm, агент (stub generate_text)."""

from __future__ import annotations

from src.rag.agent import RagAgent
from src.rag.generate import generate_llm
from src.rag.llm import build_prompt, llm_config_from_params
from src.rag.types import Chunk, RetrieveHit, RetrieveResult


class StubLlm:
    """Стаб вместо весов: generate_text(prompt) -> str."""

    def __init__(self, text: str):
        self.text = text
        self.calls: list[str] = []

    def generate_text(self, prompt: str, max_new_tokens=None) -> str:
        self.calls.append(prompt)
        return self.text


def _retrieved(query="как узнать баланс"):
    c1 = Chunk(id="A-balance", risk="A", title="Баланс", text="Баланс в приложении.")
    c2 = Chunk(id="A-card", risk="A", title="Карта", text="Карта активна.")
    hits = [RetrieveHit(chunk=c, bm25=1.0, dense=1.0, fused=1.0) for c in (c1, c2)]
    return RetrieveResult(query=query, hits=hits, p_hat=0.9)


def test_llm_config_from_yaml(params):
    cfg = llm_config_from_params(params)
    assert cfg.model_name == "ai-sage/GigaChat3-10B-A1.8B"
    assert cfg.quantization == "native-fp8"
    assert cfg.vram_budget_gb == 12.0
    assert params["rag"]["generator"]["max_new_tokens"] == 256


def test_build_prompt_no_hallucination():
    blocks = ["[A-balance] Баланс\nБаланс в приложении."]
    p_d = build_prompt("баланс?", blocks, risk="D")
    assert "НЕ ЗНАЮ" in p_d
    assert "[A-balance]" in p_d
    p_u = build_prompt("баланс?", blocks, risk="unknown")
    assert "НЕ ЗНАЮ" in p_u
    p_a = build_prompt("баланс?", blocks, risk="A")
    assert "не выдумывай" in p_a


def test_generate_llm_uses_citations_and_fallback():
    ret = _retrieved()
    gen = generate_llm(ret, StubLlm("Ответ по контексту"), risk="A")
    assert gen.text == "Ответ по контексту"
    assert gen.citations == ["A-balance", "A-card"]
    empty = RetrieveResult(query="x", hits=[], p_hat=0.0)
    gen_empty = generate_llm(empty, StubLlm("что-то"), risk="A")
    assert gen_empty.text == "" and gen_empty.citations == []
    gen_fb = generate_llm(ret, StubLlm("   "), risk="A")
    assert gen_fb.citations == ["A-balance", "A-card"]
    assert "[A-balance]" in gen_fb.text


def test_agent_answer_extractiveness_default(params):
    agent = RagAgent.from_files(embedder="hashing", params=params)
    assert agent.llm is None
    ret, gen = agent.answer("как узнать остаток по карте", use_llm=True)
    assert gen.citations and gen.citations[0] in gen.text
    d = agent.decide("как узнать остаток по карте", risk="A", use_llm=True)
    assert d.action == "answer" and d.generate.citations


def test_int8_refuses_fp8_checkpoint(monkeypatch):
    """int8/bnb поверх native-FP8 чекпойнта дал бы мусор — генератор обязан отказать."""
    import pytest

    from src.rag import llm as llm_mod

    monkeypatch.setattr(llm_mod, "repo_quant_method", lambda name: "fp8")
    gen = llm_mod.LlmGenerator(llm_mod.LlmConfig(quantization="int8"))
    with pytest.raises(RuntimeError, match="FP8"):
        gen.load()
    # bf16-чекпойнт (quant_method=None) отказа не вызывает — доходим до импорта bnb,
    # поэтому проверяем только ветку fp8 выше, без реальной загрузки весов.
