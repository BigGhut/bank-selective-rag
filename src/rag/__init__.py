"""Naive RAG v0: внешняя KB, hybrid retrieve, extractive ответ, мост к политикам."""

import os as _os
from pathlib import Path as _Path

# Гарантируем HF_HOME → .hf/ в корне проекта, чтобы модели не скачивались на C:.
if "HF_HOME" not in _os.environ:
    _os.environ["HF_HOME"] = str(_Path(__file__).resolve().parent.parent.parent / ".hf")

from src.rag.agent import RagAgent
from src.rag.generate import generate_llm
from src.rag.llm import LlmConfig, LlmGenerator, build_prompt, llm_config_from_params
from src.rag.types import Chunk, GenerateResult, RetrieveHit, RetrieveResult

__all__ = ["RagAgent", "Chunk", "GenerateResult", "RetrieveHit", "RetrieveResult",
           "generate_llm", "LlmGenerator", "LlmConfig", "build_prompt",
           "llm_config_from_params"]
