"""Baseline LLM-генератор: ai-sage/GigaChat3-10B-A1.8B, native FP8, бюджет VRAM 12 ГБ.

MoE 10B total / 1.8B активных. Веса модели УЖЕ в FP8 (FineGrainedFP8Config
в config.json) — bitsandbytes/int8 НЕЛЬЗЯ (конфликт quantization_config).
Загрузка ленивая (только по явному запросу), чтобы `pytest` / extractive
smoke не тянули веса и CUDA.
Конфиг — только из `config/params.yaml:rag.generator`, код ничего не хардкодит.
Честное ограничение: native FP8 требует compute capability >= 8.9
(RTX 4090/H100). На RTX 3060 (cc 8.6) transformers де-квантует в bf16 —
это ~20 ГБ весов, в 12 ГБ VRAM НЕ влезет (нужен CPU offload, медленно).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping


def _hf_hub_dir() -> Path:
    import os

    root = os.environ.get("HF_HOME")
    return Path(root) / "hub" if root else Path.home() / ".cache" / "huggingface" / "hub"


def _cached_config_paths(model_name: str) -> list[Path]:
    base = _hf_hub_dir() / f"models--{model_name.replace('/', '--')}" / "snapshots"
    if not base.is_dir():
        return []
    return sorted(base.rglob("config.json"))


def repo_quant_method(model_name: str) -> str | None:
    """quant_method из config.json чекпойнта ('fp8' для GigaChat3-10B-A1.8B)."""
    import json

    for cfg_path in _cached_config_paths(model_name):
        try:
            raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        qc = raw.get("quantization_config") or {}
        method = qc.get("quant_method")
        if method:
            return str(method)
    return None


def _patch_cached_config_float(model_name: str, field: str) -> None:
    """Починить int→float в кэшированном config.json (совместимость transformers>=5).

    Правит только локальный HF-кэш, веса не трогает. После патча from_pretrained
    читает уже корректный тип.
    """
    import json

    paths = _cached_config_paths(model_name)
    if not paths:
        raise FileNotFoundError(f"HF cache not found for {model_name}")
    fixed = 0
    for cfg_path in paths:
        try:
            raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(raw.get(field), int) and not isinstance(raw.get(field), bool):
            raw[field] = float(raw[field])
            cfg_path.write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")
            fixed += 1
    if not fixed:
        raise RuntimeError(f"no int field {field!r} found in cached config for {model_name}")


@dataclass(frozen=True)
class LlmConfig:
    model_name: str = "ai-sage/GigaChat3-10B-A1.8B"
    quantization: str = "native-fp8"  # веса уже FP8; int8/bnb несовместим (FineGrainedFP8Config)
    torch_dtype: str = "bfloat16"
    trust_remote_code: bool = True
    max_context_len: int = 8192
    vram_budget_gb: float = 12.0
    max_new_tokens: int = 256
    cpu_offload: bool = True  # на cc<8.9 (RTX 3060) де-квант в bf16 ~20ГБ: offload на RAM/диск


def llm_config_from_params(params: Mapping[str, Any] | None) -> LlmConfig:
    """Собрать конфиг генератора из yaml (секция rag.generator)."""
    gen: Mapping[str, Any] = {}
    if params is not None:
        gen = dict(params.get("rag", {}).get("generator", {}) or {})
    return LlmConfig(
        model_name=str(gen.get("model_name", LlmConfig.model_name)),
        quantization=str(gen.get("quantization", LlmConfig.quantization)),
        torch_dtype=str(gen.get("torch_dtype", LlmConfig.torch_dtype)),
        trust_remote_code=bool(gen.get("trust_remote_code", True)),
        max_context_len=int(gen.get("max_context_len", 8192)),
        vram_budget_gb=float(gen.get("vram_budget_gb", 12.0)),
        max_new_tokens=int(gen.get("max_new_tokens", 256)),
        cpu_offload=bool(gen.get("cpu_offload", True)),
    )


def build_prompt(query: str, context_blocks: list[str], risk: str = "unknown") -> str:
    """Промпт с явным запретом галлюцинаций (architecture.txt: знания вне весов).

    D/unknown заставляют модель отказывать при недостаточности контекста —
    это якорь селективности на уровне генератора, политика 2 решает поверх.
    """
    ctx = "\n\n".join(context_blocks)
    strict = (
        " Если ответа нет в КОНТЕКСТЕ — напиши ровно: НЕ ЗНАЮ."
        if risk in {"D", "unknown"}
        else " Если ответа нет в КОНТЕКСТЕ — так и скажи и не выдумывай."
    )
    return (
        "Ты — ассистент первой линии банка. Отвечай КРАТКО и только по КОНТЕКСТУ."
        " В конце укажи использованные источники одной строкой в виде [chunk_id] —"
        " не придумывай идентификаторы и не пиши их списком."
        + strict
        + f"\n\nКОНТЕКСТ:\n{ctx}\n\nВОПРОС: {query}\nОТВЕТ:"
    )


class LlmGenerator:
    """Ленивая обёртка над HF causal-LM. Тяжёлые импорты — внутри методов."""

    def __init__(self, cfg: LlmConfig | None = None) -> None:
        self.cfg = cfg or LlmConfig()
        self._model = None
        self._tok = None

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16}.get(
            self.cfg.torch_dtype, torch.bfloat16
        )
        # transformers>=5: torch_dtype deprecated -> dtype.
        load_kwargs: dict[str, Any] = {
            "trust_remote_code": self.cfg.trust_remote_code,
            "dtype": dtype,
            "device_map": "auto",
        }
        quant = (self.cfg.quantization or "").lower()
        if quant in {"int8", "8bit"}:
            # int8 (bitsandbytes) поверх bf16-чекпойнта. НЕЛЬЗЯ применять к FP8-релизу:
            # его тензоры уже упакованы (нужны *_scale_inv), bnb-квантайзер даст мусор.
            method = repo_quant_method(self.cfg.model_name)
            if method == "fp8":
                raise RuntimeError(
                    f"{self.cfg.model_name} — native FP8 чекпойнт (quant_method=fp8); "
                    "int8/bitsandbytes к нему неприменим. Используйте bf16-релиз: "
                    "--model <repo>-bf16 --quantization int8"
                )
            from transformers import BitsAndBytesConfig

            bnb_cfg = BitsAndBytesConfig(load_in_8bit=True)
            # int8-веса могут лежать на CPU/disk (offload) — это легально для bnb:
            # модуль остаётся 8-битным, а matmul выполнится при переносе на GPU.
            # Флаг ниже разрешает "cpu"/"disk" в device_map (иначе transformers>=4.38
            # падает с "Some modules are dispatched on the CPU or the disk").
            bnb_cfg.llm_int8_enable_fp32_cpu_offload = True
            load_kwargs["quantization_config"] = bnb_cfg
        if self.cfg.cpu_offload:
            import os

            offload_dir = Path(os.environ.get("HF_HOME", ".hf")) / "offload"
            offload_dir.mkdir(parents=True, exist_ok=True)
            load_kwargs["offload_state_dict"] = True
            load_kwargs["offload_folder"] = str(offload_dir)
            if quant in {"int8", "8bit"}:
                # Ограничиваем VRAM на GPU 0: остальное уйдёт в offload (CPU/disk).
                load_kwargs["max_memory"] = {
                    0: f"{max(1, int(self.cfg.vram_budget_gb) - 2)}GiB",
                    "cpu": "24GiB",
                }
        self._tok = AutoTokenizer.from_pretrained(
            self.cfg.model_name, trust_remote_code=self.cfg.trust_remote_code
        )
        if getattr(self._tok, "pad_token", None) is None and self._tok.eos_token is not None:
            # GigaChat3-токенизатор без pad_token: без этого generate даёт warning/ошибку.
            self._tok.pad_token = self._tok.eos_token
        try:
            self._model = AutoModelForCausalLM.from_pretrained(self.cfg.model_name, **load_kwargs)
        except TypeError as exc:
            # Старый transformers (<4.40): аргумента dtype нет — fallback на torch_dtype.
            if "dtype" not in str(exc):
                raise
            load_kwargs.pop("dtype", None)
            load_kwargs["torch_dtype"] = dtype
            self._model = AutoModelForCausalLM.from_pretrained(self.cfg.model_name, **load_kwargs)
        except Exception as exc:
            # Совместимость: transformers>=5 строго валидирует типы полей конфига
            # (напр. routed_scaling_factor: 1 int вместо 1.0 float в config.json
            # GigaChat3). Правим кэш-копию config.json и повторяем загрузку.
            if "routed_scaling_factor" not in str(exc) or self.cfg.model_name.endswith("-fp8"):
                raise
            self._patch_cached_config_float(self.cfg.model_name, "routed_scaling_factor")
            self._model = AutoModelForCausalLM.from_pretrained(self.cfg.model_name, **load_kwargs)
        if hasattr(self._model, "eval"):
            self._model.eval()

    def generate_text(self, prompt: str, max_new_tokens: int | None = None) -> str:
        if not self.loaded:
            self.load()
        import torch

        assert self._model is not None and self._tok is not None
        inputs = self._tok(prompt, return_tensors="pt", truncation=True,
                           max_length=self.cfg.max_context_len)
        # Некоторые модели (Qwen3-based) не принимают token_type_ids в generate.
        inputs.pop("token_type_ids", None)
        try:
            import torch as _t

            dev = next(self._model.parameters()).device
            inputs = {k: (v.to(dev) if isinstance(v, _t.Tensor) else v)
                      for k, v in inputs.items()}
        except Exception:
            pass
        n_new = int(max_new_tokens or self.cfg.max_new_tokens)
        with torch.no_grad():
            out = self._model.generate(**inputs, max_new_tokens=n_new, do_sample=False)
        text = self._tok.decode(out[0], skip_special_tokens=True)
        # Отрезаем эхо промпта: возвращаем только продолжение.
        if text.startswith(prompt):
            text = text[len(prompt):]
        text = text.strip()
        # Greedy-вырождение: LLM уходит в цикл повторов мусора (например,
        # "[chunk_id] => 2 => 3 => 4 ..." или "1,2,3,4,5,6,..."). Честный признак
        # того, что модель "не знает" — возвращаем пустую строку, вызывающий код
        # делает fallback на extractive.
        import re

        tail = text[-160:]
        repeats = re.findall(r"\[chunk_id\]|=>|\b\d{1,3}\b", tail)
        if len(repeats) >= 12 and len(set(repeats)) <= 4:
            return ""
        return text