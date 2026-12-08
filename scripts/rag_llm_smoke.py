"""LLM smoke: extractive baseline (--no-llm, веса не грузит) или GigaChat3 native FP8 (--llm).

--no-llm (дефолт): retrieve → extractive + политика 2, веса НЕ грузятся.
--llm: ленивая загрузка ai-sage/GigaChat3-10B-A1.8B (веса уже FP8, без
переквантования), fallback на extractive при пустом retrieve/декоде;
OOM/отсутствие весов → exit 2.
Честно: на RTX 3060 (cc 8.6) native FP8 де-квантуется в bf16 (~20 ГБ) —
влезет только с cpu_offload (медленно), для скорости нужен cc>=8.9.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.console import ensure_utf8_stdout  # noqa: E402
from src.rag.agent import RagAgent  # noqa: E402
from src.rag.kb import load_eval  # noqa: E402
from src.rag.llm import LlmGenerator, llm_config_from_params  # noqa: E402

ensure_utf8_stdout()


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="RAG LLM smoke (GigaChat3 baseline)")
    ap.add_argument("--no-llm", action="store_true", help="extractive baseline, веса не грузить")
    ap.add_argument("--llm", action="store_true", help="загрузить веса ai-sage/GigaChat3-10B-A1.8B")
    ap.add_argument("--max-new-tokens", type=int, default=None)
    ap.add_argument("--limit", type=int, default=5)
    ap.add_argument("--model", default=None, help="override rag.generator.model_name (напр. -bf16 релиз)")
    ap.add_argument("--quantization", default=None, help="override rag.generator.quantization: native-fp8 | int8")
    ap.add_argument("--torch-dtype", default=None, help="override rag.generator.torch_dtype: bfloat16 | float16")
    ap.add_argument("--no-offload", action="store_true", help="выключить cpu_offload (только если веса влезают в VRAM)")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    use_llm = bool(args.llm) and not bool(args.no_llm)
    agent = RagAgent.from_files(embedder="hashing")
    ev = load_eval()[: max(0, int(args.limit or 0))]
    llm = None
    if use_llm:
        try:
            import yaml
            from dataclasses import replace

            with (ROOT / "config" / "params.yaml").open(encoding="utf-8") as f:
                params_yaml = yaml.safe_load(f)
            cfg = llm_config_from_params(params_yaml)
            overrides: dict = {}
            if args.model:
                overrides["model_name"] = str(args.model)
            if args.quantization:
                overrides["quantization"] = str(args.quantization)
            if args.torch_dtype:
                overrides["torch_dtype"] = str(args.torch_dtype)
            if args.max_new_tokens is not None:
                overrides["max_new_tokens"] = int(args.max_new_tokens)
            if args.no_offload:
                overrides["cpu_offload"] = False
            if overrides:
                cfg = replace(cfg, **overrides)
            print(f"loading LLM: model={cfg.model_name} quant={cfg.quantization} "
                  f"dtype={cfg.torch_dtype} offload={cfg.cpu_offload}")
            llm = LlmGenerator(cfg)
            llm.load()
            agent.llm = llm
        except Exception as e:
            print(f"LLM unavailable (weights/OOM/CUDA): {e}")
            print("Hint: pip install -e .[llm]; нужна VRAM ~12GB и доступ к ai-sage/GigaChat3-10B-A1.8B.")
            return 2
    else:
        print("mode=extractive-baseline (веса LLM не загружаются)")
    hit = 0
    for q in ev:
        if use_llm:
            ret, gen = agent.answer(q["query"], k=5, use_llm=True)
        else:
            ret, gen = agent.answer(q["query"], k=5, use_llm=False)
        d = agent.decide(q["query"], use_llm=use_llm and agent.llm is not None)
        ids = [h.chunk.id for h in ret.hits]
        ok = bool(set(q["gold_ids"]) & set(ids))
        hit += int(ok)
        mark = "OK" if ok else "MISS"
        print(f"  {mark} p_hat={ret.p_hat:.3f} action={d.action} cite={gen.citations[:2]}")
        print(f"      q={q['query'][:80]}")
        print(f"      a={gen.text[:200]}")
    rate = (hit / len(ev)) if ev else 0.0
    print(f"hit@5={rate:.2f} ({hit}/{len(ev)})")
    print("rag_llm smoke: DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
