"""Скачать веса LLM-генератора в локальный HF-кэш (по умолчанию `.hf/` в проекте).

Зачем отдельный скрипт: пара квантований у GigaChat3 — native-FP8 (cc>=8.9) и bf16
(cc<8.9, тяжёлый). Качать 12–21 ГБ «молча» из smoke-скрипта неудобно, а на диске C:
места может не быть — HF_HOME задаём явно.

Примеры:
  python scripts/download_llm.py                       # bf16-релиз в .hf/
  python scripts/download_llm.py --model ai-sage/GigaChat3-10B-A1.8B
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.console import ensure_utf8_stdout  # noqa: E402

ensure_utf8_stdout()

DEFAULT_MODEL = "ai-sage/GigaChat3-10B-A1.8B-bf16"
PATTERNS = ["*.json", "*.safetensors", "*.jinja", "*.txt", "*.model"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Скачать веса LLM в локальный HF-кэш")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--hf-home", default=str(ROOT / ".hf"), help="HF_HOME (кэш на большом диске)")
    args = ap.parse_args(argv)

    os.environ["HF_HOME"] = str(Path(args.hf_home))
    from huggingface_hub import snapshot_download

    print(f"model={args.model}")
    print(f"HF_HOME={os.environ['HF_HOME']}")
    path = snapshot_download(args.model, allow_patterns=PATTERNS)
    print(f"downloaded: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
