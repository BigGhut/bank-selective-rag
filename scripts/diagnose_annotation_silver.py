from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.rag.annotation_silver import run_diagnostics


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate LLM silver annotations and report development diagnostics only")
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=ROOT / "data/annotation/pilot_v1")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists; choose a new directory")
    summary = run_diagnostics(args.annotations.resolve(), args.source.resolve(), ROOT, args.output.resolve())
    print(json.dumps({"output": str(args.output.resolve()), "origin": summary["annotation_origin"],
                      "counts": summary["counts"], "independent_test": False}, ensure_ascii=True))


if __name__ == "__main__":
    main()
