from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.rag.annotation_pilot import DEFAULT_OUTPUT, build_bundle, write_bundle


def main() -> None:
    parser = argparse.ArgumentParser(description="Export an unlabelled development annotation pilot")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists; use a new directory to preserve annotations")
    bundle = build_bundle()
    write_bundle(args.output, bundle)
    manifest = json.loads(bundle["coordinator/manifest.json"])
    print(json.dumps({"output": str(args.output.resolve()), "counts": manifest["counts"]}, ensure_ascii=True))


if __name__ == "__main__":
    main()
