from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["HF_HOME"] = str(ROOT / ".hf")

import yaml  # noqa: E402
from src.rag.h82_stage2 import DEFAULT_ATTESTATION, DEFAULT_BLIND, FROZEN, run_stage2  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="H8.2 blind stage 2 on a frozen human-authored set")
    parser.add_argument("--blind", type=Path, default=DEFAULT_BLIND)
    parser.add_argument("--attestation", type=Path, default=DEFAULT_ATTESTATION)
    parser.add_argument("--frozen-dir", type=Path, default=FROZEN)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists; stage 2 never overwrites")
    params = yaml.safe_load((ROOT / "config/params.yaml").read_text(encoding="utf-8"))
    status = args.output / "status.txt"
    try:
        summary = run_stage2(
            blind_path=args.blind.resolve(), attestation_path=args.attestation.resolve(),
            output=args.output.resolve(), params=params, frozen_dir=args.frozen_dir.resolve(), root=ROOT,
        )
        status.write_text("OK\n", encoding="utf-8")
        print(json.dumps({
            "output": str(args.output.resolve()), "stage2_ok": summary["stage2_ok"],
            "accept": summary["accept"], "failed": summary["failed"], "hard_reject": summary["hard_reject"],
        }, ensure_ascii=True))
    except Exception:
        args.output.mkdir(parents=True, exist_ok=True)
        status.write_text("FAIL\n" + traceback.format_exc(), encoding="utf-8")
        raise


if __name__ == "__main__":
    main()
