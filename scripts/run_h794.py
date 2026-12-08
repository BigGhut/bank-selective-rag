"""Этап 1 H7.9.4. Читает reports/h793_per_query.csv, NLI не грузит, h793 не пишет."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402
from src.metrics import _json_safe  # noqa: E402
from src.rag.h794 import evaluate_stage1  # noqa: E402

OUT_JSON = ROOT / "reports" / "h794_fuse.json"
OUT_CSV = ROOT / "reports" / "h794_per_query.csv"


def main() -> None:
    params = yaml.safe_load((ROOT / "config" / "params.yaml").read_text(encoding="utf-8"))
    df, summary = evaluate_stage1(params)
    OUT_JSON.write_text(json.dumps(_json_safe(summary), ensure_ascii=False, indent=2), encoding="utf-8")
    df.to_csv(OUT_CSV, index=False)
    failed = summary["stage1"]["failed"]
    print(f"h794: stage1 failed={failed} hard_reject={summary['hard_reject']} accept={summary['accept']}", flush=True)


if __name__ == "__main__":
    main()
