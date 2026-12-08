"""Этап 1 H8.1. Пишет reports/h81_*, сырой дефолт и прошлые отчёты не трогает."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402
from src.metrics import _json_safe  # noqa: E402
from src.rag.h81 import evaluate_h81  # noqa: E402

OUT_JSON = ROOT / "reports" / "h81_lemma.json"
OUT_CSV = ROOT / "reports" / "h81_per_query.csv"


def main() -> None:
    params = yaml.safe_load((ROOT / "config" / "params.yaml").read_text(encoding="utf-8"))
    df, summary = evaluate_h81(params)
    OUT_JSON.write_text(json.dumps(_json_safe(summary), ensure_ascii=False, indent=2), encoding="utf-8")
    df.to_csv(OUT_CSV, index=False)
    print(
        f"h81: failed={summary['failed']} hard_reject={summary['hard_reject']} accept={summary['accept']}",
        flush=True,
    )


if __name__ == "__main__":
    main()