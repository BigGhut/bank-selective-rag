"""Прогон H7.9.5. Не меняет pairs_h795.csv и не пишет h793/h794."""

from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import src.rag  # noqa: E402,F401
import yaml  # noqa: E402
from src.metrics import _json_safe  # noqa: E402
from src.rag.h795 import evaluate_h795  # noqa: E402

OUT_JSON = ROOT / "reports" / "h795_decision.json"
OUT_CSV = ROOT / "reports" / "h795_per_query.csv"
STATUS = ROOT / "reports" / "h795_decision.status"


def main() -> None:
    STATUS.write_text("RUNNING\n", encoding="utf-8")
    params = yaml.safe_load((ROOT / "config" / "params.yaml").read_text(encoding="utf-8"))
    print("h795: fit delta, then nli on 20 new queries", flush=True)
    df, summary = evaluate_h795(params)
    OUT_JSON.write_text(json.dumps(_json_safe(summary), ensure_ascii=False, indent=2), encoding="utf-8")
    df.to_csv(OUT_CSV, index=False)
    failed = summary["stage2"]["failed"]
    print(
        f"h795: delta={summary['delta']:.6f} accept={summary['accept']} failed={failed} "
        f"hard_reject={summary['stage2']['hard_reject']}",
        flush=True,
    )
    STATUS.write_text(("OK accept\n" if summary["accept"] else "OK reject\n"), encoding="utf-8")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        STATUS.write_text("FAIL\n" + traceback.format_exc(), encoding="utf-8")
        raise
