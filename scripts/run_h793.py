"""Прогон H7.9.3. Пишет reports/h793_*, не трогает h78/h79.

Модель качается в .hf/ (HF_HOME ставит src.rag). Дольше минуты — запускать в фоне.
"""

from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import src.rag  # noqa: E402,F401  — HF_HOME → .hf/
import yaml  # noqa: E402
from src.metrics import _json_safe  # noqa: E402
from src.rag.nli import evaluate_h793  # noqa: E402

OUT_JSON = ROOT / "reports" / "h793_nli.json"
OUT_CSV = ROOT / "reports" / "h793_per_query.csv"
STATUS = ROOT / "reports" / "h793_nli.status"


def main() -> None:
    STATUS.write_text("RUNNING\n", encoding="utf-8")
    params = yaml.safe_load((ROOT / "config" / "params.yaml").read_text(encoding="utf-8"))
    print("h793: retrieve + nli", params["rag"]["nli"]["model_name"], flush=True)
    df, summary = evaluate_h793(params)
    summary["model_name"] = params["rag"]["nli"]["model_name"]
    summary["max_length"] = int(params["rag"]["nli"]["max_length"])
    summary["num_threads"] = int(params["rag"]["nli"]["num_threads"])
    summary["batch_size"] = int(params["rag"]["nli"]["batch_size"])
    summary["n_rows"] = int(len(df))
    OUT_JSON.write_text(json.dumps(_json_safe(summary), ensure_ascii=False, indent=2), encoding="utf-8")
    df.to_csv(OUT_CSV, index=False)
    verdict = "accept" if summary["h793"]["accept"] else "reject"
    print(f"h793: wrote {OUT_JSON.name} verdict={verdict} failed={summary['h793']['failed']}", flush=True)
    STATUS.write_text(f"OK {verdict}\n", encoding="utf-8")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        STATUS.write_text("FAIL\n" + traceback.format_exc(), encoding="utf-8")
        raise
