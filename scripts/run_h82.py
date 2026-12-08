from __future__ import annotations

import hashlib
import json
import os
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ["HF_HOME"] = str(ROOT / ".hf")

import yaml  # noqa: E402
from src.metrics import _json_safe  # noqa: E402
from src.rag.h82 import evaluate_h82  # noqa: E402

OUT_JSON = ROOT / "reports" / "h82_rerank.json"
OUT_CSV = ROOT / "reports" / "h82_per_query.csv"
OUT_META = ROOT / "reports" / "h82_run_meta.json"
STATUS = ROOT / "reports" / "h82_rerank.status"


def _meta(params: dict) -> dict:
    import platform
    import torch
    import transformers

    paths = [
        "src/rag/agent.py",
        "src/rag/h82.py",
        "src/rag/index.py",
        "src/rag/p_hat.py",
        "src/rag/rerank.py",
        "config/params.yaml",
        "reports/h79_per_query.csv",
        "reports/h79_weights.json",
        "reports/h82_weights.json",
    ]
    return {
        "protocol": "H8.2",
        "seed": int(params["seed"]),
        "n_boot": int(params["policy"]["n_boot"]),
        "python": sys.version,
        "platform": platform.platform(),
        "packages": {"torch": torch.__version__, "transformers": transformers.__version__},
        "baseline_pytest_before_edits": "184 passed, 2 warnings in 44.09s",
        "sha256": {path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest() for path in paths},
    }


def main() -> None:
    STATUS.write_text("RUNNING\n", encoding="utf-8")
    params = yaml.safe_load((ROOT / "config" / "params.yaml").read_text(encoding="utf-8"))
    print("h82: torch fp32 CPU", params["rag"]["rerank"]["model_name"], flush=True)
    df, summary = evaluate_h82(params)
    if summary["onnx_required"]:
        torch_json = ROOT / "reports" / "h82_torch_fp32.json"
        torch_csv = ROOT / "reports" / "h82_torch_fp32_per_query.csv"
        torch_json.write_text(json.dumps(_json_safe(summary), ensure_ascii=False, indent=2), encoding="utf-8")
        df.to_csv(torch_csv, index=False)
        STATUS.write_text(f"ONNX_REQUIRED p95={summary['latency_gold_ms']['p95']:.3f} ms\n", encoding="utf-8")
        print(STATUS.read_text(encoding="utf-8").strip(), flush=True)
        return
    OUT_JSON.write_text(json.dumps(_json_safe(summary), ensure_ascii=False, indent=2), encoding="utf-8")
    df.to_csv(OUT_CSV, index=False)
    OUT_META.write_text(json.dumps(_json_safe(_meta(params)), ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"h82: failed={summary['failed']} hard_reject={summary['hard_reject']} "
        f"stage1_necessary_ok={summary['stage1_necessary_ok']} accept={summary['accept']}",
        flush=True,
    )
    STATUS.write_text("OK\n", encoding="utf-8")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        STATUS.write_text("FAIL\n" + traceback.format_exc(), encoding="utf-8")
        raise
