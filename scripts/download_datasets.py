"""
Download and prepare datasets for Bank Selective RAG project.
Datasets:
1. PatronusAI/financebench - Financial domain Q&A with real company reports.
2. sberquad - Russian reading comprehension and extraction from Sber NLP.
3. squad_v2 - Stanford QA with unanswerable / adversarial questions for selective prediction.
"""

import os
import sys
from pathlib import Path
import pandas as pd
from datasets import load_dataset

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

sys.path.insert(0, str(BASE_DIR))

from src.console import ensure_utf8_stdout

ensure_utf8_stdout()

def download_financebench():
    print("\n[1/3] Downloading FinanceBench (PatronusAI/financebench)...")
    out_dir = DATA_DIR / "financebench"
    out_dir.mkdir(parents=True, exist_ok=True)
    
    ds = load_dataset("PatronusAI/financebench", split="train")
    df = ds.to_pandas()
    
    parquet_path = out_dir / "financebench_sample.parquet"
    jsonl_path = out_dir / "financebench_sample.jsonl"
    
    df.to_parquet(parquet_path, index=False)
    df.to_json(jsonl_path, orient="records", lines=True, force_ascii=False)
    print(f"  -> Saved {len(df)} rows to {parquet_path} and {jsonl_path}")
    return {"name": "FinanceBench", "rows": len(df), "path": str(out_dir)}

def download_sberquad():
    print("\n[2/3] Downloading SberQuAD (Russian QA)...")
    out_dir = DATA_DIR / "sberquad"
    out_dir.mkdir(parents=True, exist_ok=True)
    
    ds_train = load_dataset("kuznetsoffandrey/sberquad", split="train")
    ds_val = load_dataset("kuznetsoffandrey/sberquad", split="validation")
    
    df_train = ds_train.to_pandas()
    df_val = ds_val.to_pandas()
    
    df_train.to_parquet(out_dir / "train.parquet", index=False)
    df_val.to_parquet(out_dir / "validation.parquet", index=False)
    print(f"  -> Saved Train: {len(df_train)} rows, Val: {len(df_val)} rows to {out_dir}")
    return {"name": "SberQuAD", "train_rows": len(df_train), "val_rows": len(df_val), "path": str(out_dir)}

def download_squad_v2():
    print("\n[3/3] Downloading SQuAD v2.0 (Unanswerable / Abstention Benchmark)...")
    out_dir = DATA_DIR / "squad_v2"
    out_dir.mkdir(parents=True, exist_ok=True)
    
    ds_train = load_dataset("rajpurkar/squad_v2", split="train")
    ds_val = load_dataset("rajpurkar/squad_v2", split="validation")
    
    df_train = ds_train.to_pandas()
    df_val = ds_val.to_pandas()
    
    df_train.to_parquet(out_dir / "train.parquet", index=False)
    df_val.to_parquet(out_dir / "validation.parquet", index=False)
    
    # Calculate unanswerable stats
    unanswerable_val = df_val['answers'].apply(lambda x: len(x['text']) == 0).sum()
    print(f"  -> Saved Train: {len(df_train)} rows, Val: {len(df_val)} rows ({unanswerable_val} unanswerable in val) to {out_dir}")
    return {"name": "SQuAD v2.0", "train_rows": len(df_train), "val_rows": len(df_val), "unanswerable_val": int(unanswerable_val), "path": str(out_dir)}

def main():
    print(f"Base Directory: {BASE_DIR}")
    print(f"Data Directory: {DATA_DIR}")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    
    results = []
    results.append(download_financebench())
    results.append(download_sberquad())
    results.append(download_squad_v2())
    
    print("\n" + "="*50)
    print("All 3 datasets downloaded successfully!")
    for r in results:
        print(f"- {r['name']}: {r}")

if __name__ == "__main__":
    main()
