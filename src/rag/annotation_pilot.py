from __future__ import annotations

import csv
import hashlib
import io
import json
import platform
import random
import re
import unicodedata
from collections import Counter, defaultdict
from importlib.metadata import version
from pathlib import Path
from typing import Any

import yaml

from src.rag.agent import RagAgent
from src.rag.generate import generate_extractive
from src.rag.kb import load_chunks, load_eval, load_nearmiss, load_probes

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "data/annotation/pilot_source_v1.yaml"
RUBRIC = ROOT / "data/annotation/pilot_rubric_v1.yaml"
DEFAULT_OUTPUT = ROOT / "data/annotation/pilot_v1"
LEGACY_PATHS = (
    "data/kb/eval_questions.yaml", "data/kb/eval_probes.yaml",
    "data/kb/eval_nearmiss.yaml", "pairs_h795.csv",
)
CODE_PATHS = (
    "src/rag/__init__.py", "src/rag/annotation_pilot.py", "src/rag/agent.py",
    "src/rag/embed.py", "src/rag/index.py", "src/rag/kb.py", "src/rag/p_hat.py",
    "src/rag/gates.py", "src/rag/generate.py", "src/rag/llm.py", "src/rag/types.py",
    "src/economics.py", "src/policies.py", "scripts/prepare_annotation_pilot.py",
)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def normalized_query(query: str) -> str:
    text = unicodedata.normalize("NFKC", query).casefold().replace("ё", "е")
    tokens = re.findall(r"\w+", text)
    return " ".join(tokens) if tokens else text.strip()


def legacy_queries() -> set[str]:
    queries = [row["query"] for row in load_eval() + load_probes() + load_nearmiss()]
    with (ROOT / "pairs_h795.csv").open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            queries.extend([row["gold_query"], row["nearmiss_query"]])
    return {normalized_query(query) for query in queries}


def prepare_queries(source: dict, params: dict, legacy: set[str]) -> list[dict]:
    provenance = source["provenance"]
    if provenance["split"] != "pilot_dev" or provenance["independent_confirmation"] is not False:
        raise ValueError("Этот источник разрешён только для pilot_dev")
    rows = []
    seen = set()
    for family in source["families"]:
        if not family["group_id"] or not family["queries"]:
            raise ValueError("Пустая группа пилота")
        for query in family["queries"]:
            if not isinstance(query, str) or not query.strip():
                raise ValueError("Нужен непустой текст запроса")
            normalized = normalized_query(query)
            if normalized in seen or normalized in legacy:
                raise ValueError("Дубликат запроса в пилоте или legacy")
            seen.add(normalized)
            rows.append({
                "query_id": "Q-" + sha256(query.encode("utf-8")),
                "query": query,
                "group_id": family["group_id"],
                "design_slice": family["design_slice"],
                "split": "pilot_dev",
                "source": source["version"],
            })
    cfg = params["annotation_pilot"]
    counts = Counter(row["design_slice"] for row in rows)
    if len(rows) != cfg["query_count"] or dict(counts) != cfg["design_slice_counts"]:
        raise ValueError("Состав пилота не совпадает с config/params.yaml")
    random.Random(int(params["seed"])).shuffle(rows)
    return rows


def json_bytes(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def csv_bytes(rows: list[dict], fields: list[str]) -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields, delimiter=";", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8-sig")


def build_bundle() -> dict[str, bytes]:
    input_paths = ["config/params.yaml", "data/kb/bank_faq.yaml", *LEGACY_PATHS, *CODE_PATHS,
                   SOURCE.relative_to(ROOT).as_posix(), RUBRIC.relative_to(ROOT).as_posix()]
    inputs = {path: (ROOT / path).read_bytes() for path in input_paths}
    params = yaml.safe_load(inputs["config/params.yaml"])
    source = yaml.safe_load(inputs[SOURCE.relative_to(ROOT).as_posix()])
    rubric = yaml.safe_load(inputs[RUBRIC.relative_to(ROOT).as_posix()])
    rows = prepare_queries(source, params, legacy_queries())
    rag = params["rag"]
    if (rag["embedder"] != "hashing" or rag["lemmatize"] or rag["rerank"]["enabled"]
            or rag["p_hat"]["version"] != "v1"):
        raise ValueError("Пилот v1 требует hashing/raw/v1 без reranker; создайте новую версию")

    chunks = load_chunks()
    aliases = {chunk.id: f"K{index}" for index, chunk in enumerate(sorted(chunks, key=lambda c: c.id), start=1)}
    common = {name: "" for name in rubric["common_fields"]}
    blanks = {layer: {**dict.fromkeys(spec["fields"], ""), **common}
              for layer, spec in rubric["layers"].items()}
    agent = RagAgent.from_files(params=params)
    query_sheet, pair_sheet, answer_sheet, traces = [], [], [], []
    for row in rows:
        query_id, query = row["query_id"], row["query"]
        retrieved = agent.retrieve(query)
        generated = generate_extractive(retrieved)
        decision = agent.decide(query)
        query_sheet.append({"query_id": query_id, "query": query, **blanks["A"]})
        display_answer = generated.text
        for chunk in generated.chunks:
            display_answer = display_answer.replace(f"[{chunk.id}]", f"[{aliases[chunk.id]}]")
        answer_id = "ANS-" + sha256(json_bytes({"query_id": query_id, "text": generated.text}))
        answer_sheet.append({
            "answer_id": answer_id, "query_id": query_id, "query": query,
            "candidate_answer": display_answer,
            "citation_chunk_ids": "|".join(aliases[c] for c in generated.citations) or "[]",
            **blanks["C"],
        })
        hits = []
        for rank, hit in enumerate(retrieved.hits, start=1):
            pair_id = "PAIR-" + sha256(json_bytes([query_id, hit.chunk.id]))
            pair_sheet.append({
                "pair_id": pair_id, "query_id": query_id, "query": query,
                "chunk_id": aliases[hit.chunk.id], "chunk_title": hit.chunk.title,
                "chunk_text": hit.chunk.text, **blanks["B"],
            })
            hits.append({"pair_id": pair_id, "chunk_id": hit.chunk.id, "rank": rank,
                         "bm25": hit.bm25, "dense": hit.dense, "fused": hit.fused})
        traces.append({
            **row, "p_hat": retrieved.p_hat, "features": retrieved.features,
            "risk_pred": decision.risk, "action_pred": decision.action, "reason_pred": decision.reason,
            "hits": hits, "answer_id": answer_id, "candidate_answer_raw": generated.text,
            "candidate_answer_display_sha256": sha256(display_answer.encode("utf-8")),
            "citations_raw": generated.citations,
        })
    rng = random.Random(int(params["seed"]))
    rng.shuffle(pair_sheet)
    rng.shuffle(answer_sheet)
    reference = [{"chunk_id": aliases[c.id], "title": c.title, "text": c.text} for c in chunks]
    rng.shuffle(reference)
    files = {
        "annotator/01_query_labels.csv": csv_bytes(query_sheet, list(query_sheet[0])),
        "annotator/02_chunk_labels.csv": csv_bytes(pair_sheet, list(pair_sheet[0])),
        "annotator/03_answer_labels.csv": csv_bytes(answer_sheet, list(answer_sheet[0])),
        "annotator/kb_reference.csv": csv_bytes(reference, list(reference[0])),
        "annotator/instructions.yaml": inputs[RUBRIC.relative_to(ROOT).as_posix()],
        "coordinator/queries.jsonl": b"".join((json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8") for row in rows),
        "coordinator/traces.json": json_bytes(traces),
        "coordinator/chunk_id_map.json": json_bytes({alias: original for original, alias in aliases.items()}),
        "coordinator/source.yaml": inputs[SOURCE.relative_to(ROOT).as_posix()],
        "coordinator/params.yaml": inputs["config/params.yaml"],
        "coordinator/kb.yaml": inputs["data/kb/bank_faq.yaml"],
    }
    groups: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        groups[row["group_id"]].append(row["query_id"])
    files["coordinator/heldout_exclusions.json"] = json_bytes({
        "forbidden_splits": source["provenance"]["forbidden_future_splits"],
        "groups": dict(groups),
        "query_normalized_sha256": [sha256(normalized_query(row["query"]).encode("utf-8")) for row in rows],
        "semantic_review_required": True,
        "warning": "Запрет включает родственные парафразы. Реестр не заменяет ручную проверку будущих семейств и сам не управляет сторонними split-скриптами.",
    })
    input_hashes = {path: sha256(content) for path, content in inputs.items()}
    manifest = {
        "bundle_version": "annotation_pilot_v1", "rubric_version": rubric["version"],
        "provenance": source["provenance"], "seed": params["seed"],
        "counts": {"queries": len(rows), "groups": len(groups), "query_chunk_pairs": len(pair_sheet),
                   "answers": len(answer_sheet), "kb_chunks": len(chunks),
                   "design_slices": dict(Counter(row["design_slice"] for row in rows))},
        "gold_labels_filled": False, "independent_test": False, "h82_stage2": False,
        "legacy_check": {"normalization": "NFKC, casefold, ё→е, word tokens; punctuation-only preserved",
                         "exact_normalized_overlap": 0, "semantic_independence_claimed": False},
        "pipeline": {
            "retrieval": {key: rag[key] for key in ("embedder", "lemmatize", "top_n", "top_k", "bm25_weight", "dense_weight", "p_hat", "rerank")},
            "generator": {"mode": "extractive", "model": None, "model_revision": None,
                          "quantization": None, "dtype": None, "offload": None, "prompt": None,
                          "decoding": None, "llm_loaded": False},
            "candidate_before_policy_and_gates": True,
            "display_transform": "Только [исходный ID] → [K-ID] в ссылках; raw ответ сохранён в traces.json",
            "pair_pool": "Только извлечённые top-k; не полный пул для оценки recall или обучения B",
            "python": platform.python_version(),
            "packages": {name: version(name) for name in ("numpy", "pandas", "PyYAML", "rank-bm25")},
            "input_sha256": input_hashes,
        },
        "artifact_sha256": {name: sha256(content) for name, content in files.items()},
        "preservation": "Экспорт не перезаписывается. Размечайте копию annotator; изменения pipeline требуют нового каталога и повторной оценки C.",
    }
    if any(sha256((ROOT / path).read_bytes()) != digest for path, digest in input_hashes.items()):
        raise RuntimeError("Входы изменились во время сборки пилота")
    files["coordinator/manifest.json"] = json_bytes(manifest)
    return files


def write_bundle(output: Path, files: dict[str, bytes]) -> None:
    output.mkdir(parents=True, exist_ok=False)
    for relative, content in sorted(files.items()):
        path = output / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as handle:
            handle.write(content)
