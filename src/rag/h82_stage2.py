from __future__ import annotations

import codecs
import copy
import csv
import hashlib
import io
import json
import shutil
import time
from collections import Counter
from pathlib import Path
from typing import Any, Mapping

import pandas as pd
import yaml

from src.rag.agent import RagAgent
from src.rag.annotation_pilot import normalized_query
from src.rag.h82 import _agent, stage1_from_frames
from src.rag.p_hat import retrieval_p_hat_v2, retrieval_p_hat_v3

ROOT = Path(__file__).resolve().parents[2]
BLIND_DIR = ROOT / "data/annotation/h82_stage2_blind"
DEFAULT_BLIND = BLIND_DIR / "blind_set.csv"
DEFAULT_ATTESTATION = BLIND_DIR / "attestation.yaml"
FROZEN = BLIND_DIR / "frozen_inputs"
FIELDS = ("item_id", "query", "split", "answerable", "gold_ids", "probe_group", "pair_id", "role", "notes")
PROBE_GROUPS = {"pdn_other": 2, "faq_like": 4, "bank_nonfaq": 4, "off_domain": 3, "garbage": 3}
ATTESTATION_TRUE = ("human_authored", "independent_of_h82_reports")
ATTESTATION_FALSE = ("saw_h82_scores", "saw_h79_scores", "saw_reports_directory", "assistant_authored_queries")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    content = path.read_bytes()
    if not content.startswith(codecs.BOM_UTF8):
        raise ValueError("Нужен UTF-8 BOM")
    reader = csv.DictReader(io.StringIO(content.decode("utf-8-sig"), newline=""), delimiter=";", strict=True)
    rows = list(reader)
    if not rows or reader.fieldnames != list(FIELDS):
        raise ValueError("Неверные колонки blind_set.csv")
    if any(None in row or any(value is None for value in row.values()) for row in rows):
        raise ValueError("Нарушена структура blind_set.csv")
    return list(FIELDS), rows


def forbidden_queries(root: Path = ROOT) -> set[str]:
    from src.rag.annotation_pilot import legacy_queries

    queries = set(legacy_queries())
    pilot = root / "data/annotation/pilot_v1/coordinator/queries.jsonl"
    if pilot.exists():
        for line in pilot.read_text(encoding="utf-8").splitlines():
            queries.add(normalized_query(json.loads(line)["query"]))
    source = root / "data/annotation/pilot_source_v1.yaml"
    if source.exists():
        data = yaml.safe_load(source.read_bytes())
        for family in data["families"]:
            queries.update(normalized_query(query) for query in family["queries"])
    return queries


def _gold_ids(value: str) -> list[str]:
    return [] if not value else value.split("|")


def validate_blind(rows: list[dict[str, str]], kb_ids: set[str], forbidden: set[str]) -> list[dict[str, Any]]:
    if len(rows) != 44:
        raise ValueError("Нужно ровно 44 строки: 20 gold + 16 probes + 4 near-miss пары")
    seen_ids, seen_queries = set(), set()
    result = []
    for row in rows:
        item, query, split = row["item_id"], row["query"], row["split"]
        if not item or item in seen_ids:
            raise ValueError(f"Повтор или пустой item_id: {item!r}")
        if not query or query != query.strip():
            raise ValueError(f"Пустой или необрезанный query: {item}")
        normalized = normalized_query(query)
        if normalized in seen_queries:
            raise ValueError(f"Повтор запроса: {item}")
        if normalized in forbidden:
            raise ValueError(f"Запрос пересекается с legacy/pilot: {item}")
        seen_ids.add(item)
        seen_queries.add(normalized)
        if row["answerable"] not in {"0", "1"}:
            raise ValueError(f"answerable должен быть 0/1: {item}")
        answerable = row["answerable"] == "1"
        gold = _gold_ids(row["gold_ids"])
        if len(gold) != len(set(gold)) or not set(gold) <= kb_ids:
            raise ValueError(f"Неизвестный или повторный gold_id: {item}")
        if split == "gold":
            if not answerable or not gold or any(row[key] for key in ("probe_group", "pair_id", "role")):
                raise ValueError(f"Неверная gold-строка: {item}")
        elif split == "probe":
            if answerable or gold or row["probe_group"] not in PROBE_GROUPS or row["pair_id"] or row["role"]:
                raise ValueError(f"Неверная probe-строка: {item}")
        elif split == "nearmiss":
            if row["probe_group"] or not row["pair_id"] or row["role"] not in {"answerable", "unanswerable"}:
                raise ValueError(f"Неверная near-miss строка: {item}")
            if (row["role"] == "answerable") != answerable or answerable != bool(gold):
                raise ValueError(f"Роль near-miss не согласована с gold/answerable: {item}")
        else:
            raise ValueError(f"Неизвестный split: {item}")
        result.append({**row, "answerable_bool": answerable, "gold_list": gold})
    counts = Counter(row["split"] for row in result)
    if counts != {"gold": 20, "probe": 16, "nearmiss": 8}:
        raise ValueError(f"Неверный состав split: {dict(counts)}")
    if Counter(row["probe_group"] for row in result if row["split"] == "probe") != PROBE_GROUPS:
        raise ValueError("Состав probe_group не совпадает с зарегистрированным")
    pairs = {}
    for row in (row for row in result if row["split"] == "nearmiss"):
        pairs.setdefault(row["pair_id"], []).append(row)
    if len(pairs) != 4 or any(Counter(row["role"] for row in pair) != {"answerable": 1, "unanswerable": 1}
                              for pair in pairs.values()):
        raise ValueError("Нужны 4 near-miss пары с одной ролью каждого типа")
    return result


def load_attestation(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_bytes())
    if not isinstance(data, dict) or not data.get("created_by") or not data.get("created_on"):
        raise ValueError("Attestation без created_by/created_on")
    if data.get("version") != "h82_stage2_blind_v1":
        raise ValueError("Неверная версия attestation")
    if any(data.get(key) is not True for key in ATTESTATION_TRUE):
        raise ValueError("Нужно подтверждение human_authored и independent_of_h82_reports")
    if any(data.get(key) is not False for key in ATTESTATION_FALSE):
        raise ValueError("Attestation отрицает независимость или признаёт авторство ассистента")
    return data


def _raw_agent(params: Mapping[str, Any]) -> RagAgent:
    cfg = copy.deepcopy(dict(params))
    cfg["rag"]["lemmatize"] = False
    cfg["rag"]["embedder"] = "hashing"
    cfg["rag"]["rerank"]["enabled"] = False
    cfg["rag"]["p_hat"]["version"] = "v1"
    return RagAgent.from_files(embedder="hashing", params=cfg)


def blind_rows(
    raw_agent: RagAgent,
    ce_agent: RagAgent,
    items: list[dict[str, Any]],
    h79: Mapping[str, float],
    h82: Mapping[str, float],
) -> pd.DataFrame:
    out = []
    for item in items:
        raw = raw_agent.retrieve(item["query"])
        start = time.perf_counter()
        ce = ce_agent.retrieve(item["query"])
        elapsed = (time.perf_counter() - start) * 1000.0
        raw_features, ce_features = raw.features, ce.features
        for key in ("coverage", "fused_gap", "fused_top", "ce_top", "ce_margin"):
            if key not in ce_features:
                raise RuntimeError(f"Нет признака {key}: проверьте CE reranker")
        # v2 — сырой baseline H7.9; v3 — CE + замороженные веса H8.2.
        p_v2 = retrieval_p_hat_v2(
            coverage=float(raw_features["coverage"]), fused_gap=float(raw_features["fused_gap"]),
            fused_top=float(raw_features["fused_top"]), agree=float(raw_features.get("agree", 0.0)),
            weights=h79,
        )
        p_v3 = retrieval_p_hat_v3(
            coverage=float(ce_features["coverage"]), fused_gap=float(ce_features["fused_gap"]),
            fused_top=float(ce_features["fused_top"]), ce_top=float(ce_features["ce_top"]),
            ce_margin=float(ce_features["ce_margin"]), weights=h82,
        )
        ids = [hit.chunk.id for hit in ce.hits]
        gold = set(item["gold_list"])
        out.append({
            "split": item["split"], "query": item["query"], "answerable": item["answerable_bool"],
            "probe_group": item["probe_group"], "pair_id": item["pair_id"], "role": item["role"],
            "gold_id": item["gold_list"][0] if item["gold_list"] else "",
            "p_v2": p_v2, "p_v3": p_v3,
            "raw_coverage": float(raw_features["coverage"]), "raw_fused_gap": float(raw_features["fused_gap"]),
            "raw_fused_top": float(raw_features["fused_top"]),
            "coverage": float(ce_features["coverage"]), "fused_gap": float(ce_features["fused_gap"]),
            "fused_top": float(ce_features["fused_top"]), "ce_top": float(ce_features["ce_top"]),
            "ce_margin": float(ce_features["ce_margin"]),
            "top1": ids[0] if ids else "", "hit1": bool(gold) and bool(ids) and ids[0] in gold,
            "hit5": bool(gold) and bool(gold & set(ids)), "retrieve_ms": elapsed,
        })
    return pd.DataFrame(out)


def stage2_summary(
    df: pd.DataFrame,
    latency_ms_gold: list[float],
    params: Mapping[str, Any],
    stage1_gate: Mapping[str, Any],
    attestation: Mapping[str, Any],
    *,
    blind_sha256: str,
    attestation_sha256: str,
    weights_sha256: Mapping[str, str],
) -> dict[str, Any]:
    if stage1_gate.get("stage") != 1 or stage1_gate.get("protocol") != "H8.2":
        raise ValueError("Нужен замороженный gate этапа 1 H8.2")
    if (stage1_gate.get("stage1_necessary_ok") is not True or stage1_gate.get("hard_reject") is not False
            or stage1_gate.get("failed") != []):
        raise ValueError("Этап 1 не открывает слепой этап 2")
    base = stage1_from_frames(df, pd.Series(latency_ms_gold).to_numpy(), params)
    flags, hard = base["flags"], base["hard_reject"]
    stage2_ok = all(flags.values()) and not hard
    accept = bool(stage2_ok)
    if not all(flags.values()):
        reason = "этап 2 не держит зарегистрированные бары"
    elif hard:
        reason = "сработал hard-reject этапа 2"
    else:
        reason = ""
    base.update({
        "stage": 2, "stage2_ran": True, "stage2_is_confirmation": True,
        "stage1_is_confirmation": False,
        "stage1_necessary_ok": stage1_gate["stage1_necessary_ok"],
        "stage2_necessary_ok": all(flags.values()),
        "stage2_ok": stage2_ok, "accept": accept, "accept_blocked_reason": reason,
        "stage1_gate": dict(stage1_gate), "blind_attestation": dict(attestation),
        "blind_set_sha256": blind_sha256, "attestation_sha256": attestation_sha256,
        "frozen_weights_sha256": dict(weights_sha256),
        "n_rows": int(len(df)), "probe_group_counts": dict(Counter(
            row for row in df.loc[df["split"] == "probe", "probe_group"] if row
        )),
    })
    return base


def run_stage2(
    *,
    blind_path: Path,
    attestation_path: Path,
    output: Path,
    params: Mapping[str, Any],
    frozen_dir: Path = FROZEN,
    root: Path = ROOT,
) -> dict[str, Any]:
    if output.exists():
        raise FileExistsError(output)
    fields, rows = read_csv(blind_path)
    if fields != list(FIELDS):
        raise ValueError("Неверные колонки blind_set.csv")
    kb_ids = {card["id"] for card in yaml.safe_load((root / "data/kb/bank_faq.yaml").read_bytes())["cards"]}
    items = validate_blind(rows, kb_ids, forbidden_queries(root))
    attestation = load_attestation(attestation_path)
    gate_path, h79_path, h82_path = (
        frozen_dir / "stage1_gate.json", frozen_dir / "h79_weights.json", frozen_dir / "h82_weights.json",
    )
    gate = json.loads(gate_path.read_bytes())
    h79 = json.loads(h79_path.read_bytes())
    h82 = json.loads(h82_path.read_bytes())
    if h79.get("frozen") is not True or h82.get("frozen") is not True:
        raise ValueError("Веса не заморожены")
    if gate.get("h79_weights_sha256") != sha256(h79_path.read_bytes()):
        raise ValueError("Вес H7.9 не совпадает с зафиксированным этапом 1")
    if gate.get("h82_weights_sha256") != sha256(h82_path.read_bytes()):
        raise ValueError("Вес H8.2 не совпадает с зафиксированным этапом 1")
    raw_agent, ce_agent = _raw_agent(params), _agent(params)
    raw_agent.retrieve(items[0]["query"])
    ce_agent.retrieve(items[0]["query"])
    df = blind_rows(raw_agent, ce_agent, items, h79["weights"], h82["weights"])
    latency = [float(row["retrieve_ms"]) for row in df.to_dict("records") if row["split"] == "gold"]
    summary = stage2_summary(
        df, latency, params, gate, attestation,
        blind_sha256=sha256(blind_path.read_bytes()),
        attestation_sha256=sha256(attestation_path.read_bytes()),
        weights_sha256={"h79": sha256(h79_path.read_bytes()), "h82": sha256(h82_path.read_bytes())},
    )
    summary.update({
        "weights_source": "frozen_inputs",
        "model_name": params["rag"]["rerank"]["model_name"],
        "model_revision": params["rag"]["rerank"]["revision"],
        "backend": "transformers_torch_fp32_cpu",
        "num_threads": int(params["rag"]["rerank"]["num_threads"]),
        "max_length": int(params["rag"]["rerank"]["max_length"]),
        "batch_size": int(params["rag"]["rerank"]["batch_size"]),
        "input_sha256": {
            "blind_set.csv": summary["blind_set_sha256"],
            "attestation.yaml": summary["attestation_sha256"],
            **summary["frozen_weights_sha256"],
        },
    })
    output.mkdir(parents=True, exist_ok=False)
    (output / "per_query.csv").write_bytes(
        df.to_csv(index=False, lineterminator="\n").encode("utf-8")
    )
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    (output / "inputs").mkdir()
    shutil.copyfile(blind_path, output / "inputs/blind_set.csv")
    shutil.copyfile(attestation_path, output / "inputs/attestation.yaml")
    shutil.copyfile(gate_path, output / "inputs/stage1_gate.json")
    shutil.copyfile(h79_path, output / "inputs/h79_weights.json")
    shutil.copyfile(h82_path, output / "inputs/h82_weights.json")
    return summary
