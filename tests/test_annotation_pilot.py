from __future__ import annotations

import codecs
import csv
import hashlib
import io
import json
import re
import sys
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path, PurePosixPath
from unittest.mock import Mock

import pytest
import yaml

from src.rag import annotation_pilot as pilot
from src.rag.agent import RagAgent
from src.rag.embed import HashingNgramEmbedder
from src.rag.gates import canned_text, select_gate
from src.rag.generate import generate_extractive
from src.rag.kb import load_chunks, load_eval, load_nearmiss, load_probes

ROOT = Path(__file__).resolve().parents[1]
SHEETS = {
    "A": "annotator/01_query_labels.csv",
    "B": "annotator/02_chunk_labels.csv",
    "C": "annotator/03_answer_labels.csv",
    "KB": "annotator/kb_reference.csv",
}
IMMUTABLE_FIELDS = {
    "A": ["query_id", "query"],
    "B": ["pair_id", "query_id", "query", "chunk_id", "chunk_title", "chunk_text"],
    "C": ["answer_id", "query_id", "query", "candidate_answer", "citation_chunk_ids"],
    "KB": ["chunk_id", "title", "text"],
}


def _digest(content):
    return hashlib.sha256(content).hexdigest()


def _json_digest(value):
    # Независимая проверка сериализации, используемой в стабильных ID.
    text = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
    return _digest((text + "\n").encode("utf-8"))


def _indexed(rows, key):
    indexed = {row[key]: row for row in rows}
    assert len(indexed) == len(rows), f"Повторяющийся {key}"
    return indexed


def _read_tree(directory):
    return {p.relative_to(directory).as_posix(): p.read_bytes()
            for p in directory.rglob("*") if p.is_file()}


@pytest.fixture(scope="session")
def source():
    return yaml.safe_load(pilot.SOURCE.read_bytes())


@pytest.fixture(scope="session")
def rubric():
    return yaml.safe_load(pilot.RUBRIC.read_bytes())


@pytest.fixture(scope="session")
def legacy():
    return pilot.legacy_queries()


@pytest.fixture(scope="session")
def kb():
    return {chunk.id: chunk for chunk in load_chunks()}


@pytest.fixture(scope="session")
def bundles():
    original_open = Path.open

    def read_only_open(path, mode="r", *args, **kwargs):
        assert not any(flag in mode for flag in "wax+"), f"Сборка пишет в {path}"
        return original_open(path, mode, *args, **kwargs)

    # Два настоящих вызова: без заглушек retrieval/generation и без записи экспорта.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(Path, "open", read_only_open)
        patch.setattr(Path, "mkdir", Mock(side_effect=AssertionError("Сборка создаёт каталог")))
        patch.setattr(pilot, "write_bundle", Mock(side_effect=AssertionError("Сборка пишет экспорт")))
        first = pilot.build_bundle()
        second = pilot.build_bundle()
    return first, second


@pytest.fixture(scope="session")
def bundle(bundles):
    return bundles[0]


@pytest.fixture(scope="session")
def sheets(bundle):
    result = {}
    for layer, path in SHEETS.items():
        content = bundle[path]
        assert content.startswith(codecs.BOM_UTF8), path
        reader = csv.DictReader(io.StringIO(content.decode("utf-8-sig"), newline=""), delimiter=";")
        rows = list(reader)
        assert rows, path
        assert all(None not in row and all(isinstance(v, str) for v in row.values()) for row in rows)
        result[layer] = (reader.fieldnames, rows)
    return result


@pytest.fixture(scope="session")
def queries(bundle):
    return [json.loads(line) for line in bundle["coordinator/queries.jsonl"].decode("utf-8").splitlines()]


@pytest.fixture(scope="session")
def traces(bundle):
    return json.loads(bundle["coordinator/traces.json"])


@pytest.fixture(scope="session")
def decisions(params, queries):
    rag = params["rag"]
    assert rag["embedder"] == "hashing"
    assert rag["lemmatize"] is False
    assert rag["p_hat"]["version"] == "v1"
    assert rag["rerank"]["enabled"] is False
    agent = RagAgent.from_files(params=deepcopy(params))
    assert isinstance(agent.index.embedder, HashingNgramEmbedder)
    assert agent.index.reranker is None
    assert agent.llm is None
    return {row["query_id"]: agent.decide(row["query"]) for row in queries}


def test_independent_builds_are_byte_identical_and_in_memory(bundles):
    first, second = bundles
    assert isinstance(first, dict) and first
    assert first is not second
    assert first == second
    for name, content in first.items():
        path = PurePosixPath(name)
        assert not path.is_absolute() and ".." not in path.parts
        assert "\\" not in name and ":" not in name
        assert path.parts[0] in {"annotator", "coordinator"}
        assert isinstance(content, bytes)


@pytest.mark.parametrize("layer", ["A", "B", "C"])
def test_csv_schemas_and_all_annotation_fields_are_blank(layer, sheets, rubric):
    fields, rows = sheets[layer]
    labels = list(rubric["layers"][layer]["fields"]) + list(rubric["common_fields"])
    assert fields == IMMUTABLE_FIELDS[layer] + labels
    for row in rows:
        assert all(row[name] == "" for name in labels), row


def test_counts_follow_config_and_inventory(params, source, kb, sheets, queries, traces, bundle):
    cfg = params["annotation_pilot"]
    n_queries = cfg["query_count"]
    per_query = min(params["rag"]["top_k"], params["rag"]["top_n"], len(kb))
    groups = {family["group_id"] for family in source["families"]}
    assert sum(len(family["queries"]) for family in source["families"]) == n_queries
    assert len(queries) == len(traces) == n_queries
    assert len(sheets["A"][1]) == len(sheets["C"][1]) == n_queries
    assert len(sheets["B"][1]) == n_queries * per_query
    assert len(sheets["KB"][1]) == len(kb)
    assert Counter(row["design_slice"] for row in queries) == cfg["design_slice_counts"]
    assert Counter(row["query_id"] for row in sheets["B"][1]) == {
        row["query_id"]: per_query for row in queries
    }
    assert all(len(trace["hits"]) == per_query for trace in traces)
    manifest = json.loads(bundle["coordinator/manifest.json"])
    assert manifest["counts"] == {
        "queries": n_queries, "groups": len(groups), "query_chunk_pairs": n_queries * per_query,
        "answers": n_queries, "kb_chunks": len(kb), "design_slices": cfg["design_slice_counts"],
    }


def test_query_pair_and_answer_ids_join_without_orphans(sheets, queries, traces, bundle, kb):
    query_by_id = _indexed(queries, "query_id")
    trace_by_id = _indexed(traces, "query_id")
    a_by_id = _indexed(sheets["A"][1], "query_id")
    c_by_query = _indexed(sheets["C"][1], "query_id")
    c_by_id = _indexed(sheets["C"][1], "answer_id")
    b_by_id = _indexed(sheets["B"][1], "pair_id")
    aliases = json.loads(bundle["coordinator/chunk_id_map.json"])
    assert set(query_by_id) == set(trace_by_id) == set(a_by_id) == set(c_by_query)
    assert set(c_by_id) == {trace["answer_id"] for trace in traces}
    trace_pairs = [hit["pair_id"] for trace in traces for hit in trace["hits"]]
    assert len(trace_pairs) == len(set(trace_pairs))
    assert set(trace_pairs) == set(b_by_id)
    for query_id, row in query_by_id.items():
        assert query_id == "Q-" + _digest(row["query"].encode("utf-8"))
        trace = trace_by_id[query_id]
        assert {key: trace[key] for key in row} == row
        assert a_by_id[query_id]["query"] == c_by_query[query_id]["query"] == row["query"]
        assert c_by_query[query_id]["answer_id"] == trace["answer_id"]
        assert trace["answer_id"] == "ANS-" + _json_digest({
            "query_id": query_id, "text": trace["candidate_answer_raw"],
        })
        assert len({hit["chunk_id"] for hit in trace["hits"]}) == len(trace["hits"])
        for rank, hit in enumerate(trace["hits"], start=1):
            assert hit["rank"] == rank
            assert hit["pair_id"] == "PAIR-" + _json_digest([query_id, hit["chunk_id"]])
            pair = b_by_id[hit["pair_id"]]
            assert pair["query_id"] == query_id and pair["query"] == row["query"]
            assert aliases[pair["chunk_id"]] == hit["chunk_id"]
            chunk = kb[hit["chunk_id"]]
            assert (pair["chunk_title"], pair["chunk_text"]) == (chunk.title, chunk.text)


def test_neutral_aliases_cover_entire_kb_not_just_retrieved_pool(bundle, sheets, kb):
    aliases = json.loads(bundle["coordinator/chunk_id_map.json"])
    assert set(aliases.values()) == set(kb)
    assert len(aliases) == len(kb)
    assert set(aliases) == {f"K{index}" for index in range(1, len(kb) + 1)}
    fields, reference = sheets["KB"]
    assert fields == IMMUTABLE_FIELDS["KB"]
    reference_by_id = _indexed(reference, "chunk_id")
    assert set(reference_by_id) == set(aliases)
    for alias, original in aliases.items():
        assert reference_by_id[alias] == {
            "chunk_id": alias, "title": kb[original].title, "text": kb[original].text,
        }
    assert {row["chunk_id"] for row in sheets["B"][1]} <= set(aliases)
    for row in sheets["C"][1]:
        citations = [] if row["citation_chunk_ids"] == "[]" else row["citation_chunk_ids"].split("|")
        assert set(citations) <= set(aliases)


def test_annotator_has_no_predictions_ranks_or_design_intentions(bundle, sheets):
    assert {name for name in bundle if name.startswith("annotator/")} == {
        *SHEETS.values(), "annotator/instructions.yaml",
    }
    assert bundle["annotator/instructions.yaml"] == pilot.RUBRIC.read_bytes()
    hidden = {
        "group_id", "family", "design_slice", "split", "source", "subject_intent",
        "subject_intention", "action_pred", "risk_pred", "reason_pred", "predicted_label",
        "p_hat", "features", "hits", "score", "scores", "rank", "ranks", "bm25", "dense", "fused",
    }
    originals = json.loads(bundle["coordinator/chunk_id_map.json"]).values()
    for fields, rows in sheets.values():
        assert hidden.isdisjoint(fields)
        for row in rows:
            for value in row.values():
                assert not any(re.search(rf"\b{re.escape(original)}\b", value) for original in originals)


def test_curated_families_stay_together_in_pilot_dev_and_heldout_registry(source, queries, bundle):
    expected = {(q, family["group_id"], family["design_slice"])
                for family in source["families"] for q in family["queries"]}
    assert {(row["query"], row["group_id"], row["design_slice"]) for row in queries} == expected
    assert {row["split"] for row in queries} == {"pilot_dev"}
    assert {row["source"] for row in queries} == {source["version"]}
    groups = defaultdict(list)
    slices = defaultdict(set)
    for row in queries:
        groups[row["group_id"]].append(row["query_id"])
        slices[row["group_id"]].add(row["design_slice"])
    assert any(len(values) > 1 for values in slices.values()), "Родственные темы есть в разных срезах"
    registry = json.loads(bundle["coordinator/heldout_exclusions.json"])
    assert registry["groups"] == dict(groups)
    assert registry["forbidden_splits"] == source["provenance"]["forbidden_future_splits"]
    assert set(registry["forbidden_splits"]) == {"calibration", "validation", "blind_test"}
    assert registry["query_normalized_sha256"] == [
        _digest(pilot.normalized_query(row["query"]).encode("utf-8")) for row in queries
    ]
    assert registry["semantic_review_required"] is True
    assert registry["warning"]


def test_no_normalized_legacy_reuse(queries, legacy, bundle):
    old_queries = [row["query"] for row in load_eval() + load_probes() + load_nearmiss()]
    with (ROOT / "pairs_h795.csv").open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            old_queries.extend([row["gold_query"], row["nearmiss_query"]])
    assert legacy == {pilot.normalized_query(query) for query in old_queries}
    assert legacy
    normalized = [pilot.normalized_query(row["query"]) for row in queries]
    assert len(normalized) == len(set(normalized))
    assert set(normalized).isdisjoint(legacy)
    check = json.loads(bundle["coordinator/manifest.json"])["legacy_check"]
    assert check["exact_normalized_overlap"] == 0
    assert check["semantic_independence_claimed"] is False


def test_manifest_is_dev_only_and_records_default_extractive_pipeline(bundle, params, source, rubric):
    manifest = json.loads(bundle["coordinator/manifest.json"])
    assert manifest["bundle_version"] == "annotation_pilot_v1"
    assert manifest["rubric_version"] == rubric["version"]
    assert manifest["seed"] == params["seed"]
    assert manifest["provenance"] == source["provenance"]
    provenance = manifest["provenance"]
    assert provenance["origin"] == "assistant_authored_synthetic"
    assert provenance["selection"] == "curated_inventory_all_rows_seeded_shuffle"
    assert provenance["split"] == "pilot_dev"
    assert provenance["author_exposed_to_legacy_scores"] is True
    for name in ("real_customer_data", "independent_confirmation", "design_slices_are_gold"):
        assert provenance[name] is False
    for name in ("gold_labels_filled", "independent_test", "h82_stage2"):
        assert manifest[name] is False
    pipeline = manifest["pipeline"]
    retrieval = pipeline["retrieval"]
    assert retrieval == {key: params["rag"][key] for key in (
        "embedder", "lemmatize", "top_n", "top_k", "bm25_weight", "dense_weight", "p_hat", "rerank",
    )}
    assert retrieval["embedder"] == "hashing" and retrieval["lemmatize"] is False
    assert retrieval["p_hat"]["version"] == "v1" and retrieval["rerank"]["enabled"] is False
    assert pipeline["candidate_before_policy_and_gates"] is True
    assert pipeline["generator"] == {
        "mode": "extractive", "model": None, "model_revision": None, "quantization": None,
        "dtype": None, "offload": None, "prompt": None, "decoding": None, "llm_loaded": False,
    }


def test_manifest_sha256_covers_artifacts_and_inputs(bundle):
    manifest_path = "coordinator/manifest.json"
    manifest = json.loads(bundle[manifest_path])
    artifacts = manifest["artifact_sha256"]
    assert set(artifacts) == set(bundle) - {manifest_path}
    assert artifacts == {path: _digest(content) for path, content in bundle.items() if path != manifest_path}
    inputs = manifest["pipeline"]["input_sha256"]
    assert {"config/params.yaml", "data/kb/bank_faq.yaml",
            pilot.SOURCE.relative_to(ROOT).as_posix(), pilot.RUBRIC.relative_to(ROOT).as_posix()} <= set(inputs)
    for path, digest in inputs.items():
        assert digest == _digest((ROOT / path).read_bytes()), path
    for exported, original in {
        "coordinator/params.yaml": ROOT / "config/params.yaml",
        "coordinator/kb.yaml": ROOT / "data/kb/bank_faq.yaml",
        "coordinator/source.yaml": pilot.SOURCE,
        "annotator/instructions.yaml": pilot.RUBRIC,
    }.items():
        assert bundle[exported] == original.read_bytes()


def test_raw_and_display_candidates_match_real_extractive_retrieval(bundle, sheets, traces, decisions):
    aliases = {original: alias for alias, original in json.loads(bundle["coordinator/chunk_id_map.json"]).items()}
    answers = _indexed(sheets["C"][1], "answer_id")
    for trace in traces:
        decision = decisions[trace["query_id"]]
        retrieved = decision.retrieve
        generated = generate_extractive(retrieved)
        assert trace["candidate_answer_raw"] == generated.text
        assert trace["citations_raw"] == generated.citations
        assert trace["p_hat"] == retrieved.p_hat
        assert trace["features"] == retrieved.features
        assert (trace["action_pred"], trace["risk_pred"], trace["reason_pred"]) == (
            decision.action, decision.risk, decision.reason,
        )
        assert [hit["chunk_id"] for hit in trace["hits"]] == [hit.chunk.id for hit in retrieved.hits]
        for exported, hit in zip(trace["hits"], retrieved.hits, strict=True):
            assert (exported["bm25"], exported["dense"], exported["fused"]) == (hit.bm25, hit.dense, hit.fused)
        answer = answers[trace["answer_id"]]
        display = re.sub(r"\[([^\[\]]+)\]", lambda match: f"[{aliases[match[1]]}]" if match[1] in aliases else match[0], generated.text)
        assert answer["candidate_answer"] == display
        assert answer["citation_chunk_ids"] == ("|".join(aliases[c] for c in generated.citations) or "[]")
        assert trace["candidate_answer_display_sha256"] == _digest(display.encode("utf-8"))


def test_triggered_gates_do_not_replace_layer_c_with_canned_answers(params, sheets, traces, decisions):
    answers = _indexed(sheets["C"][1], "answer_id")
    gated = []
    canned = {canned_text(reason, params) for reason in ("empty", "third_party", "short_query")}
    for trace in traces:
        decision = decisions[trace["query_id"]]
        action, reason = select_gate(decision.query, decision.retrieve.features, params)
        if action is None:
            continue
        gated.append(trace["query_id"])
        assert action in {"refuse", "clarify"}
        assert (decision.action, decision.reason) == (action, reason)
        assert decision.generate.text == canned_text(reason, params)
        assert trace["candidate_answer_raw"] not in canned
        assert answers[trace["answer_id"]]["candidate_answer"] not in canned
    assert gated, "Проверка должна охватывать реально сработавшие гейты, а не пустой набор"


def test_write_bundle_roundtrip_and_overwrite_preserves_existing_bytes(tmp_path, bundle):
    output = tmp_path / "pilot"
    pilot.write_bundle(output, bundle)
    assert _read_tree(output) == bundle
    annotated = output / SHEETS["A"]
    annotated.write_bytes(annotated.read_bytes() + "\nРучная разметка\n".encode("utf-8"))
    before = _read_tree(output)
    replacement = {**bundle, SHEETS["A"]: b"replacement", "annotator/new.csv": b"new"}
    with pytest.raises(FileExistsError):
        pilot.write_bundle(output, replacement)
    assert _read_tree(output) == before


def test_write_bundle_refuses_even_an_existing_empty_directory(tmp_path, bundle):
    with pytest.raises(FileExistsError):
        pilot.write_bundle(tmp_path, bundle)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("query, expected", [
    ("  ЁЖ,\tСЧЁТ?!  ", "еж счет"),
    ("СЧЕ\u0308Т", "счет"),
    ("ＢＡＮＫ　１２３", "bank 123"),
    ("  ... !!! ;;;  ", "... !!! ;;;"),
])
def test_query_normalization(query, expected):
    assert pilot.normalized_query(query) == expected


@pytest.mark.parametrize("normalized_variant", [False, True], ids=["exact", "normalized"])
def test_prepare_queries_rejects_duplicates_across_families(source, params, legacy, normalized_variant):
    changed = deepcopy(source)
    query = changed["families"][0]["queries"][0]
    duplicate = "  " + query.upper().replace(" ", "\t ") + "!!!  " if normalized_variant else query
    assert pilot.normalized_query(query) == pilot.normalized_query(duplicate)
    changed["families"][-1]["queries"][-1] = duplicate
    with pytest.raises(ValueError, match="Дубликат"):
        pilot.prepare_queries(changed, params, legacy)


@pytest.mark.parametrize("normalized_variant", [False, True], ids=["exact", "normalized"])
def test_prepare_queries_rejects_legacy_reuse(source, params, legacy, normalized_variant):
    changed = deepcopy(source)
    query = load_eval()[0]["query"]
    changed["families"][0]["queries"][0] = "  " + query.upper() + "!!!  " if normalized_variant else query
    with pytest.raises(ValueError, match="Дубликат"):
        pilot.prepare_queries(changed, params, legacy)


@pytest.mark.parametrize("invalid_quota", ["query_count", "slice_count", "redistributed_slices"])
def test_prepare_queries_rejects_incorrect_quotas(source, params, legacy, invalid_quota):
    changed = deepcopy(params)
    cfg = changed["annotation_pilot"]
    if invalid_quota == "query_count":
        cfg["query_count"] += 1
    else:
        first, second, *_ = cfg["design_slice_counts"]
        cfg["design_slice_counts"][first] += 1
        if invalid_quota == "redistributed_slices":
            cfg["design_slice_counts"][second] -= 1
    with pytest.raises(ValueError, match="Состав пилота"):
        pilot.prepare_queries(source, changed, legacy)


@pytest.mark.parametrize("split", ["train", "calibration", "validation", "blind_test"])
def test_prepare_queries_rejects_non_pilot_splits(source, params, legacy, split):
    changed = deepcopy(source)
    changed["provenance"]["split"] = split
    with pytest.raises(ValueError, match="только для pilot_dev"):
        pilot.prepare_queries(changed, params, legacy)


def test_prepare_queries_rejects_independent_confirmation_claim(source, params, legacy):
    changed = deepcopy(source)
    changed["provenance"]["independent_confirmation"] = True
    with pytest.raises(ValueError, match="только для pilot_dev"):
        pilot.prepare_queries(changed, params, legacy)


@pytest.mark.parametrize("keys, value", [
    (("embedder",), "e5"),
    (("lemmatize",), True),
    (("rerank", "enabled"), True),
    (("p_hat", "version"), "v2"),
], ids=["e5", "lemma", "reranker", "v2"])
def test_build_rejects_non_default_pipeline_before_loading_models(monkeypatch, params, keys, value):
    changed = deepcopy(params)
    target = changed["rag"]
    for key in keys[:-1]:
        target = target[key]
    target[keys[-1]] = value
    config_bytes = yaml.safe_dump(changed, allow_unicode=True).encode("utf-8")
    original_read = Path.read_bytes

    def read_input(path):
        return config_bytes if path == ROOT / "config/params.yaml" else original_read(path)

    factory = Mock(side_effect=AssertionError("Загрузка агента до проверки backend"))
    chunks = Mock(side_effect=AssertionError("Загрузка KB до проверки backend"))
    monkeypatch.setattr(Path, "read_bytes", read_input)
    monkeypatch.setattr(pilot.RagAgent, "from_files", factory)
    monkeypatch.setattr(pilot, "load_chunks", chunks)
    with pytest.raises(ValueError, match="hashing/raw/v1 без reranker"):
        pilot.build_bundle()
    factory.assert_not_called()
    chunks.assert_not_called()


def test_cli_refuses_existing_output_before_build(monkeypatch, tmp_path, capsys):
    from scripts import prepare_annotation_pilot as cli

    sentinel = tmp_path / "annotations.csv"
    sentinel.write_bytes(b"human annotations")
    build = Mock(side_effect=AssertionError("CLI начал сборку для существующего каталога"))
    write = Mock(side_effect=AssertionError("CLI пишет в существующий каталог"))
    monkeypatch.setattr(cli, "build_bundle", build)
    monkeypatch.setattr(cli, "write_bundle", write)
    monkeypatch.setattr(sys, "argv", ["prepare_annotation_pilot.py", "--output", str(tmp_path)])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2
    assert "Output already exists" in capsys.readouterr().err
    build.assert_not_called()
    write.assert_not_called()
    assert _read_tree(tmp_path) == {"annotations.csv": b"human annotations"}
