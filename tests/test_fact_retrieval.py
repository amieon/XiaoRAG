from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import runpy
import subprocess
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hybrid_retrieval.facts import FACT_SCHEMA, adapt_facts, render_fact_text
from hybrid_retrieval.hybrid import LocalBm25Session
from hybrid_retrieval.index import build_index, query_index, read_jsonl
from hybrid_retrieval.search_corpus import FACTS_FILE, prepare_search_corpus
from online import EvidenceTaskService, build_query_plan, evidence_prompt_view


def build(units, parents, embedder, index_dir, *, units_file=None):
    """测试入口：导出层先准备语料（派生＋向量＋BM25），索引层再装配。"""
    corpus = index_dir.parent / (index_dir.name + "-corpus")
    prepare_search_corpus(
        units, parents, embedder=embedder, output=corpus,
        units_file=units_file or "retrieval-units.jsonl",
    )
    return build_index(corpus, index_dir)


BODY = "系统支持 Linux。当前版本为 2。"
SECURITY = {"classification": "internal", "allowed_principals": ["group:dev"]}


def source_unit():
    return {
        "schema_version": "retrieval-unit.v1",
        "unit_id": "chapter_tree:chunk1",
        "source_chunk_id": "chunk1",
        "document_id": "doc1",
        "parent_id": "chapter_tree:parent1",
        "embedding_text": "第一章\n\n" + BODY,
        "body_text": BODY,
        "context_prefix": "第一章",
        "title_path": ["第一章"],
        "clause_path": [],
        "source_refs": [{"block_id": "b1", "page_number": 3}],
        "native_refs": [],
        "page_numbers": [3],
        "security": deepcopy(SECURITY),
        "quality_status": "pass",
        "quality": {"status": "pass"},
        "content_kinds": ["text"],
        "asset_refs": [],
        "provenance": {"producer": "chapter_tree"},
        "content_hash": hashlib.sha256(("第一章\n\n" + BODY).encode("utf-8")).hexdigest(),
    }


def source_parent():
    return {
        "schema_version": "retrieval-parent.v1",
        "parent_id": "chapter_tree:parent1",
        "source_parent_id": "parent1",
        "document_id": "doc1",
        "body_text": BODY,
        "context_prefix": "第一章",
        "title_path": ["第一章"],
        "clause_path": [],
        "page_numbers": [3],
        "security": deepcopy(SECURITY),
        "quality_status": "pass",
        "provenance": {"producer": "chapter_tree"},
    }


def evidence():
    start = BODY.index("当前版本为 2。")
    return {
        "schema_version": "knowledge-extraction.v1",
        "evidence_id": "ev_source1",
        "document_id": "doc1",
        "unit_id": "chunk1",
        "unit_content_hash": hashlib.sha256(BODY.encode("utf-8")).hexdigest(),
        "quote": "当前版本为 2。",
        "body_start": start,
        "body_end": len(BODY),
        "source_refs": [{"block_id": "b1", "page_number": 3, "char_start": start, "char_end": len(BODY)}],
        "verification": "exact_unit_body_match",
        "mapping": "unit_source_refs",
    }


def fact():
    return {
        "schema_version": "knowledge-extraction.v1",
        "fact_id": "fact1",
        "document_id": "doc1",
        "fact_type": "attribute",
        "subject": "系统",
        "predicate": "当前版本",
        "object_text": "2",
        "value_raw": None,
        "value_normalized": 2,
        "value_unit": None,
        "qualifiers": [{"type": "scope", "text": "当前版本", "value": None}],
        "evidence_quotes": ["当前版本为 2。"],
        "source_unit_ids": ["chunk1"],
        "evidence_ids": ["ev_source1"],
        "extractor_id": "test-extractor",
        "profile_id": "open-generic-v1",
        "status": "source_verified",
    }


class TinyEmbedder:
    model_id = "tiny-test"

    def encode(self, texts):
        return np.asarray([[1.0, 0.0] for _ in texts], dtype=np.float32)


class FakeSession:
    def __init__(self, units, manifest=None):
        self.units_by_id = {unit["unit_id"]: unit for unit in units}
        if manifest is not None:
            self.local_manifest = manifest

    def search(self, query, **options):
        allowed = options["allowed_unit_ids"]
        return [
            {"unit_id": unit_id, "mode": "fake", "rank": rank, "score": 1.0}
            for rank, unit_id in enumerate(sorted(allowed), 1)
        ]


def plan():
    return build_query_plan(
        "系统当前版本", task_type="simple_fact",
        evidence_groups=[{"group_id": "g1", "query": "系统当前版本"}],
        limits={"candidate_k": 10, "max_refill_rounds": 0},
    )


def adapted():
    return adapt_facts([fact()], [evidence()], [source_unit()], [source_parent()])


def test_fact_adapter_builds_derived_records_with_exact_source_and_security():
    row = adapted()[0]
    assert row["schema_version"] == FACT_SCHEMA
    assert row["unit_id"] == row["fact_id"] == "fact1"
    assert row["source_unit_id"] == "chapter_tree:chunk1"
    assert row["body_text"] == render_fact_text(fact())
    assert BODY not in row["body_text"]
    assert "客体：2" in row["body_text"] and "限定（scope）：当前版本" in row["body_text"]
    assert row["embedding_text"].startswith("第一章\n\n")
    assert row["security"] == SECURITY and row["quality_status"] == "pass"
    assert row["source_refs"] == evidence()["source_refs"]
    assert row["source_evidence_ids"] == ["ev_source1"]
    assert row["derivation"] == "derived_fact_text_not_original_body"


def test_fact_and_knowledge_unit_indexes_are_explicitly_typed_and_searchable(tmp_path):
    fact_index = tmp_path / "facts"
    fact_manifest = build(adapted(), [source_parent()], TinyEmbedder(), fact_index, units_file=FACTS_FILE)
    assert fact_manifest["evidence_source"] == "facts"
    local = LocalBm25Session(fact_index)
    hit = local.search("系统", top_k=1)[0]
    assert hit["record_type"] == "fact"
    assert hit["source_unit_id"] == "chapter_tree:chunk1"
    assert query_index(fact_index, "系统", mode="bm25", top_k=1)[0]["record_type"] == "fact"

    knowledge_index = tmp_path / "knowledge"
    knowledge_manifest = build([source_unit()], [source_parent()], TinyEmbedder(), knowledge_index)
    assert knowledge_manifest["evidence_source"] == "knowledge_units"
    assert LocalBm25Session(knowledge_index).search("Linux", top_k=1)[0]["record_type"] == "text"


def test_fact_service_returns_derived_text_and_source_labels_without_changing_permission_rules():
    row = adapted()[0]
    service = EvidenceTaskService(
        FakeSession([row], {"evidence_source": "facts"}),
        index_id="sha256:facts", evidence_source="facts",
    )
    result = service.build_task_context(plan(), principals={"group:dev"})
    assert result["status"] == "sufficient" and result["evidence_source"] == "facts"
    evidence_row = result["evidence"][0]
    assert evidence_row["record_type"] == "fact"
    assert evidence_row["evidence_origin"] == "derived_fact_text"
    assert evidence_row["body_text"] == row["body_text"]
    assert evidence_row["source_unit_id"] == "chapter_tree:chunk1"
    assert evidence_row["source_evidence_ids"] == ["ev_source1"]
    view = evidence_prompt_view([result], max_chars=2000)
    assert view["evidence_source"] == "facts"
    assert view["evidence"][0]["text"] == row["body_text"]
    assert view["evidence"][0]["source_unit_id"] == "chapter_tree:chunk1"

    forbidden = service.build_task_context(plan(), principals={"group:other"})
    assert forbidden["status"] == "insufficient" and forbidden["evidence"] == []
    assert forbidden["gaps"][0]["reason"] == "no_permission_and_quality_eligible_candidates"
    assert service.build_task_context(plan(), principals=set())["status"] == "forbidden"


def test_evidence_source_rejects_mismatched_index_and_catalog():
    with pytest.raises(ValueError, match="evidence_source"):
        EvidenceTaskService(FakeSession(adapted()), index_id="index")
    with pytest.raises(ValueError, match="evidence_source"):
        EvidenceTaskService(
            FakeSession([source_unit()]), index_id="index", evidence_source="facts",
        )
    with pytest.raises(ValueError, match="index_manifest"):
        EvidenceTaskService(
            FakeSession(adapted(), {"evidence_source": "knowledge_units"}),
            index_id="index", evidence_source="facts",
        )
    with pytest.raises(ValueError, match="evidence_source"):
        EvidenceTaskService(
            FakeSession(adapted()), index_id="index", evidence_source="hybrid",
        )


def test_fact_adapter_fails_closed_for_missing_stale_or_mismatched_sources():
    cases = []
    missing_evidence = evidence()
    missing_evidence["evidence_id"] = "other"
    cases.append((fact(), missing_evidence, source_unit(), "evidence_missing"))

    stale = evidence()
    stale["unit_content_hash"] = "0" * 64
    cases.append((fact(), stale, source_unit(), "hash_stale"))

    changed_source = source_unit()
    changed_source["body_text"] = BODY.replace("当前版本为 2", "当前版本为 3")
    changed_evidence = evidence()
    changed_evidence["unit_content_hash"] = hashlib.sha256(
        changed_source["body_text"].encode("utf-8"),
    ).hexdigest()
    cases.append((fact(), changed_evidence, changed_source, "quote_does_not_match"))

    wrong_document = evidence()
    wrong_document["document_id"] = "doc2"
    cases.append((fact(), wrong_document, source_unit(), "identity_mismatch"))

    missing_source_fact = fact()
    missing_source_fact["source_unit_ids"] = ["unknown"]
    cases.append((missing_source_fact, evidence(), source_unit(), "source_unit_missing"))

    for fact_row, evidence_row, unit, error in cases:
        with pytest.raises(ValueError, match=error):
            adapt_facts([fact_row], [evidence_row], [unit], [source_parent()])


def test_index_rejects_mixed_knowledge_and_fact_schemas(tmp_path):
    with pytest.raises(ValueError, match="consistent_unit_schema"):
        build([source_unit(), *adapted()], [source_parent()], TinyEmbedder(), tmp_path / "mixed")


def test_fact_export_cli_preserves_inputs_and_writes_complete_manifest(tmp_path):
    extraction = tmp_path / "extraction"
    extraction.mkdir()
    fact_payload = json.dumps(fact(), ensure_ascii=False) + "\n"
    evidence_payload = json.dumps(evidence(), ensure_ascii=False) + "\n"
    (extraction / "facts.jsonl").write_text(fact_payload, encoding="utf-8")
    (extraction / "evidence.jsonl").write_text(evidence_payload, encoding="utf-8")
    (extraction / "manifest.json").write_text("{}\n", encoding="utf-8")
    units = tmp_path / "retrieval-units.jsonl"
    parents = tmp_path / "retrieval-parents.jsonl"
    units.write_text(json.dumps(source_unit(), ensure_ascii=False) + "\n", encoding="utf-8")
    parents.write_text(json.dumps(source_parent(), ensure_ascii=False) + "\n", encoding="utf-8")
    before = {path: path.read_bytes() for path in (units, parents, extraction / "facts.jsonl", extraction / "evidence.jsonl")}
    output = tmp_path / "fact-export"
    completed = subprocess.run([
        sys.executable, str(ROOT / "scripts" / "offline" / "export_fact_retrieval_units.py"),
        "--extraction", str(extraction), "--units", str(units), "--output", str(output),
    ], cwd=ROOT, text=True, capture_output=True, check=True)
    manifest = json.loads(completed.stdout)
    assert manifest["evidence_source"] == "facts" and manifest["fact_count"] == 1
    assert manifest["export_complete"] is True
    assert read_jsonl(output / "retrieval-facts.jsonl")[0]["fact_id"] == "fact1"
    assert all(path.read_bytes() == payload for path, payload in before.items())


def test_task_context_cli_passes_fact_source_into_real_service(monkeypatch, capsys, tmp_path):
    namespace = runpy.run_path(str(ROOT / "scripts" / "online" / "query_task_context.py"))
    session = FakeSession(adapted())
    monkeypatch.setenv("PGVECTOR_DSN", "secret")
    monkeypatch.setattr(sys, "argv", [
        "query_task_context.py", "--index", str(tmp_path / "fact-index"),
        "--schema", "retrieval_facts", "--evidence-source", "facts",
        "--query", "系统当前版本", "--principal", "group:dev",
        "--candidate-k", "10", "--max-refill-rounds", "0",
    ])
    from unittest.mock import patch
    with patch.dict(namespace["main"].__globals__, {
        "fingerprint_index": lambda path: "sha256:facts",
        "PgvectorHybridSession": lambda path, **options: session,
    }):
        assert namespace["main"]() == 0
    result = json.loads(capsys.readouterr().out)
    assert result["index_id"] == "sha256:facts"
    assert result["evidence_source"] == "facts"
    assert result["evidence"][0]["record_type"] == "fact"


def test_online_cli_parsers_default_to_knowledge_units_and_accept_facts():
    chat = runpy.run_path(str(ROOT / "scripts" / "online" / "chat_document.py"))["build_parser"]()
    common = [
        "--index", "index", "--schema", "retrieval", "--principal", "group:dev",
        "--base-url", "http://localhost/v1", "--model", "test",
    ]
    assert chat.parse_args(common).evidence_source == "knowledge_units"
    assert chat.parse_args([*common, "--evidence-source", "facts"]).evidence_source == "facts"

    query = runpy.run_path(str(ROOT / "scripts" / "online" / "query_task_context.py"))["build_parser"]()
    common = ["--index", "index", "--schema", "retrieval", "--query", "问题"]
    assert query.parse_args(common).evidence_source == "knowledge_units"
    assert query.parse_args([*common, "--evidence-source", "facts"]).evidence_source == "facts"
