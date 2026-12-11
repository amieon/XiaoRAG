from __future__ import annotations

from copy import deepcopy
import hashlib
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from doc_parser.table_structure import parse_table_text
from hybrid_retrieval.index import build_index, query_index
from hybrid_retrieval.search_corpus import prepare_search_corpus
from hybrid_retrieval.table_rows import (
    TABLE_ROW_DERIVATION,
    TABLE_ROW_ORIGIN,
    TABLE_ROW_SCHEMA,
    table_row_records,
)


def build(units, parents, embedder, index_dir, *, assets=None):
    """测试入口：导出层先准备语料（派生＋向量＋BM25），索引层再装配。"""
    corpus = index_dir.parent / (index_dir.name + "-corpus")
    prepare_search_corpus(units, parents, embedder=embedder, output=corpus, assets=assets)
    return build_index(corpus, index_dir)
from online import EvidenceTaskService, build_query_plan, detect_conflicts, evidence_prompt_view


HTML = (
    "<table><thead><tr><th>名称</th><th>数量</th></tr></thead>"
    "<tbody><tr><td rowspan=\"2\">甲</td><td>3</td></tr>"
    "<tr><td>4</td></tr></tbody></table>"
)
SECURITY = {"classification": "internal", "allowed_principals": ["group:dev"]}


class TinyEmbedder:
    model_id = "tiny-test"

    def encode(self, texts):
        return np.asarray([[1.0, 0.0] for _ in texts], dtype=np.float32)


def table_unit(unit_id="chapter_tree:doc1:c1", *, html=HTML, quality="pass"):
    return {
        "schema_version": "retrieval-unit.v1",
        "unit_id": unit_id,
        "source_chunk_id": "c1",
        "document_id": "doc1",
        "parent_id": "chapter_tree:doc1:p1",
        "embedding_text": "第一章\n\n" + html,
        "body_text": html,
        "context_prefix": "第一章",
        "title_path": ["第一章"],
        "clause_path": [],
        "content_kinds": ["table"],
        "asset_refs": [],
        "quality_status": quality,
        "quality": {"status": quality},
        "source_refs": [{"block_id": "b1", "page_number": 2}],
        "native_refs": [],
        "page_numbers": [2],
        "security": deepcopy(SECURITY),
        "provenance": {"producer": "chapter_tree"},
        "content_hash": hashlib.sha256(("第一章\n\n" + html).encode("utf-8")).hexdigest(),
        "block_metadata": [{
            "block_id": "b1", "kind": "table", "native_kind": "table",
            "quality_status": quality,
            "metadata": {"table_structure": parse_table_text(html)},
        }],
    }


def test_header_rows_are_skipped_and_row_text_uses_headers():
    rows = table_row_records([table_unit()])
    assert [row["table_row"]["row_index"] for row in rows] == [1, 2]
    assert rows[0]["search_text"] == "名称：甲；数量：3"
    assert rows[1]["search_text"] == "名称：甲；数量：4"
    assert all(row["schema_version"] == TABLE_ROW_SCHEMA for row in rows)
    assert all(row["body_text"] == "" for row in rows)
    assert all(row["search_text_origin"] == TABLE_ROW_ORIGIN for row in rows)
    assert all(row["derivation"] == TABLE_ROW_DERIVATION for row in rows)
    assert rows[0]["embedding_text"] == "第一章\n\n" + rows[0]["search_text"]
    assert rows[0]["unit_id"] == "chapter_tree:doc1:c1:table:b1:row1"
    # 跨行单元格在后续行中保留来源行号，不伪造新单元格。
    inherited = rows[1]["table_row"]["cells"][0]
    assert inherited["origin_row_index"] == 1 and inherited["row_span"] == 2


def test_units_without_table_structure_are_skipped():
    unit = table_unit()
    unit["block_metadata"] = [{"block_id": "b1", "metadata": {}}]
    assert table_row_records([unit]) == []
    fact_unit = {"schema_version": "retrieval-fact.v1", "unit_id": "f1"}
    assert table_row_records([fact_unit]) == []


def test_malformed_table_structure_fails_closed():
    unit = table_unit()
    unit["block_metadata"][0]["metadata"]["table_structure"]["cells"][0]["row_span"] = 0
    with pytest.raises(ValueError, match="cell_row_span_invalid"):
        table_row_records([unit])

    unit = table_unit()
    unit["block_metadata"][0]["metadata"]["table_structure"]["schema_version"] = "x"
    with pytest.raises(ValueError, match="unsupported_table_structure_schema"):
        table_row_records([unit])

    unit = table_unit()
    unit["block_metadata"][0]["block_id"] = ""
    with pytest.raises(ValueError, match="requires_block_id"):
        table_row_records([unit])


def test_index_builds_and_queries_table_rows(tmp_path):
    units = [table_unit()]
    index_dir = tmp_path / "index"
    manifest = build(units, [], TinyEmbedder(), index_dir)
    assert manifest["table_row_count"] == 2
    assert manifest["table_row_policy"] == "derived_from_table_structure_rows_only"
    assert (index_dir / "table-rows.jsonl").is_file()

    hits = query_index(index_dir, "数量 3", mode="bm25", top_k=5)
    assert hits
    assert hits[0]["record_type"] == "table_row"
    assert hits[0]["body_text"] == ""
    assert hits[0]["derivation"] == TABLE_ROW_DERIVATION
    assert hits[0]["table_row"]["row_index"] == 1
    assert hits[0]["source_unit_id"] == "chapter_tree:doc1:c1"


class FakeSession:
    def __init__(self, units):
        self.units_by_id = {unit["unit_id"]: unit for unit in units}
        self.calls = []

    def search(self, query, **options):
        self.calls.append((query, deepcopy(options)))
        allowed = set(options["allowed_unit_ids"])
        return [
            {"unit_id": uid, "mode": "fake", "rank": rank, "score": 1.0 / rank}
            for rank, uid in enumerate(sorted(allowed), 1)
        ]


def test_service_accepts_table_row_evidence_with_cell_structure():
    rows = table_row_records([table_unit()])
    service = EvidenceTaskService(FakeSession(rows), index_id="sha256:test")
    result = service.build_task_context(build_query_plan("甲的数量是多少"), principals=["group:dev"])

    assert result["status"] == "sufficient"
    evidence = result["evidence"][0]
    assert evidence["record_type"] == "table_row"
    assert evidence["evidence_origin"] == "derived_table_row_text"
    assert evidence["body_text"] == ""
    assert evidence["derivation"] == TABLE_ROW_DERIVATION
    assert evidence["table_row"]["headers"][0]["text"] == "名称"
    assert evidence["quality_status"] == "pass"


def test_service_rejects_tampered_table_row_provenance():
    rows = table_row_records([table_unit()])
    tampered_id = rows[0]["unit_id"]
    rows[0]["search_text_origin"] = "generated_description"
    service = EvidenceTaskService(FakeSession(rows), index_id="sha256:test")
    result = service.build_task_context(build_query_plan("甲的数量"), principals=["group:dev"])
    # 被篡改来源标记的行不得进入证据，未被篡改的行仍可覆盖。
    assert [row["unit_id"] for row in result["evidence"]] == [rows[1]["unit_id"]]
    assert tampered_id not in {row["unit_id"] for row in result["evidence"]}
    assert result["evidence_groups"][0]["rejected_candidate_reasons"] == {
        "table_row_search_text_missing": 1,
    }

    all_tampered = table_row_records([table_unit()])
    for row in all_tampered:
        row["derivation"] = "generated_summary"
    blocked = EvidenceTaskService(FakeSession(all_tampered), index_id="sha256:test")
    result = blocked.build_task_context(build_query_plan("甲的数量"), principals=["group:dev"])
    assert result["status"] == "insufficient"
    assert result["evidence"] == []


def test_table_rows_are_not_scanned_for_key_value_conflicts():
    rows = table_row_records([table_unit()])
    evidence = [{
        "evidence_id": row["unit_id"], "document_id": "doc1", "record_type": "table_row",
        "evidence_origin": "derived_table_row_text", "body_text": "",
        "search_text": row["search_text"], "page_numbers": [2],
    } for row in rows]
    result = detect_conflicts(evidence, evidence_source="knowledge_units")
    assert result["conflicts"] == []


def test_prompt_view_exposes_table_row_structure():
    rows = table_row_records([table_unit()])
    service = EvidenceTaskService(FakeSession(rows), index_id="sha256:test")
    context = service.build_task_context(build_query_plan("甲的数量"), principals=["group:dev"])
    view = evidence_prompt_view([context], max_chars=4000)
    row = view["evidence"][0]
    assert row["record_type"] == "table_row"
    assert row["table_row"]["cells"]
    assert row["derivation"] == TABLE_ROW_DERIVATION
