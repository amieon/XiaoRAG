from __future__ import annotations

import hashlib
from copy import deepcopy
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from doc_parser.table_structure import parse_table_text
from hybrid_retrieval.index import build_index, load_manifest
from hybrid_retrieval.milvus_store import store_dense_milvus
from hybrid_retrieval.pgvector_store import store_dense_index
from hybrid_retrieval.search_corpus import prepare_search_corpus


def build(units, parents, embedder, index_dir, *, assets=None):
    """测试入口：导出层先准备语料（派生＋向量＋BM25），索引层再装配。"""
    corpus = index_dir.parent / (index_dir.name + "-corpus")
    prepare_search_corpus(units, parents, embedder=embedder, output=corpus, assets=assets)
    return build_index(corpus, index_dir)


HTML = (
    "<table><thead><tr><th>名称</th><th>数量</th></tr></thead>"
    "<tbody><tr><td>甲</td><td>3</td></tr></tbody></table>"
)


class TinyEmbedder:
    model_id = "tiny-test"

    def encode(self, texts):
        return np.asarray([[1.0, 0.0] for _ in texts], dtype=np.float32)


def _unit():
    return {
        "schema_version": "retrieval-unit.v1", "unit_id": "u1", "source_chunk_id": "c1",
        "document_id": "doc1", "parent_id": "p1",
        "embedding_text": "第一章\n\n" + HTML, "body_text": HTML,
        "context_prefix": "第一章", "title_path": ["第一章"], "clause_path": [],
        "content_kinds": ["table"], "asset_refs": [], "quality_status": "pass",
        "quality": {"status": "pass"},
        "source_refs": [{"block_id": "b1", "page_number": 1}], "native_refs": [],
        "page_numbers": [1],
        "security": {"classification": "internal", "allowed_principals": ["group:dev"]},
        "provenance": {"producer": "chapter_tree"},
        "content_hash": hashlib.sha256(("第一章\n\n" + HTML).encode("utf-8")).hexdigest(),
        "block_metadata": [{
            "block_id": "b1", "kind": "table",
            "metadata": {"table_structure": parse_table_text(HTML)},
        }],
    }


def _index(tmp_path, *, with_table=True):
    units = [_unit()] if with_table else []
    if not with_table:
        plain = _unit()
        plain["block_metadata"] = [{"block_id": "b1", "kind": "table", "metadata": {}}]
        units = [plain]
    return build(units, [], TinyEmbedder(), tmp_path / "index")


def test_healthy_index_with_table_rows_loads(tmp_path):
    manifest = _index(tmp_path)
    assert manifest["table_row_count"] == 1
    assert load_manifest(tmp_path / "index")["table_row_count"] == 1


def test_missing_table_rows_file_fails_closed(tmp_path):
    _index(tmp_path)
    (tmp_path / "index" / "table-rows.jsonl").unlink()
    with pytest.raises(ValueError, match="index_table_rows_missing"):
        load_manifest(tmp_path / "index")


def test_table_row_count_mismatch_fails_closed(tmp_path):
    _index(tmp_path)
    path = tmp_path / "index" / "table-rows.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    path.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="index_table_row_count_mismatch"):
        load_manifest(tmp_path / "index")
    path.write_text(json.dumps(rows[0], ensure_ascii=False) + "\n", encoding="utf-8")


def test_foreign_schema_in_table_rows_fails_closed(tmp_path):
    _index(tmp_path)
    path = tmp_path / "index" / "table-rows.jsonl"
    row = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
    row["schema_version"] = "retrieval-unit.v1"
    path.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="index_table_rows_schema_invalid"):
        load_manifest(tmp_path / "index")


def test_pgvector_import_rejects_table_rows_with_a_specific_reason(tmp_path):
    _index(tmp_path)
    with pytest.raises(ValueError, match="pgvector_table_row_search_not_supported_use_local_dense"):
        store_dense_index(
            tmp_path / "index", dsn="postgresql://user@127.0.0.1:1/none", schema="exp01",
        )


def test_milvus_import_rejects_table_rows_with_a_specific_reason(tmp_path):
    _index(tmp_path)
    with pytest.raises(ValueError, match="milvus_table_row_search_not_supported_use_local_dense"):
        store_dense_milvus(
            tmp_path / "index", uri=str(tmp_path / "milvus.db"), collection="exp01",
        )


def test_index_without_table_rows_still_loads_and_keeps_counts_consistent(tmp_path):
    manifest = _index(tmp_path, with_table=False)
    assert manifest["table_row_count"] == 0
    assert load_manifest(tmp_path / "index")["search_record_count"] == 1
