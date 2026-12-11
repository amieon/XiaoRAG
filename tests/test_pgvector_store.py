from __future__ import annotations

import hashlib
import json
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hybrid_retrieval.index import build_index
from hybrid_retrieval.pgvector_store import (
    query_dense_pgvector, store_dense_index, validate_schema_name,
)
from hybrid_retrieval.search_corpus import prepare_search_corpus


def build(units, parents, embedder, index_dir, *, assets=None, asset_root=None):
    """测试入口：导出层先准备语料（派生＋向量＋BM25），索引层再装配。"""
    corpus = index_dir.parent / (index_dir.name + "-corpus")
    prepare_search_corpus(
        units, parents, embedder=embedder, output=corpus, assets=assets, asset_root=asset_root,
    )
    return build_index(corpus, index_dir)


class TinyEmbedder:
    model_id = "tiny-pgvector-test-model"

    def encode(self, texts):
        values = {
            "增量更新": [1.0, 0.0], "版本快照": [0.0, 1.0], "增量": [1.0, 0.0],
        }
        return np.asarray([values[text] for text in texts], dtype=np.float32)


def unit(uid, text):
    return {
        "schema_version": "retrieval-unit.v1", "unit_id": uid, "document_id": "doc1",
        "parent_id": "chapter_tree:doc1:p1", "embedding_text": text, "body_text": text,
        "title_path": ["第一章"], "clause_path": [],
        "source_refs": [{"block_id": "b1", "page_number": 1}], "page_numbers": [1],
        "security": {"classification": "internal", "allowed_principals": ["group:dev"]},
        "content_hash": hashlib.sha256(text.encode("utf-8")).hexdigest(),
    }


class FakeCursor:
    def __init__(self, owner):
        self.owner = owner

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def execute(self, sql, params=None):
        self.owner.calls.append((sql, params))
        if sql.lstrip().startswith("SELECT value"):
            self.owner.one = (self.owner.manifest,)
        elif sql.lstrip().startswith("SELECT unit_id"):
            self.owner.rows = self.owner.result_rows

    def executemany(self, sql, rows):
        self.owner.batch_sql = sql
        self.owner.batches.append(list(rows))

    def fetchone(self):
        return self.owner.one

    def fetchall(self):
        return self.owner.rows


class FakeConnection:
    def __init__(self, manifest=None, result_rows=None):
        self.calls, self.batches = [], []
        self.manifest, self.result_rows = manifest, result_rows or []
        self.one, self.rows = None, []
        self.batch_sql = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def cursor(self):
        return FakeCursor(self)


def make_index(tmp_path):
    output = tmp_path / "index"
    build([
        unit("chapter_tree:doc1:c1", "增量更新"),
        unit("chapter_tree:doc1:c2", "版本快照"),
    ], [], TinyEmbedder(), output)
    return output


def test_store_copies_existing_dense_without_model_or_dsn_leak(tmp_path):
    connection = FakeConnection()
    with patch("hybrid_retrieval.pgvector_store._connect", return_value=connection) as connect:
        result = store_dense_index(make_index(tmp_path), dsn="postgresql://secret", schema="retrieval_exp01")
    connect.assert_called_once_with("postgresql://secret")
    assert result["unit_count"] == 2
    assert result["exact_cosine_search"] is True
    assert "secret" not in json.dumps(result)
    assert any(call[0].startswith('CREATE SCHEMA "retrieval_exp01"') for call in connection.calls)
    assert len(connection.batches) == 1 and len(connection.batches[0]) == 2
    assert "embedding vector(2)" in connection.calls[2][0]


def test_caption_proxy_index_is_rejected_before_database_write(tmp_path):
    index = make_index(tmp_path)
    manifest_path = index / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["searchable_asset_count"] = 1
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with patch("hybrid_retrieval.pgvector_store._connect", side_effect=AssertionError("不应连接数据库")):
        with pytest.raises(ValueError, match="asset_caption_search_not_supported_use_local_dense"):
            store_dense_index(index, dsn="postgresql://secret", schema="retrieval_exp01")


def test_query_uses_cosine_distance_and_restores_unit_fields():
    manifest = {
        "storage_backend": "pgvector", "schema": "retrieval_exp01",
        "embedding_model": TinyEmbedder.model_id, "embedding_dimension": 2,
    }
    source = unit("chapter_tree:doc1:c1", "增量更新")
    row = (
        source["unit_id"], source["document_id"], source["parent_id"], source["embedding_text"],
        source["body_text"], source["title_path"], source["clause_path"], source["source_refs"],
        source["page_numbers"], source["security"], 0.0,
    )
    connection = FakeConnection(manifest, [row])
    with patch("hybrid_retrieval.pgvector_store._connect", return_value=connection):
        hits = query_dense_pgvector("dsn", "retrieval_exp01", "增量", embedder=TinyEmbedder(), top_k=1)
    assert hits[0]["unit_id"] == source["unit_id"]
    assert hits[0]["score"] == 1.0 and hits[0]["cosine_distance"] == 0.0
    assert hits[0]["parent_id"] == source["parent_id"]
    query_sql = [call for call in connection.calls if call[0].lstrip().startswith("SELECT unit_id")][0]
    assert "ORDER BY embedding <=> %s::vector ASC, unit_id ASC" in query_sql[0]
    assert query_sql[1][-1] == 1


def test_schema_identifier_and_model_mismatch_fail_closed():
    with pytest.raises(ValueError, match="schema"):
        validate_schema_name('bad"; DROP TABLE public.units; --')
    connection = FakeConnection({
        "storage_backend": "pgvector", "schema": "retrieval_exp01",
        "embedding_model": "another-model", "embedding_dimension": 2,
    })
    with patch("hybrid_retrieval.pgvector_store._connect", return_value=connection):
        with pytest.raises(ValueError, match="model_mismatch"):
            query_dense_pgvector("dsn", "retrieval_exp01", "增量", embedder=TinyEmbedder())


def test_interactive_top10_loads_model_once_and_never_prints_dsn(capsys):
    namespace = runpy.run_path(str(ROOT / "scripts" / "debug" / "query_pgvector_top10.py"))
    function_globals = namespace["interactive_search"].__globals__
    connection = FakeConnection()
    model_calls, query_calls = [], []
    fake_embedder = object()

    def fake_embedder_factory(model_id, **options):
        model_calls.append((model_id, options))
        return fake_embedder

    def fake_query(dsn, schema, query, *, embedder, top_k):
        query_calls.append((dsn, schema, query, embedder, top_k))
        source = unit("chapter_tree:doc1:c1", "增量更新")
        return [{
            **source, "rank": 1, "score": 0.98, "cosine_distance": 0.02,
            "text": source["embedding_text"],
        }]

    replacements = {
        "_connect": lambda dsn: connection,
        "load_stored_manifest": lambda connection, schema: {
            "embedding_model": TinyEmbedder.model_id,
        },
        "SentenceTransformerEmbedder": fake_embedder_factory,
        "query_dense_pgvector": fake_query,
    }
    with patch.dict(function_globals, replacements), patch(
        "builtins.input", side_effect=["增量", "q"],
    ):
        namespace["interactive_search"](
            dsn="secret-dsn", schema="retrieval_exp01", top_k=10,
            device="cuda", batch_size=16,
        )
    output = capsys.readouterr().out
    assert model_calls == [(TinyEmbedder.model_id, {"device": "cuda", "batch_size": 16})]
    assert query_calls == [(
        "secret-dsn", "retrieval_exp01", "增量", fake_embedder, 10,
    )]
    assert "Top-10" in output and "[1] score=0.980000" in output
    assert "增量更新" in output and "已退出" in output
    assert "secret-dsn" not in output


def test_query_filters_authorized_ids_before_database_top_k():
    manifest = {
        "storage_backend": "pgvector", "schema": "retrieval_exp01",
        "embedding_model": TinyEmbedder.model_id, "embedding_dimension": 2,
    }
    connection = FakeConnection(manifest)
    with patch("hybrid_retrieval.pgvector_store._connect", return_value=connection):
        assert query_dense_pgvector(
            "dsn", "retrieval_exp01", "增量", embedder=TinyEmbedder(), top_k=3,
            allowed_unit_ids={"unit-b", "unit-a"},
        ) == []
    query_sql = [call for call in connection.calls if call[0].lstrip().startswith("SELECT unit_id")][0]
    assert "WHERE unit_id = ANY(%s)" in query_sql[0]
    assert query_sql[0].index("WHERE unit_id") < query_sql[0].index("ORDER BY")
    assert query_sql[1][1] == ["unit-a", "unit-b"]
    assert query_sql[1][2] == query_sql[1][0]
    assert query_sql[1][-1] == 3


def test_empty_authorized_ids_return_before_opening_database():
    with patch("hybrid_retrieval.pgvector_store._connect", side_effect=AssertionError("不应连接数据库")):
        assert query_dense_pgvector(
            "dsn", "retrieval_exp01", "增量", embedder=TinyEmbedder(), allowed_unit_ids=set(),
        ) == []
