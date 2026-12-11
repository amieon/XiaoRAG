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

from hybrid_retrieval.hybrid import PgvectorHybridSession, fuse_rrf
from hybrid_retrieval.index import build_index
from hybrid_retrieval.search_corpus import prepare_search_corpus


def build(units, parents, embedder, index_dir, *, assets=None):
    """测试入口：导出层先准备语料（派生＋向量＋BM25），索引层再装配。"""
    corpus = index_dir.parent / (index_dir.name + "-corpus")
    prepare_search_corpus(units, parents, embedder=embedder, output=corpus, assets=assets)
    return build_index(corpus, index_dir)


def unit(uid, text):
    return {
        "schema_version": "retrieval-unit.v1", "unit_id": uid, "document_id": "doc1",
        "parent_id": "chapter_tree:doc1:p1", "embedding_text": text, "body_text": text,
        "title_path": ["第一章"], "clause_path": [],
        "source_refs": [{"block_id": "b1", "page_number": 1}], "page_numbers": [1],
        "security": {"classification": "internal", "allowed_principals": ["group:dev"]},
        "content_hash": hashlib.sha256(text.encode("utf-8")).hexdigest(),
    }


def dense_hit(item, rank, score):
    return {
        **item, "rank": rank, "score": score, "cosine_distance": 1.0 - score,
        "text": item["embedding_text"],
    }


class TinyEmbedder:
    model_id = "tiny-hybrid-test-model"

    def encode(self, texts):
        values = {"增量更新": [1.0, 0.0], "版本快照": [0.0, 1.0], "无关内容": [0.0, 1.0]}
        return np.asarray([values[text] for text in texts], dtype=np.float32)


class FakeConnection:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def test_rrf_combines_reciprocal_ranks_and_preserves_raw_scores():
    a = unit("a", "增量更新")
    b = unit("b", "版本快照")
    c = unit("c", "只在关键词路出现")
    hits = fuse_rrf(
        [dense_hit(a, 1, 0.9), dense_hit(b, 2, 0.8)],
        [{**b, "rank": 1, "score": 7.0, "matched_tokens": ["版本"]},
         {**c, "rank": 2, "score": 4.0, "matched_tokens": ["关键"]}],
        top_k=3, candidate_k=50, rrf_k=60,
    )
    assert [hit["unit_id"] for hit in hits] == ["b", "a", "c"]
    assert hits[0]["rrf_score"] == pytest.approx(1 / 61 + 1 / 62)
    assert hits[0]["dense_rank"] == 2 and hits[0]["bm25_rank"] == 1
    assert hits[0]["dense_score"] == 0.8 and hits[0]["bm25_score"] == 7.0
    assert hits[1]["bm25_rank"] is None and hits[1]["bm25_contribution"] == 0
    assert hits[2]["dense_rank"] is None and hits[2]["matched_tokens"] == ["关键"]


def test_rrf_weights_validation_duplicates_and_version_mismatch():
    a = unit("a", "增量更新")
    weighted = fuse_rrf(
        [], [{**a, "rank": 1, "score": 3.0}],
        top_k=1, candidate_k=1, rrf_k=10, bm25_weight=2.0,
    )
    assert weighted[0]["rrf_score"] == pytest.approx(2 / 11)
    with pytest.raises(ValueError, match="positive_weight"):
        fuse_rrf([], [], dense_weight=0, bm25_weight=0)
    with pytest.raises(ValueError, match="candidate_k"):
        fuse_rrf([], [], top_k=10, candidate_k=5)
    with pytest.raises(ValueError, match="duplicate_dense"):
        fuse_rrf([dense_hit(a, 1, 0.9), dense_hit(a, 2, 0.8)], [])
    changed = {**a, "parent_id": "another-version"}
    with pytest.raises(ValueError, match="version_mismatch"):
        fuse_rrf([dense_hit(a, 1, 0.9)], [{**changed, "rank": 1, "score": 2.0}])


def test_pgvector_session_reuses_model_and_hydrates_bm25_units(tmp_path):
    index_dir = tmp_path / "index"
    items = [unit("a", "增量更新"), unit("b", "版本快照")]
    build(items, [], TinyEmbedder(), index_dir)
    local_manifest = json.loads((index_dir / "manifest.json").read_text(encoding="utf-8"))
    stored_manifest = {
        **local_manifest, "storage_backend": "pgvector", "schema": "retrieval_exp01",
    }
    model_calls, query_calls = [], []

    def fake_model(model_id, **options):
        model_calls.append((model_id, options))
        return TinyEmbedder()

    def fake_dense(dsn, schema, query, *, embedder, top_k):
        query_calls.append((dsn, schema, query, embedder, top_k))
        return [dense_hit(items[0], 1, 0.9)]

    with patch("hybrid_retrieval.hybrid._connect", return_value=FakeConnection()), \
            patch("hybrid_retrieval.hybrid.load_stored_manifest", return_value=stored_manifest), \
            patch("hybrid_retrieval.hybrid.SentenceTransformerEmbedder", side_effect=fake_model), \
            patch("hybrid_retrieval.hybrid.query_dense_pgvector", side_effect=fake_dense):
        session = PgvectorHybridSession(
            index_dir, dsn="secret-dsn", schema="retrieval_exp01", device="cuda",
        )
        first = session.search("增量更新")
        second = session.search("增量更新")
    assert first[0]["unit_id"] == "a" and second[0]["unit_id"] == "a"
    assert first[0]["dense_rank"] == 1 and first[0]["bm25_rank"] == 1
    assert first[0]["rrf_score"] == pytest.approx(2 / 61)
    assert first[0]["body_text"] == "增量更新"
    assert model_calls == [(TinyEmbedder.model_id, {"device": "cuda", "batch_size": 16})]
    assert len(query_calls) == 2 and query_calls[0][-1] == 50
    assert "secret-dsn" not in json.dumps(first, ensure_ascii=False)


def test_pgvector_session_rejects_mismatched_index_version(tmp_path):
    index_dir = tmp_path / "index"
    build([unit("a", "增量更新")], [], TinyEmbedder(), index_dir)
    with patch("hybrid_retrieval.hybrid._connect", return_value=FakeConnection()), \
            patch("hybrid_retrieval.hybrid.load_stored_manifest", return_value={
                "embedding_model": "another-model", "embedding_dimension": 2, "unit_count": 1,
            }):
        with pytest.raises(ValueError, match="manifest_mismatch"):
            PgvectorHybridSession(index_dir, dsn="dsn", schema="retrieval_exp01")


def test_hybrid_interactive_cli_passes_parameters_and_prints_contributions(capsys):
    namespace = runpy.run_path(str(ROOT / "scripts" / "debug" / "query_pgvector_hybrid.py"))

    class Session:
        schema = "retrieval_exp01"
        model_id = "tiny-model"

        def search(self, query, **options):
            assert query == "增量"
            assert options == {
                "top_k": 10, "candidate_k": 50, "rrf_k": 60,
                "dense_weight": 1.0, "bm25_weight": 1.0,
            }
            item = unit("a", "增量更新")
            return [{
                **item, "rank": 1, "rrf_score": 2 / 61,
                "dense_rank": 1, "dense_score": 0.9, "dense_contribution": 1 / 61,
                "bm25_rank": 1, "bm25_score": 3.0, "bm25_contribution": 1 / 61,
                "matched_tokens": ["增量"],
            }]

    with patch("builtins.input", side_effect=["增量", "q"]):
        namespace["interactive_search"](
            Session(), top_k=10, candidate_k=50, rrf_k=60,
            dense_weight=1.0, bm25_weight=1.0,
        )
    output = capsys.readouterr().out
    assert "RRF k=60" in output and "dense: rank=1" in output
    assert "bm25: rank=1" in output and "BM25 命中词: 增量" in output
    assert "增量更新" in output and "已退出" in output
