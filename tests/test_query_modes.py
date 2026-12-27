from __future__ import annotations

import hashlib
import os
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hybrid_retrieval.hybrid import LocalBm25Session, PgvectorDenseSession
from hybrid_retrieval.index import build_index
from hybrid_retrieval.search_corpus import prepare_search_corpus


def build(units, parents, embedder, index_dir, *, assets=None):
    """测试入口：导出层先准备语料（派生＋向量＋BM25），索引层再装配。"""
    corpus = index_dir.parent / (index_dir.name + "-corpus")
    prepare_search_corpus(units, parents, embedder=embedder, output=corpus, assets=assets)
    return build_index(corpus, index_dir)


class TinyEmbedder:
    model_id = "tiny-query-mode-model"

    def encode(self, texts):
        return np.asarray([[1.0, 0.0] for _ in texts], dtype=np.float32)


def unit(uid, text):
    return {
        "schema_version": "retrieval-unit.v1", "unit_id": uid,
        "document_id": "doc1", "parent_id": "p1",
        "embedding_text": text, "body_text": text,
        "title_path": ["第一章"], "clause_path": [],
        "source_refs": [{"block_id": "b1", "page_number": 1}],
        "page_numbers": [1], "security": {"classification": "internal"},
        "content_hash": hashlib.sha256(text.encode("utf-8")).hexdigest(),
    }


class FakeConnection:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def namespace():
    return runpy.run_path(str(ROOT / "scripts" / "debug" / "query_pgvector_hybrid.py"))


def test_bm25_session_needs_no_database_or_embedding_model(tmp_path):
    index_dir = tmp_path / "index"
    build([unit("a", "增量更新"), unit("b", "无关内容")], [], TinyEmbedder(), index_dir)
    with patch("hybrid_retrieval.hybrid._connect", side_effect=AssertionError("database used")), \
            patch("hybrid_retrieval.hybrid.SentenceTransformerEmbedder", side_effect=AssertionError("model loaded")):
        session = LocalBm25Session(index_dir)
        hits = session.search("增量", top_k=10)
    assert len(hits) == 1
    assert hits[0]["mode"] == "bm25" and hits[0]["unit_id"] == "a"
    assert hits[0]["body_text"] == "增量更新" and "增量" in hits[0]["matched_tokens"]


def test_dense_session_reuses_model_and_needs_no_local_index():
    model_calls, query_calls = [], []

    def fake_model(model_id, **options):
        model_calls.append((model_id, options))
        return TinyEmbedder()

    def fake_query(dsn, schema, query, *, embedder, top_k):
        query_calls.append((dsn, schema, query, embedder, top_k))
        return []

    with patch("hybrid_retrieval.hybrid._connect", return_value=FakeConnection()), \
            patch("hybrid_retrieval.hybrid.load_stored_manifest", return_value={
                "embedding_model": TinyEmbedder.model_id,
            }), \
            patch("hybrid_retrieval.hybrid.SentenceTransformerEmbedder", side_effect=fake_model), \
            patch("hybrid_retrieval.hybrid.query_dense_pgvector", side_effect=fake_query):
        session = PgvectorDenseSession(dsn="secret", schema="retrieval_exp01", device="cuda")
        session.search("第一次", top_k=10)
        session.search("第二次", top_k=5)
    assert len(model_calls) == 1
    assert [call[-1] for call in query_calls] == [10, 5]
    assert all(call[0] == "secret" for call in query_calls)


@pytest.mark.parametrize("mode", ["dense", "bm25"])
def test_single_channel_interactive_does_not_pass_rrf_parameters(mode, capsys):
    ns = namespace()
    calls = []

    class Session:
        schema = "retrieval_exp01"
        model_id = "tiny-model"
        unit_count = 2

        def search(self, query, **options):
            calls.append((query, options))
            item = unit("a", "增量更新")
            return [{
                **item, "mode": mode, "rank": 1, "score": 0.9,
                "cosine_distance": 0.1 if mode == "dense" else None,
                "matched_tokens": ["增量"] if mode == "bm25" else [],
            }]

    with patch("builtins.input", side_effect=["增量", "q"]):
        ns["interactive_search"](
            Session(), mode=mode, top_k=10, candidate_k=50, rrf_k=60,
            dense_weight=1.0, bm25_weight=1.0,
        )
    output = capsys.readouterr().out
    assert calls == [("增量", {"top_k": 10})]
    assert "score=0.900000" in output and "增量更新" in output
    assert "rrf_score=" not in output and "dense: rank=" not in output


@pytest.mark.parametrize("mode,expected_session,needs_reranker", [
    ("dense", "dense", False),
    ("bm25", "bm25", False),
    ("rrf", "hybrid", False),
    ("rrf-rerank", "hybrid", True),
])
def test_main_routes_each_mode_to_only_its_required_components(
    mode, expected_session, needs_reranker,
):
    ns = namespace()
    calls = []

    class FakeSession:
        def __init__(self, *args, **kwargs):
            pass

    def dense_session(*args, **kwargs):
        calls.append("dense")
        return FakeSession()

    def bm25_session(*args, **kwargs):
        calls.append("bm25")
        return FakeSession()

    def hybrid_session(*args, **kwargs):
        calls.append("hybrid")
        return FakeSession()

    class FakeReranker:
        def __init__(self, *args, **kwargs):
            calls.append("reranker")

    def fake_interactive(session, **options):
        calls.append(("interactive", options["mode"], options["reranker"] is not None))

    argv = ["query_pgvector_hybrid.py", "--mode", mode]
    if mode != "dense":
        argv += ["--index", "unused-index"]
    if mode != "bm25":
        argv += ["--schema", "retrieval_exp01"]
    if needs_reranker:
        argv += ["--rerank-model", "models/fake-reranker"]
    replacements = {
        "PgvectorDenseSession": dense_session,
        "LocalBm25Session": bm25_session,
        "PgvectorHybridSession": hybrid_session,
        "CrossEncoderReranker": FakeReranker,
        "interactive_search": fake_interactive,
    }
    env = {"PGVECTOR_DSN": "secret"} if mode != "bm25" else {}
    with patch.dict(ns["main"].__globals__, replacements), \
            patch.object(sys, "argv", argv), patch.dict(os.environ, env, clear=True):
        ns["main"]()
    assert expected_session in calls
    assert ("reranker" in calls) is needs_reranker
    assert ("interactive", mode, needs_reranker) in calls
    if mode == "dense":
        assert "bm25" not in calls and "hybrid" not in calls
    if mode == "bm25":
        assert "dense" not in calls and "hybrid" not in calls


@pytest.mark.parametrize("argv,expected_error", [
    (["query_pgvector_hybrid.py", "--mode", "bm25"], "--index_required_for_bm25_mode"),
    (["query_pgvector_hybrid.py", "--mode", "dense", "--schema", "s"], "PGVECTOR_DSN_required"),
    (["query_pgvector_hybrid.py", "--mode", "rrf-rerank", "--index", "i", "--schema", "s"], "--rerank-model_required"),
])
def test_main_rejects_missing_mode_requirements(argv, expected_error, capsys):
    ns = namespace()
    with patch.object(sys, "argv", argv), patch.dict(os.environ, {}, clear=True), \
            pytest.raises(SystemExit):
        ns["main"]()
    assert expected_error in capsys.readouterr().err


def test_baseline_rerank_model_without_mode_still_selects_rrf_rerank():
    ns = namespace()
    selected = []

    class FakeSession:
        def __init__(self, *args, **kwargs):
            pass

    class FakeReranker:
        def __init__(self, *args, **kwargs):
            pass

    def fake_interactive(session, **options):
        selected.append(options["mode"])

    argv = [
        "query_pgvector_hybrid.py", "--index", "unused-index",
        "--schema", "retrieval_exp01", "--rerank-model", "models/fake-reranker",
    ]
    replacements = {
        "PgvectorHybridSession": FakeSession,
        "CrossEncoderReranker": FakeReranker,
        "interactive_search": fake_interactive,
    }
    with patch.dict(ns["main"].__globals__, replacements), patch.object(sys, "argv", argv), \
            patch.dict(os.environ, {"PGVECTOR_DSN": "secret"}, clear=True):
        ns["main"]()
    assert selected == ["rrf-rerank"]
