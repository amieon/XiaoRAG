from __future__ import annotations

from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hybrid_retrieval.noise import demote_boilerplate_hits, learn_boilerplate_lines
from hybrid_retrieval.reranking import CrossEncoderReranker, rerank_rrf_hits


def hit(uid, rrf_rank, text):
    return {
        "unit_id": uid, "document_id": "doc1", "parent_id": "p1",
        "text": text, "body_text": text, "rank": rrf_rank,
        "rrf_score": 0.03, "dense_rank": rrf_rank, "dense_score": 0.5,
        "dense_contribution": 0.015, "bm25_rank": None,
        "bm25_score": None, "bm25_contribution": 0.0,
    }


def test_cross_encoder_is_offline_by_default_and_download_is_opt_in(monkeypatch):
    calls = []

    class FakeCrossEncoder:
        def __init__(self, model_id, **options):
            calls.append((model_id, options))

    monkeypatch.setitem(
        sys.modules, "sentence_transformers",
        SimpleNamespace(CrossEncoder=FakeCrossEncoder),
    )
    CrossEncoderReranker("models/bge-reranker-base", device="cuda", max_length=512)
    assert calls[-1] == ("models/bge-reranker-base", {
        "device": "cuda", "max_length": 512, "local_files_only": True,
    })
    CrossEncoderReranker("BAAI/bge-reranker-base", allow_download=True)
    assert calls[-1][1]["local_files_only"] is False


def test_cross_encoder_pair_scoring_uses_batches_and_scalar_scores():
    calls = []

    class FakeModel:
        def predict(self, pairs, **options):
            calls.append((pairs, options))
            return np.asarray([[0.25], [-1.5]])

    reranker = CrossEncoderReranker.__new__(CrossEncoderReranker)
    reranker.batch_size = 8
    reranker._model = FakeModel()
    scores = reranker.score_pairs("查询", ["正文甲", "正文乙"])
    assert scores.tolist() == [0.25, -1.5]
    assert calls == [([["查询", "正文甲"], ["查询", "正文乙"]], {
        "batch_size": 8, "convert_to_numpy": True, "show_progress_bar": False,
    })]


def test_rerank_sorts_by_score_and_preserves_rrf_rank():
    class FakeReranker:
        model_id = "fake-reranker"

        def score_pairs(self, query, documents):
            assert query == "保密"
            assert documents == ["保密规定", "香料用途"]
            return np.asarray([-2.0, 1.25])

    hits = rerank_rrf_hits(
        "保密", [hit("a", 1, "保密规定"), hit("b", 2, "香料用途")],
        reranker=FakeReranker(), top_k=2,
    )
    assert [row["unit_id"] for row in hits] == ["b", "a"]
    assert hits[0]["rerank_score"] == 1.25
    assert hits[0]["rrf_rank"] == 2 and hits[0]["rerank_rank"] == 1
    assert hits[0]["rank"] == 1 and hits[0]["mode"] == "hybrid_rrf_cross_encoder"
    assert hits[1]["rrf_rank"] == 1 and hits[1]["rerank_rank"] == 2


def test_rerank_rejects_duplicate_units_and_nonfinite_scores():
    class BadReranker:
        def score_pairs(self, query, documents):
            return np.asarray([np.nan])

    with pytest.raises(ValueError, match="duplicate_unit_id"):
        rerank_rrf_hits(
            "查询", [hit("a", 1, "甲"), hit("a", 2, "乙")], reranker=BadReranker(),
        )
    with pytest.raises(ValueError, match="nonfinite"):
        rerank_rrf_hits("查询", [hit("a", 1, "甲")], reranker=BadReranker())


def test_boilerplate_demotion_is_after_rerank_and_preserves_all_candidates():
    units = [
        {"schema_version": "retrieval-unit.v1", "document_id": "doc1",
         "body_text": "Source: Repeated Survey Footer", "page_numbers": [page]}
        for page in (1, 2, 3)
    ]
    units.append({
        "schema_version": "retrieval-unit.v1", "document_id": "doc1",
        "body_text": "Source: Unique Evidence Institute\nYear | Value\n2024 | 42",
        "page_numbers": [4],
    })
    units.append({
        "schema_version": "retrieval-unit.v1", "document_id": "doc1",
        "body_text": "跨页合并单元的有效正文不能被当成样板", "page_numbers": [5, 6],
    })
    repeated = learn_boilerplate_lines(units)
    assert repeated == {"doc1": {"source: repeated survey footer"}}
    rows = [
        hit("footer", 1, "Source: Repeated Survey Footer"),
        hit("evidence", 2, "Source: Unique Evidence Institute\nYear | Value\n2024 | 42"),
        hit("other", 3, "普通正文"),
    ]

    class FakeReranker:
        model_id = "fake"

        def score_pairs(self, query, documents):
            return np.asarray([3.0, 2.0, 1.0])

    reranked = rerank_rrf_hits("调查", rows, reranker=FakeReranker(), top_k=3)
    final = demote_boilerplate_hits("调查", reranked, repeated=repeated, top_k=3)
    assert [row["unit_id"] for row in final] == ["evidence", "other", "footer"]
    assert final[-1]["rrf_rank"] == 1 and final[-1]["rerank_rank"] == 1
    assert final[-1]["pre_demotion_rank"] == 1 and final[-1]["final_rank"] == 3
    assert final[0]["boilerplate_demoted"] is False
    # 不删除证据；用户明确问来源时也完全保持 CE 顺序。
    assert len(final) == 3
    untouched = demote_boilerplate_hits("What is the source?", reranked, repeated=repeated)
    assert [row["unit_id"] for row in untouched] == ["footer", "evidence", "other"]
    named = demote_boilerplate_hits(
        "How many people in the Repeated Survey Footer?", reranked, repeated=repeated,
    )
    assert named[0]["unit_id"] == "footer" and named[0]["boilerplate_demoted"] is False


def test_interactive_uses_rrf_top30_before_final_reranked_top10(capsys):
    namespace = runpy.run_path(str(ROOT / "scripts" / "debug" / "query_pgvector_hybrid.py"))

    class Session:
        schema = "retrieval_exp01"
        model_id = "tiny-embedding"

        def search(self, query, **options):
            assert query == "保密"
            assert options["top_k"] == 30
            return [hit("a", 1, "保密规定")]

    class Reranker:
        model_id = "tiny-reranker"

        def score_pairs(self, query, documents):
            return np.asarray([2.5])

    with patch("builtins.input", side_effect=["保密", "q"]):
        namespace["interactive_search"](
            Session(), top_k=10, candidate_k=50, rrf_k=60,
            dense_weight=1.0, bm25_weight=1.0,
            reranker=Reranker(), rerank_k=30,
        )
    output = capsys.readouterr().out
    assert "RRF Top-30 → tiny-reranker 重排 → Top-10" in output
    assert "Cross-Encoder 重排后" in output
    assert "rerank_score=2.500000" in output and "rrf_rank=1" in output
    assert "保密规定" in output and "已退出" in output
