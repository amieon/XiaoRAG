from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hybrid_retrieval.hybrid import LocalDenseHybridSession
from hybrid_retrieval.index import build_index
from hybrid_retrieval.search_corpus import prepare_search_corpus


class TinyEmbedder:
    model_id = "tiny-local-dense-model"

    def encode(self, texts):
        # 所有正文同分，dense 排序退化为 unit_id 顺序，便于断言。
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


def build(units, index_dir):
    corpus = index_dir.parent / (index_dir.name + "-corpus")
    prepare_search_corpus(units, [], embedder=TinyEmbedder(), output=corpus)
    return build_index(corpus, index_dir)


def session(index_dir):
    with patch(
        "hybrid_retrieval.hybrid.SentenceTransformerEmbedder", return_value=TinyEmbedder(),
    ):
        return LocalDenseHybridSession(index_dir, device="cpu")


def test_dense_channel_contributes_units_bm25_misses(tmp_path):
    index_dir = tmp_path / "index"
    build([unit("a", "增量更新"), unit("b", "完全无关的内容")], index_dir)
    hits = session(index_dir).search("增量", top_k=5, candidate_k=5)
    by_id = {hit["unit_id"]: hit for hit in hits}
    # b 不含查询词，只能来自 dense；两路都命中的 a 排在前面。
    assert [hit["unit_id"] for hit in hits] == ["a", "b"]
    assert by_id["a"]["mode"] == "hybrid_rrf"
    assert by_id["a"]["dense_rank"] is not None and by_id["a"]["bm25_rank"] is not None
    assert by_id["b"]["dense_rank"] is not None and by_id["b"]["bm25_rank"] is None
    assert by_id["b"]["page_numbers"] == [1]
    assert by_id["b"]["document_id"] == "doc1" and by_id["b"]["parent_id"] == "p1"


def test_allowed_unit_ids_restrict_both_channels(tmp_path):
    index_dir = tmp_path / "index"
    build([unit("a", "增量更新"), unit("b", "完全无关的内容")], index_dir)
    hits = session(index_dir).search(
        "增量", top_k=5, candidate_k=5, allowed_unit_ids={"b"},
    )
    assert [hit["unit_id"] for hit in hits] == ["b"]


def test_missing_dense_artifacts_fail_closed(tmp_path):
    index_dir = tmp_path / "index"
    build([unit("a", "增量更新")], index_dir)
    (index_dir / "embeddings.npy").unlink()
    with pytest.raises(ValueError, match="hybrid_local_dense_artifacts_missing"):
        session(index_dir)


def test_units_without_vectors_fail_closed(tmp_path):
    index_dir = tmp_path / "index"
    build([unit("a", "增量更新"), unit("b", "完全无关的内容")], index_dir)
    ids_path = index_dir / "embedding-unit-ids.json"
    ids = json.loads(ids_path.read_text(encoding="utf-8"))
    keep = [index for index, unit_id in enumerate(ids) if unit_id == "a"]
    vectors = np.load(index_dir / "embeddings.npy", allow_pickle=False)
    np.save(index_dir / "embeddings.npy", vectors[keep], allow_pickle=False)
    ids_path.write_text(json.dumps([ids[index] for index in keep]), encoding="utf-8")
    with pytest.raises(ValueError, match="hybrid_local_dense_missing_unit_vectors:b"):
        session(index_dir)


def test_unit_id_count_mismatch_fails_closed(tmp_path):
    index_dir = tmp_path / "index"
    build([unit("a", "增量更新"), unit("b", "完全无关的内容")], index_dir)
    ids_path = index_dir / "embedding-unit-ids.json"
    ids = json.loads(ids_path.read_text(encoding="utf-8"))
    ids_path.write_text(json.dumps(ids[:1]), encoding="utf-8")
    with pytest.raises(
        ValueError, match="hybrid_local_dense_unit_ids_do_not_match_embeddings",
    ):
        session(index_dir)
