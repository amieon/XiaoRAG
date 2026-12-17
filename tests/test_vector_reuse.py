"""导出层向量复用：显式来源命中内容寻址路径即复用，不再重新编码。"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hybrid_retrieval.embedding import attach_content_addressed_vectors, text_content_hash


class RecordingEmbedder:
    """记录每次 encode 收到的正文，便于断言哪些正文真的被编码了。"""

    def __init__(self, model_id: str = "reuse-test-model", dimension: int = 2) -> None:
        self.model_id = model_id
        self.dimension = dimension
        self.batches: list[list[str]] = []

    def encode(self, texts):
        self.batches.append(list(texts))
        return np.asarray(
            [[float(len(text))] + [0.0] * (self.dimension - 1) for text in texts],
            dtype=np.float32,
        )


def unit(unit_id: str, text: str) -> dict:
    return {
        "unit_id": unit_id, "embedding_text": text, "body_text": text,
        "content_hash": text_content_hash(text),
    }


def export(directory: Path, texts: list[str], embedder: RecordingEmbedder, *, reuse_dirs=()):
    directory.mkdir(parents=True, exist_ok=True)
    return attach_content_addressed_vectors(
        [unit(f"u{index}", text) for index, text in enumerate(texts)],
        embedder, directory, reuse_dirs=reuse_dirs,
    )


def test_reuse_skips_encoding_for_matching_content_and_copies_bytes(tmp_path):
    first, first_embedder = tmp_path / "first", RecordingEmbedder()
    source_records, summary = export(first, ["甲正文", "乙正文"], first_embedder)
    assert summary["encoded_unique_text_count"] == 2
    assert summary["reused_unique_text_count"] == 0
    assert first_embedder.batches == [["甲正文", "乙正文"]]

    second, reusing = tmp_path / "second", RecordingEmbedder()
    records, summary = export(second, ["甲正文", "丙正文"], reusing, reuse_dirs=[first])
    # 命中的正文不再进入编码批次，只剩新正文。
    assert reusing.batches == [["丙正文"]]
    assert summary["encoded_unique_text_count"] == 1
    assert summary["reused_unique_text_count"] == 1
    assert summary["reuse_source_count"] == 1
    # 内容寻址引用与字节都原样沿用，不因复用而改写。
    assert records[0]["vector_ref"] == source_records[0]["vector_ref"]
    assert (
        (second / records[0]["vector_ref"]["path"]).read_bytes()
        == (first / source_records[0]["vector_ref"]["path"]).read_bytes()
    )
    assert (second / records[1]["vector_ref"]["path"]).is_file()


def test_reuse_of_every_text_never_calls_the_embedder(tmp_path):
    source = tmp_path / "source"
    export(source, ["甲正文"], RecordingEmbedder())

    target, embedder = tmp_path / "target", RecordingEmbedder()
    records, summary = export(target, ["甲正文"], embedder, reuse_dirs=[source])
    assert embedder.batches == []
    assert summary["encoded_unique_text_count"] == 0
    assert summary["reused_unique_text_count"] == 1
    assert summary["embedding_dimension"] == 2
    assert np.load(target / records[0]["vector_ref"]["path"], allow_pickle=False).shape == (2,)


def test_reuse_does_not_match_another_model(tmp_path):
    source = tmp_path / "source"
    export(source, ["甲正文"], RecordingEmbedder("model-a"))

    target, embedder = tmp_path / "target", RecordingEmbedder("model-b")
    records, summary = export(target, ["甲正文"], embedder, reuse_dirs=[source])
    # vector_id 由模型与正文哈希共同决定，换模型必然不命中。
    assert embedder.batches == [["甲正文"]]
    assert summary["reused_unique_text_count"] == 0
    assert records[0]["vector_ref"]["embedding_model"] == "model-b"


def test_reuse_rejects_dimension_mismatch_between_reused_and_encoded(tmp_path):
    source = tmp_path / "source"
    export(source, ["甲正文"], RecordingEmbedder(dimension=2))

    mixed = tmp_path / "mixed"
    with pytest.raises(ValueError, match="embedding_dimension_mismatch_between_reused_and_encoded"):
        export(mixed, ["甲正文", "丙正文"], RecordingEmbedder(dimension=3), reuse_dirs=[source])


@pytest.mark.parametrize("vector, error", [
    (np.asarray([1.0, np.nan], dtype=np.float32), "reuse_vector_contains_nonfinite_values"),
    (np.asarray([1.0, 2.0], dtype=np.float64), "reuse_vector_dtype_invalid"),
    (np.asarray([[1.0, 2.0]], dtype=np.float32), "reuse_vector_shape_invalid"),
])
def test_reuse_rejects_invalid_source_vectors(tmp_path, vector, error):
    source = tmp_path / "source"
    records, _ = export(source, ["甲正文"], RecordingEmbedder())
    ref = records[0]["vector_ref"]
    np.save(source / ref["path"], vector, allow_pickle=False)

    target = tmp_path / "target"
    with pytest.raises(ValueError, match=error):
        export(target, ["甲正文"], RecordingEmbedder(), reuse_dirs=[source])


def test_reuse_refuses_to_write_over_an_existing_vector(tmp_path):
    source = tmp_path / "source"
    records, _ = export(source, ["甲正文"], RecordingEmbedder())
    target = tmp_path / "target"
    (target / "vectors").mkdir(parents=True)
    (target / records[0]["vector_ref"]["path"]).write_bytes(b"stale")
    with pytest.raises(ValueError, match="vector_output_already_exists"):
        export(target, ["甲正文"], RecordingEmbedder(), reuse_dirs=[source])


def test_batch_export_passes_exported_documents_as_reuse_sources(tmp_path, monkeypatch):
    """批量导出必须把已导出文档目录并入复用来源，否则跨文档相同正文会各编一遍。"""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "export_retrieval_units", ROOT / "scripts" / "offline" / "export_retrieval_units.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    input_root = tmp_path / "chunks"
    for name in ("doc-a", "doc-b", "doc-c"):
        directory = input_root / name
        directory.mkdir(parents=True)
        (directory / "chunks.jsonl").write_text('{"chunk_id": "x"}\n', encoding="utf-8")
        (directory / "self_check.json").write_text(
            '{"integrity": {"status": "passed"}}', encoding="utf-8",
        )

    seen: list[tuple[str, tuple[Path, ...]]] = []

    def fake_export(
        raw, chunks, *, security, producer, output, source_dir, embedder=None,
        reuse_dirs=(), include_asset_inventory=False,
    ):
        seen.append((output.name, tuple(reuse_dirs)))
        output.mkdir(parents=True, exist_ok=True)
        return {"document_id": output.name, "unit_count": 1, "parent_count": 1, "asset_unit_count": 0}

    monkeypatch.setattr(module, "_export_chunks", fake_export)
    monkeypatch.setattr(module, "merge_retrieval_exports", lambda inputs, output: {
        "document_count": len(inputs), "vectorization_performed": False,
        "unit_count": 3, "parent_count": 3, "asset_unit_count": 0,
        "asset_search_count": 0, "table_row_count": 0, "search_record_count": 3,
    })

    external = tmp_path / "previous-export"
    external.mkdir()
    module._export_batch(
        input_root, {}, "chapter_tree", tmp_path / "out",
        embedder=None, reuse_dirs=(external,),
    )

    # 第一篇只有外部来源；之后每篇都叠加上一批已导出的文档目录。
    assert seen[0][1] == (external,)
    assert seen[1][1] == (external, tmp_path / "out" / "documents" / "doc-a")
    assert seen[2][1][-1] == tmp_path / "out" / "documents" / "doc-b"

