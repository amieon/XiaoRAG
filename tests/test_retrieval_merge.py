from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from document_identity import DOCUMENT_IDENTITY_SCHEME
from hybrid_retrieval.embedding import attach_content_addressed_vectors, text_content_hash
from hybrid_retrieval.merge import merge_retrieval_exports


class TinyMergeEmbedder:
    def __init__(self, model_id="merge-test-model"):
        self.model_id = model_id

    def encode(self, texts):
        return np.asarray([[1.0, 0.0] for _ in texts], dtype=np.float32)


def write_export(
    root: Path, name: str, document_id: str, producer: str, *,
    embedder=None, embedding_text=None,
) -> Path:
    output = root / name
    output.mkdir(parents=True)
    prefix = f"{producer}:{document_id}"
    parent = {
        "schema_version": "retrieval-parent.v1", "parent_id": prefix + ":p1",
        "document_id": document_id, "text": "完整章节", "body_text": "完整章节",
        "provenance": {"producer": producer},
    }
    embedding_text = embedding_text or document_id + " 正文"
    unit = {
        "schema_version": "retrieval-unit.v1", "unit_id": prefix + ":c1",
        "document_id": document_id, "parent_id": parent["parent_id"],
        "embedding_text": embedding_text, "body_text": "正文",
        "content_hash": text_content_hash(embedding_text),
        "provenance": {"producer": producer},
    }
    vectorization = {}
    if embedder is not None:
        units, vectorization = attach_content_addressed_vectors([unit], embedder, output)
        unit = units[0]
    (output / "retrieval-units.jsonl").write_text(json.dumps(unit, ensure_ascii=False) + "\n", encoding="utf-8")
    (output / "retrieval-parents.jsonl").write_text(json.dumps(parent, ensure_ascii=False) + "\n", encoding="utf-8")
    (output / "manifest.json").write_text(json.dumps({
        "schema_version": "retrieval-preparation.v1", "document_id": document_id,
        "identity_scheme": DOCUMENT_IDENTITY_SCHEME,
        "producer": producer, "source_chunks_sha256": "abc",
        "unit_count": 1, "parent_count": 1,
        "vectorization_performed": embedder is not None, **vectorization,
    }), encoding="utf-8")
    return output


def read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_merge_multiple_documents_and_producers_without_rewriting(tmp_path):
    first = write_export(tmp_path, "one", "doc1", "chapter_tree")
    second = write_export(tmp_path, "two", "doc1", "native_fixed")
    third = write_export(tmp_path, "three", "doc2", "chapter_tree")
    output = tmp_path / "merged"
    manifest = merge_retrieval_exports([first, second, third], output)
    units = read_jsonl(output / "retrieval-units.jsonl")
    parents = read_jsonl(output / "retrieval-parents.jsonl")
    assert manifest["document_count"] == 2
    assert manifest["producer_document_count"] == 3
    assert manifest["producer_counts"] == {"chapter_tree": 2, "native_fixed": 1}
    assert [item["unit_id"] for item in units] == [
        "chapter_tree:doc1:c1", "native_fixed:doc1:c1", "chapter_tree:doc2:c1",
    ]
    assert len(parents) == 3 and manifest["records_rewritten"] is False
    assert units[0]["embedding_text"] == "doc1 正文"


def test_duplicate_id_and_duplicate_document_producer_are_rejected(tmp_path):
    first = write_export(tmp_path, "one", "doc1", "chapter_tree")
    duplicate = write_export(tmp_path, "two", "doc1", "chapter_tree")
    with pytest.raises(ValueError, match="duplicate_document_producer"):
        merge_retrieval_exports([first, duplicate], tmp_path / "out")

    other = write_export(tmp_path, "three", "doc2", "chapter_tree")
    unit_path = other / "retrieval-units.jsonl"
    unit = json.loads(unit_path.read_text(encoding="utf-8"))
    unit["unit_id"] = "chapter_tree:doc1:c1"
    unit_path.write_text(json.dumps(unit), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate_global_id"):
        merge_retrieval_exports([first, other], tmp_path / "out2")


def test_dangling_parent_and_empty_input_fail_before_output(tmp_path):
    first = write_export(tmp_path, "one", "doc1", "chapter_tree")
    unit_path = first / "retrieval-units.jsonl"
    unit = json.loads(unit_path.read_text(encoding="utf-8"))
    unit["parent_id"] = "missing"
    unit_path.write_text(json.dumps(unit), encoding="utf-8")
    output = tmp_path / "out"
    with pytest.raises(ValueError, match="dangling_parent"):
        merge_retrieval_exports([first], output)
    assert not output.exists()

    second = write_export(tmp_path, "two", "doc2", "chapter_tree")
    (second / "retrieval-units.jsonl").write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="empty_units_and_assets"):
        merge_retrieval_exports([second], tmp_path / "out2")


def test_merge_cli_then_existing_build_input_contract(tmp_path):
    first = write_export(tmp_path, "one", "doc1", "chapter_tree")
    second = write_export(tmp_path, "two", "doc2", "chapter_tree")
    output = tmp_path / "merged"
    completed = subprocess.run([
        sys.executable, str(ROOT / "scripts" / "offline" / "merge_retrieval_units.py"),
        "--inputs", str(first), str(second), "--output", str(output),
    ], cwd=ROOT, text=True, capture_output=True, check=True)
    result = json.loads(completed.stdout)
    assert result["status"] == "passed" and result["unit_count"] == 2
    assert (output / "retrieval-units.jsonl").is_file()
    assert (output / "retrieval-parents.jsonl").is_file()
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["merge_complete"] is True and len(manifest["inputs"]) == 2


def test_vectorized_merge_deduplicates_identical_vectors_and_preserves_refs(tmp_path):
    first = write_export(
        tmp_path, "one", "doc1", "chapter_tree",
        embedder=TinyMergeEmbedder(), embedding_text="共同正文",
    )
    second = write_export(
        tmp_path, "two", "doc2", "chapter_tree",
        embedder=TinyMergeEmbedder(), embedding_text="共同正文",
    )
    output = tmp_path / "merged-vectors"
    manifest = merge_retrieval_exports([first, second], output)
    units = read_jsonl(output / "retrieval-units.jsonl")
    assert manifest["vectorization_performed"] is True
    assert manifest["embedding_model"] == "merge-test-model"
    assert manifest["embedding_dimension"] == 2
    assert manifest["unique_vector_count"] == 1
    assert units[0]["vector_ref"] == units[1]["vector_ref"]
    assert len(list((output / "vectors").glob("*.npy"))) == 1
    assert np.load(output / units[0]["vector_ref"]["path"], allow_pickle=False).shape == (2,)


def test_vectorized_merge_rejects_conflicts_and_mixed_contracts(tmp_path):
    first = write_export(
        tmp_path, "one", "doc1", "chapter_tree",
        embedder=TinyMergeEmbedder(), embedding_text="共同正文",
    )
    conflict = write_export(
        tmp_path, "two", "doc2", "chapter_tree",
        embedder=TinyMergeEmbedder(), embedding_text="共同正文",
    )
    ref = read_jsonl(conflict / "retrieval-units.jsonl")[0]["vector_ref"]
    np.save(conflict / ref["path"], np.asarray([9.0, 9.0], dtype=np.float32))
    with pytest.raises(ValueError, match="merge_conflicting_vector_content"):
        merge_retrieval_exports([first, conflict], tmp_path / "conflict-output")

    other_model = write_export(
        tmp_path, "three", "doc3", "chapter_tree",
        embedder=TinyMergeEmbedder("another-model"), embedding_text="另一正文",
    )
    with pytest.raises(ValueError, match="merge_mixed_embedding_model_or_dimension"):
        merge_retrieval_exports([first, other_model], tmp_path / "model-output")

    plain = write_export(tmp_path, "four", "doc4", "chapter_tree")
    with pytest.raises(ValueError, match="merge_mixed_vectorization_state"):
        merge_retrieval_exports([first, plain], tmp_path / "mixed-output")


def test_merge_rejects_export_without_explicit_path_identity(tmp_path):
    baseline = write_export(tmp_path, "baseline", "doc1", "chapter_tree")
    manifest_path = baseline / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest.pop("identity_scheme")
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="requires_source-path-sha256-v1"):
        merge_retrieval_exports([baseline], tmp_path / "out")



def write_pure_asset_export(root: Path, name: str, document_id: str) -> Path:
    output = root / name
    output.mkdir(parents=True)
    (output / "retrieval-units.jsonl").write_text("", encoding="utf-8")
    (output / "retrieval-parents.jsonl").write_text("", encoding="utf-8")
    asset = {
        "schema_version": "retrieval-asset.v1", "asset_unit_id": f"chapter_tree:{document_id}:image:assets",
        "unit_id": f"chapter_tree:{document_id}:image", "source_chunk_id": "image",
        "document_id": document_id, "parent_id": None, "text_indexed": False,
        "asset_refs": [{"block_id": "image", "path": "assets/image.png"}],
        "provenance": {"producer": "chapter_tree"},
    }
    (output / "assets").mkdir()
    (output / "assets/image.png").write_bytes(b"pure-asset-image")
    from hybrid_retrieval.assets import materialize_assets
    asset = materialize_assets([asset], output, output)[0][0]
    (output / "retrieval-assets.jsonl").write_text(json.dumps(asset) + "\n", encoding="utf-8")
    (output / "manifest.json").write_text(json.dumps({
        "schema_version": "retrieval-preparation.v1", "document_id": document_id,
        "identity_scheme": DOCUMENT_IDENTITY_SCHEME, "producer": "chapter_tree",
        "unit_count": 0, "parent_count": 0, "asset_unit_count": 1,
        "vectorization_performed": False,
    }), encoding="utf-8")
    return output


def test_pure_asset_export_can_merge_with_vectorized_text_documents(tmp_path):
    text = write_export(
        tmp_path, "text", "doc-text", "chapter_tree", embedder=TinyMergeEmbedder(),
    )
    assets = write_pure_asset_export(tmp_path, "assets", "doc-assets")
    manifest = merge_retrieval_exports([text, assets], tmp_path / "mixed-with-assets")
    assert manifest["unit_count"] == 1 and manifest["asset_unit_count"] == 1
    assert manifest["vectorization_performed"] is True
    assert manifest["embedding_model"] == "merge-test-model"
    assert len(read_jsonl(tmp_path / "mixed-with-assets" / "retrieval-assets.jsonl")) == 1
