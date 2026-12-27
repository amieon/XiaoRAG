from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from document_identity import DOCUMENT_IDENTITY_SCHEME, document_key_for_source
from hybrid_retrieval.embedding import attach_content_addressed_vectors
from versioning import publish_version


class RecordingEmbedder:
    """显式小向量只验证版本数据流，不代表真实模型效果。"""

    def __init__(self, model_id="tiny-version-vectors"):
        self.model_id = model_id
        self.calls = []

    def encode(self, texts):
        self.calls.append(list(texts))
        rows = []
        for text in texts:
            digest = hashlib.sha256((self.model_id + "\0" + text).encode("utf-8")).digest()
            rows.append([digest[0] / 255, digest[1] / 255, digest[2] / 255, 1.0])
        return np.asarray(rows, dtype=np.float32)


def read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def write_export(
    root: Path, name: str, parent_specs, source: Path,
    document_id=None, model_id="tiny-version-vectors",
) -> Path:
    """parent_specs: [(title_path, [child_text, ...]), ...]；原件在导出时固定。"""
    document_id = document_id or document_key_for_source(source)
    output = root / name
    output.mkdir(parents=True)
    source_bytes = source.read_bytes()
    source_hash = hashlib.sha256(source_bytes).hexdigest()
    snapshot_path = output / "source" / ("original" + source.suffix.lower())
    snapshot_path.parent.mkdir()
    snapshot_path.write_bytes(source_bytes)
    parents, units = [], []
    for parent_index, (title_path, texts) in enumerate(parent_specs):
        parent_id = f"chapter_tree:{document_id}:p{parent_index}"
        parents.append({
            "schema_version": "retrieval-parent.v1", "parent_id": parent_id,
            "document_id": document_id, "text": "完整父块", "body_text": "完整父块",
            "title_path": title_path, "provenance": {"producer": "chapter_tree"},
        })
        for child_index, text in enumerate(texts):
            units.append({
                "schema_version": "retrieval-unit.v1",
                "unit_id": f"chapter_tree:{document_id}:p{parent_index}:c{child_index}",
                "document_id": document_id, "parent_id": parent_id,
                "embedding_text": text, "body_text": text, "title_path": title_path,
                "content_hash": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                "provenance": {"producer": "chapter_tree"},
            })
    units, vectorization = attach_content_addressed_vectors(
        units, RecordingEmbedder(model_id), output,
    )
    (output / "retrieval-units.jsonl").write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in units), encoding="utf-8",
    )
    (output / "retrieval-parents.jsonl").write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in parents), encoding="utf-8",
    )
    (output / "manifest.json").write_text(json.dumps({
        "schema_version": "retrieval-preparation.v1", "document_id": document_id,
        "identity_scheme": DOCUMENT_IDENTITY_SCHEME,
        "producer": "chapter_tree", "unit_count": len(units), "parent_count": len(parents),
        "source_path": str(source.resolve()), "source_sha256": source_hash,
        "source_snapshot": {
            "path": snapshot_path.relative_to(output).as_posix(),
            "sha256": source_hash, "size_bytes": len(source_bytes),
        },
        "vectorization_performed": True, **vectorization,
    }), encoding="utf-8")
    return output


def by_text(units):
    return {unit["embedding_text"]: unit for unit in units}


def version_dir(store: Path, revision: int) -> Path:
    current = json.loads((store / "documents").glob("doc_*/current.json").__next__().read_text(encoding="utf-8"))
    return store / "documents" / current["document_key"] / "versions" / f"r{revision:06d}"


def tree_hashes(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*")) if path.is_file()
    }


def test_first_publish_unchanged_and_changed_revision_with_pointer_reuse(tmp_path):
    source = tmp_path / "受管文档.txt"
    source.write_text("原始文件版本零", encoding="utf-8")
    store = tmp_path / "store"
    export0 = write_export(tmp_path, "export0", [(["第一章"], ["保持不变", "即将修改"])], source)
    export0_before = tree_hashes(export0)

    created = publish_version(export0, store)
    assert tree_hashes(export0) == export0_before
    assert created["status"] == "created" and created["revision"] == 0
    assert created["newly_copied_vector_count"] == 2
    assert created["reused_from_previous_count"] == 0
    assert created["snapshot_complete"] is True and created["diff_persisted"] is False
    root0 = version_dir(store, 0)
    assert (root0 / "source" / "original.txt").read_bytes() == source.read_bytes()
    old = by_text(read_jsonl(root0 / "retrieval-units.jsonl"))
    current = json.loads((root0.parent.parent / "current.json").read_text(encoding="utf-8"))
    assert current == {
        "document_key": created["document_key"], "revision": 0, "version_id": created["version_id"],
    }
    unchanged = publish_version(export0, store)
    assert unchanged["status"] == "unchanged" and unchanged["revision"] == 0
    assert not (root0.parent / "r000001").exists()

    source.write_text("原始文件版本一", encoding="utf-8")
    export1 = write_export(tmp_path, "export1", [(["第一章"], ["保持不变", "已经修改", "新增正文"])], source)
    export1_before = tree_hashes(export1)
    changed = publish_version(export1, store)
    assert tree_hashes(export1) == export1_before
    assert changed["revision"] == 1 and changed["previous_version_id"] == created["version_id"]
    assert changed["reused_from_previous_count"] == 1
    assert changed["newly_copied_vector_count"] == 2
    root1 = version_dir(store, 1)
    new = by_text(read_jsonl(root1 / "retrieval-units.jsonl"))
    assert new["保持不变"]["vector_ref"] == old["保持不变"]["vector_ref"]
    assert new["已经修改"]["vector_ref"]["vector_id"] != old["即将修改"]["vector_ref"]["vector_id"]
    assert new["新增正文"]["vector_ref"]["vector_id"] not in {
        old["保持不变"]["vector_ref"]["vector_id"], old["即将修改"]["vector_ref"]["vector_id"],
    }
    assert (root1 / "source" / "original.txt").read_text(encoding="utf-8") == "原始文件版本一"
    for unit in new.values():
        vector = np.load(store / unit["vector_ref"]["path"], allow_pickle=False)
        assert vector.shape == (4,) and vector.dtype == np.float32


def test_publish_uses_fixed_snapshot_after_external_source_changes(tmp_path):
    source = tmp_path / "fixed.txt"
    source.write_text("构建时原件", encoding="utf-8")
    export = write_export(tmp_path, "fixed-export", [(["章节"], ["正文"])], source)
    before = tree_hashes(export)
    source.write_text("导出后的另一份内容", encoding="utf-8")

    result = publish_version(export, tmp_path / "store")

    assert result["source_path"] == str(source.resolve())
    assert (version_dir(tmp_path / "store", 0) / "source/original.txt").read_text(encoding="utf-8") == "构建时原件"
    assert tree_hashes(export) == before


def test_missing_or_tampered_fixed_original_fails_without_version(tmp_path):
    source = tmp_path / "required.txt"
    source.write_text("固定原件", encoding="utf-8")
    missing = write_export(tmp_path, "missing-source", [(["章节"], ["正文"])], source)
    (missing / "source/original.txt").unlink()
    with pytest.raises(ValueError, match="source_snapshot_file_missing"):
        publish_version(missing, tmp_path / "missing-store")
    assert not list((tmp_path / "missing-store").glob("documents/doc_*/current.json"))

    tampered = write_export(tmp_path, "tampered-source", [(["章节"], ["正文"])], source)
    (tampered / "source/original.txt").write_text("被替换", encoding="utf-8")
    before = tree_hashes(tampered)
    with pytest.raises(ValueError, match="source_snapshot_content_mismatch"):
        publish_version(tampered, tmp_path / "tampered-store")
    assert tree_hashes(tampered) == before
    assert not list((tmp_path / "tampered-store").glob("documents/doc_*/current.json"))


def test_store_cannot_be_nested_inside_readonly_input(tmp_path):
    source = tmp_path / "nested.txt"
    source.write_text("固定原件", encoding="utf-8")
    export = write_export(tmp_path, "nested-export", [(["章节"], ["正文"])], source)
    with pytest.raises(ValueError, match="store_must_be_outside_readonly_input"):
        publish_version(export, export / "store")
    assert not (export / "store").exists()


def test_same_text_reuses_vector_after_parent_move(tmp_path):
    source = tmp_path / "move.txt"
    source.write_text("v0", encoding="utf-8")
    store = tmp_path / "store"
    export0 = write_export(tmp_path, "move0", [(["旧章节"], ["相同正文"]), (["其他"], ["旧值"])], source)
    publish_version(export0, store)
    old = by_text(read_jsonl(version_dir(store, 0) / "retrieval-units.jsonl"))

    source.write_text("v1", encoding="utf-8")
    export1 = write_export(tmp_path, "move1", [(["旧章节"], ["新值"]), (["新章节"], ["相同正文"])], source)
    result = publish_version(export1, store)
    new = by_text(read_jsonl(version_dir(store, 1) / "retrieval-units.jsonl"))
    assert result["reused_from_previous_count"] == 1
    assert new["相同正文"]["vector_ref"] == old["相同正文"]["vector_ref"]
    assert new["相同正文"]["parent_key"] != old["相同正文"]["parent_key"]
    assert new["相同正文"]["unit_key"] != old["相同正文"]["unit_key"]


def test_same_text_with_different_model_does_not_reuse(tmp_path):
    source = tmp_path / "model.txt"
    source.write_text("v0", encoding="utf-8")
    store = tmp_path / "store"
    export = write_export(tmp_path, "model0", [(["章节"], ["正文不变"])], source, model_id="model-a")
    publish_version(export, store)
    old = read_jsonl(version_dir(store, 0) / "retrieval-units.jsonl")[0]
    source.write_text("v1", encoding="utf-8")
    changed_export = write_export(tmp_path, "model1", [(["章节"], ["正文不变"])], source, model_id="model-b")
    result = publish_version(changed_export, store)
    new = read_jsonl(version_dir(store, 1) / "retrieval-units.jsonl")[0]
    assert result["reused_from_previous_count"] == 0 and result["newly_copied_vector_count"] == 1
    assert new["vector_ref"]["vector_id"] != old["vector_ref"]["vector_id"]
    assert new["vector_ref"]["embedding_model"] == "model-b"


def test_duplicate_text_multiple_parents_and_empty_title_path(tmp_path):
    source = tmp_path / "duplicates.txt"
    source.write_text("v0", encoding="utf-8")
    export = write_export(tmp_path, "duplicates", [
        ([], ["相同正文", "相同正文"]), (["重复标题"], ["尾"]), (["重复标题"], ["相同正文"]),
    ], source)
    result = publish_version(export, tmp_path / "store")
    assert result["newly_copied_vector_count"] == 2
    units = read_jsonl(version_dir(tmp_path / "store", 0) / "retrieval-units.jsonl")
    parents = read_jsonl(version_dir(tmp_path / "store", 0) / "retrieval-parents.jsonl")
    assert len({unit["vector_ref"]["vector_id"] for unit in units}) == 2
    assert units[0]["unit_key"].endswith("child:000000")
    assert units[1]["unit_key"].endswith("child:000001")
    assert parents[0]["parent_key"] == "chapter_tree:<root>#occurrence:0"
    assert parents[1]["parent_key"].endswith("#occurrence:0")
    assert parents[2]["parent_key"].endswith("#occurrence:1")


def test_global_vector_pool_reuses_across_documents(tmp_path):
    store = tmp_path / "store"
    source0, source1 = tmp_path / "a.txt", tmp_path / "b.txt"
    source0.write_text("a", encoding="utf-8")
    source1.write_text("b", encoding="utf-8")
    export0 = write_export(tmp_path, "global0", [(["章节"], ["共同", "甲"])], source0)
    export1 = write_export(tmp_path, "global1", [(["章节"], ["共同", "乙"])], source1)
    publish_version(export0, store)
    result = publish_version(export1, store)
    assert result["reused_from_global_count"] == 1
    assert result["newly_copied_vector_count"] == 1
    assert len(list((store / "vectors").glob("*.npy"))) == 3


def test_dangling_parent_and_hash_mismatch_fail_before_version_commit(tmp_path):
    source = tmp_path / "bad.txt"
    source.write_text("bad", encoding="utf-8")
    export = write_export(tmp_path, "dangling", [(["章节"], ["正文"])], source)
    unit_path = export / "retrieval-units.jsonl"
    unit = json.loads(unit_path.read_text(encoding="utf-8"))
    unit["parent_id"] = "missing"
    unit_path.write_text(json.dumps(unit), encoding="utf-8")
    with pytest.raises(ValueError, match="dangling_parent"):
        publish_version(export, tmp_path / "store")
    assert not (tmp_path / "store" / "documents").exists() or not list((tmp_path / "store" / "documents").glob("doc_*/current.json"))

    export2 = write_export(tmp_path, "bad-hash", [(["章节"], ["正文"])], source)
    unit_path = export2 / "retrieval-units.jsonl"
    unit = json.loads(unit_path.read_text(encoding="utf-8"))
    unit["content_hash"] = "0" * 64
    unit_path.write_text(json.dumps(unit), encoding="utf-8")
    with pytest.raises(ValueError, match="content_hash_mismatch"):
        publish_version(export2, tmp_path / "store2")
    assert not list((tmp_path / "store2" / "vectors").glob("*.npy"))


@pytest.mark.parametrize(("matrix", "error"), [
    (np.asarray([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32), "input_vector_shape_mismatch"),
    (np.asarray([1.0, 2.0], dtype=np.float32), "input_vector_shape_mismatch"),
    (np.asarray([1.0, 2.0, np.nan, 4.0], dtype=np.float32), "input_vector_values_invalid"),
    (np.asarray([1.0, 2.0, 3.0, 4.0], dtype=np.float64), "input_vector_values_invalid"),
])
def test_invalid_precomputed_vector_fails_without_version(tmp_path, matrix, error):
    source = tmp_path / "matrix.txt"
    source.write_text("bad", encoding="utf-8")
    export = write_export(tmp_path, "matrix", [(["章节"], ["正文"])], source)
    unit = read_jsonl(export / "retrieval-units.jsonl")[0]
    np.save(export / unit["vector_ref"]["path"], matrix)
    store = tmp_path / "store"
    with pytest.raises(ValueError, match=error):
        publish_version(export, store)
    assert not list(store.glob("documents/doc_*/current.json"))
    assert not list(store.glob("documents/doc_*/versions/r*"))


def test_missing_mismatched_and_unvectorized_input_fail_before_commit(tmp_path):
    source = tmp_path / "invalid-input.txt"
    source.write_text("bad", encoding="utf-8")

    missing = write_export(tmp_path, "missing-vector", [(["章节"], ["正文"])], source)
    unit = read_jsonl(missing / "retrieval-units.jsonl")[0]
    (missing / unit["vector_ref"]["path"]).unlink()
    with pytest.raises(ValueError, match="versioning_input_vector_file_missing"):
        publish_version(missing, tmp_path / "missing-store")

    mismatch = write_export(tmp_path, "mismatch-vector", [(["章节"], ["正文"])], source)
    path = mismatch / "retrieval-units.jsonl"
    unit = json.loads(path.read_text(encoding="utf-8"))
    unit["vector_ref"]["vector_id"] = "vec_" + "0" * 64
    path.write_text(json.dumps(unit), encoding="utf-8")
    with pytest.raises(ValueError, match="versioning_unit_vector_ref_mismatch"):
        publish_version(mismatch, tmp_path / "mismatch-store")

    plain = write_export(tmp_path, "plain-export", [(["章节"], ["正文"])], source)
    manifest_path = plain / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["vectorization_performed"] = False
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="versioning_requires_precomputed_vectors_from_export"):
        publish_version(plain, tmp_path / "plain-store")


def test_publish_cli_needs_only_input_and_store(tmp_path):
    source = tmp_path / "cli.txt"
    source.write_text("CLI 原文", encoding="utf-8")
    export = write_export(
        tmp_path, "cli-export", [(["章节"], ["CLI 正文"])], source,
        model_id="upstream-precomputed-model",
    )
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT / "src")
    completed = subprocess.run([
        sys.executable, str(ROOT / "scripts" / "versions" / "publish_document_version.py"),
        "--input", str(export), "--store", str(tmp_path / "store"),
    ], cwd=ROOT, env=environment, text=True, capture_output=True, check=True)
    result = json.loads(completed.stdout)
    assert result["status"] == "created" and result["revision"] == 0
    assert result["newly_copied_vector_count"] == 1
    assert result["embedding_model"] == "upstream-precomputed-model"


def test_publish_rejects_existing_baseline_version_chain(tmp_path):
    source = tmp_path / "baseline-chain.txt"
    source.write_text("版本零", encoding="utf-8")
    store = tmp_path / "store"
    first = write_export(tmp_path, "first", [(["章节"], ["正文零"])], source)
    publish_version(first, store)
    current_path = next((store / "documents").glob("doc_*/current.json"))
    current = json.loads(current_path.read_text(encoding="utf-8"))
    manifest_path = current_path.parent / "versions" / "r000000" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest.pop("identity_scheme")
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    source.write_text("版本一", encoding="utf-8")
    second = write_export(tmp_path, "second", [(["章节"], ["正文一"])], source)
    with pytest.raises(ValueError, match="existing_store_requires_source-path-sha256-v1"):
        publish_version(second, store)
    assert json.loads(current_path.read_text(encoding="utf-8")) == current


def test_publish_rejects_export_without_explicit_path_identity(tmp_path):
    source = tmp_path / "baseline.txt"
    source.write_text("旧产物", encoding="utf-8")
    export = write_export(tmp_path, "baseline-export", [(["章节"], ["正文"])], source)
    manifest_path = export / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest.pop("identity_scheme")
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="requires_source-path-sha256-v1"):
        publish_version(export, tmp_path / "store")
