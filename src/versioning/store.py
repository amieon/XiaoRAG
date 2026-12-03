"""最简线性版本管理：路径定文档、章节路径定 parent、内容哈希复用向量。"""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
from typing import Any
from uuid import uuid4

from filelock import FileLock
import numpy as np

from hybrid_retrieval.embedding import (
    VECTOR_STORE_VERSION, content_addressed_vector_ref, text_content_hash,
)
from hybrid_retrieval.index import read_jsonl
from hybrid_retrieval.assets import copy_materialized_assets, verify_materialized_assets
from document_identity import DOCUMENT_IDENTITY_SCHEME, document_key_for_source


VERSION_SCHEMA = "document-knowledge-version.v1"


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, records) -> None:
    path.write_text("".join(
        json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n" for record in records
    ), encoding="utf-8")


def _document_key(source: Path) -> str:
    return document_key_for_source(source)


def _current(document_root: Path) -> dict[str, Any] | None:
    path = document_root / "current.json"
    return json.loads(path.read_text(encoding="utf-8-sig")) if path.is_file() else None


def _version_dir(document_root: Path, revision: int) -> Path:
    return document_root / "versions" / f"r{revision:06d}"


def _read_export(export_dir: Path):
    manifest = json.loads((export_dir / "manifest.json").read_text(encoding="utf-8-sig"))
    if manifest.get("schema_version") != "retrieval-preparation.v1":
        raise ValueError("versioning_requires_retrieval-preparation.v1")
    units = read_jsonl(export_dir / "retrieval-units.jsonl")
    parents = read_jsonl(export_dir / "retrieval-parents.jsonl")
    assets_path = export_dir / "retrieval-assets.jsonl"
    assets = read_jsonl(assets_path) if assets_path.is_file() else []
    if (
        (not units and not assets)
        or (bool(units) and not parents)
        or len(units) != manifest.get("unit_count")
        or len(parents) != manifest.get("parent_count")
        or len(assets) != manifest.get("asset_unit_count", 0)
    ):
        raise ValueError("versioning_export_count_or_content_mismatch")
    if any(unit.get("schema_version") != "retrieval-unit.v1" for unit in units):
        raise ValueError("versioning_requires_retrieval-unit.v1")
    if any(parent.get("schema_version") != "retrieval-parent.v1" for parent in parents):
        raise ValueError("versioning_requires_retrieval-parent.v1")
    if any(asset.get("schema_version") != "retrieval-asset.v1" for asset in assets):
        raise ValueError("versioning_requires_retrieval-asset.v1")
    # 资产记录和真实文件必须同属一个自包含导出；缺失、改字节或改声明均拒绝。
    verify_materialized_assets(assets, export_dir)
    document_id = manifest.get("document_id")
    if any(unit.get("document_id") != document_id for unit in units) or any(
        parent.get("document_id") != document_id for parent in parents
    ) or any(asset.get("document_id") != document_id for asset in assets):
        raise ValueError("versioning_export_document_mismatch")
    unit_ids = [unit.get("unit_id") for unit in units]
    parent_ids = [parent.get("parent_id") for parent in parents]
    asset_ids = [asset.get("asset_unit_id") for asset in assets]
    if any(not isinstance(value, str) or not value for value in unit_ids + parent_ids + asset_ids):
        raise ValueError("versioning_export_ids_require_nonempty_strings")
    if any(len(set(values)) != len(values) for values in (unit_ids, parent_ids, asset_ids)):
        raise ValueError("versioning_export_duplicate_id")
    for unit in units:
        text = unit.get("embedding_text")
        if not isinstance(text, str) or not text:
            raise ValueError("versioning_unit_embedding_text_required")
        if unit.get("content_hash") != text_content_hash(text):
            raise ValueError("versioning_unit_content_hash_mismatch")

    # 文档身份和原件必须来自同一份自包含构建包，不再由调用者另传当前源文件。
    source_path = manifest.get("source_path")
    source_sha256 = manifest.get("source_sha256")
    snapshot = manifest.get("source_snapshot")
    if not isinstance(source_path, str) or not source_path or not Path(source_path).is_absolute():
        raise ValueError("versioning_source_path_must_be_absolute")
    if manifest.get("identity_scheme") != DOCUMENT_IDENTITY_SCHEME:
        raise ValueError("versioning_requires_source-path-sha256-v1")
    if document_id != document_key_for_source(source_path):
        raise ValueError("versioning_export_document_identity_mismatch")
    if not isinstance(source_sha256, str) or not re.fullmatch(r"[a-fA-F0-9]{64}", source_sha256):
        raise ValueError("versioning_source_sha256_invalid")
    source_sha256 = source_sha256.lower()
    if not isinstance(snapshot, dict):
        raise ValueError("versioning_source_snapshot_required")
    snapshot_hash = snapshot.get("sha256")
    if not isinstance(snapshot_hash, str) or snapshot_hash.lower() != source_sha256:
        raise ValueError("versioning_source_snapshot_hash_claim_mismatch")
    size = snapshot.get("size_bytes")
    if isinstance(size, bool) or not isinstance(size, int) or size < 0:
        raise ValueError("versioning_source_snapshot_size_invalid")
    relative = snapshot.get("path")
    if not isinstance(relative, str) or not relative:
        raise ValueError("versioning_source_snapshot_path_required")
    candidate = Path(relative)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise ValueError("versioning_source_snapshot_path_escapes_input")
    snapshot_path = (export_dir / candidate).resolve()
    try:
        snapshot_path.relative_to(export_dir)
    except ValueError as exc:
        raise ValueError("versioning_source_snapshot_path_escapes_input") from exc
    if not snapshot_path.is_file():
        raise ValueError("versioning_source_snapshot_file_missing")
    if snapshot_path.stat().st_size != size or _sha256_file(snapshot_path) != source_sha256:
        raise ValueError("versioning_source_snapshot_content_mismatch")
    manifest["source_path"] = str(Path(source_path).resolve())
    manifest["source_sha256"] = source_sha256
    model_id, dimension, input_vectors = _read_input_vectors(export_dir, manifest, units)
    return manifest, units, parents, assets, snapshot_path, model_id, dimension, input_vectors


def _vector_ref(model_id: str, content_hash: str) -> dict[str, str]:
    return content_addressed_vector_ref(model_id, content_hash)


def _read_input_vectors(export_dir: Path, manifest: dict, units: list[dict]):
    """验证上游向量的文件与绑定；不重新编码，也不声称能证明语义等价。"""
    if not units and not manifest.get("vectorization_performed"):
        return None, None, {}
    if manifest.get("vectorization_performed") is not True:
        raise ValueError("versioning_requires_precomputed_vectors_from_export")
    model_id = manifest.get("embedding_model")
    dimension = manifest.get("embedding_dimension")
    if not isinstance(model_id, str) or not model_id:
        raise ValueError("versioning_export_embedding_model_required")
    if type(dimension) is not int or dimension < 1:
        raise ValueError("versioning_export_embedding_dimension_invalid")
    if manifest.get("vector_store") != VECTOR_STORE_VERSION or manifest.get("vector_dtype") != "float32":
        raise ValueError("versioning_export_vector_format_mismatch")

    paths = {}
    for unit in units:
        content_hash = unit["content_hash"]
        ref = unit.get("vector_ref")
        expected = _vector_ref(model_id, content_hash)
        if not isinstance(ref, dict) or any(ref.get(key) != value for key, value in expected.items()):
            raise ValueError("versioning_unit_vector_ref_mismatch")
        if content_hash in paths:
            continue
        path = (export_dir / expected["path"]).resolve()
        try:
            path.relative_to(export_dir)
        except ValueError as exc:
            raise ValueError("versioning_vector_path_escapes_input") from exc
        if not path.is_file():
            raise ValueError("versioning_input_vector_file_missing")
        vector = np.load(path, allow_pickle=False)
        if not isinstance(vector, np.ndarray) or vector.ndim != 1 or vector.shape != (dimension,):
            raise ValueError("versioning_input_vector_shape_mismatch")
        if vector.dtype != np.float32 or not np.isfinite(vector).all():
            raise ValueError("versioning_input_vector_values_invalid")
        paths[content_hash] = path
    return model_id, dimension, paths


def _previous_reuse(previous_units: list[dict], store: Path, model_id: str):
    """只按内容哈希复用；不要求新旧 child 的位置或 unit_key 相同。"""
    result = {}
    for unit in previous_units:
        content_hash = unit.get("content_hash")
        ref = unit.get("vector_ref") or {}
        if not isinstance(content_hash, str) or ref.get("embedding_model") != model_id:
            continue
        expected = _vector_ref(model_id, content_hash)
        if all(ref.get(key) == value for key, value in expected.items()) and (
            store / expected["path"]
        ).is_file():
            # 保留旧引用对象的全部字段，确保未变 child 的 vector_ref 完全不变。
            result[content_hash] = ref
    return result


def _versioned_records(document_key, revision, units, parents, assets, vector_refs):
    """parent_key 使用章节路径＋同路径出现序号；child 仅保留 parent 内普通序号。"""
    parent_versions = {}
    parent_keys = {}
    occurrences = defaultdict(int)
    versioned_parents = []
    for index, parent in enumerate(parents):
        producer = (parent.get("provenance") or {}).get("producer") or "unknown"
        title_path = parent.get("title_path") or []
        if not isinstance(title_path, list) or any(not isinstance(item, str) for item in title_path):
            raise ValueError("versioning_parent_title_path_requires_strings")
        structural_path = " > ".join(title_path) if title_path else "<root>"
        occurrence_key = (producer, structural_path)
        occurrence = occurrences[occurrence_key]
        occurrences[occurrence_key] += 1
        parent_key = f"{producer}:{structural_path}#occurrence:{occurrence}"
        parent_version_id = f"{document_key}:r{revision:06d}:p{index:06d}"
        parent_versions[parent["parent_id"]] = parent_version_id
        parent_keys[parent["parent_id"]] = parent_key
        versioned_parents.append({
            **parent, "source_document_id": parent["document_id"], "document_id": document_key,
            "source_parent_id": parent["parent_id"], "parent_id": parent_version_id,
            "parent_key": parent_key, "revision": revision,
        })

    child_ordinals = defaultdict(int)
    versioned_units = []
    for index, unit in enumerate(units):
        source_parent = unit.get("parent_id")
        if source_parent not in parent_versions:
            raise ValueError("versioning_dangling_parent_id")
        expected_hash = _sha256_bytes(unit["embedding_text"].encode("utf-8"))
        if unit.get("content_hash") != expected_hash:
            raise ValueError("versioning_unit_content_hash_mismatch")
        parent_key = parent_keys[source_parent]
        ordinal = child_ordinals[source_parent]
        child_ordinals[source_parent] += 1
        unit_version_id = f"{document_key}:r{revision:06d}:c{index:06d}"
        versioned_units.append({
            **unit, "source_document_id": unit["document_id"], "document_id": document_key,
            "source_unit_id": unit["unit_id"], "unit_id": unit_version_id,
            "source_parent_id": source_parent, "parent_id": parent_versions[source_parent],
            "parent_key": parent_key, "unit_key": f"{parent_key}/child:{ordinal:06d}",
            "revision": revision, "vector_ref": vector_refs[unit["content_hash"]],
        })
    if set(child_ordinals) != set(parent_versions):
        raise ValueError("versioning_parent_without_children")
    unit_versions = {
        source["unit_id"]: versioned["unit_id"]
        for source, versioned in zip(units, versioned_units)
    }
    versioned_assets = []
    for index, asset in enumerate(assets):
        source_parent = asset.get("parent_id")
        if source_parent is not None and source_parent not in parent_versions:
            raise ValueError("versioning_dangling_asset_parent_id")
        source_unit = asset.get("unit_id")
        versioned_assets.append({
            **asset, "source_document_id": asset["document_id"], "document_id": document_key,
            "source_asset_unit_id": asset["asset_unit_id"],
            "asset_unit_id": f"{document_key}:r{revision:06d}:a{index:06d}",
            "source_unit_id": source_unit, "unit_id": unit_versions.get(source_unit),
            "source_parent_id": source_parent,
            "parent_id": parent_versions.get(source_parent) if source_parent is not None else None,
            "revision": revision,
        })
    return versioned_units, versioned_parents, versioned_assets


def publish_version(export_dir: str | Path, store: str | Path) -> dict[str, Any]:
    """只读带预计算向量的构建目录；复用旧引用或复制现成向量，不加载模型。"""
    export_dir, store = Path(export_dir).resolve(), Path(store).resolve()
    if store == export_dir or export_dir in store.parents:
        raise ValueError("versioning_store_must_be_outside_readonly_input")
    (
        export_manifest, units, parents, assets, fixed_original,
        model_id, dimension, input_vectors,
    ) = _read_export(export_dir)
    source_path = export_manifest["source_path"]
    source_sha256 = export_manifest["source_sha256"]
    document_key = _document_key(Path(source_path))
    document_root = store / "documents" / document_key
    document_root.mkdir(parents=True, exist_ok=True)
    (store / "vectors").mkdir(parents=True, exist_ok=True)

    with FileLock(str(document_root / "version.lock")):
        current = _current(document_root)
        versions_root = document_root / "versions"
        existing_versions = list(versions_root.glob("r[0-9][0-9][0-9][0-9][0-9][0-9]")) if versions_root.is_dir() else []
        if current is None and existing_versions:
            raise ValueError("versioning_unpublished_versions_require_repair")
        if current is not None:
            current_manifest = json.loads((_version_dir(document_root, current["revision"]) / "manifest.json").read_text(encoding="utf-8-sig"))
            if (
                current_manifest.get("identity_scheme") != DOCUMENT_IDENTITY_SCHEME
                or current_manifest.get("document_id") != document_key
            ):
                raise ValueError("versioning_existing_store_requires_source-path-sha256-v1")
            if current_manifest["source_sha256"] == source_sha256:
                return {**current_manifest, "status": "unchanged"}
            revision = int(current["revision"]) + 1
            previous_units = read_jsonl(_version_dir(document_root, current["revision"]) / "retrieval-units.jsonl")
        else:
            revision = 0
            previous_units = []
        if revision >= 1_000_000:
            raise ValueError("versioning_revision_limit_reached")

        reusable = _previous_reuse(previous_units, store, model_id)
        vector_refs = {}
        reused_previous = reused_global = newly_copied = 0
        for unit in units:
            content_hash = unit["content_hash"]
            if content_hash in reusable:
                vector_refs[content_hash] = reusable[content_hash]
                reused_previous += 1
                continue
            if content_hash in vector_refs:
                # 同版重复正文共享一个向量，复用计数仍按 child 数统计。
                reused_global += 1
                continue
            ref = _vector_ref(model_id, content_hash)
            target = store / ref["path"]
            vector_refs[content_hash] = ref
            if target.is_file():
                reused_global += 1
                continue
            # 上游已经完成编码；这里只复制现有文件，不加载模型，也不重新计算向量。
            temporary = target.with_name(f".{target.stem}-{uuid4().hex}.tmp")
            try:
                shutil.copyfile(input_vectors[content_hash], temporary)
                os.replace(temporary, target)
            finally:
                if temporary.exists():
                    temporary.unlink()
            newly_copied += 1

        versioned_units, versioned_parents, versioned_assets = _versioned_records(
            document_key, revision, units, parents, assets, vector_refs,
        )
        version_id = f"{document_key}:r{revision:06d}:{source_sha256[:16]}"
        manifest = {
            "schema_version": VERSION_SCHEMA, "status": "created",
            "document_key": document_key, "document_id": document_key,
            "identity_scheme": DOCUMENT_IDENTITY_SCHEME,
            "source_path": source_path, "source_sha256": source_sha256,
            "source_snapshot": export_manifest["source_snapshot"],
            "revision": revision, "version_id": version_id,
            "previous_version_id": current["version_id"] if current else None,
            "snapshot_complete": True, "diff_persisted": False,
            "chunking": export_manifest.get("chunking"),
            "unit_count": len(versioned_units), "parent_count": len(versioned_parents),
            "asset_unit_count": len(versioned_assets),
            "asset_file_count": len({
                ref["file"]["path"] for asset in assets for ref in asset.get("asset_refs", [])
            }),
            "embedding_model": model_id, "embedding_dimension": dimension,
            "vector_store": VECTOR_STORE_VERSION, "vectors_precomputed": bool(units),
            "reused_from_previous_count": reused_previous,
            "reused_from_global_count": reused_global,
            "newly_copied_vector_count": newly_copied,
        }
        staging = versions_root / f".staging-{uuid4().hex}"
        final = _version_dir(document_root, revision)
        try:
            staging.mkdir(parents=True, exist_ok=False)
            source_target = staging / export_manifest["source_snapshot"]["path"]
            source_target.parent.mkdir(parents=True)
            shutil.copyfile(fixed_original, source_target)
            copy_materialized_assets(assets, export_dir, staging)
            _write_jsonl(staging / "retrieval-units.jsonl", versioned_units)
            _write_jsonl(staging / "retrieval-parents.jsonl", versioned_parents)
            _write_jsonl(staging / "retrieval-assets.jsonl", versioned_assets)
            _write_json(staging / "manifest.json", manifest)
            os.replace(staging, final)
            current_tmp = document_root / f".current-{uuid4().hex}.tmp"
            _write_json(current_tmp, {
                "document_key": document_key, "revision": revision, "version_id": version_id,
            })
            os.replace(current_tmp, document_root / "current.json")
        finally:
            if staging.exists():
                shutil.rmtree(staging)
        return manifest
