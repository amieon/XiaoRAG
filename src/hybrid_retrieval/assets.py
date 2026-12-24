"""真实资产的内容寻址固化、复核与受管复制。

原始 ``asset_refs[].path`` 始终保留作溯源；可访问文件另存于 ``file.path``。
所有路径都是相对受管目录的安全路径，文件内容以 SHA-256 定身份。
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import mimetypes
import os
from pathlib import Path, PureWindowsPath
import re
import shutil
from typing import Any, Iterable


ASSET_FILE_SCHEMA = "asset-file.v1"
ASSET_MANIFEST_SCHEMA = "asset-manifest.v1"
_HASH = re.compile(r"[0-9a-f]{64}")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_relative(value: Any, *, error: str = "asset_path_must_be_safe_relative") -> str:
    if not isinstance(value, str) or not value or "\x00" in value or "\\" in value:
        raise ValueError(error)
    candidate = Path(value)
    windows = PureWindowsPath(value)
    if (
        candidate.is_absolute() or windows.is_absolute() or windows.drive
        or ".." in candidate.parts or ".." in windows.parts
    ):
        raise ValueError(error)
    normalized = candidate.as_posix()
    if normalized in {"", "."}:
        raise ValueError(error)
    return normalized


def _resolve_inside(root: Path, relative: Any, *, error: str) -> Path:
    safe = _safe_relative(relative, error=error)
    root = root.resolve()
    path = (root / safe).resolve()
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise ValueError(error) from exc
    return path


def _mime_type(path: str) -> str:
    return mimetypes.guess_type(path, strict=False)[0] or "application/octet-stream"


def _managed_path(sha256: str, source_path: str) -> str:
    suffix = Path(source_path).suffix.lower()
    if not re.fullmatch(r"\.[a-z0-9]{1,10}", suffix):
        suffix = ".bin"
    return f"assets/{sha256[:2]}/{sha256}{suffix}"


def _validate_file_metadata(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict) or value.get("schema_version") != ASSET_FILE_SCHEMA:
        raise ValueError("asset_file_metadata_required")
    path = _safe_relative(value.get("path"), error="asset_file_path_must_be_safe_relative")
    sha256 = value.get("sha256")
    size = value.get("size_bytes")
    mime = value.get("mime_type")
    if not isinstance(sha256, str) or not _HASH.fullmatch(sha256):
        raise ValueError("asset_file_sha256_invalid")
    if type(size) is not int or size < 0:
        raise ValueError("asset_file_size_invalid")
    if not isinstance(mime, str) or not mime:
        raise ValueError("asset_file_mime_required")
    if path != _managed_path(sha256, path):
        raise ValueError("asset_file_path_is_not_content_addressed")
    return {
        "schema_version": ASSET_FILE_SCHEMA, "path": path, "sha256": sha256,
        "size_bytes": size, "mime_type": mime,
    }


def _verify_one(root: Path, metadata: dict[str, Any]) -> Path:
    path = _resolve_inside(root, metadata["path"], error="asset_file_path_escapes_input")
    if not path.is_file():
        raise ValueError("asset_file_missing")
    if path.stat().st_size != metadata["size_bytes"] or sha256_file(path) != metadata["sha256"]:
        raise ValueError("asset_file_content_hash_mismatch")
    if _mime_type(metadata["path"]) != metadata["mime_type"]:
        raise ValueError("asset_file_mime_mismatch")
    return path


def resolve_verified_asset_file(root: str | Path, metadata: Any) -> Path:
    """解析并复核单个内容寻址资产，供受控在线看图通道复用。"""
    return _verify_one(Path(root).resolve(), _validate_file_metadata(metadata))


def resolve_asset_file(root: str | Path, relative: Any) -> Path:
    """解析受管目录内的非内容寻址文件（例如整页 PNG），拒绝路径逃逸。"""
    path = _resolve_inside(
        Path(root).resolve(), relative, error="asset_file_path_escapes_input",
    )
    if not path.is_file():
        raise ValueError("asset_file_missing")
    return path


def verify_materialized_assets(
    records: Iterable[dict[str, Any]], root: str | Path,
) -> dict[str, Path]:
    """复核记录中的每个真实文件；任何缺失或篡改都失败关闭。"""
    root = Path(root).resolve()
    files: dict[str, Path] = {}
    seen: set[tuple[str, str, str]] = set()
    for record in records:
        refs = record.get("asset_refs", [])
        if not isinstance(refs, list):
            raise ValueError("asset_refs_require_list")
        for ref in refs:
            if not isinstance(ref, dict):
                raise ValueError("asset_ref_requires_object")
            metadata = _validate_file_metadata(ref.get("file"))
            key = (str(record.get("document_id")), str(ref.get("block_id")), metadata["path"])
            if key in seen:
                continue
            seen.add(key)
            source = _verify_one(root, metadata)
            previous = files.get(metadata["path"])
            if previous is not None and previous != source:
                raise ValueError("asset_file_path_conflict")
            files[metadata["path"]] = source
    return files


def _asset_manifest(records: list[dict[str, Any]]) -> dict[str, Any]:
    files: dict[str, dict[str, Any]] = {}
    for record in records:
        for ref in record.get("asset_refs", []) or []:
            metadata = ref.get("file")
            if not isinstance(metadata, dict):
                continue
            path = metadata["path"]
            item = files.setdefault(path, {
                **deepcopy(metadata), "source_block_ids": [], "source_paths": [],
            })
            block_id = ref.get("block_id")
            if isinstance(block_id, str) and block_id and block_id not in item["source_block_ids"]:
                item["source_block_ids"].append(block_id)
            source_path = ref.get("path")
            if isinstance(source_path, str) and source_path and source_path not in item["source_paths"]:
                item["source_paths"].append(source_path)
    return {
        "schema_version": ASSET_MANIFEST_SCHEMA,
        "asset_file_count": len(files),
        "files": [files[path] for path in sorted(files)],
    }


def _copy_verified(files: dict[str, Path], output: Path) -> None:
    for relative, source in files.items():
        target = _resolve_inside(output, relative, error="asset_output_path_escapes_output")
        target.parent.mkdir(parents=True, exist_ok=True)
        if source != target:
            shutil.copyfile(source, target)
        # 同目录复用和跨目录复制都必须复核目标，而不是只相信源文件。
        metadata_path = Path(relative)
        expected_hash = metadata_path.stem
        if sha256_file(target) != expected_hash:
            raise ValueError("asset_copy_hash_mismatch")


def copy_materialized_assets(
    records: Iterable[dict[str, Any]], source_root: str | Path, output: str | Path,
) -> dict[str, Any]:
    """把已固化的记录复制到另一受管目录，输入记录保持不变。"""
    copied = deepcopy(list(records))
    files = verify_materialized_assets(copied, source_root)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    _copy_verified(files, output)
    return _asset_manifest(copied)


def source_asset_fingerprint(ir: dict[str, Any], source_root: str | Path) -> str | None:
    """把上游资产当前字节纳入检查点，防止同一路径换图后误复用旧产物。"""
    root = Path(source_root).resolve()
    values: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    for page in ir.get("pages", []) or []:
        for block in page.get("blocks", []) or []:
            metadata = block.get("metadata") or {}
            candidates: list[tuple[str, str]] = []
            if isinstance(metadata.get("asset_path"), str) and metadata["asset_path"]:
                candidates.append(("asset_path", metadata["asset_path"]))
            for path in metadata.get("asset_paths", []) if isinstance(metadata.get("asset_paths"), list) else []:
                if isinstance(path, str) and path:
                    candidates.append(("asset_paths", path))
            native_kind = metadata.get("raw_label", block.get("block_type", block.get("kind")))
            if native_kind in {"image", "figure", "chart"}:
                for path in metadata.get("refs", []) if isinstance(metadata.get("refs"), list) else []:
                    if isinstance(path, str) and path:
                        candidates.append(("refs", path))
            for field, value in candidates:
                relative = _safe_relative(value)
                key = (str(block.get("block_id", block.get("id"))), field, relative)
                if key in seen:
                    continue
                seen.add(key)
                source = _resolve_inside(root, relative, error="asset_path_escapes_input")
                if not source.is_file():
                    raise ValueError("asset_source_file_missing")
                values.append({
                    "block_id": key[0], "source_field": field, "path": relative,
                    "sha256": sha256_file(source), "size_bytes": source.stat().st_size,
                    "mime_type": _mime_type(relative),
                })
    if not values:
        return None
    import json
    payload = json.dumps(values, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def materialize_assets(
    records: Iterable[dict[str, Any]], source_root: str | Path, output: str | Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """固化原始或已固化 refs；返回深拷贝记录，不改写上游 chunks。

    已存在 ``file`` 时以其受管路径为源并复核全部声明；否则以原始 ``path``
    相对 ``source_root`` 定位。绝对路径、路径穿越和逃逸 symlink 均拒绝。
    """
    copied = deepcopy(list(records))
    source_root = Path(source_root).resolve()
    source_files: dict[str, Path] = {}
    for record in copied:
        refs = record.get("asset_refs", [])
        if not isinstance(refs, list):
            raise ValueError("asset_refs_require_list")
        for ref in refs:
            if not isinstance(ref, dict):
                raise ValueError("asset_ref_requires_object")
            original = ref.get("path")
            original = _safe_relative(original)
            existing = ref.get("file")
            if existing is not None:
                metadata = _validate_file_metadata(existing)
                source = _resolve_inside(
                    source_root, metadata["path"], error="asset_file_path_escapes_input",
                )
                _verify_one(source_root, metadata)
            else:
                source = _resolve_inside(source_root, original, error="asset_path_escapes_input")
                if not source.is_file():
                    raise ValueError("asset_source_file_missing")
                sha256 = sha256_file(source)
                metadata = {
                    "schema_version": ASSET_FILE_SCHEMA,
                    "path": _managed_path(sha256, original),
                    "sha256": sha256,
                    "size_bytes": source.stat().st_size,
                    "mime_type": _mime_type(original),
                }
            ref["file"] = metadata
            previous = source_files.get(metadata["path"])
            if previous is not None and previous != source:
                # 内容寻址路径相同但源文件不同，只有字节也完全相同才允许去重。
                if sha256_file(previous) != metadata["sha256"] or sha256_file(source) != metadata["sha256"]:
                    raise ValueError("asset_content_address_conflict")
            source_files[metadata["path"]] = source

    # 所有引用先解析并复核，再开始复制，避免半份资产被当成可用产物。
    files = {}
    for record in copied:
        for ref in record.get("asset_refs", []) or []:
            metadata = ref["file"]
            source = source_files[metadata["path"]]
            if (
                not source.is_file() or source.stat().st_size != metadata["size_bytes"]
                or sha256_file(source) != metadata["sha256"]
            ):
                raise ValueError("asset_source_content_hash_mismatch")
            files[metadata["path"]] = source
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    _copy_verified(files, output)
    return copied, _asset_manifest(copied)
