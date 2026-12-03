#!/usr/bin/env python3
"""把单文档或整个切块批次导出为 M2 统一检索单元。"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from doc_chunking.engine import read_source_snapshot
from hybrid_retrieval.adapter import PRODUCERS, adapt_structural_chunks
from hybrid_retrieval.assets import copy_materialized_assets, materialize_assets
from hybrid_retrieval.embedding import SentenceTransformerEmbedder, attach_content_addressed_vectors
from hybrid_retrieval.merge import merge_retrieval_exports


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, records) -> None:
    path.write_text("".join(
        json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n" for record in records
    ), encoding="utf-8")


def _read_chunks(path: Path) -> tuple[bytes, list[dict]]:
    raw = path.read_bytes()
    chunks = []
    for line_no, line in enumerate(raw.decode("utf-8-sig").splitlines(), 1):
        if line.strip():
            try:
                chunks.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"chunks JSONL 第 {line_no} 行无效：{exc}") from exc
    return raw, chunks


def _export_chunks(
    raw: bytes, chunks: list[dict], *, security: dict, producer: str, output: Path,
    source_dir: Path, embedder=None,
) -> dict:
    result = adapt_structural_chunks(chunks, security=security, producer=producer)
    if not result["retrieval_units"] and not result["asset_units"]:
        raise ValueError("no_nonempty_retrieval_units")
    chunks, input_asset_manifest = materialize_assets(chunks, source_dir, output)
    result = adapt_structural_chunks(chunks, security=security, producer=producer)
    source_metadata, fixed_original = read_source_snapshot(source_dir)
    if source_metadata.get("document_id") != result["document_id"]:
        raise ValueError("source_snapshot_document_id_mismatch")
    chunking_values = {
        json.dumps(chunk.get("metadata", {}).get("chunking"), ensure_ascii=False, sort_keys=True)
        for chunk in chunks
    }
    if len(chunking_values) != 1:
        raise ValueError("chunks_inconsistent_chunking_configuration")
    chunking = json.loads(chunking_values.pop())
    output.mkdir(parents=True, exist_ok=True)
    # materialize_assets 已把文件复制到导出目录；再按导出后的记录复核一次，
    # 确保清单指向的是自包含副本，而不是上游目录。
    asset_manifest = copy_materialized_assets(result["asset_units"], output, output)
    if asset_manifest != input_asset_manifest:
        raise ValueError("exported_asset_manifest_mismatch")
    snapshot = source_metadata["source_snapshot"]
    snapshot_target = output / snapshot["path"]
    snapshot_target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(fixed_original, snapshot_target)
    if _sha256_file(snapshot_target) != source_metadata["source_sha256"]:
        raise ValueError("exported_source_snapshot_hash_mismatch")
    units = result["retrieval_units"]
    vectorization = {}
    # 纯资产文档没有可编码文本；即使调用者提供了嵌入模型，也不能对空列表
    # 编码或伪造一条空字符串向量。普通文本单元仍全部需要预计算向量。
    vectorization_performed = embedder is not None and bool(units)
    if vectorization_performed:
        units, vectorization = attach_content_addressed_vectors(units, embedder, output)
    _write_jsonl(output / "retrieval-units.jsonl", units)
    _write_jsonl(output / "retrieval-parents.jsonl", result["parents"])
    _write_jsonl(output / "retrieval-assets.jsonl", result["asset_units"])
    manifest = {
        "schema_version": "retrieval-preparation.v1",
        "document_id": result["document_id"], "producer": result["producer"],
        "identity_scheme": source_metadata["identity_scheme"],
        "source_path": source_metadata["source_path"],
        "source_sha256": source_metadata["source_sha256"],
        "source_snapshot": snapshot,
        "source_chunks_sha256": hashlib.sha256(raw).hexdigest(),
        "unit_count": len(result["retrieval_units"]), "parent_count": len(result["parents"]),
        "asset_unit_count": len(result["asset_units"]),
        "asset_file_count": asset_manifest["asset_file_count"],
        "asset_manifest": asset_manifest,
        "embedding_field": "embedding_text", "vectorization_performed": vectorization_performed,
        **vectorization,
        "chunking": chunking,
        "retrieval_weight_training_performed": False,
        "self_check": result["self_check"],
    }
    _write_json(output / "manifest.json", manifest)
    return manifest


def _passed_integrity(chunks_path: Path) -> bool:
    try:
        check = json.loads(chunks_path.with_name("self_check.json").read_text(encoding="utf-8-sig"))
        return check.get("integrity", {}).get("status") == "passed"
    except (OSError, UnicodeError, ValueError, TypeError, AttributeError, json.JSONDecodeError):
        return False


def _export_batch(input_root: Path, security: dict, producer: str, output: Path, *, embedder=None) -> dict:
    input_root = input_root.resolve()
    output = output.resolve()
    chunks_paths = sorted(
        path for path in input_root.rglob("chunks.jsonl")
        if path.is_file() and output != path.parent and output not in path.parents
    )
    if not chunks_paths:
        raise ValueError("batch_input_contains_no_chunks.jsonl")
    exports = []
    documents = []
    skipped = []
    upstream_manifest_path = input_root / "batch-manifest.json"
    if upstream_manifest_path.is_file():
        upstream = json.loads(upstream_manifest_path.read_text(encoding="utf-8-sig"))
        for row in upstream.get("documents", []):
            if isinstance(row, dict) and row.get("status") == "failed":
                skipped.append({
                    "document": row.get("document"), "reason": "upstream_chunk_failed",
                    "error_type": row.get("error_type"), "error": row.get("error"),
                })
    for chunks_path in chunks_paths:
        relative = chunks_path.parent.relative_to(input_root)
        name = relative.as_posix() if relative.parts else chunks_path.parent.name
        if not _passed_integrity(chunks_path):
            skipped.append({"document": name, "reason": "integrity_not_passed"})
            continue
        raw, chunks = _read_chunks(chunks_path)
        if not chunks:
            skipped.append({"document": name, "reason": "empty_chunk_file"})
            continue
        export_dir = output / "documents" / relative
        try:
            manifest = _export_chunks(
                raw, chunks, security=security, producer=producer, output=export_dir,
                source_dir=chunks_path.parent, embedder=embedder,
            )
        except ValueError as exc:
            if str(exc) != "no_nonempty_retrieval_units":
                raise
            skipped.append({
                "document": name, "reason": "no_nonempty_retrieval_units",
                "detail": "全部 child 均为空白文本；来源仍保留在原 chunks.jsonl",
            })
            print(f"[retrieval-export] {name}: skipped=no_nonempty_retrieval_units", flush=True)
            continue
        exports.append(export_dir)
        documents.append({
            "document": name, "document_id": manifest["document_id"],
            "unit_count": manifest["unit_count"], "parent_count": manifest["parent_count"],
            "asset_unit_count": manifest["asset_unit_count"],
            "output": str(export_dir),
        })
        print(
            f"[retrieval-export] {name}: units={manifest['unit_count']}, "
            f"parents={manifest['parent_count']}, assets={manifest['asset_unit_count']}", flush=True,
        )
    if not exports:
        raise ValueError("no_passed_nonempty_chunk_documents")
    merged = merge_retrieval_exports(exports, output / "merged")
    batch_manifest = {
        "schema_version": "retrieval-batch-preparation.v1", "status": "passed",
        "input_root": str(input_root), "producer": producer,
        "embedding_model": getattr(embedder, "model_id", None) if merged["vectorization_performed"] else None,
        "vectorization_performed": merged["vectorization_performed"],
        "discovered_chunk_file_count": len(chunks_paths),
        "exported_document_count": len(exports), "skipped_documents": skipped,
        "documents": documents, "merge": merged,
    }
    _write_json(output / "batch-manifest.json", batch_manifest)
    return batch_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="单文档 chunks.jsonl，或切块批次根目录")
    parser.add_argument("--security", required=True, type=Path, help="显式权限策略 JSON")
    parser.add_argument("--producer", required=True, choices=sorted(PRODUCERS))
    parser.add_argument("--output", required=True, type=Path, help="新的空输出目录")
    parser.add_argument(
        "--model", help="提供则在构建期生成内容寻址向量；版本发布输入必须使用该模式",
    )
    parser.add_argument(
        "--allow-model-download", action="store_true",
        help="显式允许从模型站下载；默认 local_files_only=True，不联网",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if not args.input.exists():
        parser.error("输入 chunks.jsonl 或切块批次目录不存在")
    if not args.security.is_file():
        parser.error("权限策略 JSON 不存在")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("输出目录必须为空，避免混合两次实验产物")
    if args.allow_model_download and not args.model:
        parser.error("--allow-model-download 需要同时提供 --model")
    try:
        security = json.loads(args.security.read_text(encoding="utf-8-sig"))
        embedder = None
        if args.model:
            embedder = SentenceTransformerEmbedder(
                args.model, device=args.device, batch_size=args.batch_size,
                allow_download=args.allow_model_download,
            )
        if args.input.is_dir():
            result = _export_batch(args.input, security, args.producer, args.output, embedder=embedder)
            merged = result["merge"]
            summary = {
                "status": "passed", "mode": "batch",
                "document_count": merged["document_count"],
                "unit_count": merged["unit_count"], "parent_count": merged["parent_count"],
                "asset_unit_count": merged["asset_unit_count"],
                "skipped_count": len(result["skipped_documents"]),
                "retrieval_units": str(args.output / "merged" / "retrieval-units.jsonl"),
                "parents": str(args.output / "merged" / "retrieval-parents.jsonl"),
                "assets": str(args.output / "merged" / "retrieval-assets.jsonl"),
                "manifest": str(args.output / "batch-manifest.json"),
            }
        else:
            if args.input.name != "chunks.jsonl":
                raise ValueError("单文件输入必须名为 chunks.jsonl")
            raw, chunks = _read_chunks(args.input)
            manifest = _export_chunks(
                raw, chunks, security=security, producer=args.producer, output=args.output,
                source_dir=args.input.parent, embedder=embedder,
            )
            summary = {
                "document_id": manifest["document_id"], "producer": manifest["producer"],
                "retrieval_units": str(args.output / "retrieval-units.jsonl"),
                "parents": str(args.output / "retrieval-parents.jsonl"),
                "unit_count": manifest["unit_count"], "parent_count": manifest["parent_count"],
                "asset_unit_count": manifest["asset_unit_count"],
                "assets": str(args.output / "retrieval-assets.jsonl"),
                "status": "passed",
            }
    except (ValueError, RuntimeError, UnicodeError, OSError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
        return
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
