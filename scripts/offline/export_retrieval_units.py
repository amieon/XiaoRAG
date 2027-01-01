#!/usr/bin/env python3
"""把单文档或整个切块批次导出为 M2 统一检索单元。"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from doc_chunking.engine import read_source_snapshot
from hybrid_retrieval.adapter import PRODUCERS, adapt_structural_chunks
from hybrid_retrieval.assets import (
    _asset_manifest,
    copy_materialized_assets,
    materialize_assets,
)
from hybrid_retrieval.embedding import SentenceTransformerEmbedder
from hybrid_retrieval.merge import merge_retrieval_exports
from hybrid_retrieval.search_corpus import (
    build_corpus_bm25,
    derive_search_views,
    search_records,
    split_search_records,
    vectorize_records,
    write_search_corpus,
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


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


def _asset_manifest_without_visual_noise(
    input_manifest: dict, asset_manifest: dict, self_check: dict, chunks: list[dict],
) -> bool:
    """复核导出清单相对上游清单的差异只能来自「剔除视觉噪声 child」。

    与 adapter 行为严格对齐：适配器对非噪声 child 的 ``asset_refs`` 原样保留（深拷贝），
    因此剔除噪声 child 后由保留 child 重新生成的 ``_asset_manifest`` 必须与实际导出清单完全一致。
    共享图片（同一文件被噪声块与正常块同时引用）会被正常保留，仅其 ``source_block_ids``
    中的噪声块引用被剪掉；同时保留以下针对上游清单的硬性安全校验：
    - 导出文件必须在上游清单中存在，且 sha256/size/mime 等文件元数据完全一致；
    - 导出保留的块引用必须是上游引用子集，被剪掉的块引用全部属于噪声块；
    - 若某文件整体未进入导出清单，其上游全部块引用必须都属于噪声块（绝不允许删掉仍被正常块引用的文件）。
    """
    excluded_child_ids = set(self_check.get("excluded_visual_noise_child_ids") or [])
    if not excluded_child_ids or not chunks:
        return False
    noise_block_ids = {
        block_id
        for chunk in chunks
        if chunk.get("level") == "child" and chunk.get("chunk_id") in excluded_child_ids
        for block_id in chunk.get("source_block_ids") or []
    }
    if not noise_block_ids:
        return False
    kept_children = [
        chunk for chunk in chunks
        if chunk.get("level") == "child" and chunk.get("chunk_id") not in excluded_child_ids
    ]
    expected = _asset_manifest(kept_children)
    if expected != asset_manifest:
        return False

    in_by_path = {item["path"]: item for item in input_manifest.get("files", [])}
    out_by_path = {item["path"]: item for item in asset_manifest.get("files", [])}
    for path, out_item in out_by_path.items():
        in_item = in_by_path.get(path)
        if in_item is None:
            return False
        for key in ("schema_version", "path", "sha256", "size_bytes", "mime_type"):
            if out_item.get(key) != in_item.get(key):
                return False
        in_blocks = set(in_item.get("source_block_ids", []))
        out_blocks = set(out_item.get("source_block_ids", []))
        if not out_blocks or not out_blocks.issubset(in_blocks):
            return False
        if not (in_blocks - out_blocks).issubset(noise_block_ids):
            return False
    for path, in_item in in_by_path.items():
        if path not in out_by_path:
            in_blocks = set(in_item.get("source_block_ids", []))
            if not in_blocks or not in_blocks.issubset(noise_block_ids):
                return False
    return True


def _export_chunks(
    raw: bytes, chunks: list[dict], *, security: dict, producer: str, output: Path,
    source_dir: Path, embedder=None, reuse_dirs: tuple[Path, ...] = (),
    include_asset_inventory: bool = False,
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
    if asset_manifest != input_asset_manifest and not _asset_manifest_without_visual_noise(
        input_asset_manifest, asset_manifest, result["self_check"], chunks,
    ):
        raise ValueError("exported_asset_manifest_mismatch")
    snapshot = source_metadata["source_snapshot"]
    snapshot_target = output / snapshot["path"]
    snapshot_target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(fixed_original, snapshot_target)
    if _sha256_file(snapshot_target) != source_metadata["source_sha256"]:
        raise ValueError("exported_source_snapshot_hash_mismatch")
    units = result["retrieval_units"]
    assets = result["asset_units"]
    # 派生检索视图在导出层一次性完成：图题代理与表格行都是检索单元的确定性派生，
    # 索引层只装配，不再重算。
    asset_search, table_rows = derive_search_views(
        units, assets, include_inventory=include_asset_inventory,
    )
    records = search_records(units, asset_search, table_rows)
    vectorization = {}
    # 纯资产且无题注的文档没有可编码文本；即使调用者提供了嵌入模型，也不能对空列表
    # 编码或伪造一条空字符串向量。有可检索记录时全部记录都需要预计算向量。
    vectorization_performed = embedder is not None and bool(records)
    if vectorization_performed:
        records, vectorization = vectorize_records(records, embedder, output, reuse_dirs=reuse_dirs)
        units, asset_search, table_rows = split_search_records(records)
    bm25 = build_corpus_bm25(records) if records else None
    write_search_corpus(
        output, units=units, parents=result["parents"], assets=assets,
        asset_search=asset_search, table_rows=table_rows, bm25=bm25,
    )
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
        "asset_search_count": len(asset_search),
        "asset_inventory_performed": bool(include_asset_inventory),
        "table_row_count": len(table_rows),
        "search_record_count": len(records),
        "bm25_performed": bm25 is not None,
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


def _export_batch(
    input_root: Path, security: dict, producer: str, output: Path, *,
    embedder=None, reuse_dirs: tuple[Path, ...] = (),
    include_asset_inventory: bool = False,
) -> dict:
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
                # 本批次已导出的文档目录一并作为复用来源，跨文档相同正文只编码一次。
                reuse_dirs=(*reuse_dirs, *exports),
                include_asset_inventory=include_asset_inventory,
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
    parser.add_argument(
        "--reuse-vectors", action="append", default=[], type=Path, metavar="DIR",
        help="可重复；已有的导出目录或版本库根，命中内容寻址向量则复用而不重新编码",
    )
    parser.add_argument(
        "--asset-inventory", action="store_true",
        help="额外导出资产清单检索记录（页码/类型/题注），供计数类问题使用",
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
    if args.reuse_vectors and not args.model:
        parser.error("--reuse-vectors 需要同时提供 --model")
    for directory in args.reuse_vectors:
        if not directory.is_dir():
            parser.error(f"--reuse-vectors 目录不存在：{directory}")
        if directory.resolve() == args.output.resolve():
            parser.error("--reuse-vectors 不能指向本次输出目录")
    try:
        security = json.loads(args.security.read_text(encoding="utf-8-sig"))
        embedder = None
        if args.model:
            embedder = SentenceTransformerEmbedder(
                args.model, device=args.device, batch_size=args.batch_size,
                allow_download=args.allow_model_download,
            )
        reuse_dirs = tuple(item.resolve() for item in args.reuse_vectors)
        if args.input.is_dir():
            result = _export_batch(
                args.input, security, args.producer, args.output,
                embedder=embedder, reuse_dirs=reuse_dirs,
                include_asset_inventory=args.asset_inventory,
            )
            merged = result["merge"]
            summary = {
                "status": "passed", "mode": "batch",
                "document_count": merged["document_count"],
                "unit_count": merged["unit_count"], "parent_count": merged["parent_count"],
                "asset_unit_count": merged["asset_unit_count"],
                "asset_search_count": merged["asset_search_count"],
                "table_row_count": merged["table_row_count"],
                "search_record_count": merged["search_record_count"],
                "skipped_count": len(result["skipped_documents"]),
                "retrieval_units": str(args.output / "merged" / "retrieval-units.jsonl"),
                "parents": str(args.output / "merged" / "retrieval-parents.jsonl"),
                "assets": str(args.output / "merged" / "retrieval-assets.jsonl"),
                "asset_search": str(args.output / "merged" / "retrieval-asset-search.jsonl"),
                "table_rows": str(args.output / "merged" / "retrieval-table-rows.jsonl"),
                "bm25_index": str(args.output / "merged" / "bm25-index.json"),
                "manifest": str(args.output / "batch-manifest.json"),
            }
        else:
            if args.input.name != "chunks.jsonl":
                raise ValueError("单文件输入必须名为 chunks.jsonl")
            raw, chunks = _read_chunks(args.input)
            manifest = _export_chunks(
                raw, chunks, security=security, producer=args.producer, output=args.output,
                source_dir=args.input.parent, embedder=embedder, reuse_dirs=reuse_dirs,
                include_asset_inventory=args.asset_inventory,
            )
            summary = {
                "document_id": manifest["document_id"], "producer": manifest["producer"],
                "retrieval_units": str(args.output / "retrieval-units.jsonl"),
                "parents": str(args.output / "retrieval-parents.jsonl"),
                "unit_count": manifest["unit_count"], "parent_count": manifest["parent_count"],
                "asset_unit_count": manifest["asset_unit_count"],
                "asset_search_count": manifest["asset_search_count"],
                "table_row_count": manifest["table_row_count"],
                "search_record_count": manifest["search_record_count"],
                "assets": str(args.output / "retrieval-assets.jsonl"),
                "asset_search": str(args.output / "retrieval-asset-search.jsonl"),
                "table_rows": str(args.output / "retrieval-table-rows.jsonl"),
                "bm25_index": str(args.output / "bm25-index.json"),
                "status": "passed",
            }
    except (ValueError, RuntimeError, UnicodeError, OSError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
        return
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
