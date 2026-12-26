#!/usr/bin/env python3
"""离线刷新缓存切块中的表格结构，供导出/索引脚本复用（0 API、不重跑 VLM/OCR）。

背景：表格解析结果缓存在 chunks.jsonl 的 metadata.block_metadata[*].metadata.table_structure
里。解析器修复（如 OTSL 表头判定）合入后，旧切块缓存不会自动更新；直接改原缓存又会破坏
旧实验可复现性。本脚本把刷新后的切块写到新的空目录，原目录只读不动：
- 非 chunks.jsonl 的小配置文件直接复制，大二进制资产用硬链接（失败回退复制）；
- 表格原文只按 block_id 从 parsed/*/results/document.json 读取，不拼接上下文猜测；
- parse_table_text 返回 None 时移除旧 table_structure（失败关闭，不保留已知错位结构）；
- chunk 的 text / body_text 保持逐字原文不动，由导出层 adapter 按新结构生成检索视图。
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import sys
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from doc_parser.table_structure import parse_table_text


def _load_block_texts(parsed_root: Path) -> dict[str, dict[str, str]]:
    result: dict[str, dict[str, str]] = {}
    for doc_json in sorted(parsed_root.glob("*/results/document.json")):
        doc = json.loads(doc_json.read_text(encoding="utf-8-sig"))
        document_id = doc.get("document_id")
        if not isinstance(document_id, str) or not document_id:
            continue
        mapping = result.setdefault(document_id, {})
        for page in doc.get("pages") or []:
            if not isinstance(page, Mapping):
                continue
            for block in page.get("blocks") or []:
                if not isinstance(block, Mapping):
                    continue
                block_id = block.get("block_id")
                text = block.get("text")
                if isinstance(block_id, str) and isinstance(text, str):
                    mapping[block_id] = text
    return result


def refresh_chunks_for_tables(
    chunks: list[Mapping[str, Any]], block_texts: Mapping[str, str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """返回（深拷贝刷新后的 chunks, 本篇统计）；纯内存操作便于单测。"""
    output_chunks = deepcopy(list(chunks))
    stats: dict[str, Any] = {
        "table_structure_entries": 0,
        "updated": 0,
        "removed_unparsed": 0,
        "missing_source_block": 0,
        "shape_changed": 0,
        "old_with_header_entries": 0,
        "new_with_header_entries": 0,
        "header_block_ids": [],
    }
    header_blocks: set[str] = set()
    for chunk in output_chunks:
        metadata = chunk.get("metadata")
        if not isinstance(metadata, dict):
            continue
        entries = metadata.get("block_metadata")
        if not isinstance(entries, list):
            continue
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            bm_meta = entry.get("metadata")
            if not isinstance(bm_meta, dict):
                continue
            old_ts = bm_meta.get("table_structure")
            if not isinstance(old_ts, dict):
                continue
            stats["table_structure_entries"] += 1
            if old_ts.get("header_row_count"):
                stats["old_with_header_entries"] += 1
            block_id = entry.get("block_id")
            raw_text = block_texts.get(block_id) if isinstance(block_id, str) else None
            if raw_text is None:
                stats["missing_source_block"] += 1
                continue
            new_ts = parse_table_text(raw_text)
            if new_ts is None:
                bm_meta.pop("table_structure", None)
                stats["removed_unparsed"] += 1
                continue
            if (
                new_ts.get("row_count") != old_ts.get("row_count")
                or new_ts.get("column_count") != old_ts.get("column_count")
            ):
                stats["shape_changed"] += 1
            bm_meta["table_structure"] = new_ts
            stats["updated"] += 1
            if new_ts.get("header_row_count") and isinstance(block_id, str):
                header_blocks.add(block_id)
    stats["new_with_header_entries"] = sum(
        1 for c in output_chunks
        for e in ((c.get("metadata") or {}).get("block_metadata") or [])
        if isinstance(e, dict) and isinstance(e.get("metadata"), dict)
        and (e["metadata"].get("table_structure") or {}).get("header_row_count")
    )
    stats["header_block_ids"] = sorted(header_blocks)
    return output_chunks, stats


def _copy_or_link_tree(src: Path, dst: Path) -> None:
    """复制配置/文本小文件，硬链接大二进制文件（目标不存在才创建）。"""
    dst.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        if item.name == "chunks.jsonl":
            continue
        target = dst / item.name
        if item.is_dir():
            _copy_or_link_tree(item, target)
        else:
            if target.exists():
                continue
            if item.suffix.lower() in {".json", ".jsonl", ".md", ".txt"}:
                shutil.copy2(item, target)
            else:
                try:
                    os.link(item, target)
                except OSError:
                    shutil.copy2(item, target)


def refresh_chunks_root(
    chunks_root: Path, parsed_root: Path, output: Path,
) -> dict[str, Any]:
    if not chunks_root.is_dir():
        raise ValueError(f"切块目录不存在：{chunks_root}")
    if not parsed_root.is_dir():
        raise ValueError(f"解析产物目录不存在：{parsed_root}")
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"输出目录必须不存在或为空，避免混入旧产物：{output}")
    output.mkdir(parents=True, exist_ok=True)

    block_texts_by_doc = _load_block_texts(parsed_root)
    upstream_manifest = chunks_root / "batch-manifest.json"
    if upstream_manifest.is_file():
        shutil.copy2(upstream_manifest, output / "batch-manifest.json")

    documents: list[dict[str, Any]] = []
    all_header_blocks: set[str] = set()
    totals = {
        "table_structure_entries": 0, "updated": 0, "removed_unparsed": 0,
        "missing_source_block": 0, "shape_changed": 0,
        "old_with_header_entries": 0, "new_with_header_entries": 0,
    }
    for chunks_path in sorted(chunks_root.rglob("chunks.jsonl")):
        rel_parent = chunks_path.parent.relative_to(chunks_root)
        dst_dir = output / rel_parent
        _copy_or_link_tree(chunks_path.parent, dst_dir)
        chunks = [
            json.loads(line)
            for line in chunks_path.read_text(encoding="utf-8-sig").splitlines()
            if line.strip()
        ]
        doc_id = chunks[0].get("document_id") if chunks else ""
        block_texts = block_texts_by_doc.get(doc_id, {})
        new_chunks, stats = refresh_chunks_for_tables(chunks, block_texts)
        (dst_dir / "chunks.jsonl").write_text(
            "".join(json.dumps(c, ensure_ascii=False) + "\n" for c in new_chunks),
            encoding="utf-8",
        )
        for key in totals:
            totals[key] += stats[key]
        all_header_blocks.update(stats["header_block_ids"])
        documents.append({
            "relative_dir": rel_parent.as_posix(), "document_id": doc_id,
            "chunk_count": len(new_chunks),
            "stats": {k: v for k, v in stats.items() if k != "header_block_ids"},
        })

    report = {
        "schema_version": "table-structure-refresh-report.v1",
        "source_chunks_root": str(chunks_root.resolve()),
        "parsed_root": str(parsed_root.resolve()),
        "output_root": str(output.resolve()),
        "document_count": len(documents),
        "totals": {
            **totals,
            "unique_blocks_with_headers_after": len(all_header_blocks),
        },
        "documents": documents,
        "api_calls": 0,
    }
    (output / "table-structure-refresh-report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunks-root", required=True, type=Path)
    parser.add_argument("--parsed-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = refresh_chunks_root(args.chunks_root.resolve(), args.parsed_root.resolve(), args.output.resolve())
    print(json.dumps(report["totals"], ensure_ascii=False))


if __name__ == "__main__":
    main()
