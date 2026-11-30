"""按稳定块 ID 与原始阅读顺序比较两版 DocumentIR 全文，不比较 JSON 元数据。"""
from __future__ import annotations

from difflib import SequenceMatcher, unified_diff
import hashlib
import json
from pathlib import Path
from typing import Any

from document_identity import DOCUMENT_IDENTITY_SCHEME
from .document_ir import DocumentIR, iter_blocks


TEXT_DIFF_SCHEMA = "document-full-text-diff.v1"


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _read_document(path: str | Path) -> tuple[Path, bytes, DocumentIR]:
    source = Path(path).resolve()
    if not source.is_file():
        raise ValueError(f"document_text_diff_input_not_found:{source}")
    raw = source.read_bytes()
    value = json.loads(raw.decode("utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"document_text_diff_requires_object:{source}")
    if value.get("identity_scheme") != DOCUMENT_IDENTITY_SCHEME:
        raise ValueError(f"document_text_diff_requires_source-path-sha256-v1:{source}")
    return source, raw, DocumentIR.from_dict(value)


def _full_text(blocks) -> str:
    return "\n".join(block.text for block in blocks)


def _character_edits(old: str, new: str) -> list[dict[str, Any]]:
    edits = []
    for kind, old_start, old_end, new_start, new_end in SequenceMatcher(
        None, old, new, autojunk=False,
    ).get_opcodes():
        if kind == "equal":
            continue
        edits.append({
            "kind": kind,
            "old_range": [old_start, old_end],
            "new_range": [new_start, new_end],
            "old_text": old[old_start:old_end],
            "new_text": new[new_start:new_end],
        })
    return edits


def _unified_diff(old: str, new: str, old_name: str, new_name: str, context: int) -> str:
    # difflib 要求每行都有换行，否则相邻 diff 行会在终端粘连；全文哈希仍按原文计算。
    old_lines = [line + "\n" for line in old.splitlines()]
    new_lines = [line + "\n" for line in new.splitlines()]
    return "".join(unified_diff(
        old_lines, new_lines, fromfile=old_name, tofile=new_name, n=context,
    ))


def diff_document_text_files(
    old: str | Path, new: str | Path, *, context: int = 3,
) -> dict[str, Any]:
    if type(context) is not int or context < 0:
        raise ValueError("document_text_diff_context_must_be_nonnegative_integer")
    old_path, old_raw, old_document = _read_document(old)
    new_path, new_raw, new_document = _read_document(new)
    if old_document.document_id != new_document.document_id:
        raise ValueError(
            "document_text_diff_requires_same_logical_document:"
            f"{old_document.document_id}!={new_document.document_id}"
        )

    old_blocks = list(iter_blocks(old_document))
    new_blocks = list(iter_blocks(new_document))
    old_by_id = {block.block_id: block for block in old_blocks}
    new_by_id = {block.block_id: block for block in new_blocks}
    common_ids = set(old_by_id) & set(new_by_id)
    changed_blocks = []
    for block in old_blocks:
        if block.block_id not in common_ids:
            continue
        new_block = new_by_id[block.block_id]
        if block.text == new_block.text:
            continue
        changed_blocks.append({
            "block_id": block.block_id,
            "page_id": block.page_id,
            "old_text": block.text,
            "new_text": new_block.text,
            "character_edits": _character_edits(block.text, new_block.text),
        })
    removed_blocks = [
        {"block_id": block.block_id, "page_id": block.page_id, "old_text": block.text}
        for block in old_blocks if block.block_id not in new_by_id
    ]
    added_blocks = [
        {"block_id": block.block_id, "page_id": block.page_id, "new_text": block.text}
        for block in new_blocks if block.block_id not in old_by_id
    ]
    old_text, new_text = _full_text(old_blocks), _full_text(new_blocks)
    old_order = [block.block_id for block in old_blocks]
    new_order = [block.block_id for block in new_blocks]
    return {
        "schema_version": TEXT_DIFF_SCHEMA,
        "document_id": old_document.document_id,
        "identity_scheme": DOCUMENT_IDENTITY_SCHEME,
        "old": {
            "path": str(old_path), "file_sha256": _sha256_bytes(old_raw),
            "source_content_hash": old_document.content_hash,
            "full_text_sha256": _sha256_bytes(old_text.encode("utf-8")),
            "character_count": len(old_text),
        },
        "new": {
            "path": str(new_path), "file_sha256": _sha256_bytes(new_raw),
            "source_content_hash": new_document.content_hash,
            "full_text_sha256": _sha256_bytes(new_text.encode("utf-8")),
            "character_count": len(new_text),
        },
        "summary": {
            "full_text_equal": old_text == new_text,
            "source_content_equal": old_document.content_hash == new_document.content_hash,
            "block_sequence_equal": old_order == new_order,
            "old_block_count": len(old_blocks),
            "new_block_count": len(new_blocks),
            "common_block_count": len(common_ids),
            "changed_text_block_count": len(changed_blocks),
            "added_block_count": len(added_blocks),
            "removed_block_count": len(removed_blocks),
        },
        "changed_blocks": changed_blocks,
        "added_blocks": added_blocks,
        "removed_blocks": removed_blocks,
        "unified_diff": _unified_diff(
            old_text, new_text, str(old_path), str(new_path), context,
        ),
        "note": (
            "全文按 DocumentIR 页号与 reading_order 顺序拼接，块间加入一个换行；"
            "character_edits 使用各块原文的 Unicode 字符区间，不包含 JSON 元数据。"
        ),
    }


def _quoted(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)


def format_document_text_diff(report: dict[str, Any], *, limit: int = 50) -> str:
    if type(limit) is not int or limit < 0:
        raise ValueError("document_text_diff_limit_must_be_nonnegative_integer")
    summary = report["summary"]
    if summary["full_text_equal"]:
        conclusion = (
            "两版 DocumentIR 块正文完全一致，原件 content_hash 也相同"
            if summary["source_content_equal"] else
            "两版 DocumentIR 块正文完全一致；但原件 content_hash 不同，不能据此称原始 DOCX 相同"
        )
    else:
        conclusion = (
            f"DocumentIR 块正文有差异：共同块改文本 {summary['changed_text_block_count']}，"
            f"新增块 {summary['added_block_count']}，删除块 {summary['removed_block_count']}"
        )
    lines = [
        f"旧文件：{report['old']['path']}",
        f"新文件：{report['new']['path']}",
        f"结论：{conclusion}",
        (
            f"document_id：{report['document_id']}；块：旧 {summary['old_block_count']}，"
            f"新 {summary['new_block_count']}，共同 {summary['common_block_count']}；"
            f"阅读顺序变化：{'否' if summary['block_sequence_equal'] else '是'}"
        ),
        (
            f"全文字符数：{report['old']['character_count']} → "
            f"{report['new']['character_count']}"
        ),
        f"旧原件 content_hash：{report['old']['source_content_hash']}",
        f"新原件 content_hash：{report['new']['source_content_hash']}",
        "范围：这里只证明 DocumentIR 块正文是否一致，不证明原始 DOCX 的文本框、页眉页脚、格式或容器元数据一致。",
    ]
    for block in report["changed_blocks"][:limit]:
        lines.append(f"[changed] {block['block_id']}")
        for edit in block["character_edits"]:
            lines.append(
                f"  {edit['kind']} 旧{edit['old_range']} {_quoted(edit['old_text'])}"
                f" → 新{edit['new_range']} {_quoted(edit['new_text'])}"
            )
    for block in report["removed_blocks"][:limit]:
        lines.append(f"[removed] {block['block_id']}：{_quoted(block['old_text'])}")
    for block in report["added_blocks"][:limit]:
        lines.append(f"[added] {block['block_id']}：{_quoted(block['new_text'])}")
    if report["unified_diff"]:
        lines.extend(["", "===== 全文 unified diff =====", report["unified_diff"].rstrip("\n")])
    return "\n".join(lines) + "\n"
