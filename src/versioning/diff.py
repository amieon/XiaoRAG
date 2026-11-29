"""比较版本库中各文档最近两个已发布 revision，不修改版本库。"""
from __future__ import annotations

from collections import Counter, defaultdict
import json
import os
from pathlib import Path
from typing import Any

from hybrid_retrieval.index import read_jsonl


DIFF_SCHEMA = "document-version-recent-diff.v1"


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _version_path(document_root: Path, revision: int) -> Path:
    return document_root / "versions" / f"r{revision:06d}"


def _unit_view(unit: dict) -> dict[str, Any]:
    ref = unit.get("vector_ref") or {}
    return {
        "content_hash": unit.get("content_hash"),
        "embedding_text": unit.get("embedding_text"),
        "body_text": unit.get("body_text"),
        "parent_key": unit.get("parent_key"),
        "unit_key": unit.get("unit_key"),
        "title_path": unit.get("title_path") or [],
        "vector_id": ref.get("vector_id"),
        "embedding_model": ref.get("embedding_model"),
    }


def _match_units(old_units: list[dict], new_units: list[dict]) -> dict[str, Any]:
    """正文哈希相同即同一内容；每版重排的 unit_id 不参与跨版匹配。"""
    old_by_hash = defaultdict(list)
    new_by_hash = defaultdict(list)
    for unit in old_units:
        old_by_hash[unit.get("content_hash")].append(unit)
    for unit in new_units:
        new_by_hash[unit.get("content_hash")].append(unit)

    unchanged = []
    moved = []
    consumed_old = set()
    consumed_new = set()
    for content_hash in sorted(set(old_by_hash) & set(new_by_hash)):
        old_group = old_by_hash[content_hash]
        new_group = new_by_hash[content_hash]
        # 重复正文先匹配完全相同的位置，避免 A/B 交换时被误报成两次移动。
        new_at_location = defaultdict(list)
        for new in new_group:
            new_at_location[(new.get("parent_key"), new.get("unit_key"))].append(new)
        remaining_old = []
        for old in old_group:
            location = (old.get("parent_key"), old.get("unit_key"))
            candidates = new_at_location.get(location) or []
            if not candidates:
                remaining_old.append(old)
                continue
            new = candidates.pop(0)
            consumed_old.add(id(old))
            consumed_new.add(id(new))
            view = _unit_view(new)
            view["vector_ref_reused"] = old.get("vector_ref") == new.get("vector_ref")
            unchanged.append(view)
        remaining_new = [new for new in new_group if id(new) not in consumed_new]
        for old, new in zip(remaining_old, remaining_new):
            consumed_old.add(id(old))
            consumed_new.add(id(new))
            moved.append({
                **_unit_view(new),
                "old_parent_key": old.get("parent_key"),
                "new_parent_key": new.get("parent_key"),
                "old_unit_key": old.get("unit_key"),
                "new_unit_key": new.get("unit_key"),
                "vector_ref_reused": old.get("vector_ref") == new.get("vector_ref"),
            })

    removed = [_unit_view(unit) for unit in old_units if id(unit) not in consumed_old]
    added = [_unit_view(unit) for unit in new_units if id(unit) not in consumed_new]
    return {
        "added": added,
        "removed": removed,
        "moved": moved,
        "unchanged_count": len(unchanged),
    }


def _compare_parents(old_parents: list[dict], new_parents: list[dict]) -> dict[str, Any]:
    old_by_key = {parent.get("parent_key"): parent for parent in old_parents}
    new_by_key = {parent.get("parent_key"): parent for parent in new_parents}
    if len(old_by_key) != len(old_parents) or len(new_by_key) != len(new_parents):
        raise ValueError("version_diff_duplicate_parent_key")
    added = sorted(set(new_by_key) - set(old_by_key))
    removed = sorted(set(old_by_key) - set(new_by_key))
    changed = []
    for key in sorted(set(old_by_key) & set(new_by_key)):
        old, new = old_by_key[key], new_by_key[key]
        if any(old.get(field) != new.get(field) for field in ("text", "body_text", "title_path")):
            changed.append({
                "parent_key": key,
                "old_text": old.get("text"),
                "new_text": new.get("text"),
                "old_title_path": old.get("title_path") or [],
                "new_title_path": new.get("title_path") or [],
            })
    return {"added_keys": added, "removed_keys": removed, "changed": changed}


def diff_version_directories(old: str | Path, new: str | Path) -> dict[str, Any]:
    """比较两个完整版本目录；只读，正文增删不猜测哪一对是“修改”。"""
    old, new = Path(old).resolve(), Path(new).resolve()
    old_manifest = _read_json(old / "manifest.json")
    new_manifest = _read_json(new / "manifest.json")
    if old_manifest.get("document_key") != new_manifest.get("document_key"):
        raise ValueError("version_diff_document_mismatch")
    old_units = read_jsonl(old / "retrieval-units.jsonl")
    new_units = read_jsonl(new / "retrieval-units.jsonl")
    old_parents = read_jsonl(old / "retrieval-parents.jsonl")
    new_parents = read_jsonl(new / "retrieval-parents.jsonl")
    unit_changes = _match_units(old_units, new_units)
    parent_changes = _compare_parents(old_parents, new_parents)
    old_vector_ids = Counter(
        (unit.get("vector_ref") or {}).get("vector_id") for unit in old_units
    )
    new_vector_ids = Counter(
        (unit.get("vector_ref") or {}).get("vector_id") for unit in new_units
    )
    return {
        "schema_version": DIFF_SCHEMA,
        "document_key": new_manifest.get("document_key"),
        "source_path": new_manifest.get("source_path"),
        "old": {
            "revision": old_manifest.get("revision"),
            "version_id": old_manifest.get("version_id"),
            "source_sha256": old_manifest.get("source_sha256"),
            "unit_count": len(old_units),
            "parent_count": len(old_parents),
            "embedding_model": old_manifest.get("embedding_model"),
            "embedding_dimension": old_manifest.get("embedding_dimension"),
        },
        "new": {
            "revision": new_manifest.get("revision"),
            "version_id": new_manifest.get("version_id"),
            "source_sha256": new_manifest.get("source_sha256"),
            "unit_count": len(new_units),
            "parent_count": len(new_parents),
            "embedding_model": new_manifest.get("embedding_model"),
            "embedding_dimension": new_manifest.get("embedding_dimension"),
        },
        "source_changed": old_manifest.get("source_sha256") != new_manifest.get("source_sha256"),
        "embedding_model_changed": (
            old_manifest.get("embedding_model") != new_manifest.get("embedding_model")
            or old_manifest.get("embedding_dimension") != new_manifest.get("embedding_dimension")
        ),
        "summary": {
            "added_unit_count": len(unit_changes["added"]),
            "removed_unit_count": len(unit_changes["removed"]),
            "moved_unit_count": len(unit_changes["moved"]),
            "unchanged_unit_count": unit_changes["unchanged_count"],
            "added_parent_count": len(parent_changes["added_keys"]),
            "removed_parent_count": len(parent_changes["removed_keys"]),
            "changed_parent_count": len(parent_changes["changed"]),
            "newly_referenced_vector_count": len(set(new_vector_ids) - set(old_vector_ids)),
            "no_longer_referenced_vector_count": len(set(old_vector_ids) - set(new_vector_ids)),
        },
        "unit_changes": unit_changes,
        "parent_changes": parent_changes,
        "note": "added/removed 是按正文哈希得到的集合差异，不把同位置换文本强行猜成 modified；全局向量池不会因版本切换删除旧向量。",
    }


def diff_recent_versions(
    store: str | Path, document: str | None = None,
) -> list[dict[str, Any]]:
    """默认输出所有已有至少两个版本的文档；document 可传 document_key 或原始绝对路径。"""
    store = Path(store).resolve()
    documents_root = store / "documents"
    if not documents_root.is_dir():
        raise ValueError("version_diff_store_has_no_documents")
    normalized_filter = os.path.normcase(str(Path(document).resolve())) if document and not document.startswith("doc_") else document
    reports = []
    matched_filter = False
    for current_path in sorted(documents_root.glob("doc_*/current.json")):
        current = _read_json(current_path)
        revision = current.get("revision")
        if type(revision) is not int or revision < 0:
            raise ValueError("version_diff_invalid_current_revision")
        current_dir = _version_path(current_path.parent, revision)
        current_manifest = _read_json(current_dir / "manifest.json")
        source_path = current_manifest.get("source_path")
        normalized_source = os.path.normcase(str(Path(source_path).resolve())) if isinstance(source_path, str) else None
        if document and document not in {current.get("document_key"), source_path} and normalized_filter != normalized_source:
            continue
        matched_filter = True
        if revision == 0:
            if document:
                raise ValueError("version_diff_requires_two_revisions")
            continue
        previous_dir = _version_path(current_path.parent, revision - 1)
        if not previous_dir.is_dir() or not current_dir.is_dir():
            raise ValueError("version_diff_revision_snapshot_missing")
        reports.append(diff_version_directories(previous_dir, current_dir))
    if document and not matched_filter:
        raise ValueError("version_diff_document_not_found")
    if not reports:
        raise ValueError("version_diff_no_document_with_two_revisions")
    return reports


def format_diff_report(report: dict[str, Any]) -> str:
    """供小数据集人工检查的简洁文本；完整正文和元数据仍在 JSON 报告中。"""
    old, new, summary = report["old"], report["new"], report["summary"]
    lines = [
        f"文档：{report['source_path']}",
        f"版本：r{old['revision']:06d} → r{new['revision']:06d}",
        f"原件变化：{'是' if report['source_changed'] else '否'}；模型／维度变化：{'是' if report['embedding_model_changed'] else '否'}",
        (
            f"child：新增 {summary['added_unit_count']}，删除 {summary['removed_unit_count']}，"
            f"移动 {summary['moved_unit_count']}，未变 {summary['unchanged_unit_count']}"
        ),
        (
            f"parent：新增 {summary['added_parent_count']}，删除 {summary['removed_parent_count']}，"
            f"正文／标题变化 {summary['changed_parent_count']}"
        ),
        (
            f"向量引用：新增 {summary['newly_referenced_vector_count']}，"
            f"不再引用 {summary['no_longer_referenced_vector_count']}（旧文件仍保留在全局池）"
        ),
    ]
    for title, key in (("新增 child", "added"), ("删除 child", "removed")):
        for item in report["unit_changes"][key]:
            lines.extend([
                f"[{title}] {item.get('parent_key')}",
                str(item.get("embedding_text") or ""),
            ])
    for item in report["unit_changes"]["moved"]:
        lines.extend([
            f"[移动 child] {item.get('old_parent_key')} → {item.get('new_parent_key')}",
            str(item.get("embedding_text") or ""),
        ])
    for key in report["parent_changes"]["added_keys"]:
        lines.append(f"[新增 parent] {key}")
    for key in report["parent_changes"]["removed_keys"]:
        lines.append(f"[删除 parent] {key}")
    for item in report["parent_changes"]["changed"]:
        lines.extend([
            f"[变化 parent] {item['parent_key']}",
            f"- {item.get('old_text') or ''}",
            f"+ {item.get('new_text') or ''}",
        ])
    return "\n".join(lines)
