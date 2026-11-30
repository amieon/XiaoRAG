"""按 block_id 比较两次 headings JSONL，剥离路径噪声并定位预测差异。"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


DIFF_SCHEMA = "heading-prediction-diff.v1"
DEFAULT_IGNORED_FIELDS = ("source_page_result",)
CLASSIFICATION_FIELDS = frozenset({"label"})
HIERARCHY_FIELDS = frozenset({
    "hierarchy_parent_id", "hierarchy_source", "hierarchy_mode",
})
UPSTREAM_FIELDS = frozenset({
    "page_id", "document_id", "reading_order", "raw_label",
    "native_heading_count", "native_evidence",
})
RESPONSE_FIELDS = frozenset({
    "raw_model_label", "raw_model_heading_level", "format_recovery",
    "duplicate_consensus", "discarded_extra_block_ids",
})
CATEGORY_ORDER = ("classification", "hierarchy", "upstream", "response", "other")
CATEGORY_LABELS = {
    "classification": "标题分类",
    "hierarchy": "层级",
    "upstream": "上游／身份",
    "response": "模型响应审计",
    "other": "其他字段",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_rows(path: str | Path) -> tuple[Path, list[dict[str, Any]]]:
    source = Path(path).resolve()
    if not source.is_file():
        raise ValueError(f"heading_diff_input_not_found:{source}")
    rows = []
    seen = set()
    with source.open("r", encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"heading_diff_invalid_json:{source}:line={line_number}:{exc.msg}"
                ) from exc
            if not isinstance(row, dict) or not isinstance(row.get("block_id"), str) or not row["block_id"]:
                raise ValueError(f"heading_diff_invalid_block_id:{source}:line={line_number}")
            block_id = row["block_id"]
            if block_id in seen:
                raise ValueError(f"heading_diff_duplicate_block_id:{source}:{block_id}")
            seen.add(block_id)
            rows.append(row)
    return source, rows


def _field_category(field: str, old: dict[str, Any], new: dict[str, Any]) -> str:
    if field in CLASSIFICATION_FIELDS:
        return "classification"
    if field == "heading_level":
        has_hierarchy = any(
            key in old or key in new for key in HIERARCHY_FIELDS
        )
        return "hierarchy" if has_hierarchy else "classification"
    if field in HIERARCHY_FIELDS:
        return "hierarchy"
    if field in UPSTREAM_FIELDS:
        return "upstream"
    if field in RESPONSE_FIELDS:
        return "response"
    return "other"


def diff_heading_files(
    old: str | Path,
    new: str | Path,
    *,
    ignored_fields: tuple[str, ...] = DEFAULT_IGNORED_FIELDS,
) -> dict[str, Any]:
    """只读比较；忽略字段不参与变化判定，但其差异数量会单独报告。"""
    old_path, old_rows = _read_rows(old)
    new_path, new_rows = _read_rows(new)
    if len(set(ignored_fields)) != len(ignored_fields) or any(not item for item in ignored_fields):
        raise ValueError("heading_diff_invalid_ignored_fields")
    ignored = set(ignored_fields)
    old_by_id = {row["block_id"]: row for row in old_rows}
    new_by_id = {row["block_id"]: row for row in new_rows}
    old_ids, new_ids = set(old_by_id), set(new_by_id)
    common_ids = old_ids & new_ids

    block_changes = []
    ignored_only_count = 0
    ignored_path_changed_count = 0
    category_counts = {category: 0 for category in CATEGORY_ORDER}
    for block_id in sorted(common_ids):
        old_row, new_row = old_by_id[block_id], new_by_id[block_id]
        fields = (set(old_row) | set(new_row)) - ignored
        changes = {}
        categories = set()
        for field in sorted(fields):
            old_value, new_value = old_row.get(field), new_row.get(field)
            if old_value == new_value:
                continue
            changes[field] = {"old": old_value, "new": new_value}
            categories.add(_field_category(field, old_row, new_row))
        ignored_changes = sorted(
            field for field in ignored
            if old_row.get(field) != new_row.get(field)
        )
        if ignored_changes:
            ignored_path_changed_count += 1
        if not changes:
            if ignored_changes:
                ignored_only_count += 1
            continue
        ordered_categories = [item for item in CATEGORY_ORDER if item in categories]
        for category in ordered_categories:
            category_counts[category] += 1
        block_changes.append({
            "block_id": block_id,
            "categories": ordered_categories,
            "changes": changes,
            "ignored_changed_fields": ignored_changes,
        })

    prediction_changed_count = sum(
        any(category in {"classification", "hierarchy"} for category in item["categories"])
        for item in block_changes
    )
    added_ids = sorted(new_ids - old_ids)
    removed_ids = sorted(old_ids - new_ids)
    old_order = [row["block_id"] for row in old_rows]
    new_order = [row["block_id"] for row in new_rows]
    common_old_order = [item for item in old_order if item in common_ids]
    common_new_order = [item for item in new_order if item in common_ids]
    return {
        "schema_version": DIFF_SCHEMA,
        "old": {"path": str(old_path), "row_count": len(old_rows), "sha256": _sha256(old_path)},
        "new": {"path": str(new_path), "row_count": len(new_rows), "sha256": _sha256(new_path)},
        "ignored_fields": list(ignored_fields),
        "prediction_comparison_status": (
            "no_common_blocks" if not common_ids and (old_rows or new_rows) else "comparable"
        ),
        "document_identity": {
            "old_document_ids": sorted(
                {row.get("document_id") for row in old_rows}, key=lambda value: str(value),
            ),
            "new_document_ids": sorted(
                {row.get("document_id") for row in new_rows}, key=lambda value: str(value),
            ),
            "changed": (
                {row.get("document_id") for row in old_rows}
                != {row.get("document_id") for row in new_rows}
            ),
        },
        "summary": {
            "old_row_count": len(old_rows),
            "new_row_count": len(new_rows),
            "common_block_count": len(common_ids),
            "added_block_count": len(added_ids),
            "removed_block_count": len(removed_ids),
            "changed_block_count": len(block_changes),
            "identical_after_ignoring_count": len(common_ids) - len(block_changes),
            "ignored_only_block_count": ignored_only_count,
            "ignored_field_changed_block_count": ignored_path_changed_count,
            "prediction_changed_block_count": prediction_changed_count,
            "classification_changed_block_count": category_counts["classification"],
            "hierarchy_changed_block_count": category_counts["hierarchy"],
            "upstream_changed_block_count": category_counts["upstream"],
            "response_changed_block_count": category_counts["response"],
            "other_changed_block_count": category_counts["other"],
            "row_order_changed": common_old_order != common_new_order,
        },
        "added_block_ids": added_ids,
        "removed_block_ids": removed_ids,
        "block_changes": block_changes,
        "note": (
            "默认只忽略 source_page_result 等显式指定的路径字段；新增/缺失块不参与共同块预测比较。"
            "零共同块表示无法比较，不表示预测一致；不会按行号猜测跨文档身份的块对应关系。"
            "heading_level 在带层级字段时归入层级，否则归入标题分类。"
        ),
    }


def _preview(value: Any, limit: int = 180) -> str:
    text = json.dumps(value, ensure_ascii=False, sort_keys=True)
    return text if len(text) <= limit else text[:limit] + "…"


def format_heading_diff(report: dict[str, Any], *, limit: int = 30) -> str:
    if limit < 0:
        raise ValueError("heading_diff_limit_must_be_nonnegative")
    summary = report["summary"]
    prediction_count = summary["prediction_changed_block_count"]
    if report["prediction_comparison_status"] == "no_common_blocks":
        conclusion = "没有可按 block_id 对齐的共同块，无法判断模型预测是否一致"
    elif prediction_count:
        conclusion = f"共同块中有 {prediction_count} 个模型预测字段变化"
    else:
        conclusion = "共同块的模型预测字段完全一致"
    lines = [
        f"旧文件：{report['old']['path']}（{summary['old_row_count']} 行）",
        f"新文件：{report['new']['path']}（{summary['new_row_count']} 行）",
        f"结论：{conclusion}",
    ]
    if report["document_identity"]["changed"]:
        lines.append(
            "警告：document_id 集合不同；若 ID 来自原件哈希，修改原件会使全部块 ID 改变；"
            "本程序不擅自按行号猜测块对应关系。"
        )
    lines.extend([
        (
            f"块：共同 {summary['common_block_count']}，仅新增 {summary['added_block_count']}，"
            f"仅旧版 {summary['removed_block_count']}，行顺序变化："
            f"{'是' if summary['row_order_changed'] else '否'}"
        ),
        (
            f"共同块：标题分类变化 {summary['classification_changed_block_count']}，"
            f"层级变化 {summary['hierarchy_changed_block_count']}，"
            f"上游／身份变化 {summary['upstream_changed_block_count']}，"
            f"响应审计变化 {summary['response_changed_block_count']}，"
            f"其他字段变化 {summary['other_changed_block_count']}"
        ),
        (
            f"忽略 {', '.join(report['ignored_fields']) or '无'} 后完全相同 "
            f"{summary['identical_after_ignoring_count']}；其中仅忽略字段不同 "
            f"{summary['ignored_only_block_count']}；忽略字段有差异的共同块 "
            f"{summary['ignored_field_changed_block_count']}"
        ),
    ])
    for title, key in (("仅新增块", "added_block_ids"), ("仅旧版块", "removed_block_ids")):
        ids = report[key]
        if ids:
            lines.append(f"{title}（前 {min(len(ids), limit)} 个）：" + ", ".join(ids[:limit]))
    for item in report["block_changes"][:limit]:
        categories = "／".join(CATEGORY_LABELS[value] for value in item["categories"])
        lines.append(f"[{categories}] {item['block_id']}")
        for field, change in item["changes"].items():
            lines.append(
                f"  {field}: {_preview(change['old'])} -> {_preview(change['new'])}"
            )
    remaining = len(report["block_changes"]) - limit
    if remaining > 0:
        lines.append(f"……另有 {remaining} 个变化块未在文本中展开；完整内容见 --json 或 --output。")
    return "\n".join(lines) + "\n"
