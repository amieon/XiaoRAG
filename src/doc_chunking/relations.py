"""保守的跨页表格候选生产；只生成 proposed，不替上游接受关系。"""
from __future__ import annotations

import re
from typing import Any, Iterable

from .preprocess import (
    FURNITURE, NOTE_KINDS, TOC_KINDS, _columns, _header_count, _rows, _same_cells,
)


_CONTINUATION_MARKER = re.compile(r"^\s*(?:续表|续上表)(?:\s|$|[：:。.．0-9])")
_TABLE_RELATIONS = {"table_continuation", "cross_page_table"}


def _metadata(block: dict[str, Any]) -> dict[str, Any]:
    value = block.get("metadata")
    return value if isinstance(value, dict) else {}


def _is_body(block: dict[str, Any]) -> bool:
    metadata = _metadata(block)
    kind = block.get("kind")
    return not (
        kind in FURNITURE | TOC_KINDS | NOTE_KINDS
        or metadata.get("excluded_from_body") is True
        or metadata.get("is_toc") is True
    )


def _column_count(block: dict[str, Any], native: dict[str, Any]) -> int | None:
    return _columns(block, native)


def _evidence(left: dict[str, Any], right: dict[str, Any], native: dict[str, Any]) -> tuple[list[str], int]:
    """只有明确续表标记或可信重复表头才提案；列结构未知／冲突均不提案。"""
    left_columns, right_columns = _column_count(left, native), _column_count(right, native)
    if left_columns is None or right_columns is None or left_columns != right_columns:
        return [], 0
    evidence = ["adjacent_physical_pages", f"matching_column_count:{left_columns}"]
    metadata = _metadata(right)
    explicit_target = metadata.get("continuation_of") == left["block_id"]
    explicit_marker = (
        metadata.get("table_continuation") is True
        or metadata.get("cross_page_table_continuation") is True
        or explicit_target
        or _CONTINUATION_MARKER.match(right.get("text", "")) is not None
    )
    if explicit_marker:
        evidence.append("explicit_target_continuation" if explicit_target else "explicit_continuation_marker")
        return evidence, 0

    left_count, right_count = _header_count(left), _header_count(right)
    if left_count is None or left_count < 1 or left_count != right_count:
        return [], 0
    left_rows, right_rows = _rows(left, native), _rows(right, native)
    if left_rows is None or right_rows is None or left_count > min(len(left_rows), len(right_rows)):
        return [], 0
    if not _same_cells(left_rows[:left_count], right_rows[:left_count]):
        return [], 0
    evidence.append(f"matching_repeated_header_rows:{left_count}")
    return evidence, left_count


def propose_cross_page_table_relations(
    blocks: Iterable[dict[str, Any]],
    existing_relations: Iterable[dict[str, Any]] = (),
    *,
    native: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """在相邻物理页的首尾正文表格间生成确定性 proposed 候选。

    不跨正文块，不处理横向拼表，不生成段落续接，也不修改已有关系。候选显式
    带有 ``accepted=False`` 和 ``status/decision=proposed``，因此 M1 必然拒绝合并。
    """
    ordered = [block for block in blocks if _is_body(block)]
    existing = [relation for relation in existing_relations if isinstance(relation, dict)]
    claimed_pairs = {
        (relation.get("source_id", relation.get("source")), relation.get("target_id", relation.get("target")))
        for relation in existing
        if relation.get("relation_type", relation.get("kind")) in _TABLE_RELATIONS
    }
    relation_ids = {
        relation.get("relation_id", relation.get("id")) for relation in existing
    }
    native = native if isinstance(native, dict) else {}
    result = []
    for left, right in zip(ordered, ordered[1:]):
        if left.get("kind") != "table" or right.get("kind") != "table":
            continue
        if left.get("unit_type") != "physical_page" or right.get("unit_type") != "physical_page":
            continue
        if (
            type(left.get("page_number")) is not int or type(right.get("page_number")) is not int
            or right["page_number"] != left["page_number"] + 1
            or type(left.get("unit_index")) is not int or type(right.get("unit_index")) is not int
            or right["unit_index"] != left["unit_index"] + 1
            or left.get("document_id") != right.get("document_id")
            or (left["block_id"], right["block_id"]) in claimed_pairs
        ):
            continue
        # normalize_document 已按物理顺序拍平；相邻表格才允许候选，不能跨标题或段落。
        evidence, repeat_header_rows = _evidence(left, right, native)
        if not evidence:
            continue
        base_id = f"cross-page-table-proposal:{left['block_id']}:{right['block_id']}"
        relation_id = base_id
        suffix = 2
        while relation_id in relation_ids:
            relation_id = f"{base_id}:{suffix}"
            suffix += 1
        relation_ids.add(relation_id)
        result.append({
            "relation_id": relation_id,
            "relation_type": "cross_page_table",
            "source_id": left["block_id"], "target_id": right["block_id"],
            "confidence": None,
            "evidence": evidence,
            "metadata": {
                "status": "proposed", "decision": "proposed", "accepted": False,
                "producer": "deterministic-cross-page-table-v1",
                "orientation": "vertical", "repeat_header_rows": repeat_header_rows,
                "source_page": left["page_number"], "target_page": right["page_number"],
                "merge_requires": "explicit_acceptance",
            },
        })
    return result
