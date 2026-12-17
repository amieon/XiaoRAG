"""表格行级检索记录：由表格结构确定性派生，不改写原文，也不冒充原文。

设计取舍：
- 表格本身仍是一个原子知识单元；行级记录是在导出时派生的检索视图，
  与图题代理（retrieval-asset-search.v1）同一思路。
- 行文本只由表格自己的单元格文本拼出，不生成描述、不做改写；
  `body_text` 保持为空，`derivation` 显式标记为派生，回答器不得把它当逐字原文。
- 单元格坐标是表格内逻辑行列；页面定位仍由源单元的 source_refs 提供，
  这里不伪造单元格级 bbox。
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import re
from typing import Any, Iterable, Mapping, Sequence


TABLE_ROW_SCHEMA = "retrieval-table-row.v1"
TABLE_ROW_ORIGIN = "table_row_cells"
TABLE_ROW_DERIVATION = "derived_table_row_not_original_body"
TABLE_STRUCTURE_SCHEMA = "table-structure.v1"
TABLE_SEARCH_NORMALIZATION = "table_markup_v1"
_TABLE_MARKUP_RE = re.compile(r"<(?:fcel|ecel|nl)>")
_TABLE_CELL_SPLIT_RE = re.compile(r"<fcel>|<ecel>")


def normalized_table_search_text(text: str) -> str | None:
    """把 `<fcel>/<ecel>/<nl>` 表格标记改写成"表头：值"检索视图。

    只用于检索文本（embedding_text），不改写 body_text，也不改变表格结构。
    标记本身会变成 `fcel`/`ecel`/`nl` 之类的噪声 token，稀释 BM25 分数；
    改写后与行级记录同一口径，父单元与行记录可以互相命中。
    """
    if not isinstance(text, str) or not _TABLE_MARKUP_RE.search(text):
        return None
    prefixes: list[str] = []
    rows: list[list[str]] = []
    for raw_row in text.split("<nl>"):
        if not raw_row.strip():
            continue
        segments = _TABLE_CELL_SPLIT_RE.split(raw_row)
        if not _TABLE_MARKUP_RE.search(raw_row):
            prefixes.append(raw_row.strip())
            continue
        if not raw_row.lstrip().startswith(("<fcel>", "<ecel>")):
            # 首个标记之前是同块正文（例如表格上方的图题），保留为前缀。
            prefixes.append(segments[0].strip())
            segments = segments[1:]
        elif segments and not segments[0].strip():
            # 行首就是标记时，split 会留下一个空前导段，不能当成第一列。
            segments = segments[1:]
        rows.append([segment.strip() for segment in segments])
    if len(rows) < 2:
        return None
    headers = rows[0]
    lines = [prefix for prefix in prefixes if prefix]
    header_cells = [cell for cell in headers if cell]
    if header_cells:
        lines.append("表头：" + " | ".join(header_cells))
    for row in rows[1:]:
        parts: list[str] = []
        for index, value in enumerate(row):
            if not value:
                continue
            label = headers[index] if index < len(headers) and headers[index] else f"第{index + 1}列"
            parts.append(f"{label}：{value}")
        if parts:
            lines.append("；".join(parts))
    normalized = "\n".join(lines).strip()
    return normalized or None


def _text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _require_structure(value: Any, *, where: str) -> dict[str, Any]:
    """消费侧最小校验：只检查派生行记录真正用到的字段。"""
    if not isinstance(value, dict):
        raise ValueError(f"table_structure_requires_object:{where}")
    if value.get("schema_version") != TABLE_STRUCTURE_SCHEMA:
        raise ValueError(f"unsupported_table_structure_schema:{where}")
    cells = value.get("cells")
    if not isinstance(cells, list) or not cells:
        raise ValueError(f"table_structure_requires_nonempty_cells:{where}")
    for name in ("row_count", "column_count"):
        number = value.get(name)
        if type(number) is not int or number < 1:
            raise ValueError(f"table_structure_{name}_invalid:{where}")
    header_row_count = value.get("header_row_count", 0)
    if type(header_row_count) is not int or not 0 <= header_row_count <= value["row_count"]:
        raise ValueError(f"table_structure_header_row_count_invalid:{where}")
    source_row_numbers = value.get("source_row_numbers")
    if source_row_numbers is not None and (
        not isinstance(source_row_numbers, list)
        or len(source_row_numbers) != value["row_count"]
        or any(type(item) is not int for item in source_row_numbers)
    ):
        raise ValueError(f"table_structure_source_row_numbers_invalid:{where}")
    for cell in cells:
        if not isinstance(cell, dict):
            raise ValueError(f"table_structure_cell_requires_object:{where}")
        for name, minimum in (
            ("row_index", 0), ("col_index", 0), ("row_span", 1), ("col_span", 1),
        ):
            number = cell.get(name)
            if type(number) is not int or number < minimum:
                raise ValueError(f"table_structure_cell_{name}_invalid:{where}")
        if not isinstance(cell.get("text"), str):
            raise ValueError(f"table_structure_cell_text_requires_string:{where}")
        if cell["row_index"] + cell["row_span"] > value["row_count"]:
            raise ValueError(f"table_structure_cell_exceeds_row_count:{where}")
        if cell["col_index"] + cell["col_span"] > value["column_count"]:
            raise ValueError(f"table_structure_cell_exceeds_column_count:{where}")
    return value


def _header_by_column(structure: Mapping[str, Any]) -> dict[int, str]:
    headers: dict[int, str] = {}
    for cell in structure["cells"]:
        if not cell.get("is_header"):
            continue
        for column in range(cell["col_index"], cell["col_index"] + cell["col_span"]):
            headers.setdefault(column, cell["text"])
    return headers


def _row_cells(structure: Mapping[str, Any], row_index: int) -> list[dict[str, Any]]:
    rows = []
    for cell in structure["cells"]:
        start = cell["row_index"]
        if start <= row_index < start + cell["row_span"]:
            rows.append({
                "col_index": cell["col_index"],
                "col_span": cell["col_span"],
                "row_span": cell["row_span"],
                "origin_row_index": start,
                "text": cell["text"],
            })
    return sorted(rows, key=lambda item: item["col_index"])


def render_row_text(
    cells: Sequence[Mapping[str, Any]], headers: Mapping[int, str],
) -> str:
    """按"表头：值"拼出可检索文本；没有表头时退回列序号。"""
    parts: list[str] = []
    for cell in cells:
        value = cell.get("text", "")
        if not isinstance(value, str) or not value.strip():
            continue
        for column in range(cell["col_index"], cell["col_index"] + cell["col_span"]):
            header = headers.get(column, "").strip()
            label = header or f"第{column + 1}列"
            parts.append(f"{label}：{value.strip()}")
    return "；".join(parts)


def _table_blocks(unit: Mapping[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    blocks = unit.get("block_metadata")
    if not isinstance(blocks, list):
        return []
    result = []
    for entry in blocks:
        if not isinstance(entry, dict):
            continue
        metadata = entry.get("metadata")
        if not isinstance(metadata, dict):
            continue
        structure = metadata.get("table_structure")
        if structure is None:
            continue
        block_id = entry.get("block_id")
        if not isinstance(block_id, str) or not block_id:
            raise ValueError("table_structure_requires_block_id")
        result.append((block_id, _require_structure(
            structure, where=f"{unit.get('unit_id')}::{block_id}",
        )))
    return result


def _row_scope(unit: Mapping[str, Any]) -> set[int] | None:
    scope = unit.get("table_row_scope")
    if scope is None:
        return None
    if not isinstance(scope, dict):
        raise ValueError("table_row_scope_requires_object")
    rows = scope.get("row_numbers")
    if not isinstance(rows, list) or any(type(item) is not int or item < 1 for item in rows):
        raise ValueError("table_row_scope_row_numbers_invalid")
    return set(rows)


def table_row_records(units: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """从检索单元的表格结构派生行级记录；无表格结构的单元直接跳过。

    行分组 chunk 只覆盖部分行：按 `table_row_scope` 过滤，且必须能通过结构的
    `source_row_numbers` 映射回原始行号。映射不到时整块跳过，宁可少派生，
    也不让同一逻辑行被多个分组重复声明成独立证据。
    """
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    for unit in units:
        if not isinstance(unit, Mapping):
            raise ValueError("table_row_unit_requires_object")
        if unit.get("schema_version") != "retrieval-unit.v1":
            continue
        scope_rows = _row_scope(unit)
        for block_id, structure in _table_blocks(unit):
            allowed_indexes: set[int] | None = None
            source_row_numbers = structure.get("source_row_numbers")
            if scope_rows is not None:
                if not isinstance(source_row_numbers, list):
                    continue
                allowed_indexes = {
                    index for index, number in enumerate(source_row_numbers)
                    if number in scope_rows
                }
                if not allowed_indexes:
                    continue
            headers = _header_by_column(structure)
            header_rows = {
                cell["row_index"] for cell in structure["cells"] if cell.get("is_header")
            }
            for row_index in range(structure["row_count"]):
                if allowed_indexes is not None and row_index not in allowed_indexes:
                    continue
                if row_index in header_rows and row_index < structure["header_row_count"]:
                    continue
                cells = _row_cells(structure, row_index)
                if not cells:
                    continue
                search_text = render_row_text(cells, headers)
                if not search_text:
                    continue
                unit_id = f"{unit['unit_id']}:table:{block_id}:row{row_index}"
                if unit_id in seen:
                    raise ValueError("duplicate_table_row_unit_id")
                seen.add(unit_id)
                context = unit.get("context_prefix", "")
                if not isinstance(context, str):
                    raise ValueError("table_row_context_prefix_requires_string")
                embedding_text = context + ("\n\n" if context else "") + search_text
                records.append({
                    "schema_version": TABLE_ROW_SCHEMA,
                    "unit_id": unit_id,
                    "source_unit_id": unit["unit_id"],
                    "source_block_id": block_id,
                    "document_id": unit.get("document_id"),
                    "parent_id": unit.get("parent_id"),
                    "embedding_text": embedding_text,
                    # 行文本是派生视图，不是原文切片；正文保持为空以免被当作逐字原文。
                    "body_text": "",
                    "search_text": search_text,
                    "search_text_origin": TABLE_ROW_ORIGIN,
                    "derivation": TABLE_ROW_DERIVATION,
                    "table_row": {
                        "row_index": row_index,
                        "source_row_number": (
                            source_row_numbers[row_index]
                            if isinstance(source_row_numbers, list) else None
                        ),
                        "table_row_count": structure["row_count"],
                        "table_column_count": structure["column_count"],
                        "header_row_count": structure["header_row_count"],
                        "headers": [
                            {"col_index": column, "text": text}
                            for column, text in sorted(headers.items())
                        ],
                        "cells": cells,
                    },
                    "context_prefix": context,
                    "title_path": deepcopy(unit.get("title_path", [])),
                    "clause_path": deepcopy(unit.get("clause_path", [])),
                    "content_kinds": deepcopy(unit.get("content_kinds", [])),
                    "asset_refs": [],
                    "quality_status": unit.get("quality_status", "unknown"),
                    "quality": deepcopy(unit.get("quality")),
                    "source_refs": deepcopy(unit.get("source_refs", [])),
                    "native_refs": deepcopy(unit.get("native_refs", [])),
                    "page_numbers": deepcopy(unit.get("page_numbers", [])),
                    "security": deepcopy(unit.get("security")),
                    "provenance": deepcopy(unit.get("provenance")),
                    "content_hash": _text_hash(embedding_text),
                })
    return records
