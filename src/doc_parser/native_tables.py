"""XLSX／PPTX 原生表格结构：直接读库给出的坐标与合并信息，不经过 OCR。

- XLSX：合并范围来自 openpyxl 的 `merged_cells`；表头只能按"首个非空行"给候选，
  因此显式标记为启发式，不冒充原生表头。
- PPTX：合并来自 python-pptx 的 `is_merge_origin`／`span_width`／`span_height`；
  表头只认 `table.first_row`。
"""
from __future__ import annotations

import re
from typing import Any

from .table_structure import build_table_structure


_RANGE = re.compile(r"^\$?([A-Za-z]+)\$?(\d+):\$?([A-Za-z]+)\$?(\d+)$")


def column_number(letters: str) -> int:
    value = 0
    for char in letters.upper():
        value = value * 26 + ord(char) - 64
    return value


def column_letter(number: int) -> str:
    value = ""
    while number:
        number, rest = divmod(number - 1, 26)
        value = chr(65 + rest) + value
    return value


def _bounds(value: str) -> tuple[int, int, int, int]:
    match = _RANGE.match(value.strip())
    if not match:
        raise ValueError("invalid_native_merged_range")
    left, top = column_number(match.group(1)), int(match.group(2))
    right, bottom = column_number(match.group(3)), int(match.group(4))
    if bottom < top or right < left:
        raise ValueError("invalid_native_merged_range")
    return top, bottom, left, right


def xlsx_sheet_cells(sheet: Any) -> tuple[list[dict[str, Any]], list[str], str, list[int]]:
    """返回（单元格, 告警, 表头检测方式, 原始行号序列）；行列索引是稠密的逻辑索引。"""
    rows = sheet.get("rows")
    if not isinstance(rows, list):
        raise ValueError("native_sheet_requires_rows")
    warnings: list[str] = []
    merges: list[tuple[int, int, int, int]] = []
    for value in sheet.get("merged_cells") or []:
        if not isinstance(value, str):
            raise ValueError("native_merged_range_requires_string")
        merges.append(_bounds(value))
    row_numbers: set[int] = set()
    column_numbers: set[int] = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("native_row_requires_object")
        number = row.get("row_number")
        if type(number) is not int or number < 1:
            raise ValueError("invalid_native_row_number")
        row_numbers.add(number)
        for cell in row.get("cells") or []:
            column = cell.get("column")
            if type(column) is not int or column < 1:
                raise ValueError("invalid_native_cell_column")
            column_numbers.add(column)
    for top, bottom, left, right in merges:
        row_numbers.update(range(top, bottom + 1))
        column_numbers.update(range(left, right + 1))
    if not row_numbers or not column_numbers:
        return [], warnings, "none", []
    row_index = {number: index for index, number in enumerate(sorted(row_numbers))}
    column_index = {number: index for index, number in enumerate(sorted(column_numbers))}

    covered: dict[tuple[int, int], tuple[int, int]] = {}
    spans: dict[tuple[int, int], tuple[int, int]] = {}
    for top, bottom, left, right in merges:
        key = (top, left)
        if key in spans:
            warnings.append(f"overlapping_merged_range:r{top}c{left}")
        spans[key] = (bottom - top + 1, right - left + 1)
        for row in range(top, bottom + 1):
            for column in range(left, right + 1):
                covered[(row, column)] = key

    cells: list[dict[str, Any]] = []
    seen: set[tuple[int, int]] = set()
    for row in rows:
        number = row["row_number"]
        for cell in row.get("cells") or []:
            column = cell["column"]
            key = covered.get((number, column))
            if key is not None and key != (number, column):
                continue
            if key is not None:
                if key in seen:
                    continue
                seen.add(key)
                row_span, col_span = spans[key]
                origin_row, origin_column = key
            else:
                row_span = col_span = 1
                origin_row, origin_column = number, column
            value = cell.get("value")
            cells.append({
                "row_index": row_index[origin_row],
                "col_index": column_index[origin_column],
                "row_span": row_span,
                "col_span": col_span,
                "text": "" if value is None else str(value),
                "is_header": False,
            })
    detection = "none"
    if len(row_numbers) >= 2:
        first = min(row_numbers)
        first_cells = [item for item in cells if item["row_index"] == row_index[first]]
        if len([item for item in first_cells if item["text"].strip()]) >= 2:
            for item in first_cells:
                item["is_header"] = True
            detection = "first_row_heuristic"
    return cells, warnings, detection, sorted(row_numbers)


def xlsx_sheet_structure(sheet: Any) -> dict[str, Any]:
    cells, warnings, detection, source_row_numbers = xlsx_sheet_cells(sheet)
    return build_table_structure(
        cells, fmt="xlsx", header_detection=detection, warnings=warnings,
        source_row_numbers=source_row_numbers or None,
    )


def pptx_table_cells(table: Any) -> tuple[list[dict[str, Any]], list[str], str]:
    cells: list[dict[str, Any]] = []
    warnings: list[str] = []
    grid: dict[tuple[int, int], tuple[int, int]] = {}
    origins: dict[tuple[int, int], dict[str, Any]] = {}
    header = bool(getattr(table, "first_row", False))
    for row_index, row in enumerate(table.rows):
        for column_index, cell in enumerate(row.cells):
            if getattr(cell, "is_spanned", False):
                origin = grid.get((row_index - 1, column_index)) or grid.get((row_index, column_index - 1))
                if origin is None:
                    warnings.append(f"spanned_cell_without_origin:r{row_index}c{column_index}")
                else:
                    grid[(row_index, column_index)] = origin
                    target = origins[origin]
                    target["row_span"] = max(target["row_span"], row_index - origin[0] + 1)
                    target["col_span"] = max(target["col_span"], column_index - origin[1] + 1)
                continue
            key = (row_index, column_index)
            record = {
                "row_index": row_index, "col_index": column_index,
                "row_span": 1, "col_span": 1,
                "text": (cell.text or "").strip(),
                "is_header": header and row_index == 0,
            }
            origins[key] = record
            cells.append(record)
            grid[key] = key
    return cells, warnings, ("pptx_first_row" if header else "none")


def pptx_table_structure(table: Any) -> dict[str, Any]:
    cells, warnings, detection = pptx_table_cells(table)
    return build_table_structure(
        cells, fmt="pptx", header_detection=detection, warnings=warnings,
    )


def xlsx_data_regions(sheet: Any) -> list[dict[str, Any]]:
    """按连续非空行给出数据区与表头候选；候选由下游决定是否采用。"""
    rows = sheet.get("rows")
    if not isinstance(rows, list) or not rows:
        return []
    numbers = sorted({
        row["row_number"] for row in rows
        if isinstance(row, dict) and type(row.get("row_number")) is int
    })
    if not numbers:
        return []
    columns = [
        cell["column"] for row in rows if isinstance(row, dict)
        for cell in row.get("cells") or []
        if type(cell.get("column")) is int
    ]
    if not columns:
        return []
    left, right = min(columns), max(columns)
    groups: list[list[int]] = [[numbers[0]]]
    for number in numbers[1:]:
        if number == groups[-1][-1] + 1:
            groups[-1].append(number)
        else:
            groups.append([number])
    regions = []
    for index, group in enumerate(groups, 1):
        top, bottom = group[0], group[-1]
        regions.append({
            "region_id": f"native_rows_{index}",
            "range": f"{column_letter(left)}{top}:{column_letter(right)}{bottom}",
            "header_candidates": [{"row_number": top}],
            "header_status": "heuristic",
        })
    return regions
