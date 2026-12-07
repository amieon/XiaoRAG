"""DOCX 原生表格结构：直接读 OOXML 的 gridSpan／vMerge，不经过 OCR。

电子文档的表格结构与文本都是精确的，因此这里不做任何识别或猜测：
- 横向合并来自 `w:gridSpan`；
- 纵向合并来自 `w:vMerge`（`restart` 为起点，缺省或 `continue` 为续接）；
- 表头行只认显式 `w:tblHeader`，没有就标记为未检测到，不按"第一行"猜。
"""
from __future__ import annotations

from typing import Any


def _tc_props(tc: Any) -> tuple[int, str | None]:
    from docx.oxml.ns import qn

    tc_pr = tc.find(qn("w:tcPr"))
    grid_span, v_merge = 1, None
    if tc_pr is not None:
        span = tc_pr.find(qn("w:gridSpan"))
        if span is not None:
            value = span.get(qn("w:val"))
            if value and value.isdigit() and int(value) >= 1:
                grid_span = int(value)
        merge = tc_pr.find(qn("w:vMerge"))
        if merge is not None:
            v_merge = merge.get(qn("w:val")) or "continue"
    return grid_span, v_merge


def _row_is_header(tr: Any) -> bool:
    from docx.oxml.ns import qn

    tr_pr = tr.find(qn("w:trPr"))
    return tr_pr is not None and tr_pr.find(qn("w:tblHeader")) is not None


def _tc_text(tc: Any) -> str:
    from docx.oxml.ns import qn

    parts: list[str] = []
    for paragraph in tc.findall(qn("w:p")):
        text = "".join(node.text or "" for node in paragraph.iter(qn("w:t")))
        if text.strip():
            parts.append(text.strip())
    return "\n".join(parts)


def table_cells(table: Any) -> tuple[list[dict[str, Any]], list[str], bool]:
    """返回（单元格, 告警, 是否存在显式表头行）。"""
    cells: list[dict[str, Any]] = []
    warnings: list[str] = []
    grid: dict[tuple[int, int], tuple[int, int]] = {}
    origins: dict[tuple[int, int], dict[str, Any]] = {}
    has_header = False
    for row_index, tr in enumerate(table._tbl.tr_lst):
        header = _row_is_header(tr)
        has_header = has_header or header
        column = 0
        for tc in tr.tc_lst:
            grid_span, v_merge = _tc_props(tc)
            if v_merge == "continue":
                origin = grid.get((row_index - 1, column))
                if origin is None:
                    warnings.append(f"vmerge_without_origin:r{row_index}c{column}")
                else:
                    for offset in range(grid_span):
                        grid[(row_index, column + offset)] = origin
                    cell = origins[origin]
                    cell["row_span"] = max(cell["row_span"], row_index - origin[0] + 1)
                    column += grid_span
                    continue
            key = (row_index, column)
            cell = {
                "row_index": row_index, "col_index": column,
                "row_span": 1, "col_span": grid_span,
                "text": _tc_text(tc), "is_header": header,
            }
            origins[key] = cell
            cells.append(cell)
            for offset in range(grid_span):
                grid[(row_index, column + offset)] = key
            column += grid_span
    return cells, warnings, has_header


def table_structure(table: Any) -> dict[str, Any]:
    from .table_structure import build_table_structure

    cells, warnings, has_header = table_cells(table)
    return build_table_structure(
        cells, fmt="docx",
        header_detection="explicit_tblHeader" if has_header else "none",
        warnings=warnings,
    )


def table_text(table: Any) -> str:
    """保持既有渲染：行用换行、单元格用制表符，单元格内段落用换行。"""
    return "\n".join(
        "\t".join("\n".join(p.text for p in cell.paragraphs).strip() for cell in row.cells)
        for row in table.rows
    ).strip()
