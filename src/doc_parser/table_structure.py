"""表格结构规范化：把识别结果还原成行列、合并关系与单元格文本。

只做确定性解析，不调用模型，也不改写原始识别文本。无法识别的表格文本保持原样，
由调用方标记为未解析，绝不伪造结构。

支持三种来源：
- HTML `<table>`（含 thead/th、rowspan、colspan）；
- OTSL 标记流（`<fcel>`／`<ecel>`／`<lcel>`／`<ucel>`／`<xcel>`／`<nl>`）；
- Markdown 管道表。

单元格坐标是表格内的逻辑行列，不是页面坐标；页面定位仍由块级 source_refs 提供。
"""
from __future__ import annotations

from html.parser import HTMLParser
import re
from typing import Any


TABLE_STRUCTURE_SCHEMA = "table-structure.v1"
MAX_TABLE_ROWS = 2000
MAX_TABLE_COLUMNS = 200
MAX_CELL_CHARS = 2000

_OTSL_TOKENS = ("<fcel>", "<ecel>", "<lcel>", "<ucel>", "<xcel>", "<nl>")
_OTSL_SPLIT = re.compile("(" + "|".join(re.escape(token) for token in _OTSL_TOKENS) + ")", re.IGNORECASE)
_PIPE_SEPARATOR = re.compile(r"^:?-{1,}:?$")


class _TableHTMLParser(HTMLParser):
    """收集表格行列与单元格属性；忽略表格外文本。"""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.rows: list[list[dict[str, Any]]] = []
        self._depth = 0
        self._header_depth = 0
        self._row: list[dict[str, Any]] | None = None
        self._cell: dict[str, Any] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        values = {key.lower(): value for key, value in attrs}
        if tag == "table":
            self._depth += 1
            return
        if not self._depth:
            return
        if tag == "thead":
            self._header_depth += 1
        elif tag == "tr":
            self._row = []
        elif tag in ("td", "th") and self._row is not None:
            self._cell = {
                "text": [],
                "row_span": _span(values.get("rowspan")),
                "col_span": _span(values.get("colspan")),
                "is_header": tag == "th" or self._header_depth > 0,
            }
        elif tag == "br" and self._cell is not None:
            self._cell["text"].append("\n")

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag == "table":
            self._depth = max(0, self._depth - 1)
            return
        if not self._depth:
            return
        if tag in ("td", "th") and self._cell is not None and self._row is not None:
            self._row.append({
                "text": _clean("".join(self._cell["text"])),
                "row_span": self._cell["row_span"],
                "col_span": self._cell["col_span"],
                "is_header": self._cell["is_header"],
            })
            self._cell = None
        elif tag == "tr" and self._row is not None:
            if self._row:
                self.rows.append(self._row)
            self._row = None
        elif tag == "thead":
            self._header_depth = max(0, self._header_depth - 1)

    def handle_data(self, data: str) -> None:
        if self._cell is not None:
            self._cell["text"].append(data)


def _span(value: Any) -> int:
    try:
        number = int(str(value).strip())
    except (TypeError, ValueError):
        return 1
    return number if 1 <= number <= MAX_TABLE_COLUMNS else 1


def _clean(text: str) -> str:
    collapsed = re.sub(r"[ \t\r\f\v]+", " ", text.replace("\u3000", " "))
    return collapsed.strip()[:MAX_CELL_CHARS]


def _cells_from_grid(
    rows: list[list[dict[str, Any]]], *, merge: str,
) -> tuple[list[dict[str, Any]], list[str]]:
    """把行序列展开成带合并关系的单元格。

    跨度按"最大外接范围"计算而不是逐标记累加，避免同一个合并单元格在多行多列
    重复出现时被重复计数。无法解析的合并标记退化为独立空单元格并留下告警。
    """
    warnings: list[str] = []
    grid: dict[tuple[int, int], tuple[int, int]] = {}
    cells: dict[tuple[int, int], dict[str, Any]] = {}
    for row_index, row in enumerate(rows):
        if row_index >= MAX_TABLE_ROWS:
            warnings.append("row_limit_exceeded")
            break
        column = 0
        for raw in row:
            while (row_index, column) in grid:
                column += 1
            if column >= MAX_TABLE_COLUMNS:
                warnings.append("column_limit_exceeded")
                break
            token = raw.get("token") if merge == "otsl" else None
            origin: tuple[int, int] | None = None
            if token in ("<lcel>", "<xcel>"):
                origin = grid.get((row_index, column - 1)) if column > 0 else None
                if origin is None:
                    warnings.append(f"merge_without_left_origin:r{row_index}c{column}")
            if token in ("<ucel>", "<xcel>"):
                above = grid.get((row_index - 1, column)) if row_index > 0 else None
                if above is None:
                    warnings.append(f"merge_without_upper_origin:r{row_index}c{column}")
                elif origin is None:
                    origin = above
                elif above != origin:
                    warnings.append(f"merge_origin_conflict:r{row_index}c{column}")
            if origin is None:
                origin = (row_index, column)
                cells[origin] = {
                    "row_index": row_index, "col_index": column,
                    "row_span": 1, "col_span": 1,
                    "text": raw.get("text", ""), "is_header": bool(raw.get("is_header")),
                }
            grid[(row_index, column)] = origin
            cell = cells[origin]
            cell["row_span"] = max(cell["row_span"], row_index - origin[0] + 1)
            cell["col_span"] = max(cell["col_span"], column - origin[1] + 1)
            if merge == "html":
                for d_row in range(raw.get("row_span", 1)):
                    for d_col in range(raw.get("col_span", 1)):
                        grid[(row_index + d_row, column + d_col)] = origin
                cell["row_span"] = max(cell["row_span"], raw.get("row_span", 1))
                cell["col_span"] = max(cell["col_span"], raw.get("col_span", 1))
            column += 1
    ordered = [cells[key] for key in sorted(cells)]
    return ordered, warnings


def _structure(
    cells: list[dict[str, Any]], fmt: str, warnings: list[str],
) -> dict[str, Any] | None:
    if not cells:
        return None
    row_count = max(cell["row_index"] + cell["row_span"] for cell in cells)
    column_count = max(cell["col_index"] + cell["col_span"] for cell in cells)
    header_row_count = 0
    for index in range(row_count):
        row_cells = [cell for cell in cells if cell["row_index"] == index]
        if row_cells and all(cell["is_header"] for cell in row_cells):
            header_row_count = index + 1
        else:
            break
    return {
        "schema_version": TABLE_STRUCTURE_SCHEMA,
        "format": fmt,
        "row_count": row_count,
        "column_count": column_count,
        "header_row_count": header_row_count,
        "header_row_indexes": sorted({cell["row_index"] for cell in cells if cell["is_header"]}),
        "cell_count": len(cells),
        "cells": cells,
        "warnings": warnings,
    }


def _parse_html(text: str) -> dict[str, Any] | None:
    if "<table" not in text.lower():
        return None
    parser = _TableHTMLParser()
    try:
        parser.feed(text)
        parser.close()
    except Exception:
        return None
    if not parser.rows:
        return None
    cells, warnings = _cells_from_grid(parser.rows, merge="html")
    return _structure(cells, "html", warnings)


_NUMERIC_CELL_RE = re.compile(
    r"^\s*(?:[$€£¥]|Rs\.?)?\s*[-+]?(?:\(\s*)?\d[\d,]*(?:\.\d+)?\s*\)?\s*%?\s*$",
    re.IGNORECASE,
)
_INDEX_LABEL_RE = re.compile(r"^\s*(\d+)\s*\.?\s*$")


def _is_numeric_cell(text: str) -> bool:
    value = (text or "").strip()
    if not value or len(value) > 40:
        return False
    return bool(_NUMERIC_CELL_RE.match(value))


def _looks_like_otsl_header(rows: list[list[dict[str, Any]]]) -> bool:
    """保守判断 OTSL 首行是否为表头。

    OTSL 标记本身不含表头标签；仅凭“首行格非空”会把数据行、汇总行误判成列名，
    且被误判的首行会从行级派生记录里剔除。这里显式排除三类常见数据形态，
    其余保持原保守口径；宁可不给表头，也不让数据行消失。
    """
    if len(rows) < 2 or not rows[0]:
        return False
    texts0 = [cell["text"] for cell in rows[0]]
    texts1 = [cell["text"] for cell in rows[1]]
    non_empty0 = [t for t in texts0 if t.strip()]
    if not non_empty0:
        return False
    # 1) 合计/汇总行（如 "Total for all 65+ ... | 59%"）不是列名。
    first0 = non_empty0[0].strip().casefold()
    if (
        first0 in {"total", "subtotal", "grand total"}
        or first0.startswith("total ")
        or first0.startswith("subtotal ")
        or first0.startswith("合计")
    ):
        return False
    # 2) 首列连续编号（如 "7." 下一行 "8."）：典型序号数据行。
    m0 = _INDEX_LABEL_RE.match(texts0[0]) if texts0 else None
    m1 = _INDEX_LABEL_RE.match(texts1[0]) if texts1 else None
    if m0 and m1 and int(m1.group(1)) == int(m0.group(1)) + 1:
        return False
    # 3) 首行从首列起就是连续数值段、且下一行相同列也是数值：
    #    说明首行本身是数据行（如 "15.7% | 17.0%" 下一行 "204 | 228"）。
    leading_numeric_count = 0
    for text in texts0:
        if not text.strip() or not _is_numeric_cell(text):
            break
        leading_numeric_count += 1
    if leading_numeric_count and all(
        index < len(texts1) and _is_numeric_cell(texts1[index])
        for index in range(leading_numeric_count)
    ):
        return False
    # 正向条件：至少有一个非数值文本标签，避免纯数字行充当列名。
    return any(not _is_numeric_cell(t) for t in non_empty0)


def _parse_otsl(text: str) -> dict[str, Any] | None:
    lowered = text.lower()
    if not any(token in lowered for token in _OTSL_TOKENS):
        return None
    rows: list[list[dict[str, Any]]] = [[]]
    for part in _OTSL_SPLIT.split(text):
        if not part:
            continue
        token = part.lower()
        if token in _OTSL_TOKENS:
            if token == "<nl>":
                rows.append([])
                continue
            rows[-1].append({
                "token": token, "text": "", "row_span": 1, "col_span": 1,
                "is_header": False,
            })
            continue
        if rows[-1]:
            rows[-1][-1]["text"] += part
    rows = [row for row in rows if row]
    if not rows:
        return None
    for row in rows:
        for cell in row:
            cell["text"] = _clean(cell["text"])
    # OTSL 的每个标记都占据一个逻辑网格位置（包括 ecel/lcel/ucel/xcel）。
    # 行宽不一致时无法知道缺的是首列、中间列还是末列，必须保留原文而不是
    # 按出现顺序猜测对齐。首行经保守规则判定为表头时才标记。
    if len({len(row) for row in rows}) != 1:
        return None
    if _looks_like_otsl_header(rows):
        for cell in rows[0]:
            cell["is_header"] = True
    cells, warnings = _cells_from_grid(rows, merge="otsl")
    structure = _structure(cells, "otsl", warnings)
    if structure is not None:
        structure["header_detection"] = (
            "otsl_consistent_first_row" if structure["header_row_count"] else "none"
        )
        structure["column_alignment"] = "consistent_otsl_token_grid"
    return structure


def _parse_pipe(text: str) -> dict[str, Any] | None:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) < 2 or not all(line.startswith("|") and line.endswith("|") for line in lines):
        return None
    separator_index: int | None = None
    for index, line in enumerate(lines):
        values = [item.strip() for item in line.strip("|").split("|")]
        if values and all(_PIPE_SEPARATOR.match(item or "-") for item in values):
            separator_index = index
            break
    rows: list[list[dict[str, Any]]] = []
    for index, line in enumerate(lines):
        if index == separator_index:
            continue
        values = [item.strip() for item in line.strip("|").split("|")]
        rows.append([{
            "text": _clean(value), "row_span": 1, "col_span": 1,
            "is_header": separator_index is not None and index < separator_index,
        } for value in values])
    if not rows:
        return None
    cells, warnings = _cells_from_grid(rows, merge="html")
    return _structure(cells, "pipe", warnings)


def build_table_structure(
    cells: Any, *, fmt: str, header_detection: str = "explicit", warnings: Any = (),
    source_row_numbers: Any = None,
) -> dict[str, Any]:
    """由已经确定行列与跨度的单元格构造并校验结构。

    供原生通道（DOCX/XLSX/PPTX）使用：这些来源本身就有精确结构，不需要从文本反推。
    """
    if not isinstance(cells, (list, tuple)) or not cells:
        raise ValueError("table_structure_requires_nonempty_cells")
    normalized: list[dict[str, Any]] = []
    for cell in cells:
        if not isinstance(cell, dict):
            raise ValueError("table_structure_cell_requires_object")
        values = (
            ("row_index", cell.get("row_index"), 0),
            ("col_index", cell.get("col_index"), 0),
            ("row_span", cell.get("row_span", 1), 1),
            ("col_span", cell.get("col_span", 1), 1),
        )
        for name, value, minimum in values:
            if type(value) is not int or value < minimum:
                raise ValueError(f"table_structure_cell_{name}_invalid")
        text = cell.get("text", "")
        if not isinstance(text, str):
            raise ValueError("table_structure_cell_text_requires_string")
        normalized.append({
            "row_index": cell["row_index"], "col_index": cell["col_index"],
            "row_span": cell.get("row_span", 1), "col_span": cell.get("col_span", 1),
            "text": _clean(text), "is_header": bool(cell.get("is_header")),
        })
    row_count = max(item["row_index"] + item["row_span"] for item in normalized)
    column_count = max(item["col_index"] + item["col_span"] for item in normalized)
    header_row_count = 0
    for index in range(row_count):
        row_cells = [item for item in normalized if item["row_index"] == index]
        if row_cells and all(item["is_header"] for item in row_cells):
            header_row_count = index + 1
        else:
            break
    structure = {
        "schema_version": TABLE_STRUCTURE_SCHEMA,
        "format": fmt,
        "row_count": row_count,
        "column_count": column_count,
        "header_row_count": header_row_count,
        "header_row_indexes": sorted({item["row_index"] for item in normalized if item["is_header"]}),
        "header_detection": header_detection,
        "cell_count": len(normalized),
        "cells": normalized,
        "warnings": list(warnings),
    }
    if source_row_numbers is not None:
        if not isinstance(source_row_numbers, (list, tuple)) or len(source_row_numbers) != row_count:
            raise ValueError("table_structure_source_row_numbers_mismatch")
        structure["source_row_numbers"] = [int(item) for item in source_row_numbers]
    return validate_table_structure(structure)


def parse_table_text(text: Any) -> dict[str, Any] | None:
    """把表格识别文本解析为结构；无法识别时返回 None，不猜测结构。"""
    if not isinstance(text, str) or not text.strip():
        return None
    for parser in (_parse_html, _parse_otsl, _parse_pipe):
        result = parser(text)
        if result is not None:
            return result
    return None


def validate_table_structure(value: Any) -> dict[str, Any]:
    """严格校验结构对象；字段缺失或越界一律失败关闭。"""
    if not isinstance(value, dict):
        raise ValueError("table_structure_requires_object")
    if value.get("schema_version") != TABLE_STRUCTURE_SCHEMA:
        raise ValueError("unsupported_table_structure_schema")
    cells = value.get("cells")
    if not isinstance(cells, list) or not cells:
        raise ValueError("table_structure_requires_nonempty_cells")
    row_count, column_count = value.get("row_count"), value.get("column_count")
    if type(row_count) is not int or not 1 <= row_count <= MAX_TABLE_ROWS:
        raise ValueError("table_structure_row_count_invalid")
    if type(column_count) is not int or not 1 <= column_count <= MAX_TABLE_COLUMNS:
        raise ValueError("table_structure_column_count_invalid")
    header_row_count = value.get("header_row_count", 0)
    if type(header_row_count) is not int or not 0 <= header_row_count <= row_count:
        raise ValueError("table_structure_header_row_count_invalid")
    source_row_numbers = value.get("source_row_numbers")
    if source_row_numbers is not None:
        if (
            not isinstance(source_row_numbers, list)
            or len(source_row_numbers) != row_count
            or any(type(item) is not int for item in source_row_numbers)
        ):
            raise ValueError("table_structure_source_row_numbers_invalid")
    for cell in cells:
        if not isinstance(cell, dict):
            raise ValueError("table_structure_cell_requires_object")
        for name, minimum in (
            ("row_index", 0), ("col_index", 0), ("row_span", 1), ("col_span", 1),
        ):
            number = cell.get(name)
            if type(number) is not int or number < minimum:
                raise ValueError(f"table_structure_cell_{name}_invalid")
        if not isinstance(cell.get("text"), str):
            raise ValueError("table_structure_cell_text_requires_string")
        if cell["row_index"] + cell["row_span"] > row_count:
            raise ValueError("table_structure_cell_exceeds_row_count")
        if cell["col_index"] + cell["col_span"] > column_count:
            raise ValueError("table_structure_cell_exceeds_column_count")
    return value
