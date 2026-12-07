from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from doc_parser.docx_native_ir import native_docx_to_ir
from doc_parser.orchestration import _native_pages
from doc_parser.preparation import _extract_docx, _extract_pptx, _extract_xlsx
from doc_parser.table_structure import validate_table_structure


def _docx_with_merged_table(path: Path) -> Path:
    from docx import Document

    document = Document()
    document.add_paragraph("正文段落")
    table = document.add_table(rows=3, cols=3)
    for row_index, row in enumerate(table.rows):
        for column_index, cell in enumerate(row.cells):
            cell.text = f"r{row_index}c{column_index}"
    table.cell(0, 1).merge(table.cell(0, 2))
    table.cell(1, 0).merge(table.cell(2, 0))
    document.save(path)
    return path


def _xlsx_with_merge(path: Path) -> Path:
    from openpyxl import Workbook

    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "记录"
    sheet["A1"] = "名称"
    sheet["B1"] = "数量"
    sheet["A2"] = "甲"
    sheet["B2"] = 3
    sheet["A3"] = "乙"
    sheet["B3"] = 4
    sheet.merge_cells("B2:B3")
    workbook.save(path)
    return path


def _pptx_with_table(path: Path) -> Path:
    from pptx import Presentation
    from pptx.util import Inches

    presentation = Presentation()
    slide = presentation.slides.add_slide(presentation.slide_layouts[5])
    shape = slide.shapes.add_table(2, 2, Inches(1), Inches(1), Inches(4), Inches(2))
    table = shape.table
    table.first_row = True
    table.cell(0, 0).text = "名称"
    table.cell(0, 1).text = "数量"
    table.cell(1, 0).text = "甲"
    table.cell(1, 1).text = "3"
    presentation.save(path)
    return path


def _cell(structure, row, column):
    for item in structure["cells"]:
        if item["row_index"] == row and item["col_index"] == column:
            return item
    raise AssertionError(f"missing cell r{row}c{column}")


def test_docx_native_ir_carries_exact_table_structure(tmp_path):
    ir = native_docx_to_ir(_docx_with_merged_table(tmp_path / "t.docx"))
    table = next(block for block in ir.pages[0].blocks if block.block_type == "table")
    structure = validate_table_structure(table.metadata["table_structure"])
    assert structure["format"] == "docx"
    assert structure["row_count"] == 3 and structure["column_count"] == 3
    assert structure["header_detection"] == "none"
    assert _cell(structure, 0, 1)["col_span"] == 2
    assert _cell(structure, 1, 0)["row_span"] == 2
    assert structure["warnings"] == []


def test_preparation_docx_exports_table_structures(tmp_path):
    native = _extract_docx(_docx_with_merged_table(tmp_path / "t.docx"))
    assert len(native["table_structures"]) == len(native["tables"]) == 1
    assert native["table_structures"][0]["format"] == "docx"


def test_xlsx_extraction_feeds_the_structure_aware_spreadsheet_channel(tmp_path):
    from doc_chunking.formats import format_groups

    native = _extract_xlsx(_xlsx_with_merge(tmp_path / "t.xlsx"))
    sheet = native["sheets"][0]
    # 行必须带 row_number 与单元格坐标，切块层通道依赖它们。
    assert sheet["rows"][0]["row_number"] == 1
    assert sheet["rows"][0]["cells"][0]["coordinate"] == "A1"
    assert sheet["merged_cells"] == ["B2:B3"]
    assert sheet["data_regions"][0]["header_candidates"] == [{"row_number": 1}]

    structure = validate_table_structure(sheet["table_structure"])
    assert structure["format"] == "xlsx"
    assert structure["header_detection"] == "first_row_heuristic"
    assert structure["header_row_count"] == 1
    assert _cell(structure, 1, 1)["row_span"] == 2

    result = format_groups([], {"format": "xlsx"}, native, {}, {})
    assert result["channel"] == "spreadsheet"
    assert result["strategy"] == "row_group"
    assert result["groups"]
    assert result["groups"][0]["context"]["header_rows"] == [1]


def test_pptx_extraction_exports_table_structure(tmp_path):
    native = _extract_pptx(_pptx_with_table(tmp_path / "t.pptx"))
    shape = next(item for item in native["slides"][0]["shapes"] if item.get("table"))
    structure = validate_table_structure(shape["table_structure"])
    assert structure["format"] == "pptx"
    assert structure["header_detection"] == "pptx_first_row"
    assert structure["header_row_count"] == 1
    assert _cell(structure, 0, 0)["text"] == "名称"


def _prepared(tmp_path: Path, native: dict) -> Path:
    package = tmp_path / "pkg"
    (package / "native").mkdir(parents=True)
    (package / "native" / "objects.json").write_text(
        json.dumps(native, ensure_ascii=False), encoding="utf-8",
    )
    return tmp_path


def test_native_pages_emit_table_blocks_instead_of_folding_tables_into_text(tmp_path):
    native = {
        "format": "docx",
        "paragraphs": [{"text": "正文段落"}],
        "tables": [[[["名称"], ["数量"]], [["甲"], ["3"]]]],
        "table_structures": [{
            "schema_version": "table-structure.v1", "format": "docx",
            "row_count": 2, "column_count": 2, "header_row_count": 1,
            "header_row_indexes": [0], "header_detection": "none", "cell_count": 4,
            "cells": [
                {"row_index": 0, "col_index": 0, "row_span": 1, "col_span": 1, "text": "名称", "is_header": True},
                {"row_index": 0, "col_index": 1, "row_span": 1, "col_span": 1, "text": "数量", "is_header": True},
                {"row_index": 1, "col_index": 0, "row_span": 1, "col_span": 1, "text": "甲", "is_header": False},
                {"row_index": 1, "col_index": 1, "row_span": 1, "col_span": 1, "text": "3", "is_header": False},
            ],
            "warnings": [],
        }],
    }
    pages = _native_pages(
        _prepared(tmp_path, native), document_id="doc1", source_path="t.docx", starting_page_no=1,
    )
    assert len(pages) == 1
    blocks = pages[0].blocks
    assert [block.block_type for block in blocks] == ["paragraph", "table"]
    assert blocks[0].text == "正文段落"
    assert "数量" not in blocks[0].text
    assert blocks[1].metadata["table_structure"]["row_count"] == 2


def test_structured_table_block_is_never_split_by_native_segmentation(tmp_path):
    from doc_parser.document_ir import Block, Page, SourceRef
    from doc_parser.native_text import segment_native_page

    table = Block(
        block_id="p_b0001", page_id="p", block_type="table",
        bbox=[0.0, 0.0, 1.0, 1.0], text="行" * 7000, reading_order=1, confidence=1.0,
        source=SourceRef(engine="native_extraction", raw_page=1),
        metadata={"table_structure": {"schema_version": "table-structure.v1"}},
    )
    paragraph = Block(
        block_id="p_b0000", page_id="p", block_type="paragraph",
        bbox=[0.0, 0.0, 1.0, 1.0], text="段" * 7000, reading_order=0, confidence=1.0,
        source=SourceRef(engine="native_extraction", raw_page=1), metadata={},
    )
    page = Page(page_id="p", page_no=1, width=1.0, height=1.0, blocks=[paragraph, table])
    segmented, changed = segment_native_page(page)
    assert changed is True
    kinds = [block.block_type for block in segmented.blocks]
    assert kinds.count("table") == 1
    table_block = next(block for block in segmented.blocks if block.block_type == "table")
    assert len(table_block.text) == 7000
