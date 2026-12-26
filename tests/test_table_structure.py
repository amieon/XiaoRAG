from __future__ import annotations

from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from doc_parser.table_structure import (
    TABLE_STRUCTURE_SCHEMA,
    parse_table_text,
    validate_table_structure,
)


HTML_SIMPLE = (
    "<table><thead><tr><th>名称</th><th>数量</th></tr></thead>"
    "<tbody><tr><td>甲</td><td>3</td></tr></tbody></table>"
)
HTML_MERGED = (
    "<table><tr><th>项目</th><th colspan=\"2\">金额</th></tr>"
    "<tr><td rowspan=\"2\">甲</td><td>3</td><td>4</td></tr>"
    "<tr><td>5</td><td>6</td></tr></table>"
)
OTSL_SIMPLE = "<otsl><fcel>名称<ecel><fcel>数量<nl><fcel>甲<ecel><fcel>3<nl></otsl>"
OTSL_MERGED = "<fcel>A<lcel><ecel><nl><ucel><xcel><fcel>C<nl>"
PIPE = "| 名称 | 数量 |\n| --- | --- |\n| 甲 | 3 |\n| 乙 | 4 |"


def cell(structure, row, col):
    for item in structure["cells"]:
        if item["row_index"] == row and item["col_index"] == col:
            return item
    raise AssertionError(f"missing cell r{row}c{col}")


def test_html_table_with_header_row_is_parsed():
    structure = parse_table_text(HTML_SIMPLE)
    assert structure["schema_version"] == TABLE_STRUCTURE_SCHEMA
    assert structure["format"] == "html"
    assert structure["row_count"] == 2
    assert structure["column_count"] == 2
    assert structure["header_row_count"] == 1
    assert cell(structure, 0, 0)["text"] == "名称"
    assert cell(structure, 0, 0)["is_header"] is True
    assert cell(structure, 1, 1)["text"] == "3"
    assert cell(structure, 1, 1)["is_header"] is False
    assert validate_table_structure(structure) is structure


def test_html_rowspan_and_colspan_are_preserved_without_double_counting():
    structure = parse_table_text(HTML_MERGED)
    assert structure["row_count"] == 3
    assert structure["column_count"] == 3
    header = cell(structure, 0, 1)
    assert header["col_span"] == 2 and header["text"] == "金额"
    merged = cell(structure, 1, 0)
    assert merged["row_span"] == 2 and merged["text"] == "甲"
    # 被上方单元格覆盖的位置不应再生成独立单元格。
    assert not any(
        item["row_index"] == 2 and item["col_index"] == 0 for item in structure["cells"]
    )
    assert cell(structure, 2, 1)["text"] == "5"
    assert structure["warnings"] == []


def test_otsl_tokens_are_parsed_with_empty_and_merged_cells():
    structure = parse_table_text(OTSL_SIMPLE)
    assert structure["format"] == "otsl"
    assert structure["row_count"] == 2
    assert structure["column_count"] == 3
    assert cell(structure, 0, 0)["text"] == "名称"
    assert cell(structure, 1, 1)["text"] == ""
    assert cell(structure, 1, 2)["text"] == "3"

    # 2x2 合并单元格：左上 fcel，同行右侧 lcel，下一行 ucel + xcel。
    merged = parse_table_text(OTSL_MERGED)
    assert merged["format"] == "otsl"
    assert merged["row_count"] == 2 and merged["column_count"] == 3
    origin = cell(merged, 0, 0)
    assert origin["text"] == "A"
    assert origin["col_span"] == 2
    assert origin["row_span"] == 2
    assert cell(merged, 1, 2)["text"] == "C"
    assert merged["warnings"] == []


def test_pipe_table_marks_header_rows_from_separator():
    structure = parse_table_text(PIPE)
    assert structure["format"] == "pipe"
    assert structure["row_count"] == 3
    assert structure["column_count"] == 2
    assert structure["header_row_count"] == 1
    assert cell(structure, 0, 0)["is_header"] is True
    assert cell(structure, 2, 1)["text"] == "4"


@pytest.mark.parametrize("text", [
    "",
    "   ",
    "随便一段没有表格结构的文字",
    None,
    123,
])
def test_unparsable_text_returns_none_instead_of_guessing(text):
    assert parse_table_text(text) is None


@pytest.mark.parametrize("text", [
    "<fcel>A<fcel>B<fcel>C<fcel>D<nl><fcel>1<fcel>2<fcel>3<fcel>4<fcel>5<nl>",
    "<fcel>A<fcel>B<fcel>C<fcel>D<fcel>E<nl><fcel>1<fcel>2<fcel>3<fcel>4<nl>",
])
def test_otsl_inconsistent_header_and_value_columns_fail_closed(text):
    # 无法判断缺失列的位置，不生成貌似可信的错位结构。
    assert parse_table_text(text) is None


def test_otsl_consistent_grid_marks_header_provenance():
    structure = parse_table_text("<fcel>A<fcel>B<nl><fcel>1<fcel>2<nl>")
    assert structure["header_row_count"] == 1
    assert structure["header_detection"] == "otsl_consistent_first_row"
    assert structure["column_alignment"] == "consistent_otsl_token_grid"


@pytest.mark.parametrize("text", [
    # 首列连续编号数据行（7. 接 8.）
    "<fcel>7.<fcel>Chain of Lakes<fcel>IL07<nl><fcel>8.<fcel>Northwest Suburbs<fcel>IL08<nl>",
    # Total 汇总行，不是列名
    "<fcel>Total for all 65+ (n=1,526)<fcel>59%<nl><fcel>Gender<ecel><nl>",
    # 首行本身以连续数值开头，下一行同位置也是数值
    "<fcel>15.7%<fcel>17.0%<fcel>Cooperation Rate<nl><fcel>204<fcel>228<fcel>Language Barrier<nl>",
])
def test_otsl_data_or_summary_rows_are_not_promoted_to_header(text):
    structure = parse_table_text(text)
    assert structure is not None
    assert structure["header_row_count"] == 0
    assert all(not item["is_header"] for item in structure["cells"])


def test_otsl_corner_ecel_header_row_is_still_accepted():
    structure = parse_table_text(
        "<ecel><fcel>Schedule Number<fcel>2023<nl>"
        "<fcel>Funds<fcel>1<fcel>2<nl>"
    )
    assert structure["header_row_count"] == 1
    assert cell(structure, 0, 1)["text"] == "Schedule Number"
    assert cell(structure, 0, 1)["is_header"] is True


def test_otsl_merge_without_origin_is_reported_not_silently_accepted():
    structure = parse_table_text("<ucel><fcel>B<nl>")
    assert any(item.startswith("merge_without_upper_origin") for item in structure["warnings"])
    # 无法解析的合并标记退化为独立空单元格，不伪造归属。
    assert cell(structure, 0, 0)["text"] == ""


def test_validate_rejects_out_of_range_and_wrong_schema():
    structure = parse_table_text(HTML_SIMPLE)
    broken = dict(structure)
    broken["row_count"] = 1
    with pytest.raises(ValueError, match="exceeds_row_count"):
        validate_table_structure(broken)
    with pytest.raises(ValueError, match="unsupported_table_structure_schema"):
        validate_table_structure({**structure, "schema_version": "table-structure.v0"})
    with pytest.raises(ValueError, match="requires_object"):
        validate_table_structure("not-an-object")
