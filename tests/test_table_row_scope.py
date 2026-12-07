from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from doc_parser.table_structure import build_table_structure
from hybrid_retrieval.adapter import adapt_structural_chunks
from hybrid_retrieval.table_rows import table_row_records


SECURITY = {"classification": "internal", "allowed_principals": ["group:dev"]}
CELLS = [
    {"row_index": 0, "col_index": 0, "text": "名称", "is_header": True},
    {"row_index": 0, "col_index": 1, "text": "数量", "is_header": True},
    {"row_index": 1, "col_index": 0, "text": "甲", "is_header": False},
    {"row_index": 1, "col_index": 1, "text": "3", "is_header": False},
    {"row_index": 2, "col_index": 0, "text": "乙", "is_header": False},
    {"row_index": 2, "col_index": 1, "text": "4", "is_header": False},
]


def _structure(*, with_source_numbers: bool):
    return build_table_structure(
        deepcopy(CELLS), fmt="xlsx", header_detection="first_row_heuristic",
        source_row_numbers=[1, 2, 3] if with_source_numbers else None,
    )


def _chunk(chunk_id, parent_id, row_numbers, structure):
    return {
        "schema_version": "structural-chunk.v1", "document_id": "doc1",
        "chunk_id": chunk_id, "level": "child", "parent_id": parent_id, "child_ids": [],
        "strategy": "chapter_tree", "format_channel": "spreadsheet", "kind": "row_group",
        "title_path": ["记录"], "clause_path": [], "content_kinds": ["table"],
        "asset_refs": [], "quality_status": "pass", "context_prefix": "记录",
        "text": f"行{row_numbers}", "body_text": f"行{row_numbers}",
        "source_refs": [{"block_id": "b1", "page_number": 1}], "native_refs": [],
        "page_numbers": [1],
        "metadata": {
            "block_metadata": [{
                "block_id": "b1", "kind": "table",
                "metadata": {"table_structure": structure},
            }],
            "context": {"row_numbers": row_numbers, "header_rows": [1]},
        },
    }


def _parent(child_ids, structure):
    return {
        "schema_version": "structural-chunk.v1", "document_id": "doc1", "chunk_id": "p1",
        "level": "parent", "parent_id": None, "child_ids": child_ids,
        "strategy": "chapter_tree", "format_channel": "spreadsheet", "kind": "row_group",
        "title_path": ["记录"], "clause_path": [], "content_kinds": ["table"],
        "asset_refs": [], "quality_status": "pass", "context_prefix": "记录",
        "text": "x", "body_text": "x",
        "source_refs": [{"block_id": "b1", "page_number": 1}], "native_refs": [],
        "page_numbers": [1],
        "metadata": {"block_metadata": [{
            "block_id": "b1", "kind": "table", "metadata": {"table_structure": structure},
        }]},
    }


def _derive(chunks):
    result = adapt_structural_chunks(chunks, security=SECURITY, producer="chapter_tree")
    return result["retrieval_units"], table_row_records(result["retrieval_units"])


def test_row_scope_limits_derivation_to_the_rows_a_chunk_actually_covers():
    structure = _structure(with_source_numbers=True)
    chunks = [
        _parent(["c1", "c2"], structure),
        _chunk("c1", "p1", [2], structure),
        _chunk("c2", "p1", [3], structure),
    ]
    units, rows = _derive(chunks)
    assert [unit["table_row_scope"]["row_numbers"] for unit in units] == [[2], [3]]
    assert len(rows) == 2
    assert [row["search_text"] for row in rows] == ["名称：甲；数量：3", "名称：乙；数量：4"]
    # 同一逻辑行不再被两个分组重复声明。
    assert len({row["search_text"] for row in rows}) == len(rows)
    assert [row["table_row"]["source_row_number"] for row in rows] == [2, 3]


def test_row_scope_without_source_row_numbers_derives_nothing():
    structure = _structure(with_source_numbers=False)
    chunks = [
        _parent(["c1"], structure),
        _chunk("c1", "p1", [2], structure),
    ]
    _, rows = _derive(chunks)
    assert rows == []


def test_units_without_row_scope_still_derive_every_data_row():
    structure = _structure(with_source_numbers=True)
    chunk = _chunk("c1", "p1", [2], structure)
    chunk["metadata"]["context"] = {"sheet_name": "记录"}
    chunks = [_parent(["c1"], structure), chunk]
    units, rows = _derive(chunks)
    assert units[0]["table_row_scope"] is None
    assert [row["search_text"] for row in rows] == ["名称：甲；数量：3", "名称：乙；数量：4"]


def test_invalid_row_scope_fails_closed():
    structure = _structure(with_source_numbers=True)
    chunk = _chunk("c1", "p1", [2], structure)
    chunk["metadata"]["context"] = {"row_numbers": ["2"]}
    chunks = [_parent(["c1"], structure), chunk]
    units, _ = _derive(chunks)
    assert units[0]["table_row_scope"] is None  # 非整数行号不被识别为范围
    with pytest.raises(ValueError, match="table_row_scope_row_numbers_invalid"):
        table_row_records([{**units[0], "table_row_scope": {"row_numbers": ["2"]}}])


def test_source_row_numbers_must_match_row_count():
    with pytest.raises(ValueError, match="source_row_numbers_mismatch"):
        build_table_structure(
            deepcopy(CELLS), fmt="xlsx", source_row_numbers=[1, 2],
        )
    structure = _structure(with_source_numbers=True)
    broken = dict(structure)
    broken["source_row_numbers"] = [1, 2]
    with pytest.raises(ValueError, match="source_row_numbers_invalid"):
        from doc_parser.table_structure import validate_table_structure

        validate_table_structure(broken)
