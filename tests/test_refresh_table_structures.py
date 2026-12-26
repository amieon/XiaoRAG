from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _load_module():
    path = ROOT / "scripts" / "offline" / "refresh_table_structures.py"
    spec = importlib.util.spec_from_file_location("refresh_table_structures", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _chunk_with_ts(old_ts: dict, body: str) -> dict:
    return {
        "chunk_id": "c1", "document_id": "doc1", "body_text": body, "text": body,
        "metadata": {
            "block_metadata": [
                {"block_id": "b1", "metadata": {"table_structure": old_ts}},
            ],
        },
    }


def test_refresh_replaces_structure_without_mutating_input_or_body_text():
    mod = _load_module()
    body = "<fcel>7.<fcel>A<nl><fcel>8.<fcel>B<nl>"
    old_ts = {"schema_version": "table-structure.v1", "row_count": 2, "column_count": 2,
              "header_row_count": 0, "cells": []}
    original = [_chunk_with_ts(old_ts, body)]
    before = repr(original)

    updated, stats = mod.refresh_chunks_for_tables(original, {"b1": body})
    assert repr(original) == before  # 原输入未被改写
    ts = updated[0]["metadata"]["block_metadata"][0]["metadata"]["table_structure"]
    assert ts["row_count"] == 2 and ts["header_row_count"] == 0
    assert updated[0]["body_text"] == body  # 原文保持不动
    assert stats["updated"] == 1 and stats["removed_unparsed"] == 0


def test_refresh_fail_closed_removes_structure_when_unparsable():
    mod = _load_module()
    old_ts = {"schema_version": "table-structure.v1", "row_count": 2, "column_count": 2,
              "header_row_count": 0, "cells": []}
    # 新规则下网格宽度不齐返回 None
    raw = "<fcel>A<fcel>B<nl><fcel>1<fcel>2<fcel>3<nl>"
    updated, stats = mod.refresh_chunks_for_tables([_chunk_with_ts(old_ts, raw)], {"b1": raw})
    bm_meta = updated[0]["metadata"]["block_metadata"][0]["metadata"]
    assert "table_structure" not in bm_meta
    assert updated[0]["body_text"] == raw
    assert stats["removed_unparsed"] == 1
