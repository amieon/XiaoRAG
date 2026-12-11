from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from chapter_tree.heading_diff import diff_heading_files, format_heading_diff


def write_rows(path: Path, rows: list[dict]) -> Path:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    return path


def row(block_id: str, source: str, **updates) -> dict:
    return {
        "block_id": block_id,
        "document_id": "doc",
        "page_id": "page",
        "reading_order": int(block_id[1:]),
        "label": "body",
        "heading_level": None,
        "raw_label": "text",
        "source_page_result": source,
        **updates,
    }


def test_paths_and_row_order_do_not_create_prediction_changes(tmp_path):
    old = write_rows(tmp_path / "old.jsonl", [
        row("b1", "build-old/parsed/page.json"), row("b2", "build-old/parsed/page.json"),
    ])
    new = write_rows(tmp_path / "new.jsonl", [
        row("b2", "build-new/parsed/page.json"), row("b1", "build-new/parsed/page.json"),
    ])
    before = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in (old, new)}

    report = diff_heading_files(old, new)

    assert report["summary"] == {
        "old_row_count": 2, "new_row_count": 2, "common_block_count": 2,
        "added_block_count": 0, "removed_block_count": 0,
        "changed_block_count": 0, "identical_after_ignoring_count": 2,
        "ignored_only_block_count": 2, "ignored_field_changed_block_count": 2,
        "prediction_changed_block_count": 0,
        "classification_changed_block_count": 0, "hierarchy_changed_block_count": 0,
        "upstream_changed_block_count": 0, "response_changed_block_count": 0,
        "other_changed_block_count": 0, "row_order_changed": True,
    }
    assert report["block_changes"] == []
    assert "模型预测字段完全一致" in format_heading_diff(report)
    assert before == {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in (old, new)}


def test_classification_hierarchy_upstream_and_membership_are_separate(tmp_path):
    old = write_rows(tmp_path / "old.jsonl", [
        row("b1", "old", label="body", heading_level=None),
        row("b2", "old", label="heading", heading_level=2,
            hierarchy_parent_id="b1", hierarchy_source="streaming_model"),
        row("b3", "old", raw_label="text"),
        row("b4", "old"),
    ])
    new = write_rows(tmp_path / "new.jsonl", [
        row("b1", "new", label="heading", heading_level=1,
            hierarchy_parent_id=None, hierarchy_source="document_root"),
        row("b2", "new", label="heading", heading_level=1,
            hierarchy_parent_id=None, hierarchy_source="streaming_model"),
        row("b3", "new", raw_label="title"),
        row("b5", "new"),
    ])

    report = diff_heading_files(old, new)
    summary = report["summary"]
    assert summary["prediction_changed_block_count"] == 2
    assert summary["classification_changed_block_count"] == 1
    assert summary["hierarchy_changed_block_count"] == 2
    assert summary["upstream_changed_block_count"] == 1
    assert report["added_block_ids"] == ["b5"]
    assert report["removed_block_ids"] == ["b4"]
    by_id = {item["block_id"]: item for item in report["block_changes"]}
    assert by_id["b1"]["categories"] == ["classification", "hierarchy"]
    assert by_id["b2"]["categories"] == ["hierarchy"]
    assert by_id["b3"]["categories"] == ["upstream"]
    text = format_heading_diff(report, limit=1)
    assert "共同块中有 2 个模型预测字段变化" in text
    assert "另有 2 个变化块未在文本中展开" in text


def test_heading_level_is_classification_when_no_hierarchy_was_run(tmp_path):
    old = write_rows(tmp_path / "old.jsonl", [row("b1", "same", heading_level=None)])
    new = write_rows(tmp_path / "new.jsonl", [
        row("b1", "same", label="heading", heading_level=2),
    ])
    report = diff_heading_files(old, new)
    assert report["summary"]["classification_changed_block_count"] == 1
    assert report["summary"]["hierarchy_changed_block_count"] == 0


def test_zero_common_blocks_is_inconclusive_and_reports_document_identity_change(tmp_path):
    old = write_rows(tmp_path / "old.jsonl", [row("b1", "old", document_id="doc_old")])
    new = write_rows(tmp_path / "new.jsonl", [row("b2", "new", document_id="doc_new")])

    report = diff_heading_files(old, new)
    text = format_heading_diff(report)

    assert report["prediction_comparison_status"] == "no_common_blocks"
    assert report["document_identity"] == {
        "old_document_ids": ["doc_old"], "new_document_ids": ["doc_new"], "changed": True,
    }
    assert "无法判断模型预测是否一致" in text
    assert "共同块的模型预测字段完全一致" not in text
    assert "document_id 集合不同" in text


def test_duplicate_or_missing_block_id_fails_closed(tmp_path):
    duplicate = write_rows(tmp_path / "duplicate.jsonl", [row("b1", "a"), row("b1", "b")])
    valid = write_rows(tmp_path / "valid.jsonl", [row("b1", "a")])
    with pytest.raises(ValueError, match="duplicate_block_id"):
        diff_heading_files(duplicate, valid)
    invalid = tmp_path / "invalid.jsonl"
    invalid.write_text('{"document_id":"doc"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="invalid_block_id"):
        diff_heading_files(invalid, valid)


def test_cli_json_output_and_no_overwrite(tmp_path):
    old = write_rows(tmp_path / "old.jsonl", [row("b1", "old", label="body")])
    new = write_rows(tmp_path / "new.jsonl", [row("b1", "new", label="heading", heading_level=1)])
    output = tmp_path / "report.json"
    command = [
        sys.executable, str(ROOT / "scripts" / "debug" / "diff_heading_predictions.py"),
        "--old", str(old), "--new", str(new), "--json", "--output", str(output),
    ]
    completed = subprocess.run(command, cwd=ROOT, text=True, capture_output=True, check=True)
    stdout = json.loads(completed.stdout)
    saved = json.loads(output.read_text(encoding="utf-8"))
    assert stdout == saved
    assert saved["summary"]["prediction_changed_block_count"] == 1
    assert saved["summary"]["ignored_only_block_count"] == 0
    repeated = subprocess.run(command, cwd=ROOT, text=True, capture_output=True)
    assert repeated.returncode != 0
    assert "heading_diff_output_already_exists" in repeated.stderr
