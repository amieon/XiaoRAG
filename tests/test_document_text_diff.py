from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from doc_parser.text_diff import diff_document_text_files, format_document_text_diff


def write_document(
    path: Path, texts: list[str], *, document_id="doc_stable", content_text=None,
) -> Path:
    page_id = f"{document_id}_p0001"
    payload = {
        "schema_version": "0.2",
        "identity_scheme": "source-path-sha256-v1",
        "document_id": document_id,
        "content_hash": hashlib.sha256(
            (content_text if content_text is not None else "\n".join(texts)).encode("utf-8")
        ).hexdigest(),
        "pages": [{
            "page_id": page_id, "page_no": 1, "width": 100, "height": 100,
            "blocks": [{
                "block_id": f"{page_id}_b{index:04d}", "page_id": page_id,
                "block_type": "paragraph", "bbox": [0, 0, 10, 10],
                "text": text, "reading_order": index, "metadata": {},
            } for index, text in enumerate(texts)],
        }],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


def test_mysql_single_character_edit_is_aligned_by_stable_block_id(tmp_path):
    old = write_document(tmp_path / "old.json", ["MYSQL"], content_text="old-docx")
    new = write_document(tmp_path / "new.json", ["MYSQL2"], content_text="new-docx")
    report = diff_document_text_files(old, new)

    assert report["document_id"] == "doc_stable"
    assert report["summary"] == {
        "full_text_equal": False, "source_content_equal": False,
        "block_sequence_equal": True,
        "old_block_count": 1, "new_block_count": 1, "common_block_count": 1,
        "changed_text_block_count": 1, "added_block_count": 0, "removed_block_count": 0,
    }
    assert report["changed_blocks"][0]["character_edits"] == [{
        "kind": "insert", "old_range": [5, 5], "new_range": [5, 6],
        "old_text": "", "new_text": "2",
    }]
    text = format_document_text_diff(report)
    assert 'insert 旧[5, 5] "" → 新[5, 6] "2"' in text
    assert "-MYSQL\n+MYSQL2" in text
    assert report["old"]["source_content_hash"] != report["new"]["source_content_hash"]


def test_same_full_text_is_equal_even_if_original_container_hash_changes(tmp_path):
    old = write_document(tmp_path / "old.json", ["相同正文"], content_text="docx-container-old")
    new = write_document(tmp_path / "new.json", ["相同正文"], content_text="docx-container-new")
    report = diff_document_text_files(old, new)
    assert report["summary"]["full_text_equal"] is True
    assert report["unified_diff"] == ""
    assert "不能据此称原始 DOCX 相同" in format_document_text_diff(report)


def test_added_removed_and_reordered_blocks_are_reported_separately(tmp_path):
    old = write_document(tmp_path / "old.json", ["保留", "删除"])
    new_payload = json.loads(write_document(tmp_path / "new.json", ["保留", "删除"]).read_text(encoding="utf-8"))
    new_payload["pages"][0]["blocks"].reverse()
    for index, block in enumerate(new_payload["pages"][0]["blocks"]):
        block["reading_order"] = index
    (tmp_path / "new.json").write_text(json.dumps(new_payload, ensure_ascii=False), encoding="utf-8")
    report = diff_document_text_files(tmp_path / "old.json", tmp_path / "new.json")
    assert report["summary"]["changed_text_block_count"] == 0
    assert report["summary"]["block_sequence_equal"] is False
    assert report["summary"]["added_block_count"] == 0
    assert report["summary"]["removed_block_count"] == 0

    removed = write_document(tmp_path / "removed.json", ["保留"])
    removed_report = diff_document_text_files(old, removed)
    assert removed_report["summary"]["removed_block_count"] == 1
    assert removed_report["removed_blocks"][0]["old_text"] == "删除"

    added = write_document(tmp_path / "added.json", ["保留", "新增"])
    changed = diff_document_text_files(removed, added)
    assert changed["summary"]["removed_block_count"] == 0
    assert changed["summary"]["added_block_count"] == 1
    assert changed["added_blocks"][0]["new_text"] == "新增"


def test_different_logical_documents_are_not_compared_by_line_guessing(tmp_path):
    old = write_document(tmp_path / "old.json", ["甲"], document_id="doc_old")
    new = write_document(tmp_path / "new.json", ["甲"], document_id="doc_new")
    with pytest.raises(ValueError, match="requires_same_logical_document"):
        diff_document_text_files(old, new)


def test_cli_text_json_output_and_inputs_read_only(tmp_path):
    old = write_document(tmp_path / "old.json", ["MYSQL"])
    new = write_document(tmp_path / "new.json", ["MYSQL2"])
    before = [old.read_bytes(), new.read_bytes()]
    text_output = tmp_path / "全文.diff"
    command = [
        sys.executable, str(ROOT / "scripts" / "debug" / "diff_document_texts.py"),
        "--old", str(old), "--new", str(new),
    ]
    completed = subprocess.run(
        [*command, "--output", str(text_output)], cwd=ROOT,
        text=True, capture_output=True, check=True,
    )
    assert "-MYSQL\n+MYSQL2" in completed.stdout
    assert text_output.read_text(encoding="utf-8") == completed.stdout

    json_output = tmp_path / "全文.json"
    subprocess.run(
        [*command, "--json", "--output", str(json_output)], cwd=ROOT,
        text=True, capture_output=True, check=True,
    )
    report = json.loads(json_output.read_text(encoding="utf-8"))
    assert report["summary"]["changed_text_block_count"] == 1
    assert [old.read_bytes(), new.read_bytes()] == before
    rejected = subprocess.run(
        [*command, "--output", str(text_output)], cwd=ROOT,
        text=True, capture_output=True,
    )
    assert rejected.returncode != 0
    assert "output_already_exists" in rejected.stderr
