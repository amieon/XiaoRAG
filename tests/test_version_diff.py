from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from versioning import publish_version
from versioning.diff import diff_recent_versions, format_diff_report
from test_versioning import tree_hashes, write_export


def test_recent_diff_reports_add_remove_move_and_reused_vector(tmp_path):
    source = tmp_path / "小数据集.txt"
    source.write_text("版本零", encoding="utf-8")
    store = tmp_path / "store"
    old_export = write_export(tmp_path, "old", [
        (["第一章"], ["保持不变", "即将修改"]),
        (["旧位置"], ["移动正文"]),
    ], source)
    publish_version(old_export, store)

    source.write_text("版本一", encoding="utf-8")
    new_export = write_export(tmp_path, "new", [
        (["第一章"], ["保持不变", "已经修改", "新增正文"]),
        (["新位置"], ["移动正文"]),
    ], source)
    publish_version(new_export, store)
    before = tree_hashes(store)

    reports = diff_recent_versions(store)
    assert tree_hashes(store) == before
    assert len(reports) == 1
    report = reports[0]
    assert report["old"]["revision"] == 0 and report["new"]["revision"] == 1
    assert report["source_changed"] is True
    assert report["summary"] == {
        "added_unit_count": 2,
        "removed_unit_count": 1,
        "moved_unit_count": 1,
        "unchanged_unit_count": 1,
        "added_parent_count": 1,
        "removed_parent_count": 1,
        "changed_parent_count": 0,
        "newly_referenced_vector_count": 2,
        "no_longer_referenced_vector_count": 1,
    }
    changes = report["unit_changes"]
    assert {item["embedding_text"] for item in changes["added"]} == {"已经修改", "新增正文"}
    assert [item["embedding_text"] for item in changes["removed"]] == ["即将修改"]
    assert changes["moved"][0]["embedding_text"] == "移动正文"
    assert changes["moved"][0]["vector_ref_reused"] is True
    text = format_diff_report(report)
    assert "新增 2，删除 1，移动 1，未变 1" in text
    assert "已经修改" in text and "即将修改" in text


def test_duplicate_text_prefers_exact_location_over_input_order(tmp_path):
    source = tmp_path / "duplicates.txt"
    source.write_text("v0", encoding="utf-8")
    store = tmp_path / "store"
    publish_version(write_export(
        tmp_path, "old-duplicates", [(["A"], ["相同正文"]), (["B"], ["相同正文"])], source,
    ), store)
    source.write_text("v1", encoding="utf-8")
    publish_version(write_export(
        tmp_path, "new-duplicates", [(["B"], ["相同正文"]), (["A"], ["相同正文"])], source,
    ), store)
    report = diff_recent_versions(store)[0]
    assert report["summary"]["unchanged_unit_count"] == 2
    assert report["summary"]["moved_unit_count"] == 0
    assert report["summary"]["added_unit_count"] == 0
    assert report["summary"]["removed_unit_count"] == 0


def test_recent_diff_cli_json_filter_and_output_file(tmp_path):
    source = tmp_path / "cli.txt"
    source.write_text("v0", encoding="utf-8")
    store = tmp_path / "store"
    publish_version(write_export(tmp_path, "v0", [(["章节"], ["旧正文"])], source), store)
    source.write_text("v1", encoding="utf-8")
    publish_version(write_export(tmp_path, "v1", [(["章节"], ["新正文"])], source), store)
    output = tmp_path / "report.json"
    completed = subprocess.run([
        sys.executable, str(ROOT / "scripts" / "debug" / "diff_recent_versions.py"),
        "--store", str(store), "--document", str(source), "--json", "--output", str(output),
    ], cwd=ROOT, text=True, capture_output=True, check=True)
    stdout = json.loads(completed.stdout)
    saved = json.loads(output.read_text(encoding="utf-8"))
    assert stdout == saved
    assert saved[0]["unit_changes"]["added"][0]["embedding_text"] == "新正文"
    assert saved[0]["unit_changes"]["removed"][0]["embedding_text"] == "旧正文"


def test_recent_diff_requires_two_versions_and_refuses_writing_into_store(tmp_path):
    source = tmp_path / "single.txt"
    source.write_text("v0", encoding="utf-8")
    store = tmp_path / "store"
    publish_version(write_export(tmp_path, "single", [(["章节"], ["正文"])], source), store)
    with pytest.raises(ValueError, match="requires_two_revisions"):
        diff_recent_versions(store, str(source))
    with pytest.raises(ValueError, match="no_document_with_two_revisions"):
        diff_recent_versions(store)
    completed = subprocess.run([
        sys.executable, str(ROOT / "scripts" / "debug" / "diff_recent_versions.py"),
        "--store", str(store), "--output", str(store / "report.json"),
    ], cwd=ROOT, text=True, capture_output=True)
    assert completed.returncode != 0
    assert not (store / "report.json").exists()
