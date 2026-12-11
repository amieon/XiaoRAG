from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from chapter_tree.tree import ChapterTreeConfig, build_chapter_tree
from chapter_tree.tree_diff import diff_chapter_tree_files, format_chapter_tree_diff


def make_tree(document_id: str, title: str = "MYSQL", second_kind: str = "paragraph") -> dict:
    blocks = [
        {
            "block_id": f"{document_id}_p0001_b0000", "kind": "heading",
            "text": title, "metadata": {},
        },
        {
            "block_id": f"{document_id}_p0001_b0001", "kind": second_kind,
            "text": "正文保持不变", "metadata": {},
        },
    ]
    return build_chapter_tree(
        blocks, document_id=document_id,
        config=ChapterTreeConfig(heading_mode="upstream"),
    )


def write_tree(path: Path, tree: dict) -> Path:
    path.write_text(json.dumps(tree, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def test_pure_document_id_change_is_not_a_semantic_tree_difference(tmp_path):
    old = write_tree(tmp_path / "old.json", make_tree("doc_old"))
    new = write_tree(tmp_path / "new.json", make_tree("doc_new"))

    report = diff_chapter_tree_files(old, new)

    assert old.read_bytes() != new.read_bytes()
    assert report["normalization"]["document_id_changed"] is True
    assert report["summary"] == {
        "normalized_equal": True, "difference_count": 0,
        "changed_count": 0, "added_count": 0, "removed_count": 0,
    }
    assert report["differences"] == []
    assert "章节树完全一致" in format_chapter_tree_diff(report)


def test_one_character_edit_leaves_only_title_and_title_path_differences(tmp_path):
    old = write_tree(tmp_path / "old.json", make_tree("doc_old", "MYSQL"))
    new = write_tree(tmp_path / "new.json", make_tree("doc_new", "MYSQL2"))

    report = diff_chapter_tree_files(old, new)

    assert report["summary"]["normalized_equal"] is False
    assert {item["path"] for item in report["differences"]} == {
        "/nodes/1/title", "/nodes/1/title_path/0",
    }
    assert all(item["kind"] == "changed" for item in report["differences"])
    text = format_chapter_tree_diff(report)
    assert '"MYSQL"' in text and '"MYSQL2"' in text
    assert "仍有 2 处 JSON 差异" in text


def test_real_heading_structure_change_is_not_normalized_away(tmp_path):
    old = write_tree(tmp_path / "old.json", make_tree("doc_old"))
    new = write_tree(tmp_path / "new.json", make_tree("doc_new", second_kind="heading"))

    report = diff_chapter_tree_files(old, new)
    paths = {item["path"] for item in report["differences"]}

    assert "/nodes/2" in paths
    assert "/stats/input_block_count" not in paths
    assert "/stats/section_count" in paths
    assert report["new"]["stats"]["section_count"] == 2
    assert report["summary"]["normalized_equal"] is False


def test_cli_json_output_is_read_only_and_refuses_overwrite(tmp_path):
    old = write_tree(tmp_path / "old.json", make_tree("doc_old"))
    new = write_tree(tmp_path / "new.json", make_tree("doc_new", "MYSQL2"))
    before = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in (old, new)}
    output = tmp_path / "report.json"
    command = [
        sys.executable, str(ROOT / "scripts" / "debug" / "diff_chapter_trees.py"),
        "--old", str(old), "--new", str(new), "--json", "--output", str(output),
    ]

    completed = subprocess.run(command, cwd=ROOT, text=True, capture_output=True, check=True)
    stdout = json.loads(completed.stdout)
    saved = json.loads(output.read_text(encoding="utf-8"))

    assert stdout == saved
    assert saved["summary"]["difference_count"] == 2
    assert before == {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in (old, new)}
    repeated = subprocess.run(command, cwd=ROOT, text=True, capture_output=True)
    assert repeated.returncode != 0
    assert "chapter_tree_diff_output_already_exists" in repeated.stderr
