from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from doc_parser.docx_text_diff import diff_docx_text_files, format_docx_text_diff


W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


def paragraph(text: str, *, bold: bool = False) -> str:
    properties = "<w:rPr><w:b/></w:rPr>" if bold else ""
    return f"<w:p><w:r>{properties}<w:t>{text}</w:t></w:r></w:p>"


def story(body: str, *, root: str = "document") -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<w:{root} xmlns:w="{W_NS}" '
        'xmlns:v="urn:schemas-microsoft-com:vml">'
        f"{body}</w:{root}>"
    )


def write_docx(
    path: Path,
    document_xml: str,
    *,
    parts: dict[str, str] | None = None,
    extra_files: dict[str, bytes] | None = None,
) -> Path:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("word/document.xml", document_xml.encode("utf-8"))
        for name, xml in (parts or {}).items():
            archive.writestr(name, xml.encode("utf-8"))
        for name, value in (extra_files or {}).items():
            archive.writestr(name, value)
    return path


def test_main_document_mysql_edit_is_reported_without_document_ir(tmp_path):
    old = write_docx(tmp_path / "old.docx", story(paragraph("MYSQL")))
    new = write_docx(tmp_path / "new.docx", story(paragraph("MYSQL2")))

    report = diff_docx_text_files(old, new)

    assert report["summary"] == {
        "visible_text_equal": False,
        "original_file_equal": False,
        "story_part_count": 1,
        "changed_story_part_count": 1,
        "old_paragraph_count": 1,
        "new_paragraph_count": 1,
    }
    changed = report["changed_parts"][0]
    assert changed["part"] == "word/document.xml"
    assert changed["old_paragraphs"] == ["MYSQL"]
    assert changed["new_paragraphs"] == ["MYSQL2"]
    assert "-MYSQL\n+MYSQL2" in changed["unified_diff"]
    assert "可见文本有差异" in format_docx_text_diff(report)


def test_header_change_is_found_even_when_main_document_is_unchanged(tmp_path):
    main = story(paragraph("正文不变"))
    old = write_docx(
        tmp_path / "old.docx", main,
        parts={"word/header1.xml": story(paragraph("MYSQL"), root="hdr")},
    )
    new = write_docx(
        tmp_path / "new.docx", main,
        parts={"word/header1.xml": story(paragraph("MYSQL2"), root="hdr")},
    )

    report = diff_docx_text_files(old, new)

    assert report["summary"]["visible_text_equal"] is False
    assert [part["part"] for part in report["changed_parts"]] == ["word/header1.xml"]
    assert "-MYSQL\n+MYSQL2" in format_docx_text_diff(report)


def test_nested_textbox_is_a_separate_paragraph_and_is_not_duplicated(tmp_path):
    def document(textbox_text: str) -> str:
        body = (
            "<w:p><w:r><w:t>外层正文</w:t></w:r>"
            "<w:r><w:pict><v:shape><v:textbox><w:txbxContent>"
            f"{paragraph(textbox_text)}"
            "</w:txbxContent></v:textbox></v:shape></w:pict></w:r></w:p>"
        )
        return story(body)

    old = write_docx(tmp_path / "old.docx", document("MYSQL"))
    new = write_docx(tmp_path / "new.docx", document("MYSQL2"))

    report = diff_docx_text_files(old, new)
    changed = report["changed_parts"][0]
    assert changed["old_paragraphs"] == ["外层正文", "MYSQL"]
    assert changed["new_paragraphs"] == ["外层正文", "MYSQL2"]
    assert changed["unified_diff"].count("外层正文") == 1  # 仅作为共同上下文出现，没有重复文本
    assert "-MYSQL\n+MYSQL2" in changed["unified_diff"]


def test_format_only_change_does_not_claim_original_files_are_equal(tmp_path):
    old = write_docx(tmp_path / "old.docx", story(paragraph("MYSQL")))
    new = write_docx(
        tmp_path / "new.docx", story(paragraph("MYSQL", bold=True)),
        extra_files={"docProps/core.xml": b"<core>new metadata</core>"},
    )

    report = diff_docx_text_files(old, new)
    assert report["summary"]["visible_text_equal"] is True
    assert report["summary"]["original_file_equal"] is False
    assert report["changed_parts"] == []
    text = format_docx_text_diff(report)
    assert "所覆盖 OOXML 故事区的可见文本完全一致" in text
    assert "文件 SHA-256 不同" in text
    assert "未覆盖的内容、格式或容器元数据" in text

    identical = diff_docx_text_files(new, new)
    assert identical["summary"]["original_file_equal"] is True
    assert "文件 SHA-256 也相同" in format_docx_text_diff(identical)


def test_cli_text_json_output_and_inputs_read_only(tmp_path):
    old = write_docx(tmp_path / "old.docx", story(paragraph("MYSQL")))
    new = write_docx(tmp_path / "new.docx", story(paragraph("MYSQL2")))
    before = [old.read_bytes(), new.read_bytes()]
    command = [
        sys.executable, str(ROOT / "scripts" / "debug" / "diff_docx_texts.py"),
        "--old", str(old), "--new", str(new),
    ]

    text_output = tmp_path / "DOCX可见文本.diff"
    completed = subprocess.run(
        [*command, "--output", str(text_output)], cwd=ROOT,
        text=True, capture_output=True, check=True,
    )
    assert "-MYSQL\n+MYSQL2" in completed.stdout
    assert text_output.read_text(encoding="utf-8") == completed.stdout

    json_output = tmp_path / "DOCX可见文本.json"
    subprocess.run(
        [*command, "--json", "--output", str(json_output)], cwd=ROOT,
        text=True, capture_output=True, check=True,
    )
    report = json.loads(json_output.read_text(encoding="utf-8"))
    assert report["schema_version"] == "docx-ooxml-visible-text-diff.v1"
    assert report["changed_parts"][0]["part"] == "word/document.xml"
    assert [old.read_bytes(), new.read_bytes()] == before

    rejected = subprocess.run(
        [*command, "--output", str(text_output)], cwd=ROOT,
        text=True, capture_output=True,
    )
    assert rejected.returncode != 0
    assert "output_already_exists" in rejected.stderr
