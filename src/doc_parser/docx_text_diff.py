"""直接读取 DOCX/OOXML 故事区的可见文本，独立于我方 DocumentIR 做全文比较。"""
from __future__ import annotations

from difflib import unified_diff
import hashlib
from pathlib import Path
import re
from typing import Any
import xml.etree.ElementTree as ET
import zipfile


DOCX_TEXT_DIFF_SCHEMA = "docx-ooxml-visible-text-diff.v1"
W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
W_P = f"{{{W_NS}}}p"
W_T = f"{{{W_NS}}}t"
W_TAB = f"{{{W_NS}}}tab"
W_BREAKS = {f"{{{W_NS}}}br", f"{{{W_NS}}}cr"}
_AUXILIARY_STORY = re.compile(
    r"word/(?:header\d*|footer\d*|footnotes|endnotes|comments)\.xml"
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _paragraph_texts(root: ET.Element) -> list[str]:
    """每个 w:p 独立收集文本；嵌套文本框段落不会在父段落重复计算。"""
    paragraphs: list[list[str]] = []

    def visit(element: ET.Element, current: list[str] | None = None) -> None:
        if element.tag == W_P:
            current = []
            paragraphs.append(current)
        if current is not None:
            if element.tag == W_T:
                current.append(element.text or "")
            elif element.tag == W_TAB:
                current.append("\t")
            elif element.tag in W_BREAKS:
                current.append("\n")
        for child in element:
            visit(child, current)

    visit(root)
    return [text for parts in paragraphs if (text := "".join(parts))]


def _read_docx(path: str | Path) -> tuple[Path, str, dict[str, list[str]]]:
    source = Path(path).resolve()
    if not source.is_file():
        raise ValueError(f"docx_text_diff_input_not_found:{source}")
    with zipfile.ZipFile(source) as archive:
        names = set(archive.namelist())
        if "word/document.xml" not in names:
            raise ValueError(f"docx_text_diff_main_document_missing:{source}")
        story_names = ["word/document.xml"] + sorted(
            name for name in names if _AUXILIARY_STORY.fullmatch(name)
        )
        parts = {
            name: _paragraph_texts(ET.fromstring(archive.read(name)))
            for name in story_names
        }
    return source, _sha256(source), parts


def _part_order(old: dict, new: dict) -> list[str]:
    names = set(old) | set(new)
    ordered = ["word/document.xml"] if "word/document.xml" in names else []
    return ordered + sorted(names - set(ordered))


def _unified(old: list[str], new: list[str], part: str, context: int) -> str:
    return "".join(unified_diff(
        [line + "\n" for line in old],
        [line + "\n" for line in new],
        fromfile=f"old/{part}", tofile=f"new/{part}", n=context,
    ))


def diff_docx_text_files(
    old: str | Path, new: str | Path, *, context: int = 3,
) -> dict[str, Any]:
    if type(context) is not int or context < 0:
        raise ValueError("docx_text_diff_context_must_be_nonnegative_integer")
    old_path, old_hash, old_parts = _read_docx(old)
    new_path, new_hash, new_parts = _read_docx(new)
    parts = []
    for name in _part_order(old_parts, new_parts):
        old_paragraphs = old_parts.get(name, [])
        new_paragraphs = new_parts.get(name, [])
        parts.append({
            "part": name,
            "equal": old_paragraphs == new_paragraphs,
            "old_paragraph_count": len(old_paragraphs),
            "new_paragraph_count": len(new_paragraphs),
            "old_paragraphs": old_paragraphs,
            "new_paragraphs": new_paragraphs,
            "unified_diff": _unified(old_paragraphs, new_paragraphs, name, context),
        })
    changed = [part for part in parts if not part["equal"]]
    return {
        "schema_version": DOCX_TEXT_DIFF_SCHEMA,
        "old": {"path": str(old_path), "sha256": old_hash},
        "new": {"path": str(new_path), "sha256": new_hash},
        "summary": {
            "visible_text_equal": not changed,
            "original_file_equal": old_hash == new_hash,
            "story_part_count": len(parts),
            "changed_story_part_count": len(changed),
            "old_paragraph_count": sum(len(value) for value in old_parts.values()),
            "new_paragraph_count": sum(len(value) for value in new_parts.values()),
        },
        "changed_parts": changed,
        "scope": (
            "直接读取 word/document.xml、页眉、页脚、脚注、尾注和批注中的 w:t／tab／换行；"
            "不依赖 DocumentIR，不比较 DOCX 格式、图片、样式或容器元数据。"
        ),
    }


def format_docx_text_diff(report: dict[str, Any]) -> str:
    summary = report["summary"]
    if summary["visible_text_equal"]:
        conclusion = (
            "所覆盖 OOXML 故事区的可见文本完全一致，文件 SHA-256 也相同"
            if summary["original_file_equal"] else
            "所覆盖 OOXML 故事区的可见文本完全一致；但文件 SHA-256 不同，差异位于本比较器未覆盖的内容、格式或容器元数据"
        )
    else:
        conclusion = f"所覆盖 OOXML 故事区的可见文本有差异，涉及 {summary['changed_story_part_count']} 个故事区"
    lines = [
        f"旧原件：{report['old']['path']}",
        f"新原件：{report['new']['path']}",
        f"旧 SHA-256：{report['old']['sha256']}",
        f"新 SHA-256：{report['new']['sha256']}",
        f"结论：{conclusion}",
        (
            f"非空段落：{summary['old_paragraph_count']} → {summary['new_paragraph_count']}；"
            f"故事区：{summary['story_part_count']}；变化故事区：{summary['changed_story_part_count']}"
        ),
    ]
    for part in report["changed_parts"]:
        lines.extend([
            "",
            f"===== {part['part']} =====",
            part["unified_diff"].rstrip("\n"),
        ])
    return "\n".join(lines) + "\n"
