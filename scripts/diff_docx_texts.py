#!/usr/bin/env python3
"""直接比较两份 DOCX 原件的 OOXML 可见文本，覆盖正文、文本框、页眉页脚、脚注尾注和批注。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from doc_parser.docx_text_diff import diff_docx_text_files, format_docx_text_diff


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old", required=True, type=Path, help="旧版固定 original.docx")
    parser.add_argument("--new", required=True, type=Path, help="新版固定 original.docx")
    parser.add_argument("--json", action="store_true", help="输出完整 JSON，而不是人读摘要和分故事区 diff")
    parser.add_argument("--output", type=Path, help="另存当前显示格式；不得覆盖已有文件")
    parser.add_argument("--context", type=int, default=3, help="unified diff 上下文段落数，默认 3")
    args = parser.parse_args()
    try:
        report = diff_docx_text_files(args.old, args.new, context=args.context)
        text = (
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
            if args.json else format_docx_text_diff(report)
        )
        if args.output:
            output = args.output.resolve()
            if output.exists():
                raise ValueError("docx_text_diff_output_already_exists")
            if output in {Path(args.old).resolve(), Path(args.new).resolve()}:
                raise ValueError("docx_text_diff_output_must_not_overwrite_input")
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(text, encoding="utf-8")
        print(text, end="")
    except (
        ValueError, OSError, UnicodeError, json.JSONDecodeError,
        ET.ParseError, zipfile.BadZipFile, KeyError,
    ) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
