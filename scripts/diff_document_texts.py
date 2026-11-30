#!/usr/bin/env python3
"""只读比较两版 DocumentIR 全文；按 block_id 定位改文本，并输出 unified diff。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from doc_parser.text_diff import diff_document_text_files, format_document_text_diff


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old", required=True, type=Path, help="旧版 parsed DocumentIR document.json")
    parser.add_argument("--new", required=True, type=Path, help="新版 parsed DocumentIR document.json")
    parser.add_argument("--json", action="store_true", help="输出完整 JSON，而不是人读摘要与 unified diff")
    parser.add_argument("--output", type=Path, help="另存当前显示格式；不得覆盖已有文件")
    parser.add_argument("--context", type=int, default=3, help="unified diff 每处差异的上下文行数，默认 3")
    parser.add_argument("--limit", type=int, default=50, help="最多展开多少个变化／增删块，默认 50；0 表示不展开")
    args = parser.parse_args()
    try:
        report = diff_document_text_files(args.old, args.new, context=args.context)
        text = (
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
            if args.json else format_document_text_diff(report, limit=args.limit)
        )
        if args.output:
            output = args.output.resolve()
            if output.exists():
                raise ValueError("document_text_diff_output_already_exists")
            if output in {Path(args.old).resolve(), Path(args.new).resolve()}:
                raise ValueError("document_text_diff_output_must_not_overwrite_input")
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(text, encoding="utf-8")
        print(text, end="")
    except (ValueError, OSError, UnicodeError, json.JSONDecodeError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
