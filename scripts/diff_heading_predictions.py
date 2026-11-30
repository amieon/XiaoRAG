#!/usr/bin/env python3
"""结构化比较两份 headings.jsonl；默认忽略来源路径，只展开真实字段差异。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from chapter_tree.heading_diff import diff_heading_files, format_heading_diff


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old", required=True, type=Path, help="第一次运行的 headings.jsonl")
    parser.add_argument("--new", required=True, type=Path, help="第二次运行的 headings.jsonl")
    parser.add_argument("--json", action="store_true", help="在终端输出完整 JSON，而不是人读摘要")
    parser.add_argument("--output", type=Path, help="另存完整 JSON 报告；不得覆盖已有文件")
    parser.add_argument("--limit", type=int, default=30, help="文本最多展开多少个变化块，默认 30；0 表示不展开")
    parser.add_argument(
        "--include-source-paths", action="store_true",
        help="把 source_page_result 也纳入普通差异；默认仅统计并忽略其路径差异",
    )
    args = parser.parse_args()
    try:
        report = diff_heading_files(
            args.old, args.new,
            ignored_fields=() if args.include_source_paths else ("source_page_result",),
        )
        payload = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        if args.output:
            output = args.output.resolve()
            if output.exists():
                raise ValueError("heading_diff_output_already_exists")
            if output in {Path(args.old).resolve(), Path(args.new).resolve()}:
                raise ValueError("heading_diff_output_must_not_overwrite_input")
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(payload, encoding="utf-8")
        text = payload if args.json else format_heading_diff(report, limit=args.limit)
        print(text, end="")
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
