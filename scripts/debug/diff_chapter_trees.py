#!/usr/bin/env python3
"""归一化两版 document_id 后比较 chapter-tree.json，避免原件哈希换血放大 raw diff。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from chapter_tree.tree_diff import diff_chapter_tree_files, format_chapter_tree_diff


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old", required=True, type=Path, help="旧版 chapter-tree.json")
    parser.add_argument("--new", required=True, type=Path, help="新版 chapter-tree.json")
    parser.add_argument("--json", action="store_true", help="在终端输出完整 JSON，而不是人读摘要")
    parser.add_argument("--output", type=Path, help="另存完整 JSON 报告；不得覆盖已有文件")
    parser.add_argument("--limit", type=int, default=40, help="文本最多展开多少处差异，默认 40；0 表示不展开")
    args = parser.parse_args()
    try:
        report = diff_chapter_tree_files(args.old, args.new)
        payload = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        if args.output:
            output = args.output.resolve()
            if output.exists():
                raise ValueError("chapter_tree_diff_output_already_exists")
            if output in {Path(args.old).resolve(), Path(args.new).resolve()}:
                raise ValueError("chapter_tree_diff_output_must_not_overwrite_input")
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(payload, encoding="utf-8")
        text = payload if args.json else format_chapter_tree_diff(report, limit=args.limit)
        print(text, end="")
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
