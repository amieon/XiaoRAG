#!/usr/bin/env python3
"""只读输出各文档最近两个已发布 revision 的差异；默认文本，--json 输出完整结构。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from versioning.diff import diff_recent_versions, format_diff_report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", required=True, type=Path, help="knowledge-version-store 版本库")
    parser.add_argument(
        "--document", help="可选：document_key 或原始路径；省略则输出所有已有至少两个版本的文档",
    )
    parser.add_argument("--json", action="store_true", help="输出完整 JSON，而不是人读摘要")
    parser.add_argument("--output", type=Path, help="另存完整 JSON 报告；不修改版本库")
    args = parser.parse_args()
    try:
        reports = diff_recent_versions(args.store, args.document)
        payload = json.dumps(reports, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        if args.output:
            output = args.output.resolve()
            store = args.store.resolve()
            if output == store or store in output.parents:
                raise ValueError("version_diff_output_must_be_outside_readonly_store")
            if output.exists():
                raise ValueError("version_diff_output_already_exists")
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(payload, encoding="utf-8")
        print(payload if args.json else "\n\n".join(format_diff_report(report) for report in reports), end="" if args.json else "\n")
    except (ValueError, RuntimeError, OSError, json.JSONDecodeError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
