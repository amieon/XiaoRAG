#!/usr/bin/env python3
"""从已解析文档的 DocumentIR 推导「印刷页码 - 物理页」偏移，输出 JSON 供建索引使用。

题面里的 page N 是印刷页码，索引 page_numbers 是物理页；偏移来自页脚页码块
（raw_label=number），只用众数且至少 MIN_OFFSET_VOTES 票，推不出就不写，
不在建索引时猜。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from doc_parser.page_numbering import derive_page_number_offset  # noqa: E402

SCHEMA_VERSION = "page-number-offsets.v1"


def _document_json(path: Path) -> Path:
    candidate = path / "results" / "document.json"
    if candidate.is_file():
        return candidate
    candidate = path / "document.json"
    if candidate.is_file():
        return candidate
    raise ValueError(f"document_json_not_found:{path}")


def collect_offsets(parsed_dirs: list[Path]) -> tuple[dict[str, int], dict[str, str]]:
    offsets: dict[str, int] = {}
    skipped: dict[str, str] = {}
    for directory in parsed_dirs:
        document = json.loads(_document_json(directory).read_text(encoding="utf-8"))
        document_id = str(document.get("document_id") or "")
        if not document_id:
            raise ValueError(f"document_id_missing:{directory}")
        offset = derive_page_number_offset(document.get("pages") or [])
        if offset is None:
            skipped[document_id] = "offset_not_derivable"
        else:
            offsets[document_id] = offset
    return offsets, skipped


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parsed-dir", type=Path,
                        help="解析批次根目录下的 documents 目录（每个子目录含 results/document.json）")
    parser.add_argument("--document", type=Path, action="append", default=[],
                        help="单个已解析文档目录，可重复")
    parser.add_argument("--output", type=Path, help="输出 JSON；省略则打印到 stdout")
    args = parser.parse_args()
    directories = list(args.document)
    if args.parsed_dir is not None:
        if not args.parsed_dir.is_dir():
            parser.error(f"parsed_dir_not_found:{args.parsed_dir}")
        directories.extend(sorted(p for p in args.parsed_dir.iterdir() if p.is_dir()))
    if not directories:
        parser.error("no_parsed_documents_given")
    offsets, skipped = collect_offsets(directories)
    payload = {"schema_version": SCHEMA_VERSION, "offsets": offsets}
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    if args.output is not None:
        args.output.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    if skipped:
        print(f"[skipped] {json.dumps(skipped, ensure_ascii=False)}", file=sys.stderr)


if __name__ == "__main__":
    main()