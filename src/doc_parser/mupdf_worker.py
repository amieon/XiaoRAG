"""在独立进程中提取 Office 渲染 PDF 的可见文本框。

父进程通过 JSON 请求调用本脚本；进度和结果写入独立的 JSON Lines 文件。
MuPDF 可能向 stdout 或 stderr 直接写诊断，因此原生库即使直接终止进程，
父进程仍能确定最后开始的页码，并保留其原生输出。
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

SRC = Path(__file__).resolve().parents[1]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from doc_parser.preparation import _office_visible_blocks


def _emit(stream, event: str, **payload: Any) -> None:
    stream.write(json.dumps({"event": event, **payload}, ensure_ascii=False) + "\n")
    stream.flush()


def main() -> int:
    if len(sys.argv) != 3:
        raise SystemExit("usage: mupdf_worker.py REQUEST.json EVENTS.jsonl")
    request = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    events_path = Path(sys.argv[2])
    pdf_path = Path(request["pdf_path"])
    page_numbers = [int(value) for value in request["page_numbers"]]
    scale = float(request["scale"])
    if any(page_no < 1 for page_no in page_numbers):
        raise ValueError("page_numbers are one-based and must be positive")

    with events_path.open("w", encoding="utf-8") as event_stream:
        for page_no in page_numbers:
            _emit(event_stream, "page_start", page_no=page_no)
            blocks = _office_visible_blocks(pdf_path, page_no - 1, scale)
            _emit(event_stream, "page_result", page_no=page_no, blocks=blocks)
        _emit(event_stream, "done", page_count=len(page_numbers))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
