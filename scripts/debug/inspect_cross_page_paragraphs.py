"""列出跨页段落边界的判定与信号，供人工抽检。

只读 DocumentIR，不修改任何文件，也不产生关系。

示例：
  python scripts/debug/inspect_cross_page_paragraphs.py --input var/parsed/results/document.json
  python scripts/debug/inspect_cross_page_paragraphs.py --input document.json --all --json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from doc_chunking.cross_page_paragraphs import evaluate_cross_page_paragraph_boundaries
from doc_chunking.model import normalize_document


def _load_ir(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict) or not isinstance(payload.get("pages"), list):
        raise ValueError("input_requires_document_ir_json")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="DocumentIR JSON 路径")
    parser.add_argument("--all", action="store_true", help="包含未提案（tier=none）的边界")
    parser.add_argument("--json", action="store_true", help="输出 JSON 而不是表格")
    args = parser.parse_args()

    ir = _load_ir(args.input.resolve())
    blocks = normalize_document(ir)
    entries = evaluate_cross_page_paragraph_boundaries(
        blocks, ir.get("relations", []) or [], ir=ir,
    )
    summary = {"high": 0, "medium": 0, "none": 0}
    for entry in entries:
        summary[entry["tier"]] += 1
    visible = entries if args.all else [item for item in entries if item["tier"] != "none"]

    if args.json:
        print(json.dumps({"summary": summary, "boundaries": visible}, ensure_ascii=False, indent=2))
        return 0

    print(f"跨页段落边界：共 {len(entries)} 个；"
          f"high={summary['high']} medium={summary['medium']} none={summary['none']}")
    if not visible:
        print("没有需要复核的候选。")
        return 0
    for index, entry in enumerate(visible, 1):
        print(f"\n[{index}] p{entry['source_page']}→p{entry['target_page']} "
              f"{entry['source_id']} → {entry['target_id']}  判定={entry['tier']}")
        print(f"    强信号: {', '.join(entry['strong_signals']) or '-'}")
        print(f"    中信号: {', '.join(entry['medium_signals']) or '-'}")
        if entry["blockers"]:
            print(f"    阻断:   {', '.join(entry['blockers'])}")
        print(f"    左尾: …{entry['left_tail']}")
        print(f"    右首: {entry['right_head']}…")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
