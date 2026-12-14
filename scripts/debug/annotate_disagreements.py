"""人工复核来源分歧的块，结论以 append-only JSONL 落盘。

只标来源之间判断不一致的块；已标过的默认跳过。
每条记录都带 reviewer / confirmed_at / note 和当时各来源的判断快照，
同一块重复标注会追加新记录，不覆盖历史。

用法：
    python scripts/debug/annotate_disagreements.py \
        --parsed var/parsed2 --predictions DeepSeek=var/probe-deepseek.jsonl \
        --predictions 7B=var/probe-7b-b1.jsonl \
        --annotations var/heading-annotations.jsonl --reviewer 你的名字

交互命令：h=标题  b=正文  u=不确定  s=本次跳过  n=先写备注  q=退出
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

ANNOTATION_SCHEMA = "heading-annotation.v1"
DECISIONS = {"h": "heading", "b": "body", "u": "uncertain"}
TITLE_RAW_LABELS = frozenset({
    "title", "doc_title", "document_title", "paragraph_title", "section_heading",
})
HEADING_KINDS = frozenset({"heading", "title", "doc_title", "document_title"})
FURNITURE_LABELS = frozenset({
    "header", "page_header", "header_image",
    "footer", "page_footer", "footer_image",
    "page_number", "number", "watermark",
})
OCR_SOURCE = "OCR"


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def block_label(block: dict) -> str:
    raw_label = block.get("raw_label")
    if isinstance(raw_label, str) and raw_label:
        return raw_label
    kind = block.get("block_type")
    return kind if isinstance(kind, str) and kind else "unknown"


def ocr_says_heading(block: dict) -> bool:
    if block_label(block) in TITLE_RAW_LABELS:
        return True
    kind = block.get("block_type")
    return isinstance(kind, str) and kind in HEADING_KINDS


def one_line(text: str, limit: int) -> str:
    return " ".join(str(text).split())[:limit]


def parse_source(value: str) -> tuple[str, Path]:
    if "=" in value:
        name, _, path = value.partition("=")
        name, path = name.strip(), path.strip()
        if not name or not path:
            raise ValueError(f"--predictions 需要 NAME=PATH 形式：{value!r}")
        return name, Path(path)
    path = Path(value)
    return path.stem, path


def load_blocks(root: Path) -> dict[tuple[str, str], dict]:
    if root.is_file():
        documents = [root]
    else:
        documents = sorted(root.rglob("document.json"))
    if not documents:
        raise ValueError(f"未找到 document.json：{root}")
    blocks: dict[tuple[str, str], dict] = {}
    for path in documents:
        payload = read_json(path)
        document_id = payload.get("document_id")
        if not isinstance(document_id, str):
            raise ValueError(f"{path}: 缺少 document_id")
        ordered = []
        for page in payload.get("pages") or []:
            page_no = page.get("page_no")
            for position, block in enumerate(page.get("blocks") or []):
                block_id = block.get("block_id")
                if not isinstance(block_id, str):
                    continue
                metadata = block.get("metadata") or {}
                ordered.append({
                    "block_id": block_id,
                    "page_no": page_no if isinstance(page_no, int) else 0,
                    "order": block.get("reading_order")
                    if isinstance(block.get("reading_order"), int) else position,
                    "text": str(block.get("text") or ""),
                    "raw_label": metadata.get("raw_label"),
                    "block_type": block.get("block_type"),
                })
        ordered.sort(key=lambda item: (item["page_no"], item["order"]))
        for index, item in enumerate(ordered):
            item["previous_text"] = ordered[index - 1]["text"] if index else ""
            item["next_text"] = ordered[index + 1]["text"] if index + 1 < len(ordered) else ""
            blocks[(document_id, item["block_id"])] = item
    return blocks


def load_sources(values: list[str]) -> dict[str, dict[tuple[str, str], str]]:
    sources: dict[str, dict[tuple[str, str], str]] = {}
    for value in values:
        name, path = parse_source(value)
        if name in sources:
            raise ValueError(f"来源名重复：{name}")
        rows: dict[tuple[str, str], str] = {}
        with path.open("r", encoding="utf-8-sig") as stream:
            for number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                key = (row.get("document_id"), row.get("block_id"))
                if not isinstance(key[0], str) or not isinstance(key[1], str):
                    raise ValueError(f"{path}:{number}: 预测行需要 document_id 和 block_id")
                if row.get("mode") == "native" or row.get("decision_source") == "docx_native_trust":
                    continue
                rows[key] = str(row.get("label"))
        sources[name] = rows
    return sources


def load_annotations(path: Path) -> dict[tuple[str, str], dict]:
    """append-only：同一块多条记录时，最后一条是当前结论。"""
    latest: dict[tuple[str, str], dict] = {}
    if not path.is_file():
        return latest
    with path.open("r", encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            key = (record.get("document_id"), record.get("block_id"))
            if not isinstance(key[0], str) or not isinstance(key[1], str):
                raise ValueError(f"{path}:{number}: 标注行需要 document_id 和 block_id")
            latest[key] = record
    return latest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parsed", required=True, type=Path)
    parser.add_argument("--predictions", required=True, action="append", metavar="NAME=PATH",
                        help="标题预测 JSONL，可重复")
    parser.add_argument("--annotations", required=True, type=Path,
                        help="人工标注 JSONL（append-only，不存在则新建）")
    parser.add_argument("--reviewer", required=True, help="标注人，写进每条记录")
    parser.add_argument("--exclude-furniture", action="store_true",
                        help="跳过页眉／页脚／页码／页眉图（它们建树前就被剥掉）")
    parser.add_argument("--limit", type=int, default=0, help="本次最多标多少块；0 表示不限")
    parser.add_argument("--max-chars", type=int, default=1200, help="块文本显示上限")
    parser.add_argument("--neighbor-chars", type=int, default=120, help="前后块显示上限")
    parser.add_argument("--revisit", action="store_true", help="重新标注已标过的块（追加新记录）")
    parser.add_argument("--dry-run", action="store_true", help="只统计待标数量，不交互")
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    blocks = load_blocks(args.parsed)
    sources = load_sources(args.predictions)
    names = list(sources)
    annotations = load_annotations(args.annotations)

    pending: list[tuple[str, str]] = []
    for key, block in blocks.items():
        if args.exclude_furniture and block_label(block) in FURNITURE_LABELS:
            continue
        if not any(key in source for source in sources.values()):
            continue
        votes = {OCR_SOURCE: "heading" if ocr_says_heading(block) else "body"}
        for name in names:
            label = sources[name].get(key)
            if label is not None:
                votes[name] = label
        if len(set(votes.values())) <= 1:
            continue
        if not args.revisit and key in annotations:
            continue
        pending.append(key)
    pending.sort(key=lambda key: (key[0], blocks[key]["page_no"], blocks[key]["order"]))

    print(f"块 {len(blocks)} / 来源 {len(names)} 个 / 已标注 {len(annotations)} / 待标 {len(pending)}")
    if args.dry_run or not pending:
        return 0

    args.annotations.parent.mkdir(parents=True, exist_ok=True)
    done = 0
    with args.annotations.open("a", encoding="utf-8") as stream:
        for index, key in enumerate(pending, 1):
            block = blocks[key]
            votes = {OCR_SOURCE: "heading" if ocr_says_heading(block) else "body"}
            for name in names:
                label = sources[name].get(key)
                if label is not None:
                    votes[name] = label
            print("")
            print("=" * 78)
            print(f"[{index}/{len(pending)}] {key[0]} {key[1]}  "
                  f"page={block['page_no']} raw_label={block.get('raw_label')} "
                  f"len={len(block['text'])}")
            print("来源：" + "  ".join(f"{name}={label}" for name, label in votes.items()))
            if key in annotations:
                previous = annotations[key]
                print(f"已有结论：{previous.get('decision')} "
                      f"（{previous.get('reviewer')} @ {previous.get('confirmed_at')}）"
                      f" 备注：{previous.get('note') or '（无）'}")
            print(f"前一块：{one_line(block['previous_text'], args.neighbor_chars)}")
            print(f"后一块：{one_line(block['next_text'], args.neighbor_chars)}")
            print("-" * 78)
            print(block["text"][:args.max_chars])
            if len(block["text"]) > args.max_chars:
                print(f"…（截断，共 {len(block['text'])} 字）")
            print("-" * 78)

            note = ""
            while True:
                try:
                    answer = input("h=标题 b=正文 u=不确定 s=跳过 n=加备注 q=退出 > ").strip().lower()
                except EOFError:
                    print("")
                    answer = "q"
                if answer == "q":
                    print(f"已标注 {done} 条，退出。")
                    stream.flush()
                    return 0
                if answer == "s":
                    break
                if answer == "n":
                    try:
                        note = input("备注 > ").strip()
                    except EOFError:
                        note = ""
                    continue
                if answer in DECISIONS:
                    record = {
                        "schema_version": ANNOTATION_SCHEMA,
                        "document_id": key[0],
                        "block_id": key[1],
                        "decision": DECISIONS[answer],
                        "reviewer": args.reviewer,
                        "confirmed_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                        "note": note,
                        "evidence": {
                            "raw_label": block.get("raw_label"),
                            "block_type": block.get("block_type"),
                            "sources": votes,
                        },
                        "text_length": len(block["text"]),
                        "text_sha256": hashlib.sha256(
                            block["text"].encode("utf-8"),
                        ).hexdigest(),
                    }
                    stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                    stream.flush()
                    done += 1
                    break
                print("无法识别的输入。")
            if args.limit and done >= args.limit:
                print(f"达到 --limit {args.limit}，停止。")
                break

    print("")
    print(f"本次新增 {done} 条标注，累计 {len(annotations) + done} 个块有结论。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
