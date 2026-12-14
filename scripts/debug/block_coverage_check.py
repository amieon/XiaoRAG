"""只读检查：parsed 块 / 预测行 / 树输入块 三者是否一致。

诊断脚本表头的 blocks= 来自树 stats.input_block_count，而模型实际被问的块数来自预测行。
两者不等时，说明有块在进树之前被丢掉，诊断脚本对它们完全没有统计
（model_heading_but_body 只在 block_id 出现在树里时才计数）。
本脚本只读，不修改任何产物。
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

TREE_SCHEMA = "chapter-tree.v1"


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_parsed(root: Path) -> dict[tuple[str, str], dict]:
    paths = [root] if root.is_file() else sorted(root.rglob("document.json"))
    if not paths:
        raise ValueError(f"未找到 document.json：{root}")
    blocks: dict[tuple[str, str], dict] = {}
    for path in paths:
        payload = read_json(path)
        document_id = payload.get("document_id")
        for page in payload.get("pages") or []:
            for block in page.get("blocks") or []:
                block_id = block.get("block_id")
                if not isinstance(document_id, str) or not isinstance(block_id, str):
                    continue
                metadata = block.get("metadata") or {}
                blocks[(document_id, block_id)] = {
                    "text": str(block.get("text") or ""),
                    "raw_label": metadata.get("raw_label"),
                    "block_type": block.get("block_type"),
                }
    return blocks


def load_trees(root: Path) -> dict[str, dict]:
    trees: dict[str, dict] = {}
    for path in sorted(root.rglob("*.json")):
        try:
            payload = read_json(path)
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(payload, dict) or payload.get("schema_version") != TREE_SCHEMA:
            continue
        document_id = payload.get("document_id")
        if not isinstance(document_id, str):
            continue
        block_ids = {
            block_id
            for node in payload.get("nodes") or []
            for block_id in (node.get("block_ids") or [])
        }
        trees[document_id] = {
            "path": str(path),
            "block_ids": block_ids,
            "input_block_count": int((payload.get("stats") or {}).get("input_block_count", 0)),
        }
    return trees


def load_predictions(path: Path) -> dict[tuple[str, str], dict]:
    rows: dict[tuple[str, str], dict] = {}
    with path.open("r", encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            key = (row.get("document_id"), row.get("block_id"))
            if key in rows:
                raise ValueError(f"{path}:{number}: 重复的预测 {key}")
            rows[key] = row
    return rows


def one_line(text: str, limit: int = 60) -> str:
    return " ".join(text.split())[:limit]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parsed", required=True, help="DocumentIR 目录或 document.json")
    parser.add_argument("--trees", required=True, help="章节树目录（chunks 目录）")
    parser.add_argument("--predictions", required=True, help="标题预测 JSONL")
    parser.add_argument("--top", type=int, default=10, help="每类缺失样例条数")
    args = parser.parse_args()

    parsed = load_parsed(Path(args.parsed))
    trees = load_trees(Path(args.trees))
    predictions = load_predictions(Path(args.predictions))

    parsed_by_document: dict[str, set[str]] = defaultdict(set)
    for document_id, block_id in parsed:
        parsed_by_document[document_id].add(block_id)
    rows_by_document: dict[str, set[str]] = defaultdict(set)
    for document_id, block_id in predictions:
        rows_by_document[document_id].add(block_id)

    print(f"parsed 块 {len(parsed)} / 预测行 {len(predictions)} / 树 {len(trees)} 篇")
    print("")
    header = f"{'document_id':<24}{'parsed':>8}{'rows':>8}{'tree_in':>9}{'in_tree':>9}{'missing':>9}"
    print(header)
    print("-" * len(header))
    total_missing = 0
    missing_keys: list[tuple[str, str]] = []
    for document_id in sorted(set(parsed_by_document) | set(trees)):
        parsed_ids = parsed_by_document.get(document_id, set())
        row_ids = rows_by_document.get(document_id, set())
        tree = trees.get(document_id)
        tree_ids = tree["block_ids"] if tree else set()
        tree_in = tree["input_block_count"] if tree else 0
        missing = sorted(parsed_ids - tree_ids)
        total_missing += len(missing)
        missing_keys.extend((document_id, block_id) for block_id in missing)
        print(
            f"{document_id:<24}{len(parsed_ids):>8}{len(row_ids):>8}"
            f"{tree_in:>9}{len(tree_ids):>9}{len(missing):>9}"
        )
    print("")
    print(f"parsed 有、树里没有的块：{total_missing}")

    if not missing_keys:
        return 0

    by_type = Counter(str(parsed[key].get("block_type")) for key in missing_keys)
    by_label = Counter(str(parsed[key].get("raw_label")) for key in missing_keys)
    print("")
    print("缺失块按 block_type：")
    for name, count in by_type.most_common():
        print(f"  {name:<28}{count:>7}")
    print("缺失块按 raw_label：")
    for name, count in by_label.most_common():
        print(f"  {name:<28}{count:>7}")

    model_heading_missing = [
        key for key in missing_keys
        if predictions.get(key, {}).get("label") == "heading"
    ]
    print("")
    print(f"缺失块里模型判 heading 的：{len(model_heading_missing)}")
    for key in model_heading_missing[:args.top]:
        block = parsed[key]
        print(f"  {key[0]} {key[1]} raw_label={block.get('raw_label')} :: {one_line(block['text'])}")

    print("")
    print(f"缺失块样例（前 {args.top} 条）：")
    for key in missing_keys[:args.top]:
        block = parsed[key]
        print(f"  {key[0]} {key[1]} type={block.get('block_type')} "
              f"raw_label={block.get('raw_label')} :: {one_line(block['text'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
