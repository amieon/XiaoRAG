"""只读抽查：把一份预测文件里判成 heading 的块按正文长度从长到短排列。

用来检查模型的判定逻辑是否只是“短 + 带编号”的启发式。输出长度分位数、长度桶、
heading 块的 raw_label 构成，以及最长的前 N 个块（含 block_id、来源文档与正文预览）。
不改任何产物，也不重跑模型。

用法：
    python scripts/debug/rank_heading_predictions_by_length.py \\
        --parsed var/parsed2 \\
        --predictions var/Qwen2.5-7B-Instruct-GGUF-headings-schema.jsonl \\
        --top 10
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

LENGTH_BUCKETS = ((0, 19), (20, 49), (50, 99), (100, 199), (200, 10**9))


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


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
            raise ValueError(f"{path} 缺少 document_id")
        document_name = path.parents[1].name
        for page in payload.get("pages") or []:
            for block in page.get("blocks") or []:
                block_id = block.get("block_id")
                if not isinstance(block_id, str):
                    continue
                metadata = block.get("metadata") or {}
                blocks[(document_id, block_id)] = {
                    "block_id": block_id,
                    "document_id": document_id,
                    "document_name": document_name,
                    "page_no": page.get("page_no"),
                    "text": str(block.get("text") or ""),
                    "raw_label": metadata.get("raw_label"),
                    "block_type": block.get("block_type"),
                }
    return blocks


def load_predictions(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row.get("document_id"), str) or not isinstance(row.get("block_id"), str):
                raise ValueError(f"{path}:{number}: 预测行需要 document_id 和 block_id")
            rows.append(row)
    return rows


def percentile(sorted_values: list[int], ratio: float) -> int:
    if not sorted_values:
        return 0
    return sorted_values[int(ratio * (len(sorted_values) - 1))]


def one_line(text: str, limit: int) -> str:
    flat = " ".join(text.split())
    if limit <= 0 or len(flat) <= limit:
        return flat
    return flat[:limit] + " …"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parsed", type=Path, default=Path("var/parsed2"))
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--label", default="heading", help="筛选的 label（默认 heading）")
    parser.add_argument("--top", type=int, default=10, help="展示最长的前 N 条")
    parser.add_argument("--min-chars", type=int, default=0, help="只统计长度不小于该值的块")
    parser.add_argument("--preview", type=int, default=400,
                        help="每条正文预览字符数；0 表示输出全文")
    args = parser.parse_args()

    blocks = load_blocks(args.parsed)
    predictions = load_predictions(args.predictions)

    rows: list[dict] = []
    missing = 0
    for prediction in predictions:
        if prediction.get("label") != args.label:
            continue
        key = (prediction["document_id"], prediction["block_id"])
        block = blocks.get(key)
        if block is None:
            missing += 1
            continue
        text = block["text"].strip()
        if len(text) < args.min_chars:
            continue
        rows.append({
            **block,
            "text": text,
            "length": len(text),
            "prediction_raw_label": prediction.get("raw_label"),
        })

    print(f"预测总行数 {len(predictions)}，label={args.label} {len(rows) + missing} 块"
          f"（在 parsed 中找不到 {missing} 块）")
    if not rows:
        return 0

    lengths = sorted(row["length"] for row in rows)
    print(f"长度：min {lengths[0]} / p50 {percentile(lengths, 0.5)} / p90 {percentile(lengths, 0.9)}"
          f" / p95 {percentile(lengths, 0.95)} / p99 {percentile(lengths, 0.99)} / max {lengths[-1]}")
    buckets = []
    for low, high in LENGTH_BUCKETS:
        count = sum(1 for value in lengths if low <= value <= high)
        label = f"{low}+" if high >= 10**9 else f"{low}-{high}"
        buckets.append(f"{label}: {count}")
    print("长度桶：" + " | ".join(buckets))

    long_rows = [row for row in rows if row["length"] >= 100]
    print(f"raw_label（全部 {len(rows)} 块）："
          f"{dict(Counter(row['raw_label'] for row in rows).most_common())}")
    if long_rows:
        print(f"raw_label（>=100 字符的 {len(long_rows)} 块）："
              f"{dict(Counter(row['raw_label'] for row in long_rows).most_common())}")
    print(f"文档分布（>=100 字符）："
          f"{dict(Counter(row['document_name'] for row in long_rows).most_common(10))}")

    rows.sort(key=lambda row: (-row["length"], row["document_id"], row["block_id"]))
    print("")
    for rank, row in enumerate(rows[:args.top], 1):
        print(f"#{rank} len={row['length']} raw_label={row['raw_label']} block_type={row['block_type']} "
              f"page={row['page_no']} doc={row['document_name']} block_id={row['block_id']}")
        print(one_line(row["text"], args.preview))
        print("-" * 80)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
