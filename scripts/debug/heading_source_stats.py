#!/usr/bin/env python3
"""统计章节树里每个标题的来源，用于定位“正文被当成标题”究竟出在哪一层。

只读：不改写任何产物，不加载模型，不联网。
`block_decisions` 同时包含正文块（`is_heading=false`、`source=body`），本脚本只统计标题块，
并校验标题决策数与 `stats.heading_block_count` 一致，不一致直接失败。
标题来源（`block_decisions[].source`）：
  docx_style 等           DOCX 原生样式／大纲
  zero_shot_llm           零样本模型判为 heading
  transformer             微调编码器判为 heading
  upstream_layout_label   OCR 版面标签（title／paragraph_title／doc_title）抬成标题
  explicit_numbering      编号提升（≤80 字符、不含换行、不以句末标点结尾）

示例：
  python scripts/debug/heading_source_stats.py --input var/chunks
  python scripts/debug/heading_source_stats.py --input var/chunks --predictions var/headings.jsonl --top 10
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys


TREE_NAME = "chapter-tree.json"
TREE_SCHEMA = "chapter-tree.v1"
# 不看模型结论就会把块抬成标题的两条规则，是“模型说 body 仍成标题”的主要嫌疑。
RULE_SOURCES = ("upstream_layout_label", "explicit_numbering")


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _tree_paths(source: Path) -> list[Path]:
    if source.is_file():
        if source.name != TREE_NAME:
            raise ValueError(f"单文件输入必须名为 {TREE_NAME}：{source}")
        return [source]
    if not source.is_dir():
        raise ValueError(f"输入不存在：{source}")
    paths = sorted(source.rglob(TREE_NAME))
    if not paths:
        raise ValueError(f"未找到 {TREE_NAME}：{source}")
    return paths


def load_trees(source: str | Path) -> list[tuple[Path, dict]]:
    trees = []
    for path in _tree_paths(Path(source)):
        tree = _read_json(path)
        if not isinstance(tree, dict) or tree.get("schema_version") != TREE_SCHEMA:
            raise ValueError(f"{path}: 不是 {TREE_SCHEMA}")
        for key in ("document_id", "nodes", "block_decisions", "stats"):
            if key not in tree:
                raise ValueError(f"{path}: 缺少 {key}")
        if not isinstance(tree["block_decisions"], list) or not isinstance(tree["nodes"], list):
            raise ValueError(f"{path}: nodes 与 block_decisions 必须是数组")
        trees.append((path, tree))
    return trees


def load_predictions(path: str | Path) -> dict[tuple[str, str], dict]:
    """读取标题预测 JSONL；键为 (document_id, block_id)，重复或非法行直接失败。"""
    rows: dict[tuple[str, str], dict] = {}
    source = Path(path)
    with source.open("r", encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if (
                not isinstance(row, dict)
                or not isinstance(row.get("document_id"), str)
                or not isinstance(row.get("block_id"), str)
            ):
                raise ValueError(f"{source}:{number}: 预测行需要 document_id 和 block_id")
            if row.get("label") not in {"heading", "body"}:
                raise ValueError(f"{source}:{number}: label 只能是 heading 或 body")
            key = (row["document_id"], row["block_id"])
            if key in rows:
                raise ValueError(f"{source}:{number}: 重复的预测 {key}")
            rows[key] = row
    return rows


def summarize(trees, predictions=None, top: int = 5) -> dict:
    source_counts: Counter[str] = Counter()
    overridden: Counter[str] = Counter()
    vetoed = 0
    documents = []
    samples: dict[str, list[dict]] = {name: [] for name in RULE_SOURCES}
    total_blocks = total_headings = total_sections = total_empty = 0

    for path, tree in trees:
        document_id = tree["document_id"]
        nodes = tree["nodes"]
        title_by_section = {node.get("section_id"): node.get("title", "") for node in nodes}
        source_by_block = {}
        for decision in tree["block_decisions"]:
            block_id = decision.get("block_id")
            if not isinstance(block_id, str):
                raise ValueError(f"{path}: block_decisions 缺少 block_id")
            # block_decisions 同时记录正文块（is_heading=false, source=body），这里只统计标题。
            if decision.get("is_heading") is not True:
                continue
            source = decision.get("source") or "unknown"
            source_counts[source] += 1
            source_by_block[block_id] = source
            if source in samples:
                samples[source].append({
                    "document_id": document_id,
                    "block_id": block_id,
                    "title": title_by_section.get(decision.get("section_id"), ""),
                    "model_label": (
                        predictions.get((document_id, block_id), {}).get("label")
                        if predictions else None
                    ),
                })

        stats = tree["stats"]
        if int(stats.get("heading_block_count", -1)) != len(source_by_block):
            raise ValueError(
                f"{path}: stats.heading_block_count={stats.get('heading_block_count')} "
                f"与标题决策数 {len(source_by_block)} 不一致"
            )
        blocks = int(stats.get("input_block_count", 0))
        headings = int(stats.get("heading_block_count", 0))
        sections = int(stats.get("section_count", 0))
        empty = int(stats.get("empty_section_count", 0))
        total_blocks += blocks
        total_headings += headings
        total_sections += sections
        total_empty += empty

        document_overridden = 0
        document_vetoed = 0
        if predictions:
            document_blocks = {
                block_id for node in nodes for block_id in (node.get("block_ids") or [])
            }
            for (row_document, block_id), row in predictions.items():
                if row_document != document_id:
                    continue
                if row["label"] == "body" and block_id in source_by_block:
                    overridden[source_by_block[block_id]] += 1
                    document_overridden += 1
                elif (
                    row["label"] == "heading"
                    and block_id in document_blocks
                    and block_id not in source_by_block
                ):
                    vetoed += 1
                    document_vetoed += 1

        documents.append({
            "document_id": document_id,
            "path": str(path),
            "input_block_count": blocks,
            "heading_block_count": headings,
            "section_count": sections,
            "empty_section_count": empty,
            "flat_document": bool(stats.get("flat_document", False)),
            "sources": dict(Counter(source_by_block.values())),
            "model_body_but_heading": document_overridden,
            "model_heading_but_body": document_vetoed,
        })

    return {
        "document_count": len(trees),
        "input_block_count": total_blocks,
        "heading_block_count": total_headings,
        "section_count": total_sections,
        "empty_section_count": total_empty,
        "source_counts": dict(source_counts),
        "model_body_but_heading": dict(overridden),
        "model_body_but_heading_total": sum(overridden.values()),
        "model_heading_but_body_total": vetoed,
        "documents": documents,
        "samples": {name: rows[:top] for name, rows in samples.items()},
    }


def _ratio(part: int, whole: int) -> str:
    return f"{(100.0 * part / whole):.1f}%" if whole else "0.0%"


def render(summary: dict) -> str:
    lines = []
    lines.append(
        f"[heading-source] documents={summary['document_count']} "
        f"blocks={summary['input_block_count']} "
        f"headings={summary['heading_block_count']} "
        f"({_ratio(summary['heading_block_count'], summary['input_block_count'])})"
    )
    lines.append("")
    lines.append("标题来源分布（谁把这个块封成标题）：")
    headings = summary["heading_block_count"]
    for source, count in sorted(summary["source_counts"].items(), key=lambda item: (-item[1], item[0])):
        lines.append(f"  {source:<24} {count:>6}  {_ratio(count, headings)}")
    lines.append("")
    lines.append(
        f"空章节 {summary['empty_section_count']} / 章节 {summary['section_count']} "
        f"({_ratio(summary['empty_section_count'], summary['section_count'])})；"
        "空章节多通常意味着误判标题多"
    )
    if summary["model_body_but_heading"] or summary["model_heading_but_body_total"]:
        lines.append("")
        lines.append("模型与章节树不一致（需要 --predictions 才有意义）：")
        for source, count in sorted(
            summary["model_body_but_heading"].items(), key=lambda item: (-item[1], item[0])
        ):
            lines.append(f"  模型判 body 仍成标题 · {source:<24} {count:>6}")
        lines.append(
            f"  模型判 body 仍成标题 · 合计 {summary['model_body_but_heading_total']}"
        )
        lines.append(
            f"  模型判 heading 但树里不是标题 {summary['model_heading_but_body_total']}"
        )
    lines.append("")
    lines.append("按文档：")
    for row in summary["documents"]:
        sources = " ".join(
            f"{name}={count}" for name, count in sorted(row["sources"].items())
        )
        lines.append(
            f"  {row['document_id']}: blocks={row['input_block_count']} "
            f"headings={row['heading_block_count']} sections={row['section_count']} "
            f"empty={row['empty_section_count']} "
            f"model_body_but_heading={row['model_body_but_heading']}"
            + (f" [{sources}]" if sources else "")
        )
    for source in RULE_SOURCES:
        rows = summary["samples"].get(source) or []
        if not rows:
            continue
        lines.append("")
        lines.append(f"样例 · {source}（前 {len(rows)} 条）：")
        for row in rows:
            title = str(row["title"]).replace("\n", " ")[:60]
            model = f" model={row['model_label']}" if row["model_label"] else ""
            lines.append(f"  {row['document_id']} {row['block_id']}{model} :: {title}")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="切块根目录（递归找 chapter-tree.json）或单个树文件")
    parser.add_argument("--predictions", type=Path, help="标题预测 JSONL，用于统计“模型判 body 仍成标题”")
    parser.add_argument("--top", type=int, default=5, help="每条规则来源打印的样例条数")
    parser.add_argument("--json", type=Path, help="把统计结果另存为 JSON")
    args = parser.parse_args()
    if args.top < 0:
        parser.error("--top 不能为负")
    try:
        trees = load_trees(args.input)
        predictions = load_predictions(args.predictions) if args.predictions else None
        summary = summarize(trees, predictions, top=args.top)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"[heading-source] 失败：{exc}", file=sys.stderr)
        return 2
    print(render(summary))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
        )
        print(f"\n[heading-source] JSON 已写入 {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
