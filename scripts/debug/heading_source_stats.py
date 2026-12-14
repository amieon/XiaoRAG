#!/usr/bin/env python3
"""统计章节树里每个标题的来源，用于定位“正文被当成标题”究竟出在哪一层。

只读：不改写任何产物，不加载模型，不联网。
`block_decisions` 同时包含正文块（`is_heading=false`、`source=body`），本脚本只统计标题块，
并校验标题决策数与 `stats.heading_block_count` 一致，不一致直接失败。

标题来源（`block_decisions[].source`）：
  docx_style 等           DOCX 原生样式／大纲（几何匹配到 OCR 区域才算）
  zero_shot_llm           零样本模型判为 heading
  transformer             微调编码器判为 heading
  upstream_layout_label   OCR 版面标签（title／paragraph_title／doc_title）抬成标题
  explicit_numbering      编号提升（≤80 字符、不含换行、不以句末标点结尾）

示例：
  python scripts/debug/heading_source_stats.py --input var/chunks
  python scripts/debug/heading_source_stats.py --input var/chunks --predictions var/headings.jsonl --top 10
  python scripts/debug/heading_source_stats.py --input var/chunks --predictions var/headings.jsonl --parsed var/parsed
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from chapter_tree.tree import HEADING_ROLES, TRUSTED_NATIVE_SOURCES


TREE_NAME = "chapter-tree.json"
TREE_SCHEMA = "chapter-tree.v1"
# 不看模型结论就会把块抬成标题的两条规则，是“模型说 body 仍成标题”的主要嫌疑。
RULE_SOURCES = ("upstream_layout_label", "explicit_numbering")
NEIGHBOR_CHARS = 120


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


def _is_native_passthrough(row: dict) -> bool:
    """NativeHeadingClassifier 的直通行不是模型预测，不能算进模型召回／误判统计。"""
    return row.get("mode") == "native" or row.get("decision_source") == "docx_native_trust"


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


def load_blocks(parsed: str | Path) -> dict[tuple[str, str], dict]:
    """读取 DocumentIR，按阅读顺序补上前后块原文与可信原生标题证据。

    原生证据只标正例（正文段落的 native_structures 为空），所以它只能当召回侧弱 gold，
    不能用来算准确率。
    """
    root = Path(parsed)
    paths = [root] if root.is_file() else sorted(root.rglob("document.json"))
    if not paths:
        raise ValueError(f"未找到 document.json：{root}")
    blocks: dict[tuple[str, str], dict] = {}
    for path in paths:
        payload = _read_json(path)
        document_id = payload.get("document_id")
        if not isinstance(document_id, str):
            raise ValueError(f"{path}: document.json 缺少 document_id")
        ordered = []
        for page in payload.get("pages") or []:
            page_no = page.get("page_no")
            for position, block in enumerate(page.get("blocks") or []):
                block_id = block.get("block_id")
                if not isinstance(block_id, str):
                    raise ValueError(f"{path}: 块缺少 block_id")
                metadata = block.get("metadata") or {}
                native = [
                    item for item in (metadata.get("native_structures") or [])
                    if isinstance(item, dict)
                    and item.get("source") in TRUSTED_NATIVE_SOURCES
                    and item.get("role") in HEADING_ROLES
                ]
                order = block.get("reading_order")
                ordered.append({
                    "block_id": block_id,
                    "page_no": page_no if isinstance(page_no, int) else 0,
                    "order": order if isinstance(order, int) else position,
                    "text": str(block.get("text") or ""),
                    "raw_label": metadata.get("raw_label"),
                    "block_type": block.get("block_type"),
                    "native_heading_count": len(native),
                })
        ordered.sort(key=lambda item: (item["page_no"], item["order"]))
        for index, item in enumerate(ordered):
            item["previous_text"] = ordered[index - 1]["text"][-NEIGHBOR_CHARS:] if index else ""
            item["next_text"] = (
                ordered[index + 1]["text"][:NEIGHBOR_CHARS] if index + 1 < len(ordered) else ""
            )
            blocks[(document_id, item["block_id"])] = item
    return blocks


def summarize(trees, predictions=None, blocks=None, top: int = 5) -> dict:
    source_counts: Counter[str] = Counter()
    overridden: Counter[str] = Counter()
    vetoed = 0
    documents = []
    samples: dict[str, list[dict]] = {}
    empty_sections = []
    total_blocks = total_headings = total_sections = total_empty = 0
    document_ids = {tree["document_id"] for _, tree in trees}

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
            block = (blocks or {}).get((document_id, block_id)) or {}
            samples.setdefault(source, []).append({
                "document_id": document_id,
                "block_id": block_id,
                "title": title_by_section.get(decision.get("section_id"), ""),
                "model_label": (
                    predictions.get((document_id, block_id), {}).get("label")
                    if predictions else None
                ),
                "raw_label": block.get("raw_label"),
                "block_type": block.get("block_type"),
                "text": block.get("text"),
                "previous_text": block.get("previous_text"),
                "next_text": block.get("next_text"),
                "native_heading_count": block.get("native_heading_count"),
            })

        for node in nodes:
            heading_block_id = node.get("heading_block_id")
            if heading_block_id and not (node.get("content_block_ids") or []):
                empty_sections.append({
                    "document_id": document_id,
                    "heading_block_id": heading_block_id,
                    "title": node.get("title", ""),
                    "source": source_by_block.get(heading_block_id, "unknown"),
                })

        stats = tree["stats"]
        if int(stats.get("heading_block_count", -1)) != len(source_by_block):
            raise ValueError(
                f"{path}: stats.heading_block_count={stats.get('heading_block_count')} "
                f"与标题决策数 {len(source_by_block)} 不一致"
            )
        blocks_count = int(stats.get("input_block_count", 0))
        headings = int(stats.get("heading_block_count", 0))
        sections = int(stats.get("section_count", 0))
        empty = int(stats.get("empty_section_count", 0))
        total_blocks += blocks_count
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
                if row_document != document_id or _is_native_passthrough(row):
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
            "input_block_count": blocks_count,
            "heading_block_count": headings,
            "section_count": sections,
            "empty_section_count": empty,
            "flat_document": bool(stats.get("flat_document", False)),
            "sources": dict(Counter(source_by_block.values())),
            "model_body_but_heading": document_overridden,
            "model_heading_but_body": document_vetoed,
        })

    prediction_modes: Counter[str] = Counter()
    if predictions:
        for (row_document, _), row in predictions.items():
            if row_document in document_ids:
                prediction_modes[row.get("mode") or "unknown"] += 1

    native = None
    if blocks:
        scoped = {key: item for key, item in blocks.items() if key[0] in document_ids}
        native_blocks = {key: item for key, item in scoped.items() if item["native_heading_count"]}
        model_rows = {
            key: row for key, row in (predictions or {}).items()
            if not _is_native_passthrough(row)
        }
        native = {
            "block_count": len(scoped),
            "native_heading_block_count": len(native_blocks),
            "native_passthrough": sum(
                1 for key in native_blocks
                if predictions and _is_native_passthrough(predictions.get(key, {}))
            ),
            "model_predicted": sum(1 for key in native_blocks if key in model_rows),
            "model_heading": sum(
                1 for key in native_blocks if model_rows.get(key, {}).get("label") == "heading"
            ),
            "model_body": sum(
                1 for key in native_blocks if model_rows.get(key, {}).get("label") == "body"
            ),
        }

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
        "prediction_modes": dict(prediction_modes),
        "empty_sections": empty_sections,
        "native": native,
        "samples": {name: rows[:top] for name, rows in samples.items()},
    }


def _ratio(part: int, whole: int) -> str:
    return f"{(100.0 * part / whole):.1f}%" if whole else "0.0%"


def _one_line(text, limit: int = 60) -> str:
    return str(text or "").replace("\n", " ")[:limit]


def _sample_order(name: str) -> tuple[int, str]:
    return (0 if name in RULE_SOURCES else 1, name)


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
        f"({_ratio(summary['empty_section_count'], summary['section_count'])})"
    )
    if summary["model_body_but_heading"] or summary["model_heading_but_body_total"]:
        lines.append("")
        lines.append("模型与章节树不一致（需要 --predictions 才有意义）：")
        for source, count in sorted(
            summary["model_body_but_heading"].items(), key=lambda item: (-item[1], item[0])
        ):
            lines.append(f"  模型判 body 仍成标题 · {source:<24} {count:>6}")
        lines.append(f"  模型判 body 仍成标题 · 合计 {summary['model_body_but_heading_total']}")
        lines.append(f"  模型判 heading 但树里不是标题 {summary['model_heading_but_body_total']}")
    if summary["prediction_modes"]:
        modes = " ".join(
            f"{name}={count}"
            for name, count in sorted(summary["prediction_modes"].items())
        )
        lines.append("")
        lines.append(f"预测文件行的来源（mode）：{modes}")
        lines.append("  mode=native 是 NativeHeadingClassifier 的直通行，不是模型预测，已从模型统计中排除")
    if summary["native"]:
        native = summary["native"]
        lines.append("")
        lines.append(
            f"可信原生标题证据（需要 --parsed）：{native['native_heading_block_count']} / "
            f"{native['block_count']} 块；其中原生直通 {native['native_passthrough']}、"
            f"模型预测 {native['model_predicted']}"
            f"（heading {native['model_heading']} / body {native['model_body']}）"
        )
        lines.append("  原生证据只标正例，只能看召回；零样本管线默认不问这些块，模型预测数为 0 属正常")
    lines.append("")
    lines.append("按文档：")
    for row in summary["documents"]:
        sources = " ".join(f"{name}={count}" for name, count in sorted(row["sources"].items()))
        lines.append(
            f"  {row['document_id']}: blocks={row['input_block_count']} "
            f"headings={row['heading_block_count']} sections={row['section_count']} "
            f"empty={row['empty_section_count']} "
            f"model_body_but_heading={row['model_body_but_heading']}"
            + (f" [{sources}]" if sources else "")
        )
    if summary["empty_sections"]:
        lines.append("")
        lines.append(f"空章节明细（标题后无正文，共 {len(summary['empty_sections'])} 个）：")
        for row in summary["empty_sections"]:
            lines.append(
                f"  {row['document_id']} {row['heading_block_id']} "
                f"[{row['source']}] :: {_one_line(row['title'])}"
            )
    for source in sorted(summary["samples"], key=_sample_order):
        rows = summary["samples"][source]
        if not rows:
            continue
        lines.append("")
        lines.append(f"样例 · {source}（前 {len(rows)} 条）：")
        for row in rows:
            model = f" model={row['model_label']}" if row["model_label"] else ""
            raw = f" raw_label={row['raw_label']}" if row["raw_label"] else ""
            lines.append(
                f"  {row['document_id']} {row['block_id']}{model}{raw} :: {_one_line(row['title'])}"
            )
            if row.get("previous_text") or row.get("next_text"):
                lines.append(f"      前一块: {_one_line(row.get('previous_text'))}")
                lines.append(f"      后一块: {_one_line(row.get('next_text'))}")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="切块根目录（递归找 chapter-tree.json）或单个树文件")
    parser.add_argument("--predictions", type=Path, help="标题预测 JSONL，用于统计“模型判 body 仍成标题”")
    parser.add_argument("--parsed", type=Path, help="DocumentIR 根目录（document.json），用于补前后块原文与原生证据")
    parser.add_argument("--top", type=int, default=5, help="每种来源打印的样例条数")
    parser.add_argument("--json", type=Path, help="把统计结果另存为 JSON")
    args = parser.parse_args()
    if args.top < 0:
        parser.error("--top 不能为负")
    try:
        trees = load_trees(args.input)
        predictions = load_predictions(args.predictions) if args.predictions else None
        blocks = load_blocks(args.parsed) if args.parsed else None
        summary = summarize(trees, predictions, blocks, top=args.top)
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
