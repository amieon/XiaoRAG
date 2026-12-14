"""只读对比：OCR 的 raw_label 标题类 vs 多份模型预测。

以每份预测为参照，报告 raw_label 的精确率／召回率、来源两两分歧矩阵和分歧样例。
不改任何产物，不重跑模型。

判定口径与 chapter_tree/tree.py:139 保持一致：
    标题类 raw_label = {title, doc_title, document_title, paragraph_title, section_heading}
    或 block_type / kind 本身就是 heading
raw_label 缺失时退回 block_type（与 doc_chunking/model.py:_native_kind 一致）。

比较范围：
  * 原生直通块（mode=native / decision_source=docx_native_trust）从不问模型，
    OCR 侧若把它们算进去，模型侧永远无法重合，recall 会被砸穿，因此两边一律排除。
  * --exclude-furniture 额外排除页眉／页脚／页码／页眉图。它们在建树前就被
    doc_chunking/preprocess.py 剥掉，模型对它们的判断不会进入章节树。
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

TITLE_RAW_LABELS = frozenset({
    "title", "doc_title", "document_title", "paragraph_title", "section_heading",
})
HEADING_KINDS = frozenset({"heading", "title", "doc_title", "document_title"})
# 与 doc_chunking/preprocess.py:FURNITURE 对齐，并补上 KINDS 映射后的别名。
FURNITURE_LABELS = frozenset({
    "header", "page_header", "header_image",
    "footer", "page_footer", "footer_image",
    "page_number", "number", "watermark",
})
PAGE_ID_RE = re.compile(r"^(.*)_p\d+$")
OCR_SOURCE = "OCR"


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def one_line(text: str, limit: int = 70) -> str:
    return " ".join(str(text).split())[:limit]


def block_label(block: dict) -> str:
    raw_label = block.get("raw_label")
    if isinstance(raw_label, str) and raw_label:
        return raw_label
    kind = block.get("block_type")
    return kind if isinstance(kind, str) and kind else "unknown"


def _blocks_from_document(payload: dict) -> tuple[str, list[dict]]:
    document_id = payload.get("document_id")
    if not isinstance(document_id, str):
        raise ValueError("document.json 缺少 document_id")
    blocks = []
    for page in payload.get("pages") or []:
        page_no = page.get("page_no")
        for position, block in enumerate(page.get("blocks") or []):
            block_id = block.get("block_id")
            if not isinstance(block_id, str):
                continue
            metadata = block.get("metadata") or {}
            blocks.append({
                "block_id": block_id,
                "page_no": page_no if isinstance(page_no, int) else 0,
                "order": block.get("reading_order")
                if isinstance(block.get("reading_order"), int) else position,
                "text": str(block.get("text") or ""),
                "raw_label": metadata.get("raw_label"),
                "block_type": block.get("block_type"),
            })
    return document_id, blocks


def _blocks_from_page_result(payload: dict) -> tuple[str, list[dict]]:
    page = payload.get("page") or {}
    page_id = str(page.get("page_id") or "")
    match = PAGE_ID_RE.match(page_id)
    document_id = match.group(1) if match else page_id
    blocks = []
    for position, block in enumerate(page.get("blocks") or []):
        block_id = block.get("block_id")
        if not isinstance(block_id, str):
            continue
        metadata = block.get("metadata") or {}
        blocks.append({
            "block_id": block_id,
            "page_no": page.get("page_no") if isinstance(page.get("page_no"), int) else 0,
            "order": block.get("reading_order")
            if isinstance(block.get("reading_order"), int) else position,
            "text": str(block.get("text") or ""),
            "raw_label": metadata.get("raw_label"),
            "block_type": block.get("block_type"),
        })
    return document_id, blocks


def load_blocks(root: Path) -> dict[tuple[str, str], dict]:
    if root.is_file():
        documents = [root]
    else:
        documents = sorted(root.rglob("document.json"))
    page_results: list[Path] = []
    if not documents:
        page_results = sorted(root.rglob("page_result.json")) if root.is_dir() else []
        if not page_results:
            raise ValueError(f"未找到 document.json 或 page_result.json：{root}")

    blocks: dict[tuple[str, str], dict] = {}
    for path in documents:
        document_id, rows = _blocks_from_document(read_json(path))
        for row in rows:
            row["source"] = str(path)
            blocks[(document_id, row["block_id"])] = row
    for path in page_results:
        document_id, rows = _blocks_from_page_result(read_json(path))
        for row in rows:
            row["source"] = str(path)
            blocks.setdefault((document_id, row["block_id"]), row)
    return blocks


def load_predictions(path: Path) -> dict[tuple[str, str], dict]:
    rows: dict[tuple[str, str], dict] = {}
    with path.open("r", encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            key = (row.get("document_id"), row.get("block_id"))
            if not isinstance(key[0], str) or not isinstance(key[1], str):
                raise ValueError(f"{path}:{number}: 预测行需要 document_id 和 block_id")
            if key in rows:
                raise ValueError(f"{path}:{number}: 重复的预测 {key}")
            rows[key] = row
    return rows


def is_native_passthrough(row: dict) -> bool:
    return row.get("mode") == "native" or row.get("decision_source") == "docx_native_trust"


def ocr_says_heading(block: dict) -> bool:
    label = block_label(block)
    if label in TITLE_RAW_LABELS:
        return True
    kind = block.get("block_type")
    return isinstance(kind, str) and kind in HEADING_KINDS


def parse_source(value: str) -> tuple[str, Path]:
    """接受 NAME=PATH 或纯 PATH；纯 PATH 用文件名（去扩展名）当来源名。"""
    if "=" in value:
        name, _, path = value.partition("=")
        name, path = name.strip(), path.strip()
        if not name or not path:
            raise ValueError(f"--predictions 需要 NAME=PATH 形式：{value!r}")
        return name, Path(path)
    path = Path(value)
    return path.stem, path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parsed", required=True, type=Path,
                        help="DocumentIR 目录（内含 document.json）或单个文件")
    parser.add_argument("--predictions", required=True, action="append", metavar="NAME=PATH",
                        help="标题预测 JSONL，可重复；也接受纯 PATH（用文件名当来源名）")
    parser.add_argument("--top", type=int, default=10, help="每类分歧样例条数")
    parser.add_argument("--exclude-furniture", action="store_true",
                        help="排除页眉／页脚／页码／页眉图（它们建树前就被剥掉）")
    parser.add_argument("--per-document", action="store_true", help="按文档展开每个来源的明细")
    parser.add_argument("--samples", help="分歧样例针对哪个来源；默认第一个预测来源")
    args = parser.parse_args()

    blocks = load_blocks(args.parsed)

    sources: dict[str, dict[tuple[str, str], str]] = {}
    native_keys: set[tuple[str, str]] = set()
    for value in args.predictions:
        name, path = parse_source(value)
        if name in sources:
            raise ValueError(f"来源名重复：{name}")
        rows = load_predictions(path)
        sources[name] = {}
        for key, row in rows.items():
            if is_native_passthrough(row):
                native_keys.add(key)
                continue
            sources[name][key] = str(row.get("label"))

    names = list(sources)
    if not names:
        raise ValueError("至少需要一份预测")

    # 参与比较的块：有预测行、非原生直通、且未被 --exclude-furniture 排除。
    compared_keys: list[tuple[str, str]] = []
    skipped_native = skipped_missing = skipped_furniture = 0
    for key, block in blocks.items():
        row_present = any(key in source for source in sources.values())
        if not row_present:
            # 只有原生直通行（不问模型）的块单独计数，别混进"无预测行"。
            if key in native_keys:
                skipped_native += 1
            else:
                skipped_missing += 1
            continue
        if args.exclude_furniture and block_label(block) in FURNITURE_LABELS:
            skipped_furniture += 1
            continue
        compared_keys.append(key)
    compared_set = set(compared_keys)

    label_matrix: dict[str, Counter] = {name: Counter() for name in names}
    ocr_heading = {key for key in compared_keys if ocr_says_heading(blocks[key])}
    model_heading = {
        name: {key for key in compared_keys if sources[name].get(key) == "heading"}
        for name in names
    }
    # 某个来源可能只覆盖部分文档；它的指标只能在自己覆盖的块上算，
    # 否则 OCR 侧的 A 会把该来源根本没预测过的块算进去，recall/prec 全是假的。
    covered = {
        name: {key for key in compared_keys if key in sources[name]}
        for name in names
    }

    for key in compared_keys:
        label = block_label(blocks[key])
        for name in names:
            label_matrix[name][(label, sources[name].get(key, "missing"))] += 1

    print(f"parsed 块 {len(blocks)} / 参与比较 {len(compared_keys)} / 文档 "
          f"{len({key[0] for key in compared_keys})}")
    print(f"来源 {len(names)} 个：" + "、".join(names))
    print("")

    if args.per_document:
        documents = sorted({key[0] for key in compared_keys})
        for name in names:
            print(f"—— {name} ——")
            header = (f"{'document_id':<24}{'blocks':>7}{'A':>6}{'B':>6}"
                      f"{'A∩B':>6}{'A-B':>6}{'B-A':>6}{'recall':>7}{'prec':>7}")
            print(header)
            print("-" * len(header))
            for document_id in documents:
                keys = [key for key in covered[name] if key[0] == document_id]
                a_ids = ocr_heading & set(keys)
                b_ids = model_heading[name] & set(keys)
                both, only_a, only_b = a_ids & b_ids, a_ids - b_ids, b_ids - a_ids
                # A 作参照：|A∩B|/|A| 是该来源的召回，|A∩B|/|B| 是该来源的精确率。
                recall = len(both) / len(a_ids) if a_ids else float("nan")
                precision = len(both) / len(b_ids) if b_ids else float("nan")
                print(f"{document_id:<24}{len(keys):>7}{len(a_ids):>6}{len(b_ids):>6}"
                      f"{len(both):>6}{len(only_a):>6}{len(only_b):>6}"
                      f"{recall:>7.2f}{precision:>7.2f}")
            print("")

    print("OCR（A）vs 各来源（B），合计：")
    header = (f"{'source':<20}{'blocks':>7}{'A':>6}{'B':>6}"
              f"{'A∩B':>6}{'A-B':>6}{'B-A':>6}{'recall':>7}{'prec':>7}")
    print(header)
    print("-" * len(header))
    for name in names:
        a_ids, b_ids = ocr_heading & covered[name], model_heading[name]
        both, only_a, only_b = a_ids & b_ids, a_ids - b_ids, b_ids - a_ids
        recall = len(both) / len(a_ids) if a_ids else float("nan")
        precision = len(both) / len(b_ids) if b_ids else float("nan")
        print(f"{name:<20}{len(covered[name]):>7}{len(a_ids):>6}{len(b_ids):>6}"
              f"{len(both):>6}{len(only_a):>6}{len(only_b):>6}"
              f"{recall:>7.2f}{precision:>7.2f}")
    print("")
    for name in names:
        missing = len(compared_keys) - len(covered[name])
        if missing:
            print(f"注意：{name} 只覆盖 {len(covered[name])}/{len(compared_keys)} 块"
                  f"（缺 {missing}），它的 A/B/recall/prec 只在这 {len(covered[name])} 块上算，"
                  f"不能和全覆盖的来源直接比。")
    print("A = raw_label 判标题类；B = 该来源判 heading")
    print("recall = |A∩B| / |A|：OCR 说的标题里该来源也认的比例（漏判 = 1 - recall）")
    print("prec   = |A∩B| / |B|：该来源认的标题里 OCR 也标了的比例（过判 = 1 - prec）")
    print(f"已排除：原生直通 {skipped_native}（不问模型）、无预测行 {skipped_missing}"
          + (f"、装饰块 {skipped_furniture}" if args.exclude_furniture else ""))

    print("")
    print("来源两两分歧块数（同一块两方标签不同；只在双方都有预测的块上算）：")
    all_names = [OCR_SOURCE] + names
    label_of: dict[str, dict[tuple[str, str], str]] = {OCR_SOURCE: {
        key: ("heading" if key in ocr_heading else "body") for key in compared_keys
    }}
    scope: dict[str, set[tuple[str, str]]] = {OCR_SOURCE: set(compared_keys)}
    for name in names:
        label_of[name] = {key: sources[name].get(key, "missing") for key in compared_keys}
        scope[name] = covered[name]
    width = max(len(item) for item in all_names) + 2
    print(" " * width + "".join(f"{item:>{width}}" for item in all_names))
    for left in all_names:
        row = f"{left:<{width}}"
        for right in all_names:
            if left == right:
                row += f"{'-':>{width}}"
                continue
            shared = scope[left] & scope[right]
            count = sum(
                1 for key in shared if label_of[left][key] != label_of[right][key]
            )
            row += f"{count:>{width}}"
        print(row)

    for name in names:
        print("")
        print(f"raw_label × {name} 标签：")
        for (label, model), count in sorted(
            label_matrix[name].items(), key=lambda item: (-item[1], item[0]),
        ):
            print(f"  {label:<24}{model:<10}{count:>7}")

    focus = args.samples or names[0]
    if focus not in sources:
        raise ValueError(f"--samples 指定的来源不存在：{focus}（可选：{names}）")
    a_ids, b_ids = ocr_heading & covered[focus], model_heading[focus]
    only_a = sorted(a_ids - b_ids)
    only_b = sorted(b_ids - a_ids)

    print("")
    print(f"只有 OCR 说标题（{focus} 说正文），前 {args.top} 条：")
    for key in only_a[:args.top]:
        block = blocks[key]
        print(f"  {key[0]} {key[1]} raw_label={block.get('raw_label')} "
              f"len={len(block['text'])} :: {one_line(block['text'])}")
    if not only_a:
        print("  （无）")

    print("")
    print(f"只有 {focus} 说标题（OCR 说正文），前 {args.top} 条：")
    for key in only_b[:args.top]:
        block = blocks[key]
        print(f"  {key[0]} {key[1]} raw_label={block.get('raw_label')} "
              f"len={len(block['text'])} :: {one_line(block['text'])}")
    if not only_b:
        print("  （无）")

    print("")
    print("各来源对上述 B-A 块的判断（便于人工复核）：")
    for key in only_b[:args.top]:
        block = blocks[key]
        votes = " ".join(
            f"{name}={sources[name].get(key, 'missing')}" for name in names
        )
        print(f"  {key[1]} len={len(block['text'])} {votes} :: {one_line(block['text'])}")
    if not only_b:
        print("  （无）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
