"""给纯图/表数据块补同页相邻的图题／表题／最近标题上下文。

OCR 把图表数值识别成独立块时，块正文往往只有表头与数字（例如
`Category | Better off | 72% ... Less well off | 5%`），没有图题里的
``Latinos``、``children`` 等检索词。这里按几何位置在同一页内找紧贴在图表
上方的最近一个块，只接受三类可信来源：

- 显式题注块（``caption`` / ``figure_title`` / ``table_title`` 等）；
- 标题块（``heading`` / ``paragraph_title`` 等）；
- 看起来像图表标题的单行文字（以 ``%``、``图``、``表``、``Figure`` 等开头）。

找不到合格候选就跳过，不按阅读顺序猜。补上的文字进入 ``context_prefix``，
因此检索文本、向量与提示视图都会带上它；原始 ``body_text`` 与来源块不变。
"""
from __future__ import annotations

import re
from typing import Any, Iterable

VISUAL_DATA_KINDS = frozenset({"chart", "table", "figure", "image"})
VISUAL_CAPTION_KINDS = frozenset({
    "caption", "figure_title", "table_title", "figure_caption", "table_caption",
    "image_title", "image_caption", "chart_title", "chart_caption",
})
VISUAL_HEADING_KINDS = frozenset({
    "heading", "title", "paragraph_title", "section_title", "doc_title",
    "chapter_title",
})
MAX_GAP_PX = 160.0
MIN_HORIZONTAL_OVERLAP_RATIO = 0.5


def _clean(text: Any) -> str:
    return " ".join(text.split()) if isinstance(text, str) else ""


def _bbox(value: Any) -> tuple[float, float, float, float] | None:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    if any(isinstance(item, bool) or not isinstance(item, (int, float)) for item in value):
        return None
    x0, y0, x1, y1 = (float(item) for item in value)
    if x1 <= x0 or y1 <= y0:
        return None
    return x0, y0, x1, y1


def _title_like(text: str) -> bool:
    """像图表标题的单行短文字；句末标点结尾或过长段落一律拒绝。"""
    if not 4 <= len(text) <= 200:
        return False
    if text[-1] in "。.；;!！":
        return False
    if re.match(r"^(?:%|图\s*\d|表\s*\d|figure\b|fig\.|table\b|chart\b|exhibit\b|graph\b)", text, re.I):
        return True
    return text.endswith("?") and len(text) <= 120


def _block_label(entry: dict[str, Any]) -> set[str]:
    metadata = entry.get("metadata") if isinstance(entry.get("metadata"), dict) else {}
    labels = {entry.get("kind"), entry.get("native_kind"), metadata.get("raw_label")}
    return {item for item in labels if isinstance(item, str) and item}


def _iter_blocks(children: list[dict[str, Any]]) -> Iterable[dict[str, Any]]:
    for chunk_index, child in enumerate(children):
        metadata = child.get("metadata") if isinstance(child.get("metadata"), dict) else {}
        parts = {
            part.get("logical_block_id"): part
            for part in metadata.get("body_parts") or []
            if isinstance(part, dict)
        }
        for entry in metadata.get("block_metadata") or []:
            if not isinstance(entry, dict):
                continue
            block_id = entry.get("block_id")
            part = parts.get(block_id) if isinstance(block_id, str) else None
            if not isinstance(part, dict):
                continue
            text = _clean(part.get("text"))
            refs = part.get("source_refs") if isinstance(part.get("source_refs"), list) else []
            page = bbox = None
            for ref in refs:
                if not isinstance(ref, dict):
                    continue
                if page is None and isinstance(ref.get("page_number"), int) and not isinstance(ref.get("page_number"), bool):
                    page = ref["page_number"]
                if bbox is None:
                    bbox = _bbox(ref.get("bbox"))
                if page is not None and bbox is not None:
                    break
            yield {
                "chunk_index": chunk_index,
                "chunk_id": child.get("chunk_id"),
                "block_id": block_id,
                "labels": _block_label(entry),
                "text": text,
                "page": page,
                "bbox": bbox,
            }


def _visual_rect(child: dict[str, Any]) -> tuple[int, tuple[float, float, float, float]] | None:
    """纯图/表块的页号与轴对齐外接矩形；跨页或缺少 bbox 时返回 None。"""
    metadata = child.get("metadata") if isinstance(child.get("metadata"), dict) else {}
    parts = [part for part in metadata.get("body_parts") or [] if isinstance(part, dict)]
    pages: set[int] = set()
    boxes: list[tuple[float, float, float, float]] = []
    for part in parts:
        for ref in part.get("source_refs") or []:
            if not isinstance(ref, dict):
                continue
            page = ref.get("page_number")
            box = _bbox(ref.get("bbox"))
            if isinstance(page, int) and not isinstance(page, bool):
                pages.add(page)
            if box is not None:
                boxes.append(box)
    if not boxes:
        for ref in child.get("source_refs") or []:
            if not isinstance(ref, dict):
                continue
            page = ref.get("page_number")
            box = _bbox(ref.get("bbox"))
            if isinstance(page, int) and not isinstance(page, bool):
                pages.add(page)
            if box is not None:
                boxes.append(box)
    if len(pages) != 1 or not boxes:
        return None
    return next(iter(pages)), (
        min(box[0] for box in boxes), min(box[1] for box in boxes),
        max(box[2] for box in boxes), max(box[3] for box in boxes),
    )


def _classify(block: dict[str, Any]) -> str | None:
    labels = block["labels"]
    if labels & VISUAL_DATA_KINDS:
        return None
    if labels & VISUAL_CAPTION_KINDS or "caption" in labels:
        return "adjacent_caption"
    if labels & VISUAL_HEADING_KINDS:
        return "adjacent_heading"
    if _title_like(block["text"]):
        return "adjacent_title_line"
    return None


def attach_visual_context(children: list[dict[str, Any]]) -> int:
    """就地给纯图/表 child 补视觉上下文；返回补上上下文的 child 数量。"""
    if not isinstance(children, list):
        raise ValueError("visual_context_requires_children_list")
    blocks = list(_iter_blocks(children))
    attached = 0
    for chunk_index, child in enumerate(children):
        if not isinstance(child, dict):
            continue
        kinds = child.get("content_kinds") or []
        if not kinds or not set(kinds) <= VISUAL_DATA_KINDS:
            continue
        body = child.get("body_text")
        if not isinstance(body, str) or not body.strip():
            continue
        rect = _visual_rect(child)
        if rect is None:
            continue
        page, (vx0, vy0, vx1, vy1) = rect
        best: tuple[float, int, dict[str, Any]] | None = None
        for order, block in enumerate(blocks):
            if block["chunk_index"] == chunk_index or block["page"] != page:
                continue
            box = block["bbox"]
            if box is None or not block["text"]:
                continue
            bx0, by0, bx1, by1 = box
            if by1 > vy0 + 2.0:
                continue
            overlap = max(0.0, min(bx1, vx1) - max(bx0, vx0))
            if overlap < MIN_HORIZONTAL_OVERLAP_RATIO * min(bx1 - bx0, vx1 - vx0):
                continue
            gap = vy0 - by1
            if gap < 0.0 or gap > MAX_GAP_PX:
                continue
            if best is None or (gap, order) < (best[0], best[1]):
                best = (gap, order, block)
        if best is None:
            continue
        block = best[2]
        source = _classify(block)
        if source is None:
            continue
        caption = block["text"][:300].strip()
        if not caption or caption in body:
            continue
        prefix = child.get("context_prefix")
        prefix = prefix if isinstance(prefix, str) else ""
        new_prefix = f"{prefix}\n{caption}" if prefix else caption
        child["context_prefix"] = new_prefix
        child["text"] = new_prefix + "\n\n" + body
        length = child.get("length")
        if isinstance(length, dict):
            length["characters"] = len(child["text"])
        metadata = child.setdefault("metadata", {})
        if isinstance(metadata, dict):
            metadata["visual_context"] = {
                "text": caption,
                "source": source,
                "source_block_id": block["block_id"],
                "source_chunk_id": block["chunk_id"],
                "page_number": page,
                "gap": round(best[0], 3),
            }
        attached += 1
    return attached
