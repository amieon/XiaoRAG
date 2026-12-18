"""确定性章节树：显式原生／上游标题优先，编号补充，无证据区域平铺。"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import re
from typing import Any, Sequence

from doc_chunking.model import normalize_document

from heading_labels import CAPTION_RAW_LABELS, DOC_TITLE_RAW_LABELS, TITLE_RAW_LABELS

from .heading_levels import body_like_heading_reason, resolve_heading_levels


TRUSTED_NATIVE_SOURCES = frozenset({
    "docx_style", "docx_outline", "docx_style_outline",
})
HEADING_ROLES = {"heading", "document_title"}
TERMINAL_PUNCTUATION = ("。", "！", "？", "；", ".", "!", "?", ";")
# 目录标题不是正文章节：其下全是目录行，不应成为后续/自身块的 title_path。
TOC_HEADING_TITLES = frozenset({"contents", "table of contents", "目录", "目 录"})


@dataclass(frozen=True)
class ChapterTreeConfig:
    heading_mode: str = "hybrid"  # native / upstream / hybrid
    promote_numbered_headings: bool = True
    max_promoted_heading_chars: int = 80
    flat_headings: bool = False
    # 用文档内编号／并列家族／明确层级统一推导层级，忽略模型逐块猜的 heading_level。
    deterministic_heading_levels: bool = True
    # 非原生标题若明显像正文段落或题注（第X条、句末标点、过长、“图1”…），拒绝建树。
    drop_body_like_headings: bool = True

    def __post_init__(self) -> None:
        if self.heading_mode not in {"native", "upstream", "hybrid"}:
            raise ValueError("heading_mode must be native, upstream or hybrid")
        if self.max_promoted_heading_chars < 1:
            raise ValueError("max_promoted_heading_chars must be positive")


@dataclass
class _Node:
    section_id: str
    parent_id: str | None
    title: str
    level: int
    kind: str
    order: int
    heading_block_id: str | None = None
    heading_source: str | None = None
    block_ids: list[str] | None = None
    content_block_ids: list[str] | None = None
    children: list[str] | None = None

    def __post_init__(self) -> None:
        self.block_ids = [] if self.block_ids is None else self.block_ids
        self.content_block_ids = [] if self.content_block_ids is None else self.content_block_ids
        self.children = [] if self.children is None else self.children


def _first_line(text: str) -> str:
    return text.strip().splitlines()[0].strip() if text.strip() else ""


def _heading_title(text: str) -> str:
    """标题节点的完整文本：跨行标题（版面把一行拆成两行）用空格合并，不能只留首行。

    例："The Centres of\nIndian Space Programme" 的标题应是完整两行，
    否则 title_path 只剩 "The Centres of"，下游按 title_path 检索/作答直接错。
    """
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    return " ".join(lines)


def _native_evidence(block: dict[str, Any]) -> list[dict[str, Any]]:
    metadata = block.get("metadata") or {}
    values = metadata.get("native_structures", metadata.get("native_structure", []))
    if isinstance(values, dict):
        values = [values]
    if not isinstance(values, list):
        return []
    return [
        item for item in values if isinstance(item, dict)
        and item.get("source") in TRUSTED_NATIVE_SOURCES
        and item.get("role") in HEADING_ROLES
    ]


def _metadata_level(block: dict[str, Any]) -> int | None:
    metadata = block.get("metadata") or {}
    for key in ("heading_level", "title_level", "level"):
        value = metadata.get(key)
        if type(value) is int and value > 0:
            return value
    return None


def numbering_level(text: str) -> int | None:
    """识别明确的章节编号；第 X 条和小数正文不在此提升为标题。"""
    stripped = text.strip()
    match = re.match(r"^第\s*[0-9一二三四五六七八九十百千万零〇两]+\s*([部篇章节])(?:\s|$)", stripped)
    if match:
        return {"部": 1, "篇": 1, "章": 1, "节": 2}[match.group(1)]
    match = re.match(r"^(\d+(?:\.\d+){0,5})(?:[.、])?\s+\S", stripped)
    return len(match.group(1).split(".")) if match else None


def _can_promote_numbering(text: str, level: int | None, config: ChapterTreeConfig) -> bool:
    stripped = text.strip()
    return bool(
        config.promote_numbered_headings and level is not None
        and "\n" not in stripped and 0 < len(stripped) <= config.max_promoted_heading_chars
        and not stripped.endswith(TERMINAL_PUNCTUATION)
        # 句中出现句末／分句标点的是被 OCR 切断的正文或列表项（如“2. 合同管理…；月底将合”），
        # 不能因为结尾恰好没有标点就提升成标题。
        and not any(mark in stripped for mark in ("。", "；", "！", "？", "，", ","))
    )


def _layout_label(block: dict[str, Any]) -> str:
    """上游版面标签：raw_label 优先，再退回 block_type／native_kind／kind。"""
    metadata = block.get("metadata")
    metadata = metadata if isinstance(metadata, dict) else {}
    for value in (block.get("raw_label"), metadata.get("raw_label")):
        if isinstance(value, str) and value:
            return value
    for value in (block.get("block_type"), block.get("native_kind"), block.get("kind")):
        if isinstance(value, str) and value:
            return value
    return ""


def _upstream_heading(
    block: dict[str, Any], *, predictions: dict[str, dict] | None,
    config: ChapterTreeConfig, warnings: list[dict[str, Any]],
) -> dict[str, Any] | None:
    block_id = block["block_id"]
    native = _native_evidence(block)
    prediction = (predictions or {}).get(block_id)
    native_kind = str(block.get("native_kind") or block.get("kind") or "")
    raw_text = block.get("text")
    if isinstance(raw_text, str) and " ".join(raw_text.split()).casefold() in TOC_HEADING_TITLES:
        warnings.append({"type": "toc_heading_treated_as_body", "block_id": block_id})
        return None

    if config.heading_mode == "native":
        if not native:
            return None
        levels = [item.get("heading_level") for item in native if type(item.get("heading_level")) is int]
        if len(native) != 1 or len(levels) != 1:
            warnings.append({"type": "ambiguous_native_heading_level", "block_id": block_id})
        level = levels[0] if len(levels) == 1 else 1
        return {
            "level": level,
            "kind": "document_title" if native[0].get("role") == "document_title" else "section",
            "source": native[0].get("source"),
            "_explicit_level": level if type(levels[0]) is int else None,
        }

    if native:
        levels = [item.get("heading_level") for item in native if type(item.get("heading_level")) is int]
        level = levels[0] if len(levels) == 1 else 1
        return {
            "level": level,
            "kind": "document_title" if native[0].get("role") == "document_title" else "section",
            "source": native[0].get("source"),
            "_explicit_level": level if len(levels) == 1 else None,
        }

    caption_block = _layout_label(block) in CAPTION_RAW_LABELS

    if config.heading_mode == "hybrid" and prediction:
        if prediction.get("label") == "heading":
            if caption_block:
                # 图题／表题／视觉脚注不是章节标题：上游预测过判为 heading 时不提升，
                # 与训练脚本整块排除这类 heading 标签的口径一致。
                warnings.append({
                    "type": "caption_heading_prediction_rejected",
                    "block_id": block_id, "raw_label": _layout_label(block),
                })
                return None
            if config.drop_body_like_headings:
                reason = body_like_heading_reason(block.get("text", ""))
                if reason is not None:
                    warnings.append({
                        "type": "body_like_heading_rejected",
                        "block_id": block_id, "reason": reason,
                    })
                    return None
            level = prediction.get("heading_level")
            return {
                "level": level if type(level) is int and level > 0 else 1,
                "kind": "section", "source": prediction.get("mode", "prediction"),
                "_explicit_level": None,
            }
        # Transformer 的 body 可以否决上游标签；native_absent 只是缺证据，不能否决。
        if prediction.get("mode") == "transformer":
            return None

    # 图题／表题／视觉脚注不走上游标签或编号提升；可信原生证据已在前面优先返回。
    if caption_block:
        return None

    numbered_level = numbering_level(_first_line(block.get("text", "")))
    if block.get("kind") == "heading" or native_kind in TITLE_RAW_LABELS:
        metadata_level = _metadata_level(block)
        level = metadata_level or numbered_level
        if level is None:
            level = 1
            if not config.deterministic_heading_levels:
                warnings.append({"type": "heading_level_defaulted", "block_id": block_id, "level": 1})
        kind = "document_title" if native_kind in DOC_TITLE_RAW_LABELS else "section"
        if config.drop_body_like_headings and kind == "section":
            reason = body_like_heading_reason(block.get("text", ""))
            if reason is not None:
                warnings.append({
                    "type": "body_like_heading_rejected",
                    "block_id": block_id, "reason": reason,
                })
                return None
        return {
            "level": level,
            "kind": kind,
            "source": "upstream_layout_label",
            "_explicit_level": metadata_level,
        }
    metadata = block.get("metadata") or {}
    if block.get("kind") == "paragraph" and not metadata.get("list_structures") and _can_promote_numbering(
        block.get("text", ""), numbered_level, config,
    ):
        return {
            "level": numbered_level, "kind": "section", "source": "explicit_numbering",
            "_explicit_level": numbered_level,
        }
    return None


def build_chapter_tree(
    blocks: Sequence[dict[str, Any]], *, document_id: str,
    config: ChapterTreeConfig | None = None,
    predictions: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """按输入块顺序建树；不改写文本，不用 DFS/BFS 替代物理阅读顺序。"""
    config = config or ChapterTreeConfig()
    block_ids = [block.get("block_id") for block in blocks]
    if any(not isinstance(value, str) or not value for value in block_ids) or len(set(block_ids)) != len(block_ids):
        raise ValueError("chapter_tree_requires_unique_block_ids")
    prediction_map = {}
    for item in predictions or []:
        # 批量预测文件可包含多份文档；只消费当前 IR 的行，其余文档不是“未知块”。
        # 缺少 document_id 的旧文件仍按原逻辑严格校验，避免把错误预测静默混入。
        prediction_document_id = item.get("document_id")
        if isinstance(prediction_document_id, str) and prediction_document_id != document_id:
            continue
        block_id = item.get("block_id")
        if not isinstance(block_id, str) or not block_id:
            raise ValueError("heading_prediction_requires_block_id")
        if block_id in prediction_map:
            raise ValueError(f"duplicate_heading_prediction:{block_id}")
        prediction_map[block_id] = item
    unknown_predictions = sorted(set(prediction_map) - set(block_ids))
    if unknown_predictions:
        raise ValueError(f"predictions_reference_unknown_blocks:{unknown_predictions[:3]}")

    root = _Node(f"{document_id}:sec00000", None, "", 0, "root", 0)
    nodes = [root]
    stack: list[_Node] = []
    decisions = []
    warnings: list[dict[str, Any]] = []
    headings: list[dict[str, Any] | None] = []
    for block in blocks:
        headings.append(_upstream_heading(
            block, predictions=prediction_map, config=config, warnings=warnings,
        ))
    if config.deterministic_heading_levels:
        candidates = [
            {
                "block_id": block["block_id"],
                "text": block.get("text", ""),
                "kind": heading["kind"],
                "explicit_level": heading.get("_explicit_level"),
            }
            for block, heading in zip(blocks, headings) if heading is not None
        ]
        resolved_levels = resolve_heading_levels(candidates)
        resolved_iter = iter(resolved_levels)
        for heading in headings:
            if heading is None:
                continue
            resolved = next(resolved_iter)
            heading["level"] = resolved["level"]
            heading["kind"] = resolved["kind"]
            heading["_level_basis"] = resolved["basis"]
        warnings[:] = [warning for warning in warnings if warning.get("type") != "heading_level_defaulted"]
    for block, heading in zip(blocks, headings):
        block_id = block["block_id"]
        if heading is not None and config.flat_headings:
            heading = {**heading, "level": 1, "source": "baseline_no_tree", "_level_basis": "flat"}
        if heading is None:
            parent = stack[-1] if stack else root
            parent.block_ids.append(block_id)
            parent.content_block_ids.append(block_id)
            decisions.append({"block_id": block_id, "is_heading": False, "source": "body"})
            continue

        level = heading["level"]
        while stack and not (
            stack[-1].kind == "document_title" and heading["kind"] != "document_title"
        ) and stack[-1].level >= level:
            stack.pop()
        parent = stack[-1] if stack else root
        if level > parent.level + 1 and parent.kind != "document_title":
            warnings.append({
                "type": "heading_level_jump", "block_id": block_id,
                "parent_section_id": parent.section_id,
                "parent_level": parent.level, "heading_level": level,
            })
        node = _Node(
            section_id=f"{document_id}:sec{len(nodes):05d}",
            parent_id=parent.section_id,
            title=_heading_title(block.get("text", "")),
            level=level,
            kind=heading["kind"],
            order=len(nodes),
            heading_block_id=block_id,
            heading_source=heading["source"],
            block_ids=[block_id],
        )
        parent.children.append(node.section_id)
        nodes.append(node)
        stack.append(node)
        decision = {
            "block_id": block_id, "is_heading": True, "heading_level": level,
            "section_id": node.section_id, "source": heading["source"],
        }
        if heading.get("_level_basis") is not None:
            decision["level_basis"] = heading["_level_basis"]
        decisions.append(decision)

    by_id = {node.section_id: node for node in nodes}

    def path(node: _Node) -> list[str]:
        result, current = [], node
        while current.parent_id is not None:
            if current.title:
                result.append(current.title)
            current = by_id[current.parent_id]
        return list(reversed(result))

    serialized_nodes = []
    for node in nodes:
        serialized_nodes.append({
            "section_id": node.section_id,
            "parent_section_id": node.parent_id,
            "child_section_ids": node.children,
            "order": node.order,
            "depth": len(path(node)),
            "level": node.level,
            "kind": node.kind,
            "title": node.title,
            "title_path": path(node),
            "heading_block_id": node.heading_block_id,
            "heading_source": node.heading_source,
            "block_ids": node.block_ids,
            "content_block_ids": node.content_block_ids,
        })
    represented = [block_id for node in nodes for block_id in node.block_ids]
    counts = Counter(represented)
    missing = sorted(set(block_ids) - set(represented))
    duplicated = sorted(value for value, count in counts.items() if count > 1)
    if missing or duplicated or len(represented) != len(block_ids):
        raise ValueError(f"chapter_tree_source_coverage:missing={missing[:3]},duplicated={duplicated[:3]}")
    return {
        "schema_version": "chapter-tree.v1",
        "document_id": document_id,
        "root_section_id": root.section_id,
        "section_order": "preorder",
        "nodes": serialized_nodes,
        "block_decisions": decisions,
        "stats": {
            "input_block_count": len(blocks),
            "heading_block_count": sum(item["is_heading"] for item in decisions),
            "section_count": len(nodes) - 1,
            "empty_section_count": sum(not node.content_block_ids for node in nodes[1:]),
            "max_depth": max((item["depth"] for item in serialized_nodes), default=0),
            "flat_document": len(nodes) == 1,
        },
        "warnings": warnings,
        "config": asdict(config),
        "self_check": {
            "status": "passed",
            "represented_block_count": len(represented),
            "missing_block_count": len(missing),
            "duplicate_block_count": len(duplicated),
        },
    }


def build_chapter_tree_from_ir(
    ir: dict[str, Any], *, config: ChapterTreeConfig | None = None,
    predictions: Sequence[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    blocks = normalize_document(ir)
    return build_chapter_tree(
        blocks, document_id=ir["document_id"], config=config, predictions=predictions,
    ), blocks
