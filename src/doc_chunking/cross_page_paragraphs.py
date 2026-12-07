"""跨页段落续接候选：确定性多信号打分，只产出 proposed，不自动合并。

与表格候选同构：候选带 `accepted=False`／`status=proposed`／`merge_requires=explicit_acceptance`，
下游 `preprocess_document` 必然以 `relation_not_explicitly_accepted` 拒绝合并；显式接受后
才按 `paragraph_continuation` 合并（文本为 left + "\n" + right）。

分档规则（对应需求的三档）：
- high   = 至少两条强信号 → 建议合并，仍需显式接受；
- medium = 一条强信号，或至少两条中信号 → "可能连续"，必须人工复核；
- none   = 其余情况保持独立，不产生关系。

单条强信号不给 high，是因为"以'的'结尾"这类规则在完整句里也会出现。
句末标点、右侧以新编号开头等结构性证据会直接阻断提案。
"""
from __future__ import annotations

import re
from typing import Any, Iterable

from .preprocess import FURNITURE, NOTE_KINDS, TOC_KINDS


PRODUCER = "deterministic-cross-page-paragraph-v1"
RELATION_TYPE = "paragraph_continuation"
PARAGRAPH_KINDS = {"paragraph", "list_item"}

_OPENERS = "（(《「『“【〔［"
_CLOSERS = "）)》」』”】〕］"
_SENTENCE_FINAL = "。！？!?"
_TAIL_PUNCTUATION = "，、；：,;:"
_TAIL_WORDS = ("以及", "并且", "或者", "如果", "因为", "所以", "但是", "而且", "的", "了", "是", "和", "及", "或", "与")
_HEAD_WORDS = ("上述", "前述", "的", "而", "且", "但", "并", "则", "即", "如", "若", "以", "于", "又", "也", "就", "还", "这", "那", "其", "该")

_MARKERS = (
    ("paren_number", re.compile(r"[（(](\d+)[)）]")),
    ("dot_number", re.compile(r"(?<!\d)(\d+)[.、．](?!\d)")),
    ("clause", re.compile(r"第([一二三四五六七八九十百零\d]+)[条章节款项]")),
)
_LEADING_MARKERS = tuple(
    (kind, re.compile(r"^\s*" + pattern.pattern)) for kind, pattern in _MARKERS
)

_CN_DIGITS = {"零": 0, "一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}


def _metadata(block: dict[str, Any]) -> dict[str, Any]:
    value = block.get("metadata")
    return value if isinstance(value, dict) else {}


def _is_body(block: dict[str, Any]) -> bool:
    metadata = _metadata(block)
    return not (
        block.get("kind") in FURNITURE | TOC_KINDS | NOTE_KINDS
        or metadata.get("excluded_from_body") is True
        or metadata.get("is_toc") is True
    )


def _text(block: dict[str, Any]) -> str:
    value = block.get("text")
    return value.strip() if isinstance(value, str) else ""


def _balance(text: str) -> int:
    balance = 0
    for char in text:
        if char in _OPENERS:
            balance += 1
        elif char in _CLOSERS:
            balance -= 1
    return balance


def _ends_with_any(text: str, words: tuple[str, ...]) -> str | None:
    for word in words:
        if text.endswith(word):
            return word
    return None


def _starts_with_any(text: str, words: tuple[str, ...]) -> str | None:
    for word in words:
        if text.startswith(word):
            return word
    return None


def _cn_to_int(value: str) -> int | None:
    if value.isdigit():
        return int(value)
    total, section = 0, 0
    for char in value:
        if char in _CN_DIGITS:
            section = _CN_DIGITS[char]
        elif char == "十":
            total += (section or 1) * 10
            section = 0
        elif char == "百":
            total += (section or 1) * 100
            section = 0
        else:
            return None
    return total + section


def _int_to_cn(number: int) -> str:
    if number <= 0:
        return ""
    if number < 10:
        return "零一二三四五六七八九"[number]
    if number < 20:
        return "十" + ("零一二三四五六七八九"[number % 10] if number % 10 else "")
    if number < 100:
        tens, ones = divmod(number, 10)
        return "零一二三四五六七八九"[tens] + "十" + ("零一二三四五六七八九"[ones] if ones else "")
    return str(number)


def _leading_marker(text: str) -> tuple[str, str] | None:
    for kind, pattern in _LEADING_MARKERS:
        match = pattern.match(text)
        if match:
            return kind, match.group(1)
    return None


def _markers_in(text: str) -> set[tuple[str, str]]:
    found: set[tuple[str, str]] = set()
    for kind, pattern in _MARKERS:
        for match in pattern.finditer(text):
            found.add((kind, match.group(1)))
    return found


def _numbering_continues(left_text: str, right_text: str) -> bool:
    leading = _leading_marker(right_text)
    if leading is None:
        return False
    kind, value = leading
    left_markers = {item for item in _markers_in(left_text) if item[0] == kind}
    if not left_markers:
        return False
    if kind == "clause":
        number = _cn_to_int(value)
        if number is None or number <= 1:
            return False
        previous = _int_to_cn(number - 1)
        return (kind, previous) in left_markers or (kind, str(number - 1)) in left_markers
    if not value.isdigit():
        return False
    number = int(value)
    return number > 1 and (kind, str(number - 1)) in left_markers


def _page_geometry(ir: Any) -> dict[str, tuple[float, float]]:
    geometry: dict[str, tuple[float, float]] = {}
    if not isinstance(ir, dict):
        return geometry
    for page in ir.get("pages") or []:
        if not isinstance(page, dict):
            continue
        page_id = page.get("page_id")
        width, height = page.get("width"), page.get("height")
        if (
            isinstance(page_id, str) and page_id
            and isinstance(width, (int, float)) and isinstance(height, (int, float))
            and not isinstance(width, bool) and not isinstance(height, bool)
            and width > 0 and height > 0
        ):
            geometry[page_id] = (float(width), float(height))
    return geometry


def _bbox(block: dict[str, Any]) -> list[float] | None:
    for ref in block.get("sources") or []:
        if not isinstance(ref, dict):
            continue
        box = ref.get("bbox")
        if (
            isinstance(box, list) and len(box) == 4
            and all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in box)
        ):
            return [float(value) for value in box]
    return None


def _geometry_signals(left: dict[str, Any], right: dict[str, Any], geometry: dict[str, tuple[float, float]]) -> list[str]:
    signals: list[str] = []
    left_box, right_box = _bbox(left), _bbox(right)
    left_size = geometry.get(left.get("unit_id", ""))
    right_size = geometry.get(right.get("unit_id", ""))
    if left_box and right_box and left_size and right_size:
        if left_box[3] >= 0.6 * left_size[1] and right_box[1] <= 0.4 * right_size[1]:
            signals.append("page_boundary_geometry")
        tolerance = max(12.0, 0.02 * left_size[0])
        if abs(left_box[0] - right_box[0]) <= tolerance:
            signals.append("indent_alignment")
    return signals


def evaluate_cross_page_paragraph_boundaries(
    blocks: Iterable[dict[str, Any]],
    existing_relations: Iterable[dict[str, Any]] = (),
    *,
    ir: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """对每个相邻物理页的段落边界给出判定，包含未提案的边界与原因。"""
    ordered = [block for block in blocks if _is_body(block)]
    claimed = {
        (relation.get("source_id", relation.get("source")), relation.get("target_id", relation.get("target")))
        for relation in existing_relations
        if isinstance(relation, dict)
        and relation.get("relation_type", relation.get("kind")) == RELATION_TYPE
    }
    geometry = _page_geometry(ir)
    entries: list[dict[str, Any]] = []
    for left, right in zip(ordered, ordered[1:]):
        if left.get("kind") not in PARAGRAPH_KINDS or left.get("kind") != right.get("kind"):
            continue
        if left.get("unit_type") != "physical_page" or right.get("unit_type") != "physical_page":
            continue
        if (
            type(left.get("page_number")) is not int or type(right.get("page_number")) is not int
            or right["page_number"] != left["page_number"] + 1
            or type(left.get("unit_index")) is not int or type(right.get("unit_index")) is not int
            or right["unit_index"] != left["unit_index"] + 1
            or left.get("document_id") != right.get("document_id")
        ):
            continue
        left_text, right_text = _text(left), _text(right)
        entry = {
            "source_id": left["block_id"], "target_id": right["block_id"],
            "source_page": left["page_number"], "target_page": right["page_number"],
            "kind": left.get("kind"),
            "left_tail": left_text[-20:], "right_head": right_text[:20],
            "strong_signals": [], "medium_signals": [], "blockers": [],
            "tier": "none",
        }
        if not left_text or not right_text:
            entry["blockers"].append("empty_text")
            entries.append(entry)
            continue
        if (left["block_id"], right["block_id"]) in claimed:
            entry["blockers"].append("already_claimed")
            entries.append(entry)
            continue

        strong: list[str] = []
        medium: list[str] = []
        blockers: list[str] = []

        if _balance(left_text) > 0 and any(char in _CLOSERS for char in right_text):
            strong.append("unclosed_bracket")
        if _numbering_continues(left_text, right_text):
            strong.append("numbering_continuation")
        if _ends_with_any(left_text, _TAIL_WORDS):
            strong.append("unfinished_tail_word")
        if _starts_with_any(right_text, _HEAD_WORDS):
            strong.append("continuation_head")
        if left_text[-1] in _TAIL_PUNCTUATION:
            medium.append("tail_punctuation")
        medium.extend(_geometry_signals(left, right, geometry))

        if left_text[-1] in _SENTENCE_FINAL and not (
            "unclosed_bracket" in strong or "numbering_continuation" in strong
        ):
            blockers.append("sentence_final_tail")
        if _leading_marker(right_text) is not None and "numbering_continuation" not in strong:
            blockers.append("right_starts_new_item")

        entry["strong_signals"] = strong
        entry["medium_signals"] = medium
        entry["blockers"] = blockers
        if blockers:
            entry["tier"] = "none"
        elif len(strong) >= 2:
            entry["tier"] = "high"
        elif len(strong) == 1 or len(medium) >= 2:
            entry["tier"] = "medium"
        entries.append(entry)
    return entries


def propose_cross_page_paragraph_relations(
    blocks: Iterable[dict[str, Any]],
    existing_relations: Iterable[dict[str, Any]] = (),
    *,
    ir: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """只把 high／medium 的边界转成 proposed 关系；其余保持独立。"""
    existing_ids = {
        relation.get("relation_id", relation.get("id"))
        for relation in existing_relations if isinstance(relation, dict)
    }
    result: list[dict[str, Any]] = []
    for entry in evaluate_cross_page_paragraph_boundaries(blocks, existing_relations, ir=ir):
        if entry["tier"] == "none":
            continue
        base_id = f"cross-page-paragraph-proposal:{entry['source_id']}:{entry['target_id']}"
        relation_id, suffix = base_id, 2
        while relation_id in existing_ids:
            relation_id = f"{base_id}:{suffix}"
            suffix += 1
        existing_ids.add(relation_id)
        result.append({
            "relation_id": relation_id,
            "relation_type": RELATION_TYPE,
            "source_id": entry["source_id"], "target_id": entry["target_id"],
            "confidence": entry["tier"],
            "evidence": [*entry["strong_signals"], *entry["medium_signals"]],
            "metadata": {
                "status": "proposed", "decision": "proposed", "accepted": False,
                "producer": PRODUCER,
                "confidence_tier": entry["tier"],
                "strong_signals": entry["strong_signals"],
                "medium_signals": entry["medium_signals"],
                "source_page": entry["source_page"], "target_page": entry["target_page"],
                "merge_requires": "explicit_acceptance",
                "review": "required" if entry["tier"] == "medium" else "recommended",
                "left_tail": entry["left_tail"], "right_head": entry["right_head"],
            },
        })
    return result
