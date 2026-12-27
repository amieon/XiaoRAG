"""审稿自证冲突护栏（Review Self-Consistency Guard）。

只读取题面与审稿器自己输出的 status / reason，绝不读取金标或 answer_spec。
拦截对象非常窄：审稿器判了 ready，但在自己的 reason 里明确承认以下矛盾之一——
1. 把题面写明的年份、人群或机构等条件当成“笔误 / typo / OCR 误读”换成文档里的其他条件；
2. 明确写出题面年份与证据年份不一致，却仍采信/采用证据年份作答；
3. 明确写出题面所问的页码在文档中不存在，却仍判 ready 把不存在页按空页作答。

触发后不调用任何额外模型：直接把该次 ready 改判为契约合法的 impossible，
清空其 answer/open 证据提名，并换用不含替代数值与替代年份的自然语言拒答理由，
让后续流程走既有的 impossible 诚实拒答路径（0 额外检索与 0 额外模型调用）。
"""
from __future__ import annotations

import re
from typing import Any, Mapping

from .page_hints import parse_page_hints_extended
from .planner import validate_evidence_review


REVIEW_SELF_CONSISTENCY_GATE_MODES = ("off", "on")

_TYPO_PATTERN = re.compile(
    r"笔误|OCR\s*误读|typographical\s+error|(?<![A-Za-z])typos?(?![A-Za-z])",
    re.IGNORECASE,
)
_TYPO_NEGATION = re.compile(
    r"not\s+a\s+typo|并非笔误|不是笔误|非笔误|不属笔误",
    re.IGNORECASE,
)
_YEAR_CONFLICT_PATTERN = re.compile(
    r"(\d{4})\s*年?\s*与[^。\n]{0,25}?(\d{4})\s*年?[^。\n]{0,15}(?:不一致|不符)[^。\n]{0,15}(?:采信|采用|为准|作答)"
)
_YEAR_ADOPT_PATTERN = re.compile(r"(?:不一致|不符)[^。\n]{0,12}(?:最自然口径|采信|采用)")
_FOUR_DIGIT_YEAR = re.compile(r"\d{4}")
# 间隙中禁止跨句号/分号/逗号，避免“第5页不存在表格，但第8页有答案”跨过逗号误抓后一页。
_PAGE_NONEXIST_PATTERNS = (
    re.compile(r"第\s*(\d+)(?:\s*[-–—~]\s*(\d+))?\s*页[^。\n；;，,]{0,25}(?:并不存在|不存在)"),
    re.compile(r"(?:并不存在|不存在)[^。\n；;，,]{0,10}第\s*(\d+)(?:\s*[-–—~]\s*(\d+))?\s*页"),
)

GUARD_REASON_TYPO = (
    "审稿复核未通过（自证冲突护栏）：先前审稿理由自认将题面明确给出的年份、人群或机构等限定条件"
    "当作笔误并替换为文档中的其他条件。文档未提供题目原指定条件下的数据，不能用其他条件的数据替代作答。"
)
GUARD_REASON_YEAR = (
    "审稿复核未通过（自证冲突护栏）：先前审稿理由自认题面指定年份与文档证据年份不一致，"
    "却仍采信证据中的其他年份作答。文档未提供题目所问年份下的数据，不能用其他年份的数据替代。"
)
GUARD_REASON_PAGES = (
    "审稿复核未通过（自证冲突护栏）：先前审稿理由自认题面指定的页码在本文档中并不存在，"
    "却仍判定可以直接作答。题面所问页码超出文档实际页码范围，文档未提供该页码范围的内容。"
)


def _nonexistent_requested_page_hit(question: str, reason: str) -> str | None:
    if not isinstance(question, str) or not question:
        return None
    q_pages = set(parse_page_hints_extended(question, include_ordinals=True) or [])
    if not q_pages:
        return None
    for pattern in _PAGE_NONEXIST_PATTERNS:
        for match in pattern.finditer(reason):
            start_p = int(match.group(1))
            end_p = int(match.group(2)) if match.group(2) else start_p
            lo, hi = min(start_p, end_p), max(start_p, end_p)
            # 区间异常长时只取合理窗口，避免把无关大数字卷入页码集合
            span = set(range(lo, min(hi, lo + 50) + 1))
            if span & q_pages:
                return match.group(0)[:120]
    return None


def detect_review_self_conflict(
    question: str, review: Mapping[str, Any],
) -> tuple[str, str, str] | None:
    """返回 (reason_code, matched_snippet, clean_guard_reason)；未命中返回 None。"""
    if not isinstance(review, Mapping) or review.get("status") != "ready":
        return None
    reason = str(review.get("reason") or "")
    if not reason:
        return None

    typo_match = _TYPO_PATTERN.search(reason)
    if typo_match and not _TYPO_NEGATION.search(reason):
        return ("self_admitted_typo_override", typo_match.group(0)[:120], GUARD_REASON_TYPO)

    year_match = _YEAR_CONFLICT_PATTERN.search(reason)
    if year_match:
        return ("year_condition_conflict_adopted", year_match.group(0)[:120], GUARD_REASON_YEAR)
    adopt_match = _YEAR_ADOPT_PATTERN.search(reason)
    if adopt_match and _FOUR_DIGIT_YEAR.search(reason):
        return ("year_condition_conflict_adopted", adopt_match.group(0)[:120], GUARD_REASON_YEAR)

    page_snippet = _nonexistent_requested_page_hit(question, reason)
    if page_snippet is not None:
        return ("self_admitted_nonexistent_pages", page_snippet, GUARD_REASON_PAGES)

    return None


def apply_review_self_consistency_guard(
    question: str, review: Mapping[str, Any], *, mode: str = "off",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """非变异入口：返回 (处理后的审稿 dict, 审计 trace)。原 review 不被就地修改。"""
    if mode not in REVIEW_SELF_CONSISTENCY_GATE_MODES:
        raise ValueError("review_self_consistency_gate_mode_invalid")
    if not isinstance(review, Mapping):
        raise ValueError("review_self_consistency_guard_review_requires_mapping")
    if mode == "off" or review.get("status") != "ready":
        return dict(review), {"mode": mode, "triggered": False}

    hit = detect_review_self_conflict(question, review)
    if hit is None:
        return dict(review), {"mode": mode, "triggered": False}
    reason_code, snippet, clean_reason = hit

    guarded = validate_evidence_review({
        **dict(review),
        "status": "impossible",
        "reason": clean_reason,
        "answer_evidence_ids": [],
        "open_evidence_ids": [],
        "new_evidence_groups": [],
    })
    trace = {
        "mode": mode,
        "triggered": True,
        "reason_code": reason_code,
        "matched_text": snippet,
        "original_review_status": "ready",
        "original_reason": str(review.get("reason") or "")[:600],
    }
    return guarded, trace
