"""从查询文本里解析页码线索；只做确定性正则，不做语义推断。

页码线索（"page 47"、"pages 47-49"、"p.47"、"第47页"）在 BM25 里没有任何
可匹配的字段，只能显式转成 page_numbers 过滤。命中不到候选时由调用方回退到
不带过滤的检索，避免把"页码写错"的查询直接判成无证据。
"""
from __future__ import annotations

import re


MAX_PAGE_HINTS = 20

# 只截掉句尾「答案格式说明 / 举例」从句（如 "The answer should be formatted as ... ['Page 2', 'Page 4']"），
# 不截句首 "Format the date mentioned on page 14 ..." 这类真实页码所在的指令。
_FORMAT_SUFFIX_RE = re.compile(
    r"(?:\bthe\s+answer\s+should\s+be\b|\byour\s+answer\s+should\s+be\b|\bthe\s+answer\s+format\b|"
    r"\bfor\s+example\b|\be\.g\.[,]?|\bformatted\s+as\s+(?:a|an)\s+list\s+like\b)",
    re.IGNORECASE,
)

_RANGE_PATTERNS = (
    re.compile(r"\bpages?\s*(\d{1,4})\s*(?:-|–|—|~|to)\s*(\d{1,4})\b", re.IGNORECASE),
    re.compile(r"第\s*(\d{1,4})\s*(?:页)?\s*(?:至|到|-|–|~)\s*(\d{1,4})\s*页"),
)
# "pages 16 and 18" 指第 16 与第 18 两个离散页，不是 16-18 连续区间（区间才用 - / to / 至）。
_DISCRETE_PAIR_PATTERNS = (
    re.compile(r"\bpages\s+(\d{1,4})\s*(?:and|,|、)\s*(\d{1,4})\b", re.IGNORECASE),
    re.compile(r"第\s*(\d{1,4})\s*页\s*(?:和|与|、|,)\s*第?\s*(\d{1,4})\s*页"),
)
_SINGLE_PATTERNS = (
    re.compile(r"\bpages?\s*(\d{1,4})\b", re.IGNORECASE),
    re.compile(r"\bp\.\s*(\d{1,4})\b", re.IGNORECASE),
    re.compile(r"第\s*(\d{1,4})\s*页"),
    re.compile(r"页\s*(\d{1,4})"),
)


def clean_hint_text(query: str) -> str:
    """去掉答案格式说明与举例后缀，避免把示例里的 Page 2 / Page 4 误当成题面页码。"""
    if not isinstance(query, str) or not query:
        return ""
    match = _FORMAT_SUFFIX_RE.search(query)
    return (query[: match.start()] if match else query).strip()


def parse_page_hints(query: str) -> list[int] | None:
    """返回升序去重的数字页码列表（不含序数词）；没有线索时返回 None。"""
    if not isinstance(query, str) or not query.strip():
        return None
    text = clean_hint_text(query)
    pages: set[int] = set()
    for pattern in _RANGE_PATTERNS:
        for start_text, end_text in pattern.findall(text):
            start, end = int(start_text), int(end_text)
            if start < 1 or end < 1 or end < start:
                continue
            if end - start + 1 > MAX_PAGE_HINTS:
                continue
            pages.update(range(start, end + 1))
    for pattern in _DISCRETE_PAIR_PATTERNS:
        for start_text, end_text in pattern.findall(text):
            start, end = int(start_text), int(end_text)
            if start >= 1:
                pages.add(start)
            if end >= 1:
                pages.add(end)
    for pattern in _SINGLE_PATTERNS:
        for value in pattern.findall(text):
            page = int(value)
            if page >= 1:
                pages.add(page)
    if not pages:
        return None
    return sorted(pages)[:MAX_PAGE_HINTS]


PAGE_HINT_MODES = ("hard", "soft_union")

_ORDINAL_WORD_TO_INT = {
    "first": 1, "1st": 1,
    "second": 2, "2nd": 2,
    "third": 3, "3rd": 3,
    "fourth": 4, "4th": 4,
    "fifth": 5, "5th": 5,
}
_ORDINAL_PATTERN = re.compile(
    r"\b(first|1st|second|2nd|third|3rd|fourth|4th|fifth|5th)\s+(?:cover\s+page|page)\b",
    re.IGNORECASE,
)
# 只认明确的“封面页/在封面上/front cover/back cover/封面”，避免把动词 cover（涵盖）误判为封面图请求。
_COVER_PATTERN = re.compile(
    r"(?:\bcover\s+page\b|\bon\s+the\s+cover\b|\bfront\s+cover\b|\bback\s+cover\b|封面)",
    re.IGNORECASE,
)


def parse_page_hints_extended(query: str, *, include_ordinals: bool = False) -> list[int] | None:
    """在数字页码基础上可选合并英文序数页码（second page -> 2），仅由 soft_union 调用。"""
    pages = set(parse_page_hints(query) or [])
    if include_ordinals and isinstance(query, str) and query:
        for word in _ORDINAL_PATTERN.findall(clean_hint_text(query)):
            pages.add(_ORDINAL_WORD_TO_INT[word.lower()])
    if not pages:
        return None
    return sorted(pages)[:MAX_PAGE_HINTS]


def cover_intent(query: str) -> bool:
    """问题是否明确询问封面页内容（不含 'cover the topics' 这类动词用法）。"""
    return isinstance(query, str) and bool(_COVER_PATTERN.search(query))
