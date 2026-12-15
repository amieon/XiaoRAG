"""标题层级的确定性推导规则。

背景：上游 OCR 的 ``raw_label`` 只回答“是不是标题”，不提供层级；零样本模型逐块
返回的 ``heading_level`` 又极易把并列条目猜成递增嵌套（例如十个并列的“线路X”
被猜成 1,1,2,1,2,3,4,4）。这里给出一套可审计的文档内规则：

1. 原生 / 元数据明确层级：直接保留。
2. 显式编号：不枚举完整写法，而是拆成“编号符号 × 分隔符”的有限词法——
   阿拉伯数字（含 ``1.2.3``、``1/1/2`` 这类点号／斜杠多级）、全角／圈号、
   中文数字（``一、``、``（一）``、``一）``）、大小写罗马（``I.``、``ii.``）、
   字母（``A.``、``a)``、``(a)``）、``#`` 级数；同一文档内按编号类型归并成
   连续层级，多级编号按段数递增。样式先后默认按常见排版顺序，若文档里有
   显式层级则优先按显式层级校准。
3. 并列家族：共享同一模板前缀的标题（“线路一：…”“Exercise 4 …”
   “Chapter 1 …”）归为同级兄弟，不因前缀里的数字／中文数字不同或模型猜测
   而互相嵌套。
4. 其余标题回退到文档内最小已解析层级（通常为 1），宁可平铺也不伪造嵌套。

此外提供 ``body_like_heading_reason``：识别 OCR 偶尔标成 ``paragraph_title``
的正文样段落（“第X条 …”“…。”“过长句”）和题注样标题（“图1”“Listing 1:”
），建树时拒绝，不污染章节树。
"""
from __future__ import annotations

import re
import unicodedata
from typing import Any, Sequence

CJK_NUMERALS = "零〇一二三四五六七八九十百千万两"

# 编号类型的规范先后顺序；文档内只保留实际出现的类型再压缩为连续层级。
# 遇到显式层级与默认顺序冲突时，以显式层级为准（见 resolve_heading_levels）。
STYLE_ORDER = {
    "hash": 5,
    "part": 10,
    "chapter": 20,
    "section": 30,
    "cn_dunhao": 40,
    "cn_paren": 50,
    "roman": 60,
    "letter": 70,
    "arabic": 80,
    "arabic_paren": 90,
    "letter_paren": 100,
    "circled": 110,
}

# 圈号数字在 NFKC 下会变成普通阿拉伯数字，必须先于归一化识别。
_CIRCLED = re.compile(r"^[\u2460-\u2473\u24ea]\s*\S")
_HASH = re.compile(r"^(#{1,6})\s+\S")
_NUMBERED_CHAPTER = re.compile(rf"^第\s*[{CJK_NUMERALS}0-9]+\s*([编部篇章节])")
_CN_DUNHAO = re.compile(rf"^[{CJK_NUMERALS}]{{1,4}}\s*[、.．]\s*\S")
_CN_PAREN = re.compile(
    rf"^(?:[（(]\s*[{CJK_NUMERALS}]{{1,4}}\s*[）)]|[{CJK_NUMERALS}]{{1,4}}\s*[）)])\s*\S"
)
_ARABIC_PAREN = re.compile(r"^(?:[（(]\s*\d{1,3}\s*[）)]|\d{1,3}\s*[)）])\s*\S")
_ROMAN_UPPER = re.compile(r"^[IVX]{1,5}\s*[.、．)]\s*(?=[A-Z\u4e00-\u9fff])")
_ROMAN_LOWER = re.compile(
    r"^(?:i|ii|iii|iv|v|vi|vii|viii|ix|x|xi|xii)\s*[.)]\s*(?!(?:e|g)\.)(?=[A-Za-z\u4e00-\u9fff])"
)
_ROMAN_PAREN = re.compile(
    r"^[（(]\s*(?:i|ii|iii|iv|v|vi|vii|viii|ix|x|xi|xii)\s*[）)]\s*(?=[A-Za-z\u4e00-\u9fff])"
)
_LETTER = re.compile(r"^[A-Z]\s*[.、．]\s*(?=[A-Z\u4e00-\u9fff])")
_LETTER_PAREN = re.compile(
    r"^(?:[（(]\s*[A-Za-z]\s*[）)]|[A-Za-z]\s*[)）])\s*(?=[A-Za-z\u4e00-\u9fff])"
)
# 多级阿拉伯编号：分隔符可用 . 或 /（如 1.2.3、1/1/2），最多 6 段；
# 允许末尾带一个句点／顿号（“1.2. 标题”）。
_ARABIC_MULTI = re.compile(r"^(\d{1,3}(?:[./]\d{1,3}){1,5})[.、)]?(?![\d./])")
_ARABIC_PUNCT = re.compile(r"^(\d{1,3})\s*[.、．]\s*(?=\S)")
_ARABIC_SPACE = re.compile(r"^(\d{1,3})\s+(?=[\u4e00-\u9fffA-Za-z])")

_FAMILY_COLON = re.compile(r"^([^：:]{1,24}[：:])")
_FAMILY_NOCOLON = re.compile(
    rf"^[^\s：:]{{1,12}}?\s*(?:\d{{1,3}}|[{CJK_NUMERALS}]{{1,4}}|[IVX]{{1,5}})(?=\s|$)"
)
_ARTICLE_START = re.compile(rf"^第\s*[{CJK_NUMERALS}0-9]+\s*条")
_CAPTION_PREFIX = re.compile(
    r"^(?:图|表|figure|table|listing|algorithm)\s*\d+", re.IGNORECASE,
)


def _collapse(text: str) -> str:
    return " ".join(str(text or "").split())


def _normalize(text: str) -> str:
    """折叠空白并把全角／兼容字符归一（全角数字、．、／、Ⅰ、ⅱ、㈠ 等）。"""
    return unicodedata.normalize("NFKC", _collapse(text))


def detect_numbering_style(text: str) -> tuple[str, int] | None:
    """返回 ``(style, depth)``；无显式编号时返回 None。

    ``depth`` 表示层级深度：多级阿拉伯编号（1.1／2.1.3／1/1/2）为段数，
    ``#`` 标题为其井号个数，其余编号类型为 1。
    """
    raw = _collapse(text)
    if not raw:
        return None
    if _CIRCLED.match(raw):
        return "circled", 1
    value = _normalize(raw)
    match = _HASH.match(value)
    if match:
        return "hash", len(match.group(1))
    match = _NUMBERED_CHAPTER.match(value)
    if match:
        marker = match.group(1)
        style = {"编": "part", "部": "part", "篇": "part", "章": "chapter", "节": "section"}[marker]
        return style, 1
    if _CN_DUNHAO.match(value):
        return "cn_dunhao", 1
    if _CN_PAREN.match(value):
        return "cn_paren", 1
    if _ARABIC_PAREN.match(value):
        return "arabic_paren", 1
    if _ROMAN_PAREN.match(value):
        return "roman", 1
    if _ROMAN_UPPER.match(value) or _ROMAN_LOWER.match(value):
        return "roman", 1
    if _LETTER.match(value):
        return "letter", 1
    if _LETTER_PAREN.match(value):
        return "letter_paren", 1
    match = _ARABIC_MULTI.match(value)
    if match:
        segments = re.split(r"[./]", match.group(1))
        return "arabic", len(segments)
    if _ARABIC_PUNCT.match(value) or _ARABIC_SPACE.match(value):
        return "arabic", 1
    return None


def heading_family_key(text: str) -> str | None:
    """把并列标题归成共享模板 key。

    - 带冒号前缀：``线路一：…``、``Exercise 4: …`` → 前缀里数字／中文数字归一成 #；
    - 无冒号：仅当前缀里含编号 token（``Exercise 4 Reading…``、``Chapter 1 …``）
      才归族，避免把普通同首词标题误并。
    无编号的纯文本冒号前缀（``注意：…``）保持成族，但同一 key 至少出现两次才生效。
    """
    value = _normalize(text)
    if not value:
        return None
    colon = _FAMILY_COLON.match(value)
    if colon:
        head = colon.group(1)
    else:
        match = _FAMILY_NOCOLON.match(value)
        if not match:
            return None
        head = match.group(0)
    normalized = re.sub(r"\d+", "#", head)
    normalized = re.sub(rf"[{CJK_NUMERALS}]+", "#", normalized)
    normalized = re.sub(r"\s+", "", normalized).casefold()
    if "#" not in normalized:
        if colon is None:
            return None
        if len(normalized.replace("：", "").replace(":", "")) < 1:
            return None
        return normalized
    prefix = normalized.split("#", 1)[0].replace("：", "").replace(":", "")
    if len(prefix) < 1:
        return None
    return normalized


def body_like_heading_reason(text: str) -> str | None:
    """非原生标题候选若明显像正文／题注，返回原因；否则 None。"""
    value = _collapse(text)
    if not value:
        return "empty"
    if _ARTICLE_START.match(value):
        return "article"
    if value.endswith(("。", "；", ";", ".")):
        return "sentence_end"
    if len(value) > 120:
        return "too_long"
    if len(value) > 60 and ("。" in value or "；" in value):
        return "paragraph"
    if _CAPTION_PREFIX.match(value):
        return "caption_prefix"
    return None


def resolve_heading_levels(items: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """为按文档顺序排列的标题候选推导层级。

    每个输入项字段：``block_id``、``text``、``kind``（``section`` 或
    ``document_title``）、``explicit_level``（原生／元数据明确层级，可为 None）。
    返回同序列表，每项含 ``block_id``、``level``、``kind``、``basis``。
    """
    total = len(items)
    parsed: list[tuple[dict[str, Any], str, tuple[str, int] | None]] = []
    for item in items:
        value = _collapse(item.get("text", ""))
        style = detect_numbering_style(value)
        kind = str(item.get("kind") or "section")
        explicit = item.get("explicit_level")
        # OCR 偶尔把“2.2 Maslow's ...”这类带编号的小节标成 doc_title；
        # 有显式编号且没有可信原生层级时按普通章节处理。
        if kind == "document_title" and style is not None and not (
            isinstance(explicit, int) and explicit > 0
        ):
            kind = "section"
        parsed.append((item, kind, style))

    # 同一文档内编号类型压缩成连续层级；带可信原生／元数据层级的编号标题
    # 标定该编号类型的基准层级（DOCX 原生标题可能只覆盖一部分）。
    explicit_bases: dict[str, int] = {}
    for item, kind, style in parsed:
        explicit = item.get("explicit_level")
        if kind != "section" or style is None or not (isinstance(explicit, int) and explicit > 0):
            continue
        name, depth = style
        base = explicit - (depth - 1)
        if base > 0 and name not in explicit_bases:
            explicit_bases[name] = base
    present_styles = sorted({
        style[0]
        for item, kind, style in parsed
        if kind == "section" and style is not None
    }, key=lambda name: STYLE_ORDER.get(name, 999))
    # 文档显式层级优先于全局样式先验：只重排“有显式基准”的样式槽位，
    # 其余样式保持相对先验位置。这样 “1.” 为 H1、“一、”为 H2 这类反常识
    # 混合编排不会被全局顺序推翻。
    explicit_slots = [i for i, name in enumerate(present_styles) if name in explicit_bases]
    if len(explicit_slots) > 1:
        ranked = sorted(
            (present_styles[i] for i in explicit_slots),
            key=lambda name: explicit_bases[name],
        )
        for slot, name in zip(explicit_slots, ranked):
            present_styles[slot] = name
    style_base: dict[str, int] = {}
    last_base = 0
    for name in present_styles:
        base = explicit_bases.get(name)
        if base is None or base <= last_base:
            base = last_base + 1
        style_base[name] = base
        last_base = base

    levels: list[int | None] = [None] * total
    reasons: list[str] = [""] * total
    kinds: list[str] = ["section"] * total
    for index, (item, kind, style) in enumerate(parsed):
        kinds[index] = kind
        if kind == "document_title":
            levels[index] = 1
            reasons[index] = "document_title"
            continue
        explicit = item.get("explicit_level")
        if isinstance(explicit, int) and explicit > 0:
            levels[index] = explicit
            reasons[index] = "explicit"
            continue
        if style is not None:
            name, depth = style
            levels[index] = style_base[name] + depth - 1
            reasons[index] = "numbering"

    # 无编号标题默认回退到一级：宁可平铺为并列章节，也不按模型猜测伪造嵌套。
    fallback = 1

    families: dict[str, list[int]] = {}
    for index, (item, kind, _style) in enumerate(parsed):
        if kind != "section":
            continue
        key = heading_family_key(item.get("text", ""))
        if key is not None:
            families.setdefault(key, []).append(index)
    for members in families.values():
        if len(members) < 2:
            continue
        known = [levels[index] for index in members if levels[index] is not None]
        family_level = min(known) if known else fallback
        for index in members:
            if levels[index] is None:
                levels[index] = family_level
                reasons[index] = "sibling_family"

    for index in range(total):
        if levels[index] is None:
            levels[index] = fallback
            reasons[index] = "default"

    return [{
        "block_id": parsed[index][0].get("block_id"),
        "level": int(levels[index]),
        "kind": kinds[index],
        "basis": reasons[index],
    } for index in range(total)]
