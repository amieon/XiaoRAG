"""纯代码题面搜索范围判定（AdaNav 范围路由思想内建版）：交付形式与搜索范围解耦。

三档范围（全部只读题面文本，不读金标/answer_spec，不调用 LLM）：
- specific：题面给出可直接定位的精确锚点——显式页码（pages 表达式）、编号章节/单元
  （Unit 8、units 4, 5, and 6、Section 3.2、Appendix C）或编号图表（Figure 3、Table 2）。
  接线策略（见 service.py _apply_search_scope_to_context）：
  * page_range + list：沿用 v6.8 页码锁整页包（explicit_page_scope 支持英文数词、or、to page N 等完整消费）；
  * page_range + count/普通题：不挂 40k 整页包、不硬删证据行，只按文档页码偏移换算后做页内软优先 + 页码提醒；
  * section_unit / figure_table + 非 list（count/普通题）：定位锚点单元注入并软优先，锚点页数 1~8 页时挂局部整页包
    （不设 scope_locked_pages 硬过滤，避免误删跨页基线证据），图表类同步交付锚点页原图并附范围提醒；
    定位不到锚点页时完全回退 v6.8 基线行为；
  * section_unit / figure_table + list：保持 v6.8 全局枚举整页包不变，避免干扰已稳定得分的清单题。
- local：无精确编号锚点，但题面出现局部容器词（in the figure / in the appendix / table of contents 等）。
  仅记录 trace，检索、整页包与提示词全部保持 v6.8 基线不变（绝不据此硬过滤页码，保护描述性指代与无编号文档）。
- global：其余所有题（默认兜底）。上下文、检索与视图 100% 保持原有链路行为不变。

护栏：
- 剥离格式示例（for example / e.g. / 引号示例 / 输出格式说明尾巴）后再提锚点，避免把示例里的
  "Chapter 1" 当成范围锁（如 "Which chapters... formatted as ['Chapter 1']" 仍是 global）；
- 锚点列表要求完整消费，支持 "Unit 1 and Unit 2"、"Figure 5 and Figure 6"、"Table 1-1"；
  遇到未消费的半截编号并列（如 "units 4, 5, or 7" 中的多余残留）返回子集拒绝守卫；
- 排除 "excluding the Appendix" 这类把附录当排除项的句子，不误判为附录范围；
- 页码复用 explicit_page_scope（不锁 "Starting from page 62" 这类只有起点的句子）。
"""
from __future__ import annotations

import re
from typing import Any, Mapping, Sequence

from .page_labels import explicit_page_scope

_SEARCH_SCOPE_VERSION = "search-scope.v1"

_PAREN_EXAMPLE_RE = re.compile(r"\([^()]*(?:for\s+example|for\s+instance|e\.g\.)\b[^()]*\)", re.IGNORECASE)
_QUOTED_RE = re.compile(r"'[^'\n]{1,200}'|\"[^\"\n]{1,200}\"")
_FORMAT_TAIL_RE = re.compile(
    r"\b(?:your\s+answer\s+should|the\s+answer\s+shall|the\s+answer\s+should|please\s+write|please\s+give|write\s+your\s+answer)\b",
    re.IGNORECASE,
)

_FIG_KIND_MAP = {
    "fig": "figure", "fig.": "figure", "figure": "figure", "figures": "figure",
    "table": "table", "tables": "table",
    "chart": "chart", "charts": "chart",
    "exhibit": "exhibit", "exhibits": "exhibit",
}
_SEC_KIND_MAP = {
    "unit": "unit", "units": "unit",
    "section": "section", "sections": "section",
    "chapter": "chapter", "chapters": "chapter",
    "appendix": "appendix", "appendices": "appendix",
}
_SEC_DISPLAY = {"unit": "Unit", "section": "Section", "chapter": "Chapter", "appendix": "Appendix"}
_FIG_DISPLAY = {"figure": "Figure", "table": "Table", "chart": "Chart", "exhibit": "Exhibit"}

_FIG_HEADER_RE = re.compile(r"\b(figures?|fig\.?|tables?|charts?|exhibits?)\s*(?=\d)", re.IGNORECASE)
_SEC_HEADER_RE = re.compile(r"\b(units?|sections?|chapters?|appendices?|appendix)\s+(?=[0-9A-Za-z])", re.IGNORECASE)

_GLOBAL_FORCE_RE = re.compile(
    r"\b(?:in\s+the\s+(?:whole|entire)\b|throughout\s+the\s+(?:document|report|paper|slides)|"
    r"all\s+(?:chapters|sections|pages)\s+(?:in|of)\s+the\s+(?:document|report|paper))\b",
    re.IGNORECASE,
)

_CONTAINER_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bin\s+this\s+(figure|chart|table|photo|image|diagram|picture)\b", re.I), "题面指定容器（this figure/chart/table）"),
    (re.compile(r"\bin\s+the\s+(figure|chart|table|photo|image|diagram|picture)\b", re.I), "题面指定容器（in the figure/chart/table/photo/image）"),
    (re.compile(r"\bin\s+the\s+table\s+of\s+contents\b", re.I), "目录范围（table of contents）"),
    (re.compile(r"\bappendix\b(?!\s*(?:\d|[A-Z](?![a-z])))", re.I), "附录范围（appendix）"),
    (re.compile(r"\bin\s+the\s+slide\s+that\s+includes\b", re.I), "题面指定标题的幻灯片（slide that includes...）"),
)

# 代码词法：点分多级码 3.2 / 字母后缀码 3b / 纯数字 / 单字母（Appendix C）
_ANCHOR_CODE_RE = re.compile(r"\d+(?:\.\d+)+[A-Za-z]?|\d+[A-Za-z]|\d+|[A-Za-z](?![A-Za-z0-9])")


def _clean_anchor_text(question: str) -> str:
    text = question
    for _ in range(3):
        new_text = _PAREN_EXAMPLE_RE.sub(" ", text)
        if new_text == text:
            break
        text = new_text
    text = _QUOTED_RE.sub(" ", text)
    m = _FORMAT_TAIL_RE.search(text)
    if m:
        text = text[:m.start()]
    return text


def _parse_anchor_items_after(
    text: str, start: int, initial_kind: str, *, kind_map: dict[str, str], max_codes: int = 12,
) -> tuple[list[dict[str, str]], int, bool] | None:
    """从 start 位置消费编号列表；返回 (anchors, end_pos, complete) 或 None（首项即非法/半截）。"""
    keyword_re = (
        re.compile(r"^\s*(?:figures?|fig\.?|tables?|charts?|exhibits?)\s*", re.I)
        if kind_map is _FIG_KIND_MAP else
        re.compile(r"^\s*(?:units?|sections?|chapters?|appendices?|appendix)\s+", re.I)
    )

    def parse_one(pos: int, cur_kind: str) -> tuple[list[dict[str, str]], int, str] | None:
        p = pos
        while p < len(text) and text[p].isspace():
            p += 1
        # 允许显式重复类型词（如 "Unit 1 and Unit 2"、"Figure 3 or Table 4"）
        km = keyword_re.match(text[p:])
        if km:
            kw = km.group(0).strip().lower()
            cur_kind = kind_map.get(kw, cur_kind)
            p += km.end()
        m = _ANCHOR_CODE_RE.match(text, p)
        if not m:
            return None
        tok = m.group(0)
        if not tok[0].isdigit() and not tok.isupper():
            # 单字母代码必须大写（排除 "chapter a book" 的冠词 a）
            return None
        end = m.end()
        # 检查区间 N-M / N to M（仅当两端都是纯整数、跨度 2~8 且递增时按区间展开；否则整段连字符作为层级标签如 1-1）
        rest_after = text[end:]
        rm = re.match(r"\s*(?:[-–—]|to\b)\s*(\d{1,3})(?![\d.])", rest_after, re.I)
        if rm and tok.isdigit():
            b = int(rm.group(1))
            a = int(tok)
            if b > a and b - a <= 8:
                codes = [str(x) for x in range(a, b + 1)]
                return ([{"kind": cur_kind, "code": c} for c in codes], end + rm.end(), cur_kind)
            if "-" not in tok and b <= a:
                # 如 Table 1-1：把 a-b 整体作为层级编号标签（要求中间确实是连字符而非空格）
                hm = re.match(r"\s*([-–—])\s*(\d{1,3})(?![\d.])", rest_after)
                if hm:
                    label = f"{tok}-{hm.group(2)}"
                    return ([{"kind": cur_kind, "code": label}], end + hm.end(), cur_kind)
        return ([{"kind": cur_kind, "code": tok}], end, cur_kind)

    items: list[dict[str, str]] = []
    first = parse_one(start, initial_kind)
    if first is None:
        return None
    items.extend(first[0])
    cur_kind = first[2]
    pos = first[1]

    while len(items) < max_codes:
        ws_end = pos
        while ws_end < len(text) and text[ws_end].isspace():
            ws_end += 1
        sep_end = None
        ch = text[ws_end:ws_end + 1]
        if ch in (",", "&"):
            sep_end = ws_end + 1
            m_and = re.match(r"\s*(?:and|or)\b", text[sep_end:], re.I)
            if m_and:
                sep_end += m_and.end()
        else:
            m_sep = re.match(r"\s*(?:and|or)\b", text[pos:], re.I)
            if m_sep:
                sep_end = pos + m_sep.end()
        if sep_end is None:
            break
        nxt = parse_one(sep_end, cur_kind)
        if nxt is None:
            # 分隔符后不是新编号（如 "units 4, 5, and quizzes"）：停在分隔符前，且标记半截风险交给外层守卫
            break
        items.extend(nxt[0])
        cur_kind = nxt[2]
        pos = nxt[1]
        if len(items) > max_codes:
            return None

    # 半截残留守卫：紧跟未消费的带数字并列/区间连接符（如 ", 7"、"or 8"），说明编号列表没吃全，拒绝返回子集
    rest = text[pos:]
    if re.match(r"^\s*(?:,|&|and\b|or\b|to\b|[-–—])\s*(?:\w+\s+){0,2}\d", rest, re.I):
        return None
    return items[:max_codes], pos, True


def _dedup_labels(items: list[dict[str, str]]) -> list[dict[str, str]]:
    seen: set[tuple[str, str]] = set()
    out: list[dict[str, str]] = []
    for it in items:
        k = (it["kind"], it["code"])
        if k not in seen:
            seen.add(k)
            out.append(it)
    return out


def detect_search_scope(question: Any) -> dict[str, Any]:
    """判定题面搜索范围；纯代码确定性输出，不修改输入，不读任何金标字段。"""
    result: dict[str, Any] = {
        "schema_version": _SEARCH_SCOPE_VERSION,
        "scope": "global",
        "kind": "global_default",
        "pages": [],
        "section_anchors": [],
        "figure_anchors": [],
        "scope_note": "",
    }
    if not isinstance(question, str) or not question.strip():
        return result

    pages = explicit_page_scope(question)
    clean_text = _clean_anchor_text(question)

    # 1. 显式页码锚点（最高优先）
    if pages:
        result.update({
            "scope": "specific", "kind": "page_range", "pages": list(pages),
            "scope_note": f"指定页码 pages {list(pages)}",
        })
        return result

    # 2. 编号图表 / 编号章节单元锚点（先收集全题所有命中点，支持跨句多锚点，但必须通过完整消费守卫）
    fig_anchors: list[dict[str, str]] = []
    for m in _FIG_HEADER_RE.finditer(clean_text):
        raw_kw = m.group(1).lower()
        kind = _FIG_KIND_MAP.get(raw_kw, "figure")
        parsed = _parse_anchor_items_after(
            clean_text, m.end(), kind, kind_map=_FIG_KIND_MAP,
        )
        if parsed is not None:
            fig_anchors.extend(parsed[0])
    fig_anchors = _dedup_labels(fig_anchors)

    sec_anchors: list[dict[str, str]] = []
    for m in _SEC_HEADER_RE.finditer(clean_text):
        kw = m.group(1).lower()
        kind = _SEC_KIND_MAP[kw]
        parsed = _parse_anchor_items_after(
            clean_text, m.end(), kind, kind_map=_SEC_KIND_MAP,
        )
        if parsed is not None:
            sec_anchors.extend(parsed[0])
    sec_anchors = _dedup_labels(sec_anchors)

    if sec_anchors:
        labels = [f"{_SEC_DISPLAY[a['kind']]} {a['code']}" for a in sec_anchors]
        result.update({
            "scope": "specific", "kind": "section_unit",
            "section_anchors": sec_anchors, "figure_anchors": fig_anchors,
            "scope_note": "指定章节/单元 " + "、".join(labels[:8]),
        })
        return result
    if fig_anchors:
        labels = [f"{_FIG_DISPLAY[a['kind']]} {a['code']}" for a in fig_anchors]
        result.update({
            "scope": "specific", "kind": "figure_table",
            "figure_anchors": fig_anchors, "section_anchors": [],
            "scope_note": "指定图表 " + "、".join(labels[:8]),
        })
        return result

    # 3. 局部容器范围（无编号但明确限定容器，且题面无全篇强制词）
    if not _GLOBAL_FORCE_RE.search(question):
        for pat, note in _CONTAINER_PATTERNS:
            for m in pat.finditer(question):
                prefix = question[:m.start()]
                # "excluding the Appendix" / "other than the appendix" 是排除附录，不是限定在附录
                if note.startswith("附录范围") and re.search(
                    r"(?:excluding|exclude|except|outside|other\s+than)\s+(?:the\s+)?$", prefix, re.I,
                ):
                    continue
                result.update({"scope": "local", "kind": "container", "scope_note": note})
                return result

    return result


# ---------------------------------------------------------------------------
# 锚点定位器（纯函数、0 LLM）：只在章节标题（title_path）与图注/表注首行中匹配，
# 绝不匹配正文里的 "see Figure 3" 这类引用句，避免把引用页当成图表所在页。
# ---------------------------------------------------------------------------

_SEC_LOCATE_KW: dict[str, str] = {
    "unit": r"units?",
    "section": r"sections?",
    "chapter": r"chapters?",
    "appendix": r"(?:appendices|appendix)",
}
_FIG_LOCATE_KW: dict[str, str] = {
    "figure": r"(?:figures?|fig\.)",
    "table": r"tables?",
    "chart": r"charts?",
    "exhibit": r"exhibits?",
}


def _code_boundary_pattern(code: str) -> str:
    # 码后不允许紧跟字母/数字，也不允许紧跟 -数字（防 Unit 1 误中 Unit 10 / Units 1-8）；
    # 允许 "."（Unit 4 可命中其子节 Unit 4.1）、空格、冒号、括号或行尾。
    return re.escape(str(code)) + r"(?![A-Za-z0-9]|[-–—]\d)"


def _sec_heading_re(kind: str, code: str) -> re.Pattern[str]:
    kw = _SEC_LOCATE_KW.get(kind, _SEC_LOCATE_KW["section"])
    return re.compile(rf"^\s*{kw}\s*[:.#]?\s*{_code_boundary_pattern(code)}", re.IGNORECASE)


def _fig_caption_re(kind: str, code: str) -> re.Pattern[str]:
    kw = _FIG_LOCATE_KW.get(kind, _FIG_LOCATE_KW["figure"])
    # 兼容 "Figure 3." / "Figure 3:" / "Fig. 3" / "Table 1-1" 等图注表注起始写法
    return re.compile(rf"^\s*{kw}\s*(?:[:.#]|\s)\s*{_code_boundary_pattern(code)}", re.IGNORECASE)


def _unit_tp_strings(unit: Mapping[str, Any]) -> list[str]:
    tp = unit.get("title_path")
    if not isinstance(tp, list):
        return []
    return [s.strip() for s in tp if isinstance(s, str) and s.strip()]


def _unit_pages_int(unit: Mapping[str, Any]) -> list[int]:
    ps = unit.get("page_numbers")
    if not isinstance(ps, list):
        return []
    return sorted({p for p in ps if type(p) is int and p > 0})


def _first_body_line(unit: Mapping[str, Any]) -> str:
    body = unit.get("body_text")
    if not isinstance(body, str):
        return ""
    for line in body.splitlines():
        if line.strip():
            return line.strip()
    return ""


def locate_section_anchors(
    units: Any, section_anchors: Sequence[Mapping[str, str]],
) -> dict[str, Any]:
    """按 title_path 标题定位编号章节/单元；只处理 schema_version == retrieval-unit.v1 的主知识单元。"""
    anchors = [
        a for a in (section_anchors or [])
        if isinstance(a, Mapping) and isinstance(a.get("code"), str) and a.get("code")
    ]
    if not anchors:
        return {"unit_ids": [], "pages": [], "tier1_pages": []}

    matchers = [
        (_sec_heading_re(str(a.get("kind") or "section"), str(a["code"])))
        for a in anchors
    ]
    tier1_uids: set[str] = set()
    tier2_uids: set[str] = set()
    for u in units or ():
        if not isinstance(u, Mapping) or u.get("schema_version") != "retrieval-unit.v1":
            continue
        uid = u.get("unit_id")
        if not isinstance(uid, str) or not uid:
            continue
        tp = _unit_tp_strings(u)
        if not tp:
            continue
        if any(r.search(tp[-1]) for r in matchers):
            tier1_uids.add(uid)
        elif any(any(r.search(seg) for r in matchers) for seg in tp[:-1]):
            tier2_uids.add(uid)

    def pages_of(uids: set[str]) -> set[int]:
        out: set[int] = set()
        for u in units or ():
            if isinstance(u, Mapping) and u.get("unit_id") in uids:
                out.update(_unit_pages_int(u))
        return out

    # 为了按页码、单元号稳定排序，收集 (min_page, uid) 排序
    uid_pages: dict[str, list[int]] = {}
    for u in units or ():
        if isinstance(u, Mapping) and isinstance(u.get("unit_id"), str):
            uid_pages[u["unit_id"]] = _unit_pages_int(u)

    def ordered(uids: set[str]) -> list[str]:
        return sorted(uids, key=lambda x: (uid_pages.get(x) or [10**9], x))

    t1_pages = pages_of(tier1_uids)
    t2_pages = pages_of(tier2_uids)
    chosen_pages = sorted(t1_pages or t2_pages)
    chosen_uids = ordered(tier1_uids) + [u for u in ordered(tier2_uids) if u not in tier1_uids]
    return {"unit_ids": chosen_uids, "pages": chosen_pages, "tier1_pages": sorted(t1_pages)}


def locate_figure_table_anchors(
    units: Any, figure_anchors: Sequence[Mapping[str, str]],
) -> dict[str, Any]:
    """按图注/表注首行或末级标题定位编号图表所在页（不扫描正文引用句）。"""
    anchors = [
        a for a in (figure_anchors or [])
        if isinstance(a, Mapping) and isinstance(a.get("code"), str) and a.get("code")
    ]
    base_result: dict[str, Any] = {"unit_ids": [], "pages": [], "fallback_pages": []}
    if not anchors:
        return base_result

    main_matchers: list[re.Pattern[str]] = []
    fb_matchers: list[re.Pattern[str]] = []
    for a in anchors:
        kind = str(a.get("kind") or "figure")
        code = str(a["code"])
        main_matchers.append(_fig_caption_re(kind, code))
        # chart 图注常写作 "Figure X"，主匹配找不到时回退 figure 前缀再试一次
        if kind == "chart":
            fb_matchers.append(_fig_caption_re("figure", code))

    unit_list = [
        u for u in (units or ())
        if isinstance(u, Mapping) and u.get("schema_version") == "retrieval-unit.v1"
        and isinstance(u.get("unit_id"), str) and u.get("unit_id")
    ]
    pages_by_uid = {u["unit_id"]: _unit_pages_int(u) for u in unit_list}

    def run(matchers: list[re.Pattern[str]]) -> tuple[list[str], list[int]]:
        t1: set[str] = set()
        t2: set[str] = set()
        for u in unit_list:
            uid = u["unit_id"]
            tp = _unit_tp_strings(u)
            first_line = _first_body_line(u)
            last_tp = tp[-1] if tp else ""
            hit_t1 = bool(
                (first_line and any(r.search(first_line) for r in matchers))
                or (last_tp and any(r.search(last_tp) for r in matchers))
            )
            if hit_t1:
                t1.add(uid)
            elif tp and any(any(r.search(seg) for r in matchers) for seg in tp[:-1]):
                t2.add(uid)

        def sort_key(x: str) -> tuple[int, str]:
            ps = pages_by_uid.get(x) or []
            return (ps[0] if ps else 10**9, x)

        ordered = sorted(t1, key=sort_key) + [x for x in sorted(t2, key=sort_key) if x not in t1]
        chosen_pages = {p for uid in (t1 or t2) for p in pages_by_uid.get(uid, [])}
        return ordered, sorted(chosen_pages)

    ordered_main, pages = run(main_matchers)
    if not ordered_main and fb_matchers:
        fb_ordered, fb_pages = run(fb_matchers)
        return {
            "unit_ids": fb_ordered, "pages": fb_pages, "fallback_pages": fb_pages,
        }

    return {"unit_ids": ordered_main, "pages": pages, "fallback_pages": []}
