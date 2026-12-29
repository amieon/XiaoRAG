"""v6.8 页码与图表视图辅助纯函数（默认不启用，不读取任何金标/answer_spec 字段）。

包含四个通用能力：
1. explicit_page_scope：从题面解析显式页码限定（如 "on pages 10 and 11"），供整页扩展锁定范围。
2. build_footer_page_label_index / apply_footer_page_labels_to_view：
   从版面解析 document.json 中页脚区的真实页码块提取 printed_page_numbers（支持罗马数字页码），
   替代全局线性偏移产生的负数/错位页码估算。
3. visual_figure_question / figure_caption_priority：
   识别图表视觉外观类问题，并给含图题（caption）且与题面视觉词相关的页更高装填优先级。
"""
from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any, Iterable, Mapping


# 显式页码范围解析：完整消费页码表达式，绝不返回半截子集（半截解析曾会把未解析页从范围锁中踢掉）。
_PAGE_NUM_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
    "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20,
}
_NUM_ALT = r"(?:\d{1,4}|twenty|nineteen|eighteen|seventeen|sixteen|fifteen|fourteen|thirteen|twelve|eleven|ten|nine|eight|seven|six|five|four|three|two|one)"
_STRICT_SCOPE_START_RE = re.compile(
    rf"\b(?:on|in|according\s+to)\s+pages?\s+(?={_NUM_ALT}(?![\d.A-Za-z]))"
    rf"|\bfrom\s+pages?\s+(?={_NUM_ALT}(?![\d.A-Za-z])\s*(?:to\b|[-–—]))",
    re.IGNORECASE,
)
_STRICT_TOKEN_RE = re.compile(
    rf"\s*(?:(?P<page>pages?)\b|(?P<and>and)\b|(?P<or>or)\b|(?P<to>to)\b|(?P<dash>[-–—])|(?P<sep>[,&])|(?P<num>{_NUM_ALT})(?![\d.A-Za-z]))",
    re.IGNORECASE,
)
_STRICT_TAIL_UNCONSUMED_RE = re.compile(
    rf"^\s*(?:(?:[,&]|and\b|or\b|to\b|[-–—])\s*(?:pages?\s+)?{_NUM_ALT}\b|{_NUM_ALT}\b|[.,]\s*\d)",
    re.IGNORECASE,
)


def _strict_page_tokens(text: str) -> tuple[list[tuple[str, str]], list[int]]:
    tokens: list[tuple[str, str]] = []
    ends: list[int] = []
    pos = 0
    n = len(text)
    while pos < n:
        m = _STRICT_TOKEN_RE.match(text, pos)
        if not m or m.end() == pos:
            break
        kind = m.lastgroup or ""
        tokens.append((kind, m.group(kind)))
        ends.append(m.end())
        pos = m.end()
    return tokens, ends


def _parse_page_num(raw: str) -> int | None:
    t = raw.strip().lower()
    if t.isdigit():
        v = int(t)
        return v if v > 0 else None
    return _PAGE_NUM_WORDS.get(t)


def _parse_strict_page_expression(question: str, max_pages: int) -> list[int] | None:
    m = _STRICT_SCOPE_START_RE.search(question)
    if not m:
        return None
    tail = question[m.end():]
    tokens, token_ends = _strict_page_tokens(tail)
    if not tokens:
        return None

    # 文法：expr := item (sep item)*；item := PAGE? NUM ((dash|to) PAGE? NUM)?；
    # sep := (','|'&') (AND)? | AND（支持 "10, 11, and 12"、"10 & 11"、"10 and page 11"、"10 to page 12"、"page three"）。
    items: list[tuple[int, int]] = []
    pos = 0

    def parse_item(i: int) -> tuple[tuple[int, int], int] | None:
        if i < len(tokens) and tokens[i][0] == "page":
            i += 1
        if i >= len(tokens) or tokens[i][0] != "num":
            return None
        a = _parse_page_num(tokens[i][1])
        i += 1
        if a is None:
            return None
        if i < len(tokens) and tokens[i][0] in ("dash", "to"):
            i += 1
            if i < len(tokens) and tokens[i][0] == "page":
                i += 1
            if i >= len(tokens) or tokens[i][0] != "num":
                return None
            b = _parse_page_num(tokens[i][1])
            i += 1
            if b is None:
                return None
            return (a, b), i
        return (a, a), i

    def parse_sep(i: int) -> int | None:
        if i >= len(tokens):
            return None
        t = tokens[i][0]
        if t in ("and", "or"):
            return i + 1
        if t == "sep":
            j = i + 1
            if tokens[i][1] == "," and j < len(tokens) and tokens[j][0] in ("and", "or"):
                j += 1
            return j
        return None

    first = parse_item(0)
    if first is None:
        return None
    items.append(first[0])
    pos = first[1]
    while True:
        sep_end = parse_sep(pos)
        if sep_end is None:
            break
        nxt = parse_item(sep_end)
        if nxt is None:
            break
        items.append(nxt[0])
        pos = nxt[1]

    # 残留安全检查：若紧跟未消费的数字/数词或带数字连接符（如 "or 12"、", 13"、"12"、"12.5"），
    # 说明只解析了半截，宁可返回 None 不锁定，也绝不返回漏页子集。
    consumed_end = token_ends[pos - 1] if 0 < pos <= len(token_ends) else 0
    if _STRICT_TAIL_UNCONSUMED_RE.match(tail[consumed_end:]):
        return None

    out: list[int] = []
    for a, b in items:
        lo, hi = min(a, b), max(a, b)
        if hi - lo + 1 > max_pages:
            return None
        for p in range(lo, hi + 1):
            if p not in out:
                out.append(p)
        if len(out) > max_pages:
            return None
    return out or None

_ROMAN_PAGE_VALUES = frozenset({
    "i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x",
})


def explicit_page_scope(question: Any, *, max_pages: int = 12) -> list[int] | None:
    """解析题面显式限定的物理页码列表（如 "on pages 10 and 11" -> [10, 11]）。

    匹配介词 on/in/according to/from 后的 pages 数字或英文数词（one~twenty）表达式，完整消费从句
    （支持牛津逗号、&、or、to 区间含 to page N、重复 page）；若残留未消费数字或带数字连接符（如 "or 12"、"12.5"）、
    页数超过 max_pages（如 pages 1-200）、页码 <=0 或解析失败，一律返回 None 不锁定，绝不返回半截子集。
    全部输入仅为题面文本。
    """
    if not isinstance(question, str) or not question.strip() or type(max_pages) is not int or max_pages < 1:
        return None
    return _parse_strict_page_expression(question, max_pages)


def _normalize_footer_label(raw: Any) -> str | None:
    if not isinstance(raw, str):
        return None
    s = raw.strip()
    if not s or len(s) > 16:
        return None
    m = re.fullmatch(r"(\d{1,4})", s)
    if m:
        return str(int(m.group(1)))
    m = re.fullmatch(r"[Pp]\.?\s*(\d{1,4})", s)
    if m:
        return str(int(m.group(1)))
    m = re.fullmatch(r"(?i:page)\s+(\d{1,4})", s)
    if m:
        return str(int(m.group(1)))
    low = s.lower()
    if low in _ROMAN_PAGE_VALUES:
        return low
    return None


def extract_page_footer_label(page: Mapping[str, Any]) -> str | None:
    """从单页解析块中提取页脚印刷页码标签（纯数字或罗马数字），有歧义时返回 None。"""
    if not isinstance(page, Mapping):
        return None
    height = page.get("height")
    if not isinstance(height, (int, float)) or height <= 0:
        return None
    blocks = page.get("blocks")
    if not isinstance(blocks, list):
        return None

    strict_labels: set[str] = set()
    loose_labels: set[str] = set()
    for b in blocks:
        if not isinstance(b, Mapping):
            continue
        bb = b.get("bbox")
        if not isinstance(bb, (list, tuple)) or len(bb) != 4:
            continue
        try:
            x1, y1, x2, y2 = (float(v) for v in bb)
        except (TypeError, ValueError):
            continue
        if y2 <= y1:
            continue
        label = _normalize_footer_label(b.get("text"))
        if label is None:
            continue
        btype = str(b.get("block_type") or "")
        bheight = y2 - y1
        if btype == "number" and y1 >= height * 0.85 and bheight <= height * 0.08:
            strict_labels.add(label)
        if y1 >= height * 0.92 and bheight <= height * 0.05:
            loose_labels.add(label)

    chosen = strict_labels or loose_labels
    if len(chosen) == 1:
        return next(iter(chosen))
    return None


def _document_json_paths(vision_page_root: Path, wanted: set[str]) -> dict[str, Path]:
    """在 parsed/documents 下定位 document_id -> results/document.json 路径（优先读小 manifest 加速）。"""
    found: dict[str, Path] = {}
    if not vision_page_root.is_dir():
        return found
    try:
        subs = sorted(p for p in vision_page_root.iterdir() if p.is_dir())
    except OSError:
        return found
    for sub in subs:
        if not wanted.difference(found.keys()):
            break
        dj = sub / "results" / "document.json"
        if not dj.is_file():
            continue
        doc_id: str | None = None
        mj = sub / "manifest.json"
        if mj.is_file():
            try:
                meta = json.loads(mj.read_text(encoding="utf-8"))
                if isinstance(meta, Mapping) and isinstance(meta.get("document_id"), str):
                    doc_id = meta["document_id"]
            except (OSError, ValueError):
                doc_id = None
        if doc_id is None or doc_id not in wanted:
            try:
                head = json.loads(dj.read_text(encoding="utf-8"))
                if isinstance(head, Mapping) and isinstance(head.get("document_id"), str):
                    doc_id = head["document_id"]
            except (OSError, ValueError):
                continue
        if doc_id in wanted and doc_id not in found:
            found[doc_id] = dj
    return found


def build_footer_page_label_index(
    vision_page_root: str | Path | None, document_ids: Iterable[str],
) -> dict[str, dict[int, str]]:
    """构建 {document_id: {physical_page_no: printed_label_str}}，异常安全降级为空。"""
    wanted = {str(d) for d in document_ids if isinstance(d, str) and d}
    if vision_page_root is None or not wanted:
        return {}
    root = Path(vision_page_root)
    try:
        paths = _document_json_paths(root, wanted)
    except Exception:
        return {}
    index: dict[str, dict[int, str]] = {}
    for doc_id, dj in paths.items():
        try:
            data = json.loads(dj.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        pages = data.get("pages") if isinstance(data, Mapping) else None
        if not isinstance(pages, list):
            continue
        doc_map: dict[int, str] = {}
        for p in pages:
            if not isinstance(p, Mapping):
                continue
            pn = p.get("page_no")
            if type(pn) is not int or pn < 1:
                continue
            lbl = extract_page_footer_label(p)
            if lbl is not None:
                doc_map[pn] = lbl
        if doc_map:
            index[doc_id] = doc_map
    return index


def apply_footer_page_labels_to_view(
    view: Mapping[str, Any], label_index: Mapping[str, Mapping[int, str]],
) -> tuple[dict[str, Any], dict[str, int]]:
    """把视图行中的 printed_page_numbers 修正为真实页脚标签；无可靠标签的行清除线性偏移估算值。

    仅在 page_numbers 中每一页都有真实页脚标签时写入 printed_page_numbers（保证多页一一对应），
    避免部分页缺失导致错位。返回 (新 view, 统计 dict)。
    """
    rows = view.get("evidence") if isinstance(view, Mapping) else None
    if not isinstance(rows, list):
        return dict(view), {"updated_rows": 0, "cleared_estimated_rows": 0}
    new_rows: list[Any] = []
    updated = 0
    cleared = 0
    for row in rows:
        if not isinstance(row, Mapping):
            new_rows.append(row)
            continue
        r = dict(row)
        doc_id = r.get("document_id")
        pages = r.get("page_numbers")
        labels_for_doc = label_index.get(doc_id) if isinstance(doc_id, str) else None
        has_all = (
            isinstance(pages, list) and bool(pages)
            and isinstance(labels_for_doc, Mapping)
            and all(type(p) is int and p in labels_for_doc for p in pages)
        )
        if has_all:
            new_printed = [labels_for_doc[p] for p in pages]
            if r.get("printed_page_numbers") != new_printed:
                updated += 1
            r["printed_page_numbers"] = new_printed
        elif "printed_page_numbers" in r:
            # 例如全局线性偏移 -8 把罗马数字目录页算成 -1/-5：无真实页脚标签时宁可不给也不误导。
            r.pop("printed_page_numbers", None)
            cleared += 1
        new_rows.append(r)
    out = dict(view)
    out["evidence"] = new_rows
    return out, {"updated_rows": updated, "cleared_estimated_rows": cleared}


_VISUAL_FIG_OBJECT_RE = re.compile(r"\b(?:figures?|charts?)\b", re.IGNORECASE)
_VISUAL_FIG_APPEARANCE_RE = re.compile(
    r"\b(?:line\s+plots?|line\s+charts?|bar\s+charts?|pie\s+charts?|scatter\s+plots?|"
    r"histograms?|curves?|graphs?|flow\s*charts?|diagrams?|heatmaps?|box\s+plots?)\b",
    re.IGNORECASE,
)

# 通用图表形态近义词族（用于图注与题面视觉对象的词干重叠打分，不含任何具体答案词）。
_FIG_TERM_FAMILIES: dict[str, tuple[str, ...]] = {
    "plot": ("plot", "curve", "graph"),
    "line": ("line", "curve", "trend"),
    "bar": ("bar", "histogram", "column"),
    "pie": ("pie", "donut", "proportion", "share"),
    "scatter": ("scatter",),
    "histogram": ("histogram", "distribution"),
    "curve": ("curve", "plot"),
    "graph": ("graph", "plot", "curve"),
    "diagram": ("diagram", "architecture", "structure", "flow"),
}

_CAPTION_LINE_RE = re.compile(
    r"(?m)^\s*(?:Figure|Fig\.|FIGURE)\s+(\d+)\s*[:.–—-]?\s+([A-Z][^\n]{4,140})"
)


def visual_figure_question(question: Any) -> bool:
    """题面是否属于「哪些图/图表具备某种视觉形态」（如 Which figures include line plots）。"""
    if not isinstance(question, str) or not question:
        return False
    return bool(_VISUAL_FIG_OBJECT_RE.search(question) and _VISUAL_FIG_APPEARANCE_RE.search(question))


def figure_caption_lines(page_text: Any) -> list[str]:
    """提取页内形如「Figure 6 Training loss curves...」的图题行（排除 Figure 5a, we... 正文引用）。"""
    if not isinstance(page_text, str) or not page_text:
        return []
    out: list[str] = []
    for m in _CAPTION_LINE_RE.finditer(page_text):
        title = m.group(2).strip()
        # 排除 “Figure 1 shows...” 这类以 shows/illustrates 等动词开头的正文句首引用。
        first_word = title.split()[0].lower().strip(",.:") if title.split() else ""
        if first_word in {"shows", "show", "illustrates", "illustrate", "depicts", "depict", "presents", "compare", "compares"}:
            continue
        out.append(f"Figure {m.group(1)} {title}")
    return out


def figure_caption_priority(question: Any, page_text: Any) -> tuple[int, int]:
    """候选页装填优先级：(是否有图题行, 图题与题面视觉词族的命中数)。同分由调用方稳定排序。"""
    captions = figure_caption_lines(page_text)
    if not captions:
        return (0, 0)
    q = str(question or "").lower()
    wanted_families: set[str] = set()
    for key, fam in _FIG_TERM_FAMILIES.items():
        if re.search(rf"\b{re.escape(key)}\b", q):
            wanted_families.update(fam)
    cap_text = " ".join(captions).lower()
    overlap = 0
    for term in wanted_families:
        if re.search(rf"\b{re.escape(term)}", cap_text):
            overlap += 1
    return (1, overlap)
