"""List／计数候选登记簿（跨轮笔记本）与交卷完备性核对。

设计边界：
- 只读取题面文本、模型审稿输出和已授权证据内容，绝不读取 answer_spec、金标格式或金标页码。
- 笔记由审稿模型在既有审稿调用中顺带输出（ledger_notes 字段），代码只做宽松清洗、去重合并、
  真实 evidence_id 溯源落地与视图保留，不另开模型调用来“记笔记”。
- 代码绝不直接改写答案文本、数字或数组元素；只在检测到高置信不一致且预算允许时，
  触发至多一次带明确疑点说明的回答器自我核对，并用非退化护栏决定是否采纳。
"""
from __future__ import annotations

import ast
from difflib import SequenceMatcher
import json
import re
from typing import Any, Mapping, Sequence


LEDGER_MODES = ("off", "on")
LEDGER_STATUSES = ("include", "unsure", "exclude")
MAX_LEDGER_ITEMS = 80
MAX_NOTES_PER_ROUND = 40
MAX_ITEM_VALUE_CHARS = 140
MAX_ITEM_NOTE_CHARS = 160


_LIST_INTENT_RE = re.compile(
    r"(\blist\b|\benumerate\b|\blisting\b"
    r"|\bwhat\s+are\b"
    r"|\bwhat\s+(?:models|types|kinds|names|titles|countries|companies|courses|chapters|sections|pages|steps|items|categories)\b"
    r"|\bwhat\s+(?:two|three|four|five|six|seven|eight|nine|ten|\d+)\s+[A-Za-z]{2,}s\b"
    r"|\bwhich\s+(?:pages|companies|models|countries|charts|tables|courses|sections|items|chapters|steps|types|units)\b"
    r"|列出(?:所有|全部|清单)|哪些|所有[^。？?\n]{0,12}(?:名称|标题|国家|公司))",
    re.IGNORECASE,
)
_COUNT_HOW_MANY_RE = re.compile(
    r"\bhow\s+many\s+(?!%|percent\b|percentage\b|millions\b|billions\b)|多少|几个|几项|几门|几条",
    re.IGNORECASE,
)
# 只认典型的总量询问句式 “What is the (total) number of ...”，天然排除
# phone number of / average number of / When did the number of / rate of number of 等非离散计数问法。
_NUMBER_OF_RE = re.compile(
    r"^\s*(?:what\s+is|what's|what\s+are)\s+the\s+(?:total\s+)?number\s+of\b",
    re.IGNORECASE,
)
_PAGE_LABEL_QUESTION_RE = re.compile(r"\bpages?\b|\bslides?\b|\bindex\b|页码|第.{0,4}页", re.IGNORECASE)
_PAGE_VALUE_RE = re.compile(r"^([pP])?\s*(\d{1,4})$")
_EVIDENCE_ID_RE = re.compile(r"^ev_[A-Za-z0-9_-]+$")
_CITATION_RE = re.compile(r"\[ev_[A-Za-z0-9_-]+\]")

_REFUSAL_RES = tuple(
    re.compile(pat, re.IGNORECASE)
    for pat in (
        r"^\s*not\s+(?:answerable|applicable)\b",
        r"\bcannot\s+(?:be\s+)?(?:determin|answer|find|identify)",
        r"\bcan'?t\s+(?:find|determin|answer|identify)",
        r"\b(?:does\s+not|do\s+not)\s+(?:provide|contain|mention|specify|give|list|have)\b",
        r"\bunable\s+to\s+(?:find|determin|answer|identify)",
        r"\binsufficient\s+(?:evidence|information|data)",
        r"\bno\s+(?:information|data|evidence|matching\s+\w+)\s+(?:is\s+|are\s+)?(?:available|provided|found|about|on|for)",
        r"\bnot\s+(?:mentioned|specified|provided|available|given|included|listed)\b",
        r"无法回答|无法确定|未能找到|未提供|未提及|未列出|证据不足|不足以回答",
    )
)


def ledger_question_intent(question: str) -> str | None:
    """从题面文本判断是否为列举（list）或计数（count）任务；非此类返回 None。

    注意题面同时含 how many 与 List all（如“多少页？以列表给出”）时归为 list，
    因为要求的最终交付物是列表而非单个整数。纯代码正则，不读任何金标字段。
    """
    if not isinstance(question, str) or not question.strip():
        return None
    q = question.strip()
    if _LIST_INTENT_RE.search(q):
        return "list"
    if re.search(r"\bhow\s+many\s+more\b[^?]{0,80}\bin\s+(?:millions?|billions?)\b", q, re.IGNORECASE):
        return None
    if _COUNT_HOW_MANY_RE.search(q):
        return "count"
    if _NUMBER_OF_RE.search(q):
        return "count"
    return None


def is_refusal_text(text: Any) -> bool:
    """判断一段去掉引用后的答案文本是否为拒答句（而非 0、数值或含否定词的正面答案）。"""
    if not isinstance(text, str):
        return False
    clean = _CITATION_RE.sub("", text).strip()
    if not clean:
        return True
    if _parse_string_list(clean):
        return False
    if re.fullmatch(r"\s*\d+(?:\.\d+)?\s*[%％]?\s*", clean):
        return False
    if len(clean) > 400:
        return False
    return any(pat.search(clean) for pat in _REFUSAL_RES)


_COVERAGE_UNCERTAINTY_PATTERNS = (
    r"only\s+(?:selected|part|partial|some)\b",
    r"covers?\s+only\s+(?:part|some)\b",
    r"cannot\s+(?:be\s+)?(?:determin\w*|confirm\w*|verif\w*)\s+(?:a\s+|the\s+)?(?:complete|full|exact|total)\b",
    r"complete\s+(?:list|inventory|count|coverage|scan|index|table\s+of\s+contents)\s+(?:is\s+|can\s+be\s+)?not\b",
    r"not\s+(?:a\s+)?(?:full|complete)\s+(?:inventory|scan|coverage|list)\b",
    r"(?:partial|incomplete)\s+(?:coverage|inventory|list|scan)\b",
    r"full\s+document\s+is\s+not\s+covered",
    r"cannot\s+rule\s+out\b",
    r"does\s+not\s+(?:cover|include)\s+an?\s*(?:complete|full)\b",
    r"lacks?\s+[^.\n]{0,40}\b(?:complete|full)\b[^.\n]{0,40}\b(?:inventory|list|content|coverage)\b",
    r"未(?:完整)?覆盖|只覆盖|仅覆盖|仅列出部分|只列出部分",
    r"缺少[^。\n]{0,20}(?:完整)?(?:清单|列表|目录)",
    r"没有(?:提供)?[^。\n]{0,15}完整(?:清单|列表|目录)",
    r"(?:完整|全部|全篇|全文)[^。\n]{0,12}(?:清单|列表|枚举)[^。\n]{0,8}(?:缺|未|不)",
    r"(?:无法|不能)确认[^。\n]{0,20}(?:完整|全部|所有|是否唯一|穷尽)",
    r"(?:不能|无法)排除[^。\n]{0,15}(?:其他|还有|遗漏)",
)
_COVERAGE_UNCERTAINTY_RE = re.compile(
    "|".join(f"(?:{p})" for p in _COVERAGE_UNCERTAINTY_PATTERNS), re.IGNORECASE,
)


def has_coverage_uncertainty(*texts: Any) -> bool:
    """判断答案/审稿理由是否属于『已找到部分证据、但因未扫全/不能确认穷尽而不敢下结论』。"""
    for text in texts:
        if isinstance(text, str) and text.strip():
            clean = _CITATION_RE.sub("", text)
            if _COVERAGE_UNCERTAINTY_RE.search(clean):
                return True
    return False


def _clean_note_value(raw: Any) -> str:
    if not isinstance(raw, str):
        return ""
    text = _CITATION_RE.sub("", raw)
    text = " ".join(text.split()).strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in {"'", '"'}:
        text = text[1:-1].strip()
    text = re.sub(r"^(?:[-*•]|\d+[.)])\s+", "", text).strip()
    if len(text) > MAX_ITEM_VALUE_CHARS:
        text = text[:MAX_ITEM_VALUE_CHARS].rstrip()
    return text


def _coerce_page(raw: Any) -> int | None:
    if type(raw) is int:
        return raw if 1 <= raw <= 100000 else None
    if isinstance(raw, str) and re.fullmatch(r"\s*\d{1,5}\s*", raw):
        val = int(raw.strip())
        return val if 1 <= val <= 100000 else None
    return None


def _coerce_status(raw: Any) -> str:
    if not isinstance(raw, str):
        return "unsure"
    s = raw.strip().casefold()
    if s in {"include", "included", "yes", "keep", "match", "valid", "符合", "纳入", "保留"}:
        return "include"
    if s in {"exclude", "excluded", "no", "drop", "reject", "rejectted", "rejected", "排除", "剔除"}:
        return "exclude"
    return "unsure"


def sanitize_ledger_notes(value: Any) -> dict[str, Any]:
    """宽松清洗审稿输出的 ledger_notes：绝不抛错、绝不触发契约纠错重试。"""
    if isinstance(value, Mapping):
        raw_items = value.get("items")
    elif isinstance(value, list):
        raw_items = value
    else:
        raw_items = []
    if not isinstance(raw_items, list):
        return {"items": []}

    cleaned: list[dict[str, Any]] = []
    for raw in raw_items[:MAX_NOTES_PER_ROUND * 5]:
        if len(cleaned) >= MAX_NOTES_PER_ROUND:
            break
        if not isinstance(raw, Mapping):
            continue
        item_value = _clean_note_value(raw.get("value"))
        if not item_value:
            continue
        eids: list[str] = []
        raw_eids = raw.get("evidence_ids")
        candidates: list[Any] = []
        if isinstance(raw.get("evidence_id"), str):
            candidates.append(raw["evidence_id"])
        if isinstance(raw_eids, list):
            candidates.extend(raw_eids)
        for cand in candidates:
            if isinstance(cand, str) and _EVIDENCE_ID_RE.fullmatch(cand.strip()) and cand.strip() not in eids:
                eids.append(cand.strip())
            if len(eids) >= 3:
                break
        note = " ".join(str(raw.get("note") or "").split())[:MAX_ITEM_NOTE_CHARS]
        cleaned.append({
            "value": item_value,
            "status": _coerce_status(raw.get("status")),
            "page": _coerce_page(raw.get("page")),
            "evidence_ids": eids,
            "note": note,
        })
    return {"items": cleaned}


def _is_asset_like_row(row: Mapping[str, Any]) -> bool:
    if row.get("record_type") == "asset":
        return True
    if row.get("evidence_origin") == "derived_asset_inventory_text":
        return True
    retrieval = row.get("retrieval")
    return isinstance(retrieval, Mapping) and retrieval.get("full_scan_kind") == "asset_inventory"


def _row_haystack(row: Mapping[str, Any]) -> str:
    parts: list[str] = []
    for key in ("body_text", "text", "search_text", "object_text", "subject"):
        val = row.get(key)
        if isinstance(val, str) and val:
            parts.append(val)
    tr = row.get("table_row")
    if isinstance(tr, Mapping):
        for cell in tr.get("cells") or []:
            if isinstance(cell, Mapping) and isinstance(cell.get("text"), str):
                parts.append(cell["text"])
    return " ".join(parts).casefold()


def _value_matches_haystack(value: str, haystack: str) -> bool:
    needle = value.strip().casefold()
    if not needle or len(re.sub(r"\W", "", needle)) < 2:
        return False
    if needle[0].isalnum() and needle[-1].isalnum():
        pattern = r"(?<![A-Za-z0-9])" + re.escape(needle) + r"(?![A-Za-z0-9])"
        return re.search(pattern, haystack) is not None
    return needle in haystack


def _norm_label(text: Any) -> str:
    """与官方评分的标签归一方向一致（小写、去首尾空白/引号/括号注释/多余空格），仅用于内部核对。"""
    s = str(text or "").lower().strip()
    s = re.sub(r"\s*\([^)]*\)", "", s).strip()
    s = re.sub(r"^['\"]|['\"]$", "", s).strip()
    return " ".join(s.split())


def _labels_match(a: Any, b: Any) -> bool:
    na, nb = _norm_label(a), _norm_label(b)
    if not na or not nb:
        return False
    if na == nb:
        return True
    if min(len(na), len(nb)) < 4:
        return False
    return SequenceMatcher(None, na, nb).ratio() >= 0.85


def _parse_string_list(clean_text: str) -> list[str] | None:
    if "[" not in clean_text or "]" not in clean_text:
        return None
    start = clean_text.find("[")
    end = clean_text.rfind("]")
    if end <= start:
        return None
    snippet = clean_text[start:end + 1]
    parsed: Any = None
    for loader in (json.loads, ast.literal_eval):
        try:
            parsed = loader(snippet)
            break
        except (ValueError, SyntaxError):
            continue
    if not isinstance(parsed, list):
        return None
    out: list[str] = []
    for item in parsed:
        if isinstance(item, (str, int, float)) and not isinstance(item, bool):
            out.append(str(item).strip())
        else:
            return None
    return [item for item in out if item]


class LedgerStore:
    """单个问题跨轮累积的候选登记簿（纯内存对象，随 run_turn 生命周期结束）。"""

    def __init__(self, *, question: str, intent: str) -> None:
        if intent not in {"list", "count"}:
            raise ValueError("ledger_store_intent_invalid")
        self.question = question
        self.intent = intent
        self.page_key_mode = bool(_PAGE_LABEL_QUESTION_RE.search(question or ""))
        self._items: dict[str, dict[str, Any]] = {}
        self.round_updates: list[dict[str, int]] = []

    def _key_for(self, value: str) -> tuple[str, Any]:
        m = _PAGE_VALUE_RE.fullmatch(value.strip())
        if self.page_key_mode and m:
            return ("page", int(m.group(2)))
        # 去重键只折叠大小写与连续空白、剥外层成对引号：不能删括号注释，
        # 否则 “Openness (2020)” 与 “Openness (2021)” 等不同条目会被误并成一项。
        text = " ".join(str(value or "").casefold().split()).strip()
        if len(text) >= 2 and text[0] == text[-1] and text[0] in {"'", '"'}:
            text = text[1:-1].strip()
        return ("val", text)

    def update_from_review(
        self, notes: Any, *, contexts: Sequence[Mapping[str, Any]], round_idx: int,
    ) -> dict[str, int]:
        sanitized = sanitize_ledger_notes(notes)
        raw_items = sanitized["items"]
        before_count = len(self._items)
        before_include = self.counts()["include"]

        known_rows: dict[str, Mapping[str, Any]] = {}
        row_order: list[str] = []
        row_haystacks: dict[str, str] = {}
        for ctx in contexts:
            if not isinstance(ctx, Mapping):
                continue
            for row in ctx.get("evidence") or []:
                if not isinstance(row, Mapping):
                    continue
                eid = row.get("evidence_id")
                if not isinstance(eid, str) or not eid or eid in known_rows:
                    continue
                known_rows[eid] = row
                row_order.append(eid)
                row_haystacks[eid] = _row_haystack(row)

        added_raw = 0
        for item in raw_items:
            key = self._key_for(item["value"])
            if key not in self._items and len(self._items) >= MAX_LEDGER_ITEMS:
                continue
            added_raw += 1

            grounded: list[str] = []
            for eid in item["evidence_ids"]:
                if eid in known_rows and eid not in grounded:
                    grounded.append(eid)
            # 用“页码匹配 + 原文包含该标签”在真实上下文里找支撑行，防止审稿给错或编造 evidence_id。
            if len(grounded) < 3:
                candidates = [
                    eid for eid in row_order
                    if not _is_asset_like_row(known_rows[eid])
                    and (item["page"] is None or item["page"] in (known_rows[eid].get("page_numbers") or []))
                    and _value_matches_haystack(item["value"], row_haystacks[eid])
                ]
                for eid in candidates:
                    if eid not in grounded:
                        grounded.append(eid)
                    if len(grounded) >= 3:
                        break
            # 页码兜底：该页的非卡片正文/表格行给一条可引用证据，确保该候选在最终视图中可被核对。
            if not grounded and item["page"] is not None:
                page_candidates = [
                    eid for eid in row_order
                    if not _is_asset_like_row(known_rows[eid])
                    and item["page"] in (known_rows[eid].get("page_numbers") or [])
                ]
                grounded.extend(page_candidates[:2])

            pages_set = {item["page"]} if type(item["page"]) is int else set()
            for eid in grounded:
                for pg in known_rows[eid].get("page_numbers") or []:
                    if type(pg) is int:
                        pages_set.add(pg)
            grounded = grounded[:4]
            pages_sorted = sorted(pages_set)[:8]

            if key not in self._items:
                self._items[key] = {
                    "value": item["value"],
                    "status": item["status"],
                    "pages": set(pages_sorted),
                    "evidence_ids": list(grounded),
                    "note": item["note"],
                    "first_round": round_idx,
                    "last_round": round_idx,
                }
            else:
                cur = self._items[key]
                cur["pages"] = set(sorted(cur["pages"] | set(pages_sorted))[:8])
                merged_eids = list(dict.fromkeys([*cur["evidence_ids"], *grounded]))[:4]
                cur["evidence_ids"] = merged_eids
                # 明确的 include / exclude 可以覆盖旧状态（含推翻先前误判）；
                # 含糊的 unsure 不会把已经明确判过 include / exclude 的条目降级。
                if item["status"] in {"include", "exclude"}:
                    cur["status"] = item["status"]
                    if item["note"]:
                        cur["note"] = item["note"]
                elif cur["status"] == "unsure":
                    cur["status"] = "unsure"
                    if item["note"]:
                        cur["note"] = item["note"]
                cur["last_round"] = round_idx

        self.round_updates.append({
            "round": int(round_idx),
            "notes_emitted": len(raw_items),
            "new_distinct_items": len(self._items) - before_count,
            "total_items": len(self._items),
            "include_count": self.counts()["include"],
            "include_delta": self.counts()["include"] - before_include,
        })
        return {
            "notes_emitted": len(raw_items),
            "new_distinct_items": len(self._items) - before_count,
        }

    def has_items(self) -> bool:
        return bool(self._items)

    def counts(self) -> dict[str, int]:
        out = {"include": 0, "unsure": 0, "exclude": 0}
        for item in self._items.values():
            out[item["status"]] = out.get(item["status"], 0) + 1
        return out

    def items_snapshot(self) -> list[dict[str, Any]]:
        status_rank = {"include": 0, "unsure": 1, "exclude": 2}
        indexed = list(enumerate(self._items.values()))
        indexed.sort(key=lambda pair: (
            status_rank.get(pair[1]["status"], 1),
            min(pair[1]["pages"]) if pair[1]["pages"] else 10**9,
            pair[0],
        ))
        return [{
            "value": it["value"],
            "status": it["status"],
            "pages": sorted(it["pages"]),
            "evidence_ids": list(it["evidence_ids"]),
            "note": it["note"],
            "first_round": it["first_round"],
            "last_round": it["last_round"],
        } for _, it in indexed]

    def evidence_ids_for_view(self, *, max_ids: int = 32) -> list[str]:
        """include 优先、unsure 其次的落地证据 ID（不含 exclude 干扰项证据）。"""
        ordered: list[str] = []
        snap = self.items_snapshot()
        for status in ("include", "unsure"):
            for it in snap:
                if it["status"] != status:
                    continue
                for eid in it["evidence_ids"]:
                    if eid not in ordered:
                        ordered.append(eid)
                        if len(ordered) >= max_ids:
                            return ordered
        return ordered

    def prompt_view(self, *, max_items: int = 50, max_chars: int = 3600) -> dict[str, Any]:
        snap = self.items_snapshot()
        compact: list[dict[str, Any]] = []
        for it in snap[:max_items]:
            row: dict[str, Any] = {
                "value": it["value"],
                "status": it["status"],
                "pages": it["pages"],
            }
            if it["evidence_ids"]:
                row["evidence_ids"] = it["evidence_ids"]
            if it["note"] and (it["status"] != "include"):
                row["note"] = it["note"][:100]
            compact.append(row)

        truncated = len(snap) > max_items
        while True:
            payload = {
                "schema": "candidate-ledger-view.v1",
                "note": "跨轮候选笔记本（工作记忆，非标准答案；请回 evidence 原文核对条件）",
                "include_count": self.counts()["include"],
                "items": compact,
                "truncated": truncated,
            }
            if len(json.dumps(payload, ensure_ascii=False)) <= max_chars or not compact:
                return payload
            compact.pop()
            truncated = True

    def audit_summary(self) -> dict[str, Any]:
        return {
            "intent": self.intent,
            "counts": self.counts(),
            "rounds": list(self.round_updates),
            "items": self.items_snapshot(),
        }


LEDGER_REVIEWER_EXTRA = (
    "候选笔记本规则（本题唯一允许新增的额外字段为 ledger_notes，优先级高于前文“不输出额外字段”）："
    "每次审稿 JSON 都必须带 \"ledger_notes\": {\"items\": [...]}，item 形如 "
    "{\"value\": \"短标签\", \"status\": \"include\", \"page\": 3, \"evidence_id\": \"ev_...\", \"note\": \"简短理由\"}。"
    "1）value 写题面真正要列/要数的那个对象本身：问公司名就写公司短名（如 IBM、ORACLE，不要写产品全名 IBM COGNOS）；"
    "问图表/章节名写原标题；问页码或幻灯片序号就写序号本身（如 \"4\" 或 \"p4\"，按题面示例格式），不要把页面标题或正文句子当 value；"
    "不要加 [ev_...] 标记或解释句。计数题尽量一个被数对象一条 item（便于去重计数）。"
    "2）status：include=已核对符合题面条件（年份/对象/范围/排除项）；exclude=明确不符（note 写违反哪条条件，防止重复误收）；unsure=相关但拿不准条件。"
    "3）【need_more 必须存笔记】status 为 need_more 时，正是要把本轮已找到的相关候选先存进笔记本留给下一轮，"
    "不要把已经看到的候选丢掉交空数组——只有当前证据里确实一个相关候选对象都没有时，items 才给 []。"
    "系统会自动跨轮合并去重；纠正先前误判时重发同 value 并给新 status 即可，不要用 unsure 覆盖已确认的 include。"
    "4）判 ready 时把所有支撑 include 的 evidence_id 放进 answer_evidence_ids；题面指定页码/章节/对象范围已核对、"
    "候选已确认就给 ready，不要因无法证明绝对穷尽而无限 need_more（只有题面指定范围明显未读完时才 need_more）。"
    "若已有多条明确 include 候选、仅因担心可能还有遗漏而不确定是否穷尽（尤其补搜之后），也优先给 ready 让回答器基于已确认项作答。"
)


# v6.8 审稿候选登记纪律补充（独立开关控制追加；不改写 LEDGER_REVIEWER_EXTRA 原文）。
LEDGER_REVIEWER_V68_EXTRA = (
    "补充候选登记纪律（v6.8）："
    "1）禁止用外部常识覆盖原文归类：判断候选是否属于题目所问类别时，只依据文档原文、图表标签与列表语境。"
    "若某名称在原文中与其他同类项并列出现在同一表格、列表或分类条目中，不得凭外部印象（如认为它属于另一种地名或产品类型）"
    "将其排除；拿不准时标 unsure 并在 note 摘录其所在的并列原文语境，交由最终回答器回原文裁决。"
    "2）区分主体条目与脚注/来源附带提及：枚举图表、调查或正文中的对象时，区分作为图表坐标轴类别、主体数据项、"
    "列表条目或正文论述对象出现的名称，与仅在脚注（footnote/Note）、来源声明（Source:...）、版权或参考文献中顺带提及的名称。"
    "仅在脚注或 Source 来源声明中附带的名称不要直接标 include，标 unsure 并在 note 中注明 footnote/source mention 供核对。"
    "3）页码双口径备注：页码值按题面示例格式写；若 note 涉及页码位置，建议同时注明 PDF 物理页与页内印刷页码（若有），"
    "并留意文档前置目录常用罗马数字页码（i、ii…）、正文重新从 1 起算。"
)


def _is_dense_numeric_line(s: str) -> bool:
    nums = re.findall(r"\d[\d.,]*", s)
    words = re.findall(r"[A-Za-z]{2,}", s)
    if s.count("|") >= 3 or "<fcel>" in s or len(nums) >= 8:
        return True
    return len(nums) >= 4 and len(words) <= 2


def _snippet_around_value(text: str, value: str, *, max_chars: int = 260) -> str:
    """在原文 text 中定位候选 value 并截取带上下文的原文片段。

    - 纯数字候选优先匹配「整行即该序号」的页码/编号行（页脚页码、slide index）；
    - 其次匹配行内独立数字（排除小数点/千分位邻接），并跳过纯数字表格行，避免截出一串股价误导模型；
    - 非数字文本候选支持跨行折行压缩匹配兜底；长行截断始终以 value 实际匹配位置为锚点。
    """
    raw = text or ""
    if not raw.strip() or not value:
        return ""
    is_num = value.isdigit()
    if is_num:
        strict_line_re = re.compile(rf"^\s*{re.escape(value)}[.)]?\s*$")
        pat = re.compile(rf"(?<![\d.,]){re.escape(value)}(?![\d.,])")
    else:
        strict_line_re = None
        pat = re.compile(re.escape(value), re.IGNORECASE)

    lines = raw.splitlines()

    def render_window(idx: int) -> str:
        lo = max(0, idx - 2)
        hi = min(len(lines), idx + 3)
        chunk = re.sub(r"\s+", " ", " ".join(l.strip() for l in lines[lo:hi] if l.strip())).strip()
        if len(chunk) <= max_chars:
            return chunk
        m = pat.search(chunk)
        pos = m.start() if m else max_chars // 3
        start = max(0, pos - max_chars // 4)
        end = min(len(chunk), start + max_chars)
        return ("…" if start > 0 else "") + chunk[start:end] + ("…" if end < len(chunk) else "")

    if strict_line_re is not None:
        for idx, line in enumerate(lines):
            if strict_line_re.match(line):
                return render_window(idx)
    for idx, line in enumerate(lines):
        if pat.search(line) and not _is_dense_numeric_line(line):
            return render_window(idx)

    if not is_num:
        clean = re.sub(r"\s+", " ", raw).strip()
        m = pat.search(clean)
        if m:
            start = max(0, m.start() - 80)
            end = min(len(clean), m.end() + 120)
            return ("…" if start > 0 else "") + clean[start:end] + ("…" if end < len(clean) else "")
    return ""


def build_v68_pending_candidates_instruction(
    intent: str, store: LedgerStore, contexts: Sequence[Mapping[str, Any]],
) -> str:
    """为回答器构造 unsure 候选的原文线索卡（纯代码截取 snippet，不增加任何 LLM/检索调用）。"""
    items = store.items_snapshot()
    unsure_items = [it for it in items if it.get("status") == "unsure"][:14]
    include_count = sum(1 for it in items if it.get("status") == "include")

    ev_by_id: dict[str, Mapping[str, Any]] = {}
    all_text_rows: list[Mapping[str, Any]] = []
    pack_rows_by_page: dict[int, list[Mapping[str, Any]]] = {}
    for ctx in contexts or []:
        if not isinstance(ctx, Mapping):
            continue
        for row in (ctx.get("evidence") or []):
            if not isinstance(row, Mapping):
                continue
            eid = row.get("evidence_id")
            if isinstance(eid, str) and eid:
                ev_by_id.setdefault(eid, row)
            body = row.get("body_text") or ""
            if not body:
                continue
            all_text_rows.append(row)
            if row.get("derivation") == "enum_page_pack":
                for pn in (row.get("page_numbers") or []):
                    if type(pn) is int:
                        pack_rows_by_page.setdefault(pn, []).append(row)

    cards: list[str] = []
    for it in unsure_items:
        val = str(it.get("value") or "").strip()
        if not val:
            continue
        snippet = ""
        label_prefix = "原文片段"
        pages_int = [p for p in (it.get("pages") or []) if type(p) is int and p > 0]
        # 若候选值本身是页码/序号（如 "18"、"p4"），它指代的是那一页本身而非页面里某处数字：
        # 优先直接截取该候选登记页的整页开头（页标题与首段正文），避免硬搜数字误中日期/表格数字。
        num_label_m = re.fullmatch(r"[Pp]\.?\s*(\d+)", val)
        if num_label_m or val.isdigit():
            target_pns = ([int(num_label_m.group(1))] if num_label_m else []) + pages_int
            for pn in dict.fromkeys(target_pns):
                for row in pack_rows_by_page.get(pn, []):
                    body = re.sub(r"\s+", " ", str(row.get("body_text") or "")).strip()
                    if body:
                        snippet = body[:240] + ("…" if len(body) > 240 else "")
                        label_prefix = f"该候选登记物理第 {pn} 页的页首内容"
                        break
                if snippet:
                    break
        # 其次（仅当上方未取到时）从该候选自己登记的 evidence_ids 行里截取原文片段。
        if not snippet:
            for eid in (it.get("evidence_ids") or []):
                row = ev_by_id.get(eid)
                if row is not None:
                    cand_snippet = _snippet_around_value(str(row.get("body_text") or ""), val)
                    if cand_snippet:
                        snippet = cand_snippet
                        label_prefix = "原文片段"
                        break
        # 其次从笔记记录的物理页整页 pack 行里找。
        if not snippet:
            for pn in (it.get("pages") or []):
                if type(pn) is int:
                    for row in pack_rows_by_page.get(pn, []):
                        cand_snippet = _snippet_around_value(str(row.get("body_text") or ""), val)
                        if cand_snippet:
                            snippet = cand_snippet
                            label_prefix = "原文片段"
                            break
                if snippet:
                    break
        # 最后全视图文本兜底。
        if not snippet:
            for row in all_text_rows:
                cand_snippet = _snippet_around_value(str(row.get("body_text") or ""), val)
                if cand_snippet:
                    snippet = cand_snippet
                    label_prefix = "原文片段"
                    break
        pages = [p for p in (it.get("pages") or []) if type(p) is int][:6]
        note = str(it.get("note") or "").strip()[:140]
        snippet_part = f"{label_prefix}「{snippet}」" if snippet else "未在已装入文本中自动定位到片段，请按 evidence_id 回视图查找"
        note_part = f"；笔记理由：{note}" if note else ""
        cards.append(
            f"- 候选 {val!r}（页码 {pages}，证据 ID {[e for e in (it.get('evidence_ids') or []) if isinstance(e, str)][:3]}）："
            f"{snippet_part}{note_part}"
        )

    parts: list[str] = []
    if cards and intent in ("list", "count"):
        body = (
            "\n【待逐项裁决候选（unsure）原文线索卡】以下候选此前被审稿标记为 unsure，现附上自动定位的原文片段供你直接核对。"
            "请逐条阅读并回 evidence 原文确认，显式做出纳入或排除决定，严禁因为 unsure 标签就整批忽略："
            + ("确认符合题面全部限定条件的条目应补入答案数组（或计数候选），确认不符合的才排除。\n"
               if intent == "list" else
               "若核实它们同样属于题面要求统计的对象，应在去重后一并计入数量。\n")
            + "\n".join(cards) + "\n"
        )
        parts.append(body)
    if intent == "list" and include_count <= 2 and items:
        parts.append(
            "\n【防主题词锚定漏项】当前笔记本中已确认（include）的候选很少。若题面要求列出文档中所有符合条件的对象，"
            "请特别检查自己是否只写了全文反复出现的标题词/主题地名，而忽略了表格行、对比列表、图注或其他页中并列出现的同类实体；"
            "请扫视视图中的各页整页原文与上方线索卡核实是否有遗漏的合格项。\n"
        )
    return "".join(parts)


def build_answer_ledger_instruction(intent: str, store: LedgerStore) -> str:
    """构造给最终回答器的笔记本与完备性提示（经 extra_instruction 注入，不改全局契约常量）。"""
    if not store.has_items():
        return ""
    view_json = json.dumps(store.prompt_view(max_items=40, max_chars=2400), ensure_ascii=False)
    common = (
        "\n笔记本核对（candidate_ledger 是前几轮审稿登记的候选，属工作记忆非标准答案，最终以 evidence 原文与附图为准）："
        + view_json + "\n"
    )
    anti_wrap = (
        "【严禁混合否定尾句】不要把“部分答案+解释”揉在一句话里（例如“…are confirmed, but…cannot be confirmed”、"
        "“已找到3个但其余未核实”、“The chart shows three, not two: [...]”）——这类句子会被判成拒答而白丢分。"
        "若非审稿 impossible，你要么直接给干净的答案本体，要么给不夹带任何候选数值的简短纯拒答句。\n"
    )
    if intent == "list":
        rules = anti_wrap + (
            "核对要求：1）逐条回原文核对 include 项是否严格满足题面所有限定条件（年份/对象/平台/范围载体/排除项），"
            "符合的都要保留、不要只写前几项；只有原文明确证明某条不符条件时才剔除。2）unsure 确认满足条件才纳入，"
            "exclude 不纳入（除非原文证明排除理由错了）；同一对象跨页重复只列一次。3）数组元素个数必须恰好等于你确认合格的条目数；"
            "若题面限定了特定载体范围（如某类 survey、指定页码），不要把范围外出现的相似对象混进来。"
            "4）每个元素只写原文短名称本身（不加后缀/注释，题面给了格式示例如 [\"p1\"] 或 [1, 2] 就严格照示例写）。"
            "5）只要有核实合格的条目，answer 直接写 JSON 字符串数组本体并附真实 [ev_...] 引用（status=answered），不要写解释句。"
        )
    else:
        rules = anti_wrap + (
            "核对要求：1）同一对象跨页重复只计一次；核对 include 各项是否符合题面年份/对象/平台条件后去重计数。"
            "2）include_count 是强参考而非标准答案：include 项都核实无误时计数应与核实后的条目数一致；"
            "若某条违反题面条件或确有遗漏，可按原文核实值作答，但须有原文依据。3）题面问合计只写一个整数；"
            "分别问两类数量（无合计词）写两个整数的数组。4）有核实依据时 answer 直接写整数本身并附真实 [ev_...] 引用（status=answered），"
            "不要写任何解释句；只有确认原问特定对象/年份/范围在文档中不存在时才写简短纯拒答句（不要夹带替代数值，也不要把不存在当 0）。"
        )
    return common + rules


_UNCONFIRMED_TAIL_RE = re.compile(
    r"cannot\s+be\s+(?:confirmed|verified|determined|identified|ascertained)"
    r"|not\s+possible\s+to\s+(?:determine|confirm|verify|count)"
    r"|unable\s+to\s+(?:confirm|verify|determine)"
    r"|cannot\s+(?:confirm|verify)\b"
    r"|无法确认|不能确认|无法确定|不能确定",
    re.IGNORECASE,
)
_NEGATION_OR_CONTRAST_RE = re.compile(r"\bnot\b|\bbut\b|\bhowever\b|未|无法|不能|不符", re.IGNORECASE)


def _outer_explanation_text(answer_text: Any) -> str:
    """去掉引用标记和数组字面量后剩下的解释性文字（去标点空格后判空）。"""
    clean = _CITATION_RE.sub("", str(answer_text or "")).strip()
    if "[" in clean and "]" in clean and clean.rfind("]") > clean.find("["):
        start, end = clean.find("["), clean.rfind("]")
        clean = (clean[:start] + " " + clean[end + 1:]).strip()
    return re.sub(r"[\s.。;:：，,、()（）\[\]\"'“”-]", "", clean)


def is_clean_answer_form(intent: str, answer_text: Any) -> bool:
    """判断答案是否已是干净的答案本体（List 为纯非空数组字面量；count 为纯整数或双整数数组，无解释句）。"""
    clean = _CITATION_RE.sub("", str(answer_text or "")).strip()
    if not clean or is_refusal_text(clean):
        return False
    if intent == "count":
        if re.fullmatch(r"\d+", clean):
            return True
        parsed = _parse_string_list(clean)
        return bool(
            parsed and 1 <= len(parsed) <= 2
            and all(re.fullmatch(r"\d+", item) for item in parsed)
            and not _outer_explanation_text(clean)
        )
    if intent == "list":
        parsed = _parse_string_list(clean)
        return bool(parsed and not _outer_explanation_text(clean))
    return False


def _count_include_mentions(clean: str, include_items: Sequence[Mapping[str, Any]]) -> int:
    norm_clean = _norm_label(clean)
    hits = 0
    for it in include_items:
        v = _norm_label(it.get("value"))
        if len(v) >= 2 and (v in norm_clean or (len(v) > 28 and v[:24] in norm_clean)):
            hits += 1
    return hits


def assess_answer_completeness(
    intent: str, answer_text: str, items: Sequence[Mapping[str, Any]], *,
    coverage_uncertainty: bool = False,
) -> dict[str, Any]:
    """纯函数：核对最终答案与笔记本候选之间的确定性不一致信号（不直接改答案）。"""
    clean = _CITATION_RE.sub("", str(answer_text or "")).strip()
    refusal = is_refusal_text(answer_text)
    parsed_list = _parse_string_list(clean)
    count_value: int | None = None
    if re.fullmatch(r"\s*\d+\s*", clean):
        count_value = int(clean.strip())
    elif parsed_list is None and not refusal:
        m = re.fullmatch(r"\s*(\d+)\s*[.。]?\s*", clean)
        if m:
            count_value = int(m.group(1))

    include_items = [it for it in items if it.get("status") == "include"]
    exclude_items = [it for it in items if it.get("status") == "exclude"]
    clean_form = is_clean_answer_form(intent, answer_text)

    missing_include: list[dict[str, Any]] = []
    included_excludes: list[str] = []
    if parsed_list is not None:
        for it in include_items:
            if not any(_labels_match(it.get("value"), ans_item) for ans_item in parsed_list):
                missing_include.append(it)
        for ans_item in parsed_list:
            if any(_labels_match(ans_item, it.get("value")) for it in exclude_items):
                included_excludes.append(ans_item)

    reasons: list[str] = []
    trigger = False
    code = "none"

    if not clean_form and not refusal:
        # 非纯拒答、但又不是干净的答案本体（混了解释句/否定头尾）：
        # 这类句子最容易被抽取器整句判成 Not answerable 白丢分，优先触发“本体提纯”核对。
        unconfirmed_hit = bool(_UNCONFIRMED_TAIL_RE.search(clean))
        wrapped_trigger = False
        if intent == "count" and include_items:
            mentions = _count_include_mentions(clean, include_items)
            if unconfirmed_hit or mentions >= 1:
                wrapped_trigger = True
        elif intent == "list":
            # 数组被包裹在“不是两个，而是三个：[...]”这类否定前缀里（即便 include 暂空也触发格式提纯）；
            # 或散文中写出了具体候选并附未确认尾巴且笔记本有 include 支撑。
            if parsed_list and (_NEGATION_OR_CONTRAST_RE.search(clean) or unconfirmed_hit or _outer_explanation_text(clean)):
                wrapped_trigger = True
            elif unconfirmed_hit and include_items and _count_include_mentions(clean, include_items) >= 1:
                wrapped_trigger = True
        if wrapped_trigger:
            trigger = True
            code = "wrapped_conclusion_needs_cleaning"
            reasons.append(
                f"你的答案没有写成干净的答案本体，而是混入了头尾解释/否定或未确认句：「{clean[:260]}」。"
                "这种混合句会被抽取器判成无法作答而直接得 0 分。笔记本 include 候选有 "
                f"{len(include_items)} 条：" + "、".join(f"“{it.get('value')}”" for it in include_items[:10])
            )
    if not trigger and refusal and coverage_uncertainty:
        trigger = True
        code = "incomplete_coverage_refusal"
        reasons.append(
            "你的答案因为『证据只覆盖部分内容/缺少完整清单/无法确认是否穷尽』而拒答。"
            "这种因担心遗漏而交白卷的写法在确实有相关证据时是白丢分："
            f"请回当前 evidence 原文与附图逐条核实，把已亲眼确认符合题面条件的条目去重后作为当前最佳答案交出"
            f"（当前笔记本含 include {len(include_items)} 条、unsure {sum(1 for it in items if it.get('status') == 'unsure')} 条）。"
        )
    if not trigger and refusal and include_items:
        trigger = True
        code = "refusal_with_include_items"
        preview = "、".join(f"“{it.get('value')}”(页 {it.get('pages')})" for it in include_items[:8])
        reasons.append(
            f"答案写成了拒答，但笔记本中已有 {len(include_items)} 条先前审稿核实为符合题意的 include 条目：{preview}"
            "（请回原文确认这些条目是否确实符合题意；若确有几条符合，应给出答案而不是拒答）。"
        )
    elif (
        not trigger and intent == "list" and parsed_list is not None
        and (
            included_excludes
            or (missing_include and len(parsed_list) < len(include_items))
        )
    ):
        # 仅在模型明显把 exclude 项写进答案，或数组长度少于笔记 include 总数（确有漏项空间）时核对；
        # 模型列出的条目比笔记 include 还多时不因“没包含某条可疑 include”把正确答案叫回来改错。
        trigger = True
        code = "list_candidate_mismatch"
        if missing_include:
            preview = "、".join(
                f"“{it.get('value')}”(页 {it.get('pages')}, evidence_ids={it.get('evidence_ids')})"
                for it in missing_include[:10]
            )
            reasons.append(
                f"你的答案数组共 {len(parsed_list)} 项，但笔记本中以下 {len(missing_include)} 条 include 候选没有出现在数组里：{preview}。"
            )
        if included_excludes:
            reasons.append(
                f"你的答案数组包含了先前审稿标记为 exclude（违反某题面条件）的项：{included_excludes[:8]}。"
            )
    elif (
        intent == "count" and count_value is not None
        and 2 <= len(include_items) <= 30
        and count_value != len(include_items)
        and count_value <= max(25, 2 * len(include_items))
    ):
        # 只核对同量级的小规模枚举计数差（如 10 数成 7、11 数成 10）；
        # 模型直接读表得出的数千级总数（如 8980）与笔记登记的几条候选不在一个口径，不触发核对。

        trigger = True
        code = "count_candidate_mismatch"
        preview = "、".join(f"“{it.get('value')}”(页 {it.get('pages')})" for it in include_items[:12])
        reasons.append(
            f"你给出的计数是 {count_value}，但笔记本里登记的 include 去重候选有 {len(include_items)} 条：{preview}。"
            "请逐条回原文核对（是否有重复计数、哪条不符合条件、是否漏数了某页/某行），给出核对后的准确整数。"
        )

    return {
        "trigger": trigger,
        "code": code,
        "reasons": reasons,
        "is_refusal": refusal,
        "is_clean_form": clean_form,
        "raw_clean_answer": clean[:400],
        "parsed_list_length": len(parsed_list) if parsed_list is not None else None,
        "count_value": count_value,
        "distinct_include_count": len(include_items),
        "missing_include_values": [it.get("value") for it in missing_include],
        "included_exclude_values": included_excludes,
    }


def build_reconcile_instruction(
    intent: str, store: LedgerStore, assessment: Mapping[str, Any], *,
    extra_clues: str = "",
) -> str:
    view_json = json.dumps(store.prompt_view(max_items=40, max_chars=2600), ensure_ascii=False)
    code = assessment.get("code")
    if code == "incomplete_coverage_refusal":
        if intent == "list":
            body_rule = (
                "answer 正文去掉引用后必须只是一个 JSON 数组字面量（例如 [\"ORACLE\", \"IBM\"] 或按题面示例的 [\"p1\", \"p2\"]），"
                "元素只写原文短名称本身（公司写短名，不加解释或序号），数组前后不得有任何解释或否定文字。"
            )
        else:
            body_rule = (
                "answer 正文去掉引用后必须只写纯整数本身（例如 3），整数必须等于你核实后纳入计算的合格条目数，"
                "绝不写英文数词、单位、区间或任何解释句。"
            )
        clue_block = (
            "\n上一轮审稿记录到的线索（仅供定位，必须回 evidence 原文复核，不要照抄审稿措辞）：「"
            + str(extra_clues).strip()[:500] + "」"
        ) if str(extra_clues or "").strip() else ""
        return "\n".join([
            "\n【交卷核对：不要因『怕还有遗漏』交白卷，请基于已核实证据给出最佳答案】",
            "你上一版因为觉得证据只覆盖部分页面、缺少完整清单而无法确认穷尽，选择了拒答。现在做最后一次定向复核：",
            "候选笔记本：" + view_json + clue_block,
            "处理规则：",
            "1）回到当前输入 evidence 原文与随附图片，把明确满足题面全部条件（对象/年份/期间/平台/范围载体/排除项）的条目逐条找出并去重；"
            "上一轮审稿线索与笔记本 include/unsure 里出现的候选也要逐一回原文核实，符合条件的都收进来。",
            "2）核心要求：不要因为『不确定文档其他页是否还有遗漏』而拒答——先把你在当前 evidence 里已经亲眼核实合格的条目作为最佳答案给出；"
            "数组元素个数（或计数整数）必须恰好等于你最终确认合格的条目数，严禁写任何『无法确认完整/部分确认』之类的解释或否定尾句。",
            body_rule,
            "3）诚实底线：只有当你核对后确认当前 evidence 里没有任何符合题面条件的条目（例如只有其他年份/其他人群/相邻概念的替代数据）时，"
            "才允许输出简短纯拒答句（不夹带任何候选数值或半截清单）。",
            "4）只输出合法 JSON（schema_version=chat-answer.v1，status 为 answered 或 partial，evidence_ids 与正文 [ev_...] 引用严格一致，且只引用输入 evidence 中存在的 ID）。",
        ])
    if code == "wrapped_conclusion_needs_cleaning":
        if intent == "count":
            body_rule = (
                "answer 正文去掉引用后必须只写纯整数本身（例如直接写 3，绝不写 Three/三个，绝不带“已确认/但其余未核实”等任何解释头尾）；"
                "只有题面明确分别问两个并列类别各自数量时，才写两个整数的数组如 [2, 3]。"
            )
        else:
            body_rule = (
                "answer 正文去掉引用后必须只是一个 JSON 字符串数组字面量（例如 [\"ORACLE\", \"IBM\"]），"
                "元素只写原文短名称本身（公司名就写公司短名，不要写产品全名；不要加解释句或序号），数组前后不得有任何解释文字。"
            )
        return "\n".join([
            "\n【交卷完备性核对：你的上一版答案本体与解释句混在一起，会被判成拒答，请做格式提纯与条件核对】",
            "上一版答案全文（去掉引用）：「" + str(assessment.get("raw_clean_answer") or "") + "」",
            "候选笔记本：", view_json,
            "处理规则：",
            "1）先回输入 evidence 原文核对你在上一版正文里已经写出的候选对象/数值是否符合题面限定条件（年份/期间/对象/平台/范围/排除项），"
            "并把笔记本里核实合格的 include 项一并考虑（重复对象只算一次）；不符合条件的项剔除，已确认符合的保留，不要额外编造新数值。",
            body_rule,
            "3）如果你核对原文后确认这些候选其实都不符合题面所问条件、原问数据确实不存在，可以写简短的纯拒答句（不夹带候选数值），"
            "但绝不要再写“已确认 X 但无法确认总数”这类既给数又否定的混合句。",
            "4）只输出合法 JSON（schema_version=chat-answer.v1，status 为 answered 或 partial，evidence_ids 与正文 [ev_...] 引用严格一致，且只引用输入 evidence 中存在的 ID）。",
        ])
    lines = [
        "\n【交卷完备性核对：发现答案与候选笔记本存在不一致，请做最后一次针对性复核】",
        "代码核对发现的疑点：",
        *[f"- {reason}" for reason in (assessment.get("reasons") or [])],
        "当前候选笔记本：",
        view_json,
        "复核要求：",
        "1）笔记本只是工作记忆，不要求你盲目全收或盲目改数；请只依据输入 evidence 原文与随附图片，"
        "针对上面点名的具体条目逐条核实题面限定条件（年份/期间/对象/平台/范围/排除项）。",
    ]
    if code == "refusal_with_include_items":
        lines.append(
            "1.5）特别重要（防误答平衡）：上面列出的 include 条目只是先前审稿的判断，完全可能不符合题面真正要求的年份/人群/平台/范围。"
            "请严格回原文核实：只有当你确认原文确实给出了题面原问条件下的数据时，才把答案改为具体数值/数组；"
            "如果你核实后确认这些条目其实都是其他年份、其他人群、其他平台或相邻指标的替代数据、原问条件的数据确实不存在，"
            "必须维持简短拒答（不夹带替代数值），不要为了迎合笔记本而硬答。"
        )
    if intent == "list":
        lines.append(
            "2）若确实有漏列的合格条目就补进数组，确实有混入的不合格条目（如 exclude 项违反条件）就剔除；"
            "每个元素仍是原文短标签本身，数组元素个数必须恰好等于你最终确认合格的条目数。"
        )
    else:
        lines.append(
            "2）若属于跨页重复计数或混入不合格对象就减去，若确属漏数就加上；最终 answer 主体写核对后的整数本身。"
        )
    lines.append(
        "3）重新输出完整合法 JSON（schema_version=chat-answer.v1，status 为 answered 或 partial，answer 写最终短答案，"
        "正文中的 [ev_...] 引用与 evidence_ids 数组严格一致，且只能引用输入 evidence 里存在的 evidence_id）。"
        "如果你回原文核对后确认原答案才是对的，也可以维持原答案结论（但要保证引用格式合法）。"
    )
    return "\n".join(lines)
