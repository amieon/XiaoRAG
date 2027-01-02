"""Answer-Context Page Delivery：用 reviewer 已选答案证据定位页面，只交付整页图。

默认关闭，审稿非 ready 时只增不减补候选整页图。目标 evidence_id 与回答视图保持同步，
保证随附图 evidence_id 同时也是回答器允许引用的 evidence_id。
"""
from __future__ import annotations

import re
from typing import Any, Mapping, Sequence

from .context_views import _table_row_display_text, is_asset_card_row
from .page_hints import cover_intent, parse_page_hints_extended
from .visual_count import visual_count_intent


ANSWER_CONTEXT_DELIVERY_MODES = {"off", "conservative_append"}
DELIVERY_PAGE_SELECTION_MODES = ("baseline", "candidate_pages")
DELIVERY_SCHEMA = "answer-context-page-delivery.v1"
# conservative_append：审稿非 ready 时只补尚未整页附上的页，只增不减地追加，
# 允许最终整页总数达到该上限（off 臂 Final Open 本身仍按 max_pages=2 构建）。
CONSERVATIVE_APPEND_PAGE_CAP = 4

READY_LIST_COUNT_DELIVERY_MODES = ("off", "on")
# 清单/列表条目计数对象（区别于图内点数人头/数图）：图形文字常被 OCR 漏字或跨页截断，ready 零图时补原页核对。
_LIST_COUNT_TARGET = re.compile(
    r"\bhow\s+many\b[^?]{0,80}("
    r"\btypes\s+of\b[^?]{0,40}\b(?:listed|shown)\b|\bstrengths\b|\bweaknesses\b|\bvideos\b|"
    r"\binstances\b|\bentries\b\s+(?:listed|mentioned)|"
    r"\bpeople\b[^?]{0,40}\bin\s+total\s+in\s+the\b[^?]{0,50}"
    r"\b(?:leadership|staff|department|team|committee|section|division)\b"
    r")",
    re.IGNORECASE,
)
_LIST_COUNT_SCENE_EXCLUDE = re.compile(
    r"\bin\s+the\s+(?:images?|pictures?|photos?|figures?)\b|\bon\s+the\s+cover\b",
    re.IGNORECASE,
)


def list_count_intent(question: str) -> bool:
    """是否为易漏项的清单/名单/类别条目计数题（排除图内点数场景，交由视觉级联处理）。"""
    if not isinstance(question, str) or not question:
        return False
    if _LIST_COUNT_SCENE_EXCLUDE.search(question):
        return False
    return bool(_LIST_COUNT_TARGET.search(question))



def _page_key(document_id: Any, page_number: Any) -> tuple[str | None, int] | None:
    """整页交付的键必须是（文档, 页码）：不同文档的同页码不是同一页。"""
    if type(page_number) is not int:
        return None
    document = document_id if isinstance(document_id, str) and document_id else None
    return (document, page_number)


def visual_or_table_question(question: str) -> bool:
    import re
    if visual_count_intent(question).get("supported"):
        return True
    return bool(
        re.search(
            r"\b(?:image|images|picture|pictures|figure|figures|chart|logo|color|colour|red|orange|visualization)\b",
            question, re.IGNORECASE,
        )
        # 用词边界：portable／comfortable／suitable 之类的普通单词不该被当成表格题。
        or re.search(r"\btables?\b", question, re.IGNORECASE)
        or re.search(r"表格|图片|图像|图表", question)
    )


def delivery_gate(
    question: str, reviews: Sequence[Mapping[str, Any]], *, mode: str,
    ready_list_count_delivery: str = "off", has_images: bool = True,
) -> dict[str, Any]:
    """非 ready 审稿触发整页交付；不再用题面关键词门槛拦截。

    实测旧 visual_or_table_question 词表（仅认字面 table/chart/figure/image 等词）会把
    “LinkedIn 占比多少”“第2页第一个矩形框里写了什么”等自然问法全部漏掉，导致该机制在
    v4 全量 116 题里触发 0 次、非 ready 轮次被迫无图 partial。visual_or_table_question
    仍作为元数据写入 gate trace，仅用于分析，不参与放行判定。
    """
    if mode not in ANSWER_CONTEXT_DELIVERY_MODES:
        raise ValueError("answer_context_delivery_mode_invalid")
    if ready_list_count_delivery not in READY_LIST_COUNT_DELIVERY_MODES:
        raise ValueError("ready_list_count_delivery_mode_invalid")
    latest = reviews[-1] if reviews else {}
    status = latest.get("status") or "missing"
    visual_table = visual_or_table_question(question)
    review_not_ready = status != "ready"
    base_trigger = mode == "conservative_append" and review_not_ready
    narrow_trigger = (
        ready_list_count_delivery == "on"
        and mode == "conservative_append"
        and not review_not_ready
        and not has_images
        and list_count_intent(question)
    )
    trigger = base_trigger or narrow_trigger
    if base_trigger:
        reason = "nonready_review_page_delivery_gate"
    elif narrow_trigger:
        reason = "ready_zero_image_list_count_gate"
    else:
        reason = "mode_off" if mode == "off" else "review_latest_status_ready"
    return {
        "mode": mode, "trigger": trigger, "reason": reason,
        "visual_or_table_question": visual_table,
        "latest_review_status": status, "review_not_ready": review_not_ready,
    }


def merge_append_only_pages(
    delivery_images: Sequence[Mapping[str, Any]], current_images: Sequence[Mapping[str, Any]], *,
    page_cap: int,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """只增不减合并：完整保留 current_images，仅用剩余页预算追加新整页（不丢任何原图）。"""
    result = [dict(image) for image in current_images]
    seen_sha = {(image.get("audit") or {}).get("sha256") for image in result}
    have_pages = {
        key for key in (
            _page_key(
                (image.get("audit") or {}).get("document_id"),
                (image.get("audit") or {}).get("page_number"),
            )
            for image in result if (image.get("audit") or {}).get("source_type") == "page"
        ) if key is not None
    }
    pages = sum(
        (image.get("audit") or {}).get("source_type") == "page" for image in result
    )
    for image in delivery_images:
        audit = image.get("audit") or {}
        digest = audit.get("sha256")
        key = _page_key(audit.get("document_id"), audit.get("page_number"))
        if audit.get("source_type") != "page":
            continue
        if not isinstance(digest, str) or not digest or digest in seen_sha:
            continue
        # 页码未知就无法判断它是否已附上，也不该顶掉预算：直接跳过。
        if key is None or pages >= page_cap or key in have_pages:
            continue
        pages += 1
        have_pages.add(key)
        seen_sha.add(digest)
        result.append(dict(image))
    return result, {
        "added_image_count": len(result) - len(current_images),
        "merged_image_count": len(result),
        "merged_page_image_count": pages,
    }


def missing_page_candidates(
    contexts: Sequence[Mapping[str, Any]], evidence_view: Mapping[str, Any],
    reviews: Sequence[Mapping[str, Any]], current_images: Sequence[Mapping[str, Any]],
) -> tuple[list[tuple[str | None, int]], dict[tuple[str | None, int], list[str]]]:
    """返回 (按优先级排序的未整页附上（文档, 页码）, 键→可见候选 evidence_id 列表)。

    优先级：reviewer answer_evidence_ids 页 → reviewer open_evidence_ids 页 → 其余可见证据页。
    所有候选 evidence_id 都必须在当前 evidence_view 可见，保证附图 evidence_id 可合法引用。
    键必须带文档：多文档同页码若只按整数页码去重，会把另一份文档的页图当成已附上或错附。
    """
    visible_ids = {
        row["evidence_id"] for row in (evidence_view.get("evidence") or [])
        if isinstance(row, Mapping) and isinstance(row.get("evidence_id"), str)
    }
    id_pages: dict[str, list[int]] = {}
    page_ids: dict[int, list[str]] = {}
    seen_rows: set[str] = set()
    for context in contexts:
        for row in context.get("evidence") or []:
            if not isinstance(row, Mapping):
                continue
            eid = row.get("evidence_id")
            if not isinstance(eid, str) or eid not in visible_ids or eid in seen_rows:
                continue
            seen_rows.add(eid)
            document_id = row.get("document_id")
            pages: list[tuple[str | None, int]] = []
            for ref in row.get("source_refs") or []:
                if not isinstance(ref, Mapping):
                    continue
                key = _page_key(document_id, ref.get("page_number"))
                if key is not None and isinstance(ref.get("page_image_ref"), str) and ref["page_image_ref"]:
                    if key not in pages:
                        pages.append(key)
            id_pages[eid] = pages
            for key in pages:
                page_ids.setdefault(key, []).append(eid)

    have_full_pages = {
        key for key in (
            _page_key(
                (image.get("audit") or {}).get("document_id"),
                (image.get("audit") or {}).get("page_number"),
            )
            for image in current_images if (image.get("audit") or {}).get("source_type") == "page"
        ) if key is not None
    }

    def ordered_ids(key: str) -> list[str]:
        out: list[str] = []
        for review in reviews:
            for eid in review.get(key) or []:
                if isinstance(eid, str) and eid not in out:
                    out.append(eid)
        return out

    def pages_for(ids: Sequence[str]) -> list[tuple[str | None, int]]:
        out: list[tuple[str | None, int]] = []
        for eid in ids:
            for key in id_pages.get(eid, []):
                if key not in out:
                    out.append(key)
        return out

    tiers = [
        pages_for(ordered_ids("answer_evidence_ids")),
        pages_for(ordered_ids("open_evidence_ids")),
        list(page_ids.keys()),
    ]
    target_pages: list[tuple[str | None, int]] = []
    for tier in tiers:
        for key in tier:
            if key in have_full_pages or key not in page_ids or key in target_pages:
                continue
            target_pages.append(key)
    return target_pages, page_ids


_QUERY_STOPWORDS = frozenset({
    "what", "which", "that", "with", "from", "this", "these", "those", "have", "were",
    "does", "when", "where", "much", "many", "their", "they", "them", "into", "than",
    "then", "about", "after", "before", "page", "pages", "document", "format", "answer",
    "list", "name", "names", "give", "write", "please", "there", "more", "most", "less",
    "who", "whom", "whose", "why", "how", "and", "the", "for", "are", "was", "will",
    "would", "could", "should", "can", "may", "might", "shall", "been", "being", "has",
    "had", "not", "all", "any", "each", "other", "according", "based", "following",
    "shown", "show", "provided", "contain", "contains", "include", "includes",
    "different", "between", "among", "compared", "compare", "largest", "smallest",
    "highest", "lowest", "maximum", "minimum", "least", "int", "str", "float",
    "table", "tables", "column", "columns", "row", "rows", "total", "number", "value",
})
# 句首大写常见词不当作专有名词加权，避免把 "Among"/"Write" 当实体
_SENTENCE_START_NON_PROPER = frozenset({
    "what", "which", "when", "where", "who", "whom", "whose", "why", "how",
    "among", "in", "on", "at", "for", "from", "to", "by", "with", "without",
    "according", "based", "write", "answer", "list", "give", "compare", "compared",
    "does", "do", "did", "is", "are", "was", "were", "can", "could", "would", "should",
    "may", "might", "find", "identify", "calculate", "compute", "name", "state",
})
_DOT_LEADER_RE = re.compile(r"\.{4,}")


def _delivery_row_text_parts(row: Mapping[str, Any]) -> tuple[str, str]:
    """返回 (正文/表格主体文本, 章节定位文本 context_prefix+title_path)。

    table_row 行的 body_text/search_text 在上下文里常为空，单元格真实内容在 table_row.cells，
    必须经 _table_row_display_text 渲染后才能被实体词与数值匹配看到。
    """
    body = row.get("body_text") or row.get("search_text") or ""
    if row.get("record_type") == "table_row" and isinstance(row.get("table_row"), Mapping):
        ttext = _table_row_display_text(row["table_row"])
        body = f"{body}\n{ttext}".strip() if body else ttext
    prefix_parts = [
        row.get("context_prefix") or "",
        " ".join(t for t in (row.get("title_path") or []) if isinstance(t, str)),
    ]
    prefix = " ".join(p for p in prefix_parts if p).strip()
    return body, prefix


def _service_page_offsets(service: Any) -> dict[str, int]:
    raw = getattr(service, "page_number_offsets", None)
    merged: dict[str, int] = {}
    if isinstance(raw, Mapping):
        for sub in raw.values():
            if isinstance(sub, Mapping):
                for k, v in sub.items():
                    if isinstance(k, str) and type(v) is int and v != 0:
                        merged[k] = v
    return merged


def _table_unit_key(row: Mapping[str, Any]) -> str | None:
    """提取同一物理表格的 family 前缀（形如 ...:table:<block_id>），用于跨页续表合并。"""
    if row.get("record_type") != "table_row":
        return None
    uid = str(row.get("unit_id") or "")
    if ":row" in uid:
        return uid.split(":row", 1)[0]
    return None


def plan_candidate_delivery_pages(
    contexts: Sequence[Mapping[str, Any]], evidence_view: Mapping[str, Any],
    reviews: Sequence[Mapping[str, Any]], question: str,
    current_images: Sequence[Mapping[str, Any]],
    page_offsets: Mapping[str, int] | None = None,
    review_answer_pages_first: bool = False,
) -> list[dict[str, Any]]:
    """candidate_pages 模式选页计划（纯函数，不读文件/不调模型）。

    优先级原则（面向全部传入上下文行，含调用方并入的“已接受但预算外溢”行）：
    - 第 0 梯队：明确封面意图时直接指定物理封面页 1（即使页 1 在索引里 0 单元，用同文档合法证据做锚点）；
    - 第 1 梯队：非卡片正文/表格行的实体、短语与章节匹配页（目录点线行降权；表格问题加权真实 table_row；
      同一 table family 跨页续表页紧随主表页，避免只给半张表）；
    - 第 2 梯队：审稿 answer_evidence_ids / open_evidence_ids 中有非卡片正文的页（优先非卡片锚点）；
    - 第 3 梯队：审稿点名但仅有卡片行的页（Final Open 往往已给过这些页的裁剪图，因此放最后而不是最前）；
    - 第 4 梯队：当前基础视图非卡片页兜底。
    每个返回项 {key:(doc,page), anchor_eid, direct}；chat.py 负责保证非视图内的 anchor_eid 被补入最终视图。
    """
    all_rows: list[Mapping[str, Any]] = []
    seen_eids: set[str] = set()
    row_by_eid: dict[str, Mapping[str, Any]] = {}
    for context in contexts:
        for row in context.get("evidence") or []:
            if not isinstance(row, Mapping):
                continue
            eid = row.get("evidence_id")
            if isinstance(eid, str) and eid and eid not in seen_eids:
                seen_eids.add(eid)
                all_rows.append(row)
                row_by_eid[eid] = row

    visible_ids = {
        r["evidence_id"] for r in (evidence_view.get("evidence") or [])
        if isinstance(r, Mapping) and isinstance(r.get("evidence_id"), str)
    }
    have_pages = {
        key for key in (
            _page_key((im.get("audit") or {}).get("document_id"), (im.get("audit") or {}).get("page_number"))
            for im in current_images if (im.get("audit") or {}).get("source_type") == "page"
        ) if key is not None
    }
    crop_pages = {
        key for key in (
            _page_key((im.get("audit") or {}).get("document_id"), (im.get("audit") or {}).get("page_number"))
            for im in current_images if (im.get("audit") or {}).get("source_type") == "crop"
        ) if key is not None
    }

    id_pages: dict[str, list[tuple[str | None, int]]] = {}
    page_anchors: dict[tuple[str | None, int], list[str]] = {}
    doc_eids: dict[str | None, list[str]] = {}
    doc_noncard_eids: dict[str | None, list[str]] = {}
    for row in all_rows:
        eid = row["evidence_id"]
        doc = row.get("document_id")
        doc_eids.setdefault(doc, []).append(eid)
        if not is_asset_card_row(row):
            doc_noncard_eids.setdefault(doc, []).append(eid)
        keys: list[tuple[str | None, int]] = []
        for ref in row.get("source_refs") or []:
            if not isinstance(ref, Mapping):
                continue
            key = _page_key(doc, ref.get("page_number"))
            if key is None:
                continue
            row_pages = row.get("page_numbers") or []
            if isinstance(row_pages, list) and row_pages and key[1] not in row_pages:
                continue
            if key not in keys:
                keys.append(key)
        if not keys:
            for p in row.get("page_numbers") or []:
                key = _page_key(doc, p)
                if key is not None and key not in keys:
                    keys.append(key)
        id_pages[eid] = keys
        for key in keys:
            page_anchors.setdefault(key, []).append(eid)

    def best_page_anchor(key: tuple[str | None, int], fallback_eids: Sequence[str]) -> str | None:
        cands = page_anchors.get(key) or list(fallback_eids)

        def rank(eid: str) -> tuple[int, int, int]:
            row = row_by_eid.get(eid) or {}
            return (
                0 if not is_asset_card_row(row) else 1,
                0 if eid in visible_ids else 1,
                0 if (row.get("body_text") or "") else 1,
            )

        return sorted(cands, key=rank)[0] if cands else None

    def has_non_card(key: tuple[str | None, int]) -> bool:
        return any(
            not is_asset_card_row(row_by_eid.get(e) or {})
            for e in (page_anchors.get(key) or [])
        )

    ordered: list[dict[str, Any]] = []
    seen_keys: set[tuple[str | None, int]] = set(have_pages)

    def push(
        key: tuple[str | None, int] | None, anchor: str | None, direct: bool, *,
        hint_group: int | None = None,
    ) -> None:
        if key is None or anchor is None or key in seen_keys or key[0] is None:
            return
        seen_keys.add(key)
        item: dict[str, Any] = {"key": key, "anchor_eid": anchor, "direct": bool(direct)}
        if hint_group is not None:
            item["hint_group"] = hint_group
        ordered.append(item)

    # 第 0 梯队：封面页直取
    if cover_intent(question):
        for doc in doc_eids:
            key = (doc, 1)
            anchor = (
                next((e for e in doc_noncard_eids.get(doc, []) if e in visible_ids), None)
                or next((e for e in doc_eids[doc] if e in visible_ids), None)
                or (doc_noncard_eids.get(doc) or doc_eids[doc])[0]
            )
            push(key, anchor, True)

    # 第 0.5 梯队：题面显式页码线索（Pages 25-28 / Page 3 / second page）直取题面原页。
    # 若某条线索的候选页（原页或其文档印刷偏移页）已有整页图在桌上（Final Open 已交付），视为已满足，
    # 不再把 h-off 换算出的其他页塞进剩余补图空位（避免 Pages 18-19 已有 18/19 又硬塞 20/21 污染计数）。
    hints = parse_page_hints_extended(question, include_ordinals=True) or []
    raw_hint_order: list[int] = []
    for h in hints:
        if type(h) is int and h >= 1 and h not in raw_hint_order:
            raw_hint_order.append(h)
    def push_explicit_candidate(h: int, doc: Any, p: int) -> None:
        key = (doc, p)
        page_eids = page_anchors.get(key) or []
        # 整页图锚点优先用该页已在视图中的真实资产卡片：图片 evidence_id 对应页内图片资产且已在视图，
        # 既不触发二次视图重建挤掉其他目标页卡片，也避免拿乱码文本碎片给整页图当标签。
        anchor = (
            next(
                (
                    e for e in page_eids
                    if is_asset_card_row(row_by_eid.get(e) or {}) and e in visible_ids
                ),
                None,
            )
            or next(
                (
                    e for e in page_eids
                    if not is_asset_card_row(row_by_eid.get(e) or {}) and e in visible_ids
                ),
                None,
            )
            or next((e for e in page_eids if is_asset_card_row(row_by_eid.get(e) or {})), None)
            or next((e for e in page_eids if not is_asset_card_row(row_by_eid.get(e) or {})), None)
            or next((e for e in doc_noncard_eids.get(doc, []) if e in visible_ids), None)
            or (doc_noncard_eids.get(doc) or doc_eids[doc])[0]
        )
        push(key, anchor, True, hint_group=h)

    # 两遍推送：先推全部未满足线索的原页 h（保证 Pages 18-19 排在最前的是 [18, 19]），
    # 再推它们的偏移兜底页 h-off（仅在原页图构建失败或前序已满足时作为后备，绝不交错插在原页中间）。
    unsatisfied_pairs: list[tuple[int, Any]] = []
    for h in raw_hint_order:
        for doc in doc_eids:
            off = page_offsets.get(doc) if isinstance(page_offsets, Mapping) else None
            cands = [h]
            if type(off) is int and off != 0 and h - off >= 1:
                cands.append(h - off)
            if any((doc, p) in have_pages for p in cands):
                continue
            unsatisfied_pairs.append((h, doc))
    for h, doc in unsatisfied_pairs:
        push_explicit_candidate(h, doc, h)
    for h, doc in unsatisfied_pairs:
        off = page_offsets.get(doc) if isinstance(page_offsets, Mapping) else None
        if type(off) is int and off != 0 and h - off >= 1:
            push_explicit_candidate(h, doc, h - off)
    # 多页显式范围（如 Pages 18-19、Pages 25-28）只交付题面指定的页，绝不拿其他页凑满 4 页配额；
    # 若这些页已全部由 Final Open 整页图覆盖（ordered 为空），直接返回空计划不再补无关页。
    is_explicit_range = len(hints) >= 2 or bool(
        re.search(r"\bpages\s*\d+\s*(?:-|–|—|~|to)\s*\d+", question or "", re.IGNORECASE)
    )
    if hints and is_explicit_range:
        return ordered

    # 通用优先级补丁（可选开关，底层默认关闭不改变旧调用行为）：
    # M1：ready 零图计数补图名额有限时，审稿人最新点名 answer_evidence_ids 所在页优先于泛词匹配页；
    if review_answer_pages_first:
        seen_rev_ans: set[str] = set()
        for review in reversed(reviews):
            for eid in review.get("answer_evidence_ids") or []:
                if not isinstance(eid, str) or eid in seen_rev_ans:
                    continue
                seen_rev_ans.add(eid)
                for key in id_pages.get(eid) or []:
                    push(key, best_page_anchor(key, [eid]), False)

    # 第 1 梯队：非卡片正文/表格行的实体、短语、章节匹配
    q = question or ""
    phrases: list[str] = []
    for m in re.findall(r"[\"'“”]([^\"'“”]{3,60})[\"'“”]", q):
        phrases.append(m.strip())
    for m in re.findall(r"\b[A-Z][A-Za-z0-9&-]*(?:\s+[A-Z][A-Za-z0-9&-]*)+\b", q):
        if not all(w.lower() in _QUERY_STOPWORDS for w in m.split()):
            if m not in phrases:
                phrases.append(m)

    proper_list: list[str] = []
    content_set: list[str] = []
    for m in re.finditer(r"\b[A-Za-z][A-Za-z0-9-]*\b", q):
        tok = m.group(0)
        low = tok.lower()
        if low in _QUERY_STOPWORDS or len(low) < 2:
            continue
        before = q[: m.start()].rstrip()
        at_sentence_start = (not before) or before[-1] in ".?!:"
        is_proper = tok.isupper() or (
            tok[0].isupper() and not (at_sentence_start and low in _SENTENCE_START_NON_PROPER)
        )
        if is_proper and len(low) >= 2:
            if tok not in proper_list:
                proper_list.append(tok)
        elif len(low) >= 4 and low not in content_set:
            content_set.append(low)
    proper_lows = {t.lower() for t in proper_list}
    content_tokens = [t for t in content_set if t not in proper_lows]
    year_tokens = re.findall(r"\b(?:18|19|20)\d{2}\b", q)
    is_table_question = bool(re.search(r"\b(table|tables|column|columns|row|rows)\b", q, re.IGNORECASE))

    page_row_scores: dict[tuple[str | None, int], list[tuple[float, str, str | None]]] = {}
    tkey_pages: dict[tuple[str, str | None], list[tuple[tuple[str | None, int], str]]] = {}
    for row in all_rows:
        if is_asset_card_row(row):
            continue
        body, prefix = _delivery_row_text_parts(row)
        body_low, prefix_low = body.lower(), prefix.lower()
        score = 0.0
        for ph in phrases:
            pl = ph.lower()
            if pl and pl in body_low:
                score += 10.0
                if ph in body:
                    score += 3.0
        for tok in proper_list:
            if tok in body:
                score += 4.0
            elif tok.lower() in body_low:
                score += 1.5
            if tok in prefix:
                score += 1.5
        for tok in content_tokens:
            if tok in prefix_low:
                score += 2.0
            if tok in body_low:
                score += 1.2
        for yt in year_tokens:
            if re.search(rf"(?<!\d){re.escape(yt)}(?!\d)", body):
                score += 2.0
        if is_table_question and row.get("record_type") == "table_row":
            score += 4.0 if score > 0 else 2.5
        if _DOT_LEADER_RE.search(body):
            score *= 0.2
        if row.get("record_type") != "table_row" and len(body.strip()) < 30:
            score *= 0.3
        eid = row["evidence_id"]
        tkey = _table_unit_key(row)
        for key in id_pages.get(eid) or []:
            if tkey is not None:
                tkey_pages.setdefault((tkey, key[0]), [])
                if (key, eid) not in tkey_pages[(tkey, key[0])]:
                    tkey_pages[(tkey, key[0])].append((key, eid))
            if score <= 0:
                continue
            page_row_scores.setdefault(key, []).append((score, eid, tkey))

    page_agg: list[tuple[float, tuple[str | None, int], str, set[str]]] = []
    for key, items in page_row_scores.items():
        items_sorted = sorted(items, key=lambda x: -x[0])
        top4 = items_sorted[:4]
        agg_score = top4[0][0] + 0.35 * sum(x[0] for x in top4[1:])
        anchor_eid = top4[0][1]
        top_score = top4[0][0]
        tkeys = {
            x[2] for x in items_sorted
            if x[2] is not None and x[0] >= max(2.0, top_score * 0.4)
        }
        page_agg.append((agg_score, key, anchor_eid, tkeys))
    page_agg.sort(key=lambda x: (-x[0], 1 if x[1] in crop_pages else 0, str(x[1])))

    for _, key, anchor_eid, tkeys in page_agg:
        push(key, anchor_eid, False)
        # 同一张跨页表的续表页紧随主表页，避免只给半张表
        for tk in sorted(tkeys):
            siblings = tkey_pages.get((tk, key[0]), [])
            sibling_pages = sorted({s_key for s_key, _ in siblings if s_key != key}, key=lambda k: k[1])
            for s_key in sibling_pages:
                s_eids = [eid for sk, eid in siblings if sk == s_key]
                s_anchor = best_page_anchor(s_key, s_eids)
                push(s_key, s_anchor, False)

    # 第 2 梯队：审稿点名的非卡片页
    for field in ("answer_evidence_ids", "open_evidence_ids"):
        for review in reviews:
            for eid in review.get(field) or []:
                for key in id_pages.get(eid) or []:
                    if has_non_card(key):
                        push(key, best_page_anchor(key, [eid]), False)

    # 第 3 梯队：审稿点名但仅有卡片行的页（放最后，避免空 caption 卡片挤占实体页名额）
    for field in ("open_evidence_ids", "answer_evidence_ids"):
        for review in reviews:
            for eid in review.get(field) or []:
                for key in id_pages.get(eid) or []:
                    push(key, best_page_anchor(key, [eid]), False)

    # 第 4 梯队：当前视图非卡片页兜底
    for row in evidence_view.get("evidence") or []:
        if not isinstance(row, Mapping) or is_asset_card_row(row):
            continue
        eid = row.get("evidence_id")
        for key in id_pages.get(eid) or []:
            push(key, best_page_anchor(key, [eid]), False)
    return ordered


def _build_single_eid_pages(
    contexts: Sequence[Mapping[str, Any]], eid: str, *, service: Any,
    asset_root: str, page_root: str | None,
) -> dict[int, dict[str, Any]]:
    from .vision import build_final_open_images
    try:
        images, _trace = build_final_open_images(
            list(contexts), [eid], service=service, asset_root=asset_root,
            page_root=page_root, max_crops=0, max_pages=16,
        )
    except (OSError, ValueError):
        return {}
    result: dict[tuple[str | None, int], dict[str, Any]] = {}
    for image in images:
        audit = image.get("audit") or {}
        key = _page_key(audit.get("document_id"), audit.get("page_number"))
        if audit.get("source_type") == "page" and key is not None:
            result.setdefault(key, image)
    return result


def section_sandwich_extra_pages(
    contexts: Sequence[Mapping[str, Any]],
    current_images: Sequence[Mapping[str, Any]],
    reviews: Sequence[Mapping[str, Any]],
    max_extra: int = 1,
) -> list[tuple[tuple[str | None, int], str]]:
    """纯追加式夹心漏页补齐：当 current_images 已含同一文档 P 与 P+2 两页整页图，
    且中间页 P+1 在上下文中与 P 或 P+2 共享专指叶子标题（非根标题、长度≥10、跨页数≤8），
    同时 P+1 未被审稿 open_evidence_ids 显式点名时，返回中间页及其锚点 evidence_id（最多 max_extra 个）。
    只用于在原有补图之后追加，绝不替换或挤占任何原有图片。
    """
    if max_extra <= 0:
        return []
    id_pages: dict[str, list[tuple[str | None, int]]] = {}
    row_by_eid: dict[str, Mapping[str, Any]] = {}
    page_anchors: dict[tuple[str | None, int], list[str]] = {}
    for context in contexts:
        for row in context.get("evidence") or []:
            if not isinstance(row, Mapping):
                continue
            eid = row.get("evidence_id")
            doc = row.get("document_id")
            if not isinstance(eid, str) or not eid or doc is None:
                continue
            row_by_eid.setdefault(eid, row)
            keys: list[tuple[str | None, int]] = []
            for ref in row.get("source_refs") or []:
                if not isinstance(ref, Mapping):
                    continue
                pno = ref.get("page_number")
                if type(pno) is not int:
                    continue
                rp = row.get("page_numbers")
                if isinstance(rp, list) and rp and pno not in rp:
                    continue
                if (doc, pno) not in keys:
                    keys.append((doc, pno))
            if not keys:
                for pno in row.get("page_numbers") or []:
                    if type(pno) is int and (doc, pno) not in keys:
                        keys.append((doc, pno))
            id_pages[eid] = keys
            for k in keys:
                page_anchors.setdefault(k, []).append(eid)

    have_pages = {
        (
            (im.get("audit") or {}).get("document_id"),
            (im.get("audit") or {}).get("page_number"),
        )
        for im in current_images
        if isinstance(im, Mapping)
        and (im.get("audit") or {}).get("source_type") == "page"
        and type((im.get("audit") or {}).get("page_number")) is int
        and (im.get("audit") or {}).get("document_id")
    }

    def _leaf_title(row_obj: Mapping[str, Any]) -> str:
        tp = row_obj.get("title_path")
        if isinstance(tp, list) and tp and isinstance(tp[-1], str):
            cand = " ".join(tp[-1].split())
            if len(tp) >= 2 and isinstance(tp[0], str) and cand == " ".join(tp[0].split()):
                return ""
            return cand if len(cand) >= 10 else ""
        return ""

    page_titles: dict[tuple[str | None, int], set[str]] = {}
    for row in row_by_eid.values():
        lt = _leaf_title(row)
        if not lt:
            continue
        for k in id_pages.get(row.get("evidence_id") or "", []):
            page_titles.setdefault(k, set()).add(lt)
    title_freq: dict[str, int] = {}
    for ts in page_titles.values():
        for t in ts:
            title_freq[t] = title_freq.get(t, 0) + 1

    open_keys_all: set[tuple[str | None, int]] = set()
    for review in reviews:
        for eid in review.get("open_evidence_ids") or []:
            for k in id_pages.get(eid, []):
                open_keys_all.add(k)

    out: list[tuple[tuple[str | None, int], str]] = []
    seen_mid: set[tuple[str | None, int]] = set()
    docs = sorted({k[0] for k in have_pages if k[0] is not None})
    for doc in docs:
        ps = sorted(p for (d, p) in have_pages if d == doc)
        for pno in ps:
            mid = pno + 1
            right = pno + 2
            if (doc, right) not in have_pages:
                continue
            mid_key = (doc, mid)
            if mid_key in have_pages or mid_key in open_keys_all or mid_key in seen_mid:
                continue
            ts_mid = page_titles.get(mid_key) or set()
            if not ts_mid:
                continue
            flank_ts = (page_titles.get((doc, pno)) or set()) | (page_titles.get((doc, right)) or set())
            shared = [t for t in (ts_mid & flank_ts) if title_freq.get(t, 0) <= 8]
            if not shared:
                continue
            eids_on_mid = page_anchors.get(mid_key) or []
            if not eids_on_mid:
                continue
            seen_mid.add(mid_key)
            out.append((mid_key, eids_on_mid[0]))
            if len(out) >= max_extra:
                return out
    return out


def _apply_conservative_append(
    *, contexts: Sequence[Mapping[str, Any]], evidence_view: Mapping[str, Any],
    reviews: Sequence[Mapping[str, Any]], current_images: Sequence[Mapping[str, Any]],
    service: Any, asset_root: str, page_root: str | None, max_pages: int,
    trace: dict[str, Any], mode: str = "conservative_append",
    question: str = "", selection_mode: str = "baseline",
    page_cap_override: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any] | None]:
    if int(max_pages) <= 0:
        # max_pages=0 是显式「不要整页图」，不能被保守下限悄悄抬回 4 页。
        trace.update({
            "status": "no_op", "reason": "vision_max_pages_disabled",
            "image_set_changed": False,
        })
        return list(current_images), trace, None
    current_page_count = sum(
        (image.get("audit") or {}).get("source_type") == "page" for image in current_images
    )
    page_cap = (
        max(int(page_cap_override), current_page_count)
        if page_cap_override is not None else max(int(max_pages), CONSERVATIVE_APPEND_PAGE_CAP)
    )
    needed = max(0, page_cap - current_page_count)

    eid_cache: dict[str, dict[int, dict[str, Any]]] = {}
    collected: list[dict[str, Any]] = []
    if selection_mode == "candidate_pages":
        from .vision import build_direct_page_image
        plan = plan_candidate_delivery_pages(
            contexts, evidence_view, reviews, question, current_images,
            page_offsets=_service_page_offsets(service),
            review_answer_pages_first=bool(page_cap_override is not None),
        )
        trace["selection_mode"] = selection_mode
        trace["target_pages"] = [
            {"document_id": item["key"][0], "page_number": item["key"][1]}
            for item in plan[:max(needed, 1)]
        ]
        if needed == 0 or not plan:
            trace.update({
                "status": "no_op",
                "reason": "delivery_page_cap_already_full" if needed == 0 else "no_missing_target_pages",
                "image_set_changed": False,
            })
            return list(current_images), trace, None
        satisfied_hint_groups: set[int] = set()
        for item in plan:
            if len(collected) >= needed:
                break
            hg = item.get("hint_group")
            # 同一条显式页码线索（原页与 h-off 兜底页）最多交付一张整页图：原页成功即不再塞偏移页。
            if hg is not None and hg in satisfied_hint_groups:
                continue
            key = item["key"]
            eid = item["anchor_eid"]
            image = None
            if not item["direct"]:
                if eid not in eid_cache:
                    eid_cache[eid] = _build_single_eid_pages(
                        contexts, eid, service=service, asset_root=asset_root, page_root=page_root,
                    )
                image = eid_cache[eid].get(key)
            if image is None:
                image, _err = build_direct_page_image(
                    contexts, key[0], key[1], eid, service=service,
                    asset_root=asset_root, page_root=page_root,
                )
            if image is not None:
                collected.append(image)
                if hg is not None:
                    satisfied_hint_groups.add(hg)
    else:
        target_keys, page_ids = missing_page_candidates(
            contexts, evidence_view, reviews, current_images,
        )
        trace["target_pages"] = [
            {"document_id": document_id, "page_number": page} for document_id, page in target_keys
        ]
        if needed == 0 or not target_keys:
            trace.update({
                "status": "no_op",
                "reason": "delivery_page_cap_already_full" if needed == 0 else "no_missing_target_pages",
                "image_set_changed": False,
            })
            return list(current_images), trace, None
        for key in target_keys:
            if len(collected) >= needed:
                break
            for eid in page_ids.get(key, []):
                if eid not in eid_cache:
                    eid_cache[eid] = _build_single_eid_pages(
                        contexts, eid, service=service, asset_root=asset_root, page_root=page_root,
                    )
                image = eid_cache[eid].get(key)
                if image is not None:
                    collected.append(image)
                    break

    extra_sandwich_info: list[dict[str, Any]] = []
    if selection_mode == "candidate_pages":
        for mid_key, anchor_eid in section_sandwich_extra_pages(
            contexts, current_images, reviews, max_extra=1,
        ):
            image = None
            if anchor_eid not in eid_cache:
                eid_cache[anchor_eid] = _build_single_eid_pages(
                    contexts, anchor_eid, service=service, asset_root=asset_root, page_root=page_root,
                )
            image = eid_cache[anchor_eid].get(mid_key)
            if image is None:
                image, _err = build_direct_page_image(
                    contexts, mid_key[0], mid_key[1], anchor_eid,
                    service=service, asset_root=asset_root, page_root=page_root,
                )
            if image is not None:
                collected.append(image)
                extra_sandwich_info.append({"page_number": mid_key[1], "evidence_id": anchor_eid})
    effective_page_cap = page_cap + len(extra_sandwich_info)
    if not collected:
        trace.update({"status": "fallback", "reason": "no_new_delivery_pages_built"})
        return list(current_images), trace, None
    if extra_sandwich_info:
        trace["section_sandwich_extra_pages"] = extra_sandwich_info

    merged, merge_info = merge_append_only_pages(collected, current_images, page_cap=effective_page_cap)
    trace.update(merge_info)
    before_sha = {(image.get("audit") or {}).get("sha256") for image in current_images}
    after_sha = {(image.get("audit") or {}).get("sha256") for image in merged}
    if before_sha == after_sha:
        trace.update({
            "status": "no_op", "reason": "image_set_unchanged",
            "attached_delivery_evidence_ids": [], "image_set_changed": False,
        })
        return list(current_images), trace, None

    collected_sha = {(image.get("audit") or {}).get("sha256") for image in collected}
    attached_delivery = [
        image for image in merged if (image.get("audit") or {}).get("sha256") in collected_sha
    ]
    attached_ids = sorted({image["audit"]["evidence_id"] for image in attached_delivery})
    attached_pages = [
        (image.get("audit") or {}).get("page_number")
        for image in attached_delivery
        if type((image.get("audit") or {}).get("page_number")) is int
    ]
    attached_page_keys = [
        {
            "document_id": (image.get("audit") or {}).get("document_id"),
            "page_number": (image.get("audit") or {}).get("page_number"),
        }
        for image in attached_delivery
        if type((image.get("audit") or {}).get("page_number")) is int
    ]
    trace.update({
        "status": "applied", "reason": None,
        "attached_delivery_evidence_ids": attached_ids,
        "attached_delivery_pages": attached_pages,
        "attached_delivery_page_keys": attached_page_keys,
        "image_set_changed": True,
        "delivery_page_cap": page_cap,
    })
    usage_rules = [
        "在原有图片基础上额外追加了候选相关页整图（未替换原图），用于核对 OCR 漏项、图表与跨页上下文。",
        "只采用与问题目标平台、指标、期间和对象相符的图内信息；无关页面内容不要强行写入答案。",
        "引用时使用当前 evidence 与提示中真实存在的 evidence_id；整页图不证明其他未附页的内容。",
    ]
    prompt = {
        "schema_version": DELIVERY_SCHEMA, "mode": mode,
        "attached_delivery_evidence_ids": attached_ids,
        "attached_delivery_pages": attached_pages,
        "usage_rules": usage_rules,
    }
    return merged, trace, prompt


def apply_answer_context_delivery(
    *, mode: str, question: str, contexts: Sequence[Mapping[str, Any]],
    evidence_view: Mapping[str, Any], reviews: Sequence[Mapping[str, Any]],
    current_images: Sequence[Mapping[str, Any]], service: Any, asset_root: str | None,
    page_root: str | None, max_crops: int, max_pages: int,
    selection_mode: str = "baseline", ready_list_count_delivery: str = "off",
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any] | None]:
    """返回 (合并后的图片, trace, 给回答器的说明)；不修改输入列表。"""
    if selection_mode not in DELIVERY_PAGE_SELECTION_MODES:
        raise ValueError("delivery_page_selection_mode_invalid")
    if ready_list_count_delivery not in READY_LIST_COUNT_DELIVERY_MODES:
        raise ValueError("ready_list_count_delivery_mode_invalid")
    gate = delivery_gate(
        question, reviews, mode=mode, ready_list_count_delivery=ready_list_count_delivery,
        has_images=bool(current_images),
    )
    trace: dict[str, Any] = {
        "schema_version": DELIVERY_SCHEMA, "status": "not_applicable", "reason": gate["reason"],
        "gate": gate, "current_image_count": len(current_images),
    }
    if mode == "off":
        return list(current_images), trace, None
    if not gate["trigger"]:
        return list(current_images), trace, None
    if asset_root is None:
        trace.update({"status": "fallback", "reason": "vision_asset_root_not_configured"})
        return list(current_images), trace, None
    return _apply_conservative_append(
        contexts=contexts, evidence_view=evidence_view, reviews=reviews,
        current_images=current_images, service=service, asset_root=asset_root,
        page_root=page_root, max_pages=max_pages, trace=trace, mode=mode,
        question=question, selection_mode=selection_mode,
        page_cap_override=2 if gate.get("reason") == "ready_zero_image_list_count_gate" else None,
    )
