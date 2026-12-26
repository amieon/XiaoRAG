"""Answer-Context Page Delivery：用 reviewer 已选答案证据定位页面，只交付整页图。

与 SLIDERS 数值抽取无关，默认关闭。候选 evidence_id 始终限定在当前最终文本视图，
保证随附图 evidence_id 同时也是回答器允许引用的 evidence_id。
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

from .visual_count import visual_count_intent


ANSWER_CONTEXT_DELIVERY_MODES = {
    "off", "conservative", "conservative_append", "conservative_append_all",
}
DELIVERY_SCHEMA = "answer-context-page-delivery.v1"
# conservative_append：触发门槛与 conservative 相同，但只补尚未整页附上的页，只增不减地追加，
# 允许最终整页总数达到该上限（off 臂 Final Open 本身仍按 max_pages=2 构建）。
# conservative_append_all：不区分 ready / non-ready 都按同一“只加不减”规则补到页数上限
# （借鉴 Deep Reader：复杂表格、图表标题与多级表头在 OCR 文本中易失真，ready 也应核对原页图）。
CONSERVATIVE_APPEND_PAGE_CAP = 4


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


def delivery_gate(question: str, reviews: Sequence[Mapping[str, Any]], *, mode: str) -> dict[str, Any]:
    """非 ready 审稿触发整页交付；不再用题面关键词门槛拦截。

    实测旧 visual_or_table_question 词表（仅认字面 table/chart/figure/image 等词）会把
    “LinkedIn 占比多少”“第2页第一个矩形框里写了什么”等自然问法全部漏掉，导致该机制在
    v4 全量 116 题里触发 0 次、非 ready 轮次被迫无图 partial。visual_or_table_question
    仍作为元数据写入 gate trace，仅用于分析，不参与放行判定。
    """
    if mode not in ANSWER_CONTEXT_DELIVERY_MODES:
        raise ValueError("answer_context_delivery_mode_invalid")
    latest = reviews[-1] if reviews else {}
    status = latest.get("status") or "missing"
    visual_table = visual_or_table_question(question)
    review_not_ready = status != "ready"
    trigger = (
        mode == "conservative_append_all"
        or (mode in {"conservative", "conservative_append"} and review_not_ready)
    )
    if not trigger:
        reason = "mode_off" if mode == "off" else "review_latest_status_ready"
    elif mode == "conservative_append_all":
        reason = "all_review_status_page_delivery_gate"
    else:
        reason = "nonready_review_page_delivery_gate"
    return {
        "mode": mode, "trigger": trigger, "reason": reason,
        "visual_or_table_question": visual_table,
        "latest_review_status": status, "review_not_ready": review_not_ready,
    }


def candidate_evidence_ids(
    reviews: Sequence[Mapping[str, Any]], *, fallback_ids: Sequence[str], visible_ids: set[str],
) -> list[str]:
    """按审稿先后顺序去重取 answer_evidence_ids，再与当前视图允许引用 ID 取交集。"""
    ordered: list[str] = []
    for review in reviews:
        for evidence_id in review.get("answer_evidence_ids") or []:
            if isinstance(evidence_id, str) and evidence_id and evidence_id not in ordered:
                ordered.append(evidence_id)
    if not ordered:
        ordered.extend(evidence_id for evidence_id in fallback_ids if isinstance(evidence_id, str) and evidence_id)
    return [evidence_id for evidence_id in ordered if evidence_id in visible_ids]


def merge_delivery_images(
    delivery_images: Sequence[Mapping[str, Any]], current_images: Sequence[Mapping[str, Any]], *,
    max_crops: int, max_pages: int,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """交付整页优先，其次保留现有图；SHA 去重且总页/裁块配额不放大。"""
    if not delivery_images:
        return list(current_images), {
            "added_image_count": 0, "merged_image_count": len(current_images),
            "merged_page_image_count": sum(
                (image.get("audit") or {}).get("source_type") == "page" for image in current_images
            ),
        }
    result: list[dict[str, Any]] = []
    seen_sha: set[str] = set()
    crops = 0
    pages = 0
    for image in [*delivery_images, *current_images]:
        audit = image.get("audit") or {}
        digest = audit.get("sha256")
        if not isinstance(digest, str) or not digest or digest in seen_sha:
            continue
        kind = audit.get("source_type")
        if kind == "page":
            if pages >= max_pages:
                continue
            pages += 1
        elif kind == "crop":
            if crops >= max_crops:
                continue
            crops += 1
        seen_sha.add(digest)
        result.append(dict(image))
    added = sum(
        (image.get("audit") or {}).get("sha256") not in {
            (item.get("audit") or {}).get("sha256") for item in current_images
        }
        for image in result
    )
    return result, {
        "added_image_count": added, "merged_image_count": len(result),
        "merged_page_image_count": pages,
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


def _apply_conservative_append(
    *, contexts: Sequence[Mapping[str, Any]], evidence_view: Mapping[str, Any],
    reviews: Sequence[Mapping[str, Any]], current_images: Sequence[Mapping[str, Any]],
    service: Any, asset_root: str, page_root: str | None, max_pages: int,
    trace: dict[str, Any], mode: str = "conservative_append",
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any] | None]:
    if int(max_pages) <= 0:
        # max_pages=0 是显式「不要整页图」，不能被保守下限悄悄抬回 4 页。
        trace.update({
            "status": "no_op", "reason": "vision_max_pages_disabled",
            "image_set_changed": False,
        })
        return list(current_images), trace, None
    page_cap = max(int(max_pages), CONSERVATIVE_APPEND_PAGE_CAP)
    current_page_count = sum(
        (image.get("audit") or {}).get("source_type") == "page" for image in current_images
    )
    needed = max(0, page_cap - current_page_count)
    target_keys, page_ids = missing_page_candidates(contexts, evidence_view, reviews, current_images)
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

    eid_cache: dict[str, dict[int, dict[str, Any]]] = {}
    collected: list[dict[str, Any]] = []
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

    if not collected:
        trace.update({"status": "fallback", "reason": "no_new_delivery_pages_built"})
        return list(current_images), trace, None

    merged, merge_info = merge_append_only_pages(collected, current_images, page_cap=page_cap)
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
    if mode == "conservative_append_all":
        usage_rules.append(
            "涉及表格、图表、示意图标题或多级表头时，优先按原页图里的表头层级、行列对齐与图注核对正文文字，纠正 OCR 错列或漏字。"
        )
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
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any] | None]:
    """返回 (合并后的图片, trace, 给回答器的说明)；不修改输入列表。"""
    gate = delivery_gate(question, reviews, mode=mode)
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
    if mode in {"conservative_append", "conservative_append_all"}:
        return _apply_conservative_append(
            contexts=contexts, evidence_view=evidence_view, reviews=reviews,
            current_images=current_images, service=service, asset_root=asset_root,
            page_root=page_root, max_pages=max_pages, trace=trace, mode=mode,
        )

    visible_ids = {
        row["evidence_id"] for row in (evidence_view.get("evidence") or [])
        if isinstance(row, Mapping) and isinstance(row.get("evidence_id"), str)
    }
    fallback_ids = [row["evidence_id"] for row in (evidence_view.get("evidence") or []) if isinstance(row, Mapping) and isinstance(row.get("evidence_id"), str)]
    candidate_ids = candidate_evidence_ids(reviews, fallback_ids=fallback_ids, visible_ids=visible_ids)
    trace["candidate_evidence_ids"] = candidate_ids
    if not candidate_ids:
        trace.update({"status": "fallback", "reason": "no_visible_answer_evidence_ids_for_delivery"})
        return list(current_images), trace, None

    from .vision import build_final_open_images
    try:
        delivery_images, image_trace = build_final_open_images(
            list(contexts), candidate_ids, service=service, asset_root=asset_root,
            page_root=page_root, max_crops=0, max_pages=max_pages,
        )
    except (OSError, ValueError) as exc:
        trace.update({"status": "fallback", "reason": f"delivery_image_build_failed:{type(exc).__name__}"})
        return list(current_images), trace, None

    merged, merge_info = merge_delivery_images(
        delivery_images, current_images, max_crops=max_crops, max_pages=max_pages,
    )
    trace["image_trace"] = image_trace
    trace.update(merge_info)
    delivery_sha = {
        (image.get("audit") or {}).get("sha256") for image in delivery_images
    }
    attached_delivery = [
        image for image in merged if (image.get("audit") or {}).get("sha256") in delivery_sha
    ]
    if not attached_delivery:
        trace.update({"status": "fallback", "reason": "no_delivery_pages_survived_merge"})
        return list(current_images), trace, None

    attached_ids = sorted({image["audit"]["evidence_id"] for image in attached_delivery})
    attached_pages = sorted({image["audit"]["page_number"] for image in attached_delivery if type(image["audit"].get("page_number")) is int})
    before_sha = {(image.get("audit") or {}).get("sha256") for image in current_images}
    after_sha = {(image.get("audit") or {}).get("sha256") for image in merged}
    if before_sha == after_sha:
        # 图片一张都没换时不附带额外说明，保证 on 臂输入与 off 臂完全一致（严格零副作用）。
        trace.update({
            "status": "no_op",
            "reason": "image_set_unchanged",
            "attached_delivery_evidence_ids": [],
            "delivery_candidate_pages": attached_pages,
            "image_set_changed": False,
        })
        return list(current_images), trace, None
    trace.update({
        "status": "applied",
        "reason": None,
        "attached_delivery_evidence_ids": attached_ids,
        "attached_delivery_pages": attached_pages,
        "image_set_changed": True,
    })
    prompt = {
        "schema_version": DELIVERY_SCHEMA, "mode": mode,
        "attached_delivery_evidence_ids": attached_ids,
        "attached_delivery_pages": attached_pages,
        "usage_rules": [
            "随消息附带的整页图来自 reviewer 已选答案相关证据所在页，可用于核对 OCR 漏项、图表与跨页上下文。",
            "只采用与问题目标平台、指标、期间和对象相符的图内信息；无关页面内容不要强行写入答案。",
            "引用时使用当前 evidence 与提示中真实存在的 evidence_id；整页图不证明其他未附页的内容。",
        ],
    }
    return merged, trace, prompt
