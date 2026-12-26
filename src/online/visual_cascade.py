"""AdaptiveChatEngine 的视觉计数级联编排。

只在实验模式非 off 时运行。原回答先产生并作为 D 的比较对象；策略成功或明确 partial
才改写结果，其余情况保留原回答。所有引用均限制在当前可见证据或已授权扩展证据中。
"""
from __future__ import annotations

import re
from typing import Any, Mapping

from .answering import validate_chat_answer
from .model_client import ModelBudgetExceeded, ModelCallBudget
from .visual_count import (
    has_multi_page_scope,
    run_mode_a,
    run_mode_b,
    run_mode_d,
    visual_count_intent,
)
from .visual_observations import (
    build_visual_candidate_pool,
    expand_same_page_evidence_rows,
)


VISUAL_CASCADE_TRACE_SCHEMA = "vision-cascade-trace.v1"


def _safe_error_code(exc: BaseException) -> str:
    text = str(exc)
    if text and len(text) <= 120 and all(char.isalnum() or char == "_" for char in text):
        return text
    return type(exc).__name__


def _page_numbers_for_rows(rows: list[Mapping[str, Any]]) -> set[int]:
    pages = {
        ref.get("page_number")
        for row in rows for ref in (row.get("source_refs") or [])
        if isinstance(ref, Mapping) and type(ref.get("page_number")) is int
    }
    for row in rows:
        if pages:
            break
        pages.update(item for item in (row.get("page_numbers") or []) if type(item) is int)
    return pages


_EXPLICIT_PAGE_PATTERNS = (
    re.compile(r"\bpages?\s+(?:number\s+|no\.?\s*)?(\d+)\b", re.IGNORECASE),
    re.compile(r"第\s*(\d+)\s*页"),
)


def _resolve_target_page(
    question: str, base_rows: list[Mapping[str, Any]], base_pages: set[int],
) -> tuple[int | None, str]:
    """把视觉计数锁定到单一目标页，避免把多个检索页的候选混进一次独立求和。"""
    if isinstance(question, str):
        if has_multi_page_scope(question):
            # 页码范围／多页并列：只取第一个页码当目标页会把"数了一页"当成完整答案。
            return None, "question_multi_page_scope"
        for pattern in _EXPLICIT_PAGE_PATTERNS:
            match = pattern.search(question)
            if match:
                page = int(match.group(1))
                if page >= 1:
                    return page, "question_explicit_page"
        if re.search(r"\bcover\b", question, re.IGNORECASE) or "封面" in question:
            return 1, "question_cover_page1"
    if len(base_pages) == 1:
        return next(iter(base_pages)), "single_base_page"
    # 多页命中时优先按带图像块 bbox 的 source_ref 投票；平局取较小页码，不跨页混算。
    votes: dict[int, int] = {}
    for row in base_rows:
        asset_blocks = {
            ref.get("block_id") for ref in (row.get("asset_refs") or [])
            if isinstance(ref, Mapping) and isinstance(ref.get("block_id"), str)
        }
        for ref in (row.get("source_refs") or []):
            if not isinstance(ref, Mapping) or ref.get("bbox") is None:
                continue
            page = ref.get("page_number")
            if type(page) is not int or page < 1:
                continue
            if asset_blocks and ref.get("block_id") not in asset_blocks:
                continue
            votes[page] = votes.get(page, 0) + 1
    if votes:
        return sorted(votes.items(), key=lambda item: (-item[1], item[0]))[0][0], "image_block_vote"
    if base_pages:
        return sorted(base_pages)[0], "lowest_base_page"
    return None, "unresolved"


def apply_visual_cascade(
    *, result: Mapping[str, Any], question: str, contexts: list[Mapping[str, Any]],
    evidence_view: Mapping[str, Any], final_open_ids: list[str], answer_mode: str,
    budget: ModelCallBudget, service: Any, principals: set[str],
    vision_asset_root: str, vision_page_root: str | None, client: Any,
    response_format: bool, mode: str, max_images: int, max_local_calls: int,
    max_verifier_calls: int, max_tokens: int, unresolved: str,
) -> dict[str, Any]:
    if mode == "off":
        return dict(result)
    output = dict(result)
    visible_ids = {
        row.get("evidence_id") for row in (evidence_view.get("evidence") or [])
        if isinstance(row, Mapping) and isinstance(row.get("evidence_id"), str)
    }
    open_ids = [item for item in final_open_ids if item in visible_ids]
    trace: dict[str, Any] = {
        "schema_version": VISUAL_CASCADE_TRACE_SCHEMA,
        "mode": mode, "applied": False, "decision": "not_applicable",
        "answer_source": None,
    }
    output["vision_cascade"] = trace

    def keep_original(reason: str, *, decision: str = "fallback") -> dict[str, Any]:
        trace["applied"] = decision != "not_applicable"
        trace["decision"] = decision
        trace["answer_source"] = "original_answer_fallback" if decision == "fallback" else None
        trace["reason"] = reason
        trace["model_usage"] = budget.snapshot()
        return output

    if not open_ids:
        return keep_original("no_visible_final_open_evidence", decision="not_applicable")
    intent = visual_count_intent(question)
    trace["question_route"] = intent
    if not intent["supported"]:
        return keep_original(intent["reason"], decision="not_applicable")

    open_id_set = set(open_ids)
    base_rows = [
        row for context in contexts for row in (context.get("evidence") or [])
        if isinstance(row, Mapping) and row.get("evidence_id") in open_id_set
    ]
    if not base_rows:
        return keep_original("open_evidence_rows_missing", decision="not_applicable")
    if client is None:
        return keep_original("vision_cascade_client_unavailable")

    base_pages = _page_numbers_for_rows(base_rows)
    initial_target_page, page_source = _resolve_target_page(question, base_rows, base_pages)
    trace["target_page_number"] = initial_target_page
    trace["target_page_source"] = page_source
    # 多页场景下靠图像块投票猜出的页可能根本不是题目指的页；猜错页得到的 0 也是自信的错答案。
    # 只有页范围由问题显式锚定（封面/具体页码）或所有证据本身同页时才允许级联接管。
    if page_source not in {
        "question_explicit_page", "question_cover_page1", "single_base_page",
    }:
        return keep_original(
            "target_page_not_explicitly_scoped", decision="not_applicable",
        )
    try:
        additional_rows, expansion_trace = expand_same_page_evidence_rows(
            contexts, allowed_evidence_ids=set(open_ids), service=service,
            principals=principals, target_page_number=initial_target_page,
        )
        candidate_contexts: list[Mapping[str, Any]] = list(contexts)
        if additional_rows:
            candidate_contexts.append({"evidence": additional_rows, "evidence_source": "knowledge_units"})
        candidate_allowed_ids = open_id_set | {row["evidence_id"] for row in additional_rows}
        pool = build_visual_candidate_pool(
            candidate_contexts, allowed_evidence_ids=candidate_allowed_ids,
            service=service, asset_root=vision_asset_root, page_root=vision_page_root,
            target_page_number=initial_target_page, max_images=max_images,
        )
        trace["expansion"] = expansion_trace
        trace["pool"] = pool.to_dict()
        # 程序答案可以引用原有可见证据，或本次服务层授权的扩展证据。
        allowed_answer_ids = set(visible_ids) | {row["evidence_id"] for row in additional_rows}
        # 让 context_evidence 能解析扩展证据；不改变检索结果本身。
        output["task_contexts"] = candidate_contexts
        trace["additional_evidence_ids"] = [row["evidence_id"] for row in additional_rows]
    except (ValueError, OSError, ModelBudgetExceeded) as exc:
        return keep_original(f"candidate_preparation_{_safe_error_code(exc)}")

    target_page = initial_target_page
    if target_page is None and len(pool.target_pages) == 1:
        target_page = pool.target_pages[0]
    page_candidates = [
        item for item in pool.page_candidates
        if item.unavailable_reason is None and (target_page is None or item.scope.page_number == target_page)
    ]
    page_candidate = sorted(page_candidates, key=lambda item: item.key)[0] if page_candidates else None
    if mode in {"a", "d"} and page_candidate is None:
        return keep_original("whole_page_candidate_unavailable")

    original_answer = {
        "schema_version": "chat-answer.v1",
        "status": output.get("status") if output.get("status") in {"answered", "partial"} else "partial",
        "answer": output.get("answer") if isinstance(output.get("answer"), str) else "",
        "evidence_ids": list(output.get("evidence_ids") or []),
    }
    trace["original_result"] = {
        "status": output.get("status"), "answer": output.get("answer"),
        "evidence_ids": list(output.get("evidence_ids") or []),
    }

    try:
        if mode == "a":
            strategy = run_mode_a(
                client, question=question, page_candidate=page_candidate, budget=budget,
                allowed_evidence_ids=allowed_answer_ids, max_local_calls=max_local_calls,
                max_tokens=max_tokens, response_format=response_format,
                unresolved=unresolved, fallback_answer=original_answer,
            )
        elif mode == "b":
            strategy = run_mode_b(
                client, question=question, pool=pool, budget=budget,
                allowed_evidence_ids=allowed_answer_ids, max_local_calls=max_local_calls,
                max_tokens=max_tokens, response_format=response_format,
                unresolved=unresolved, fallback_answer=original_answer,
            )
        elif mode == "d":
            strategy = run_mode_d(
                client, question=question, pool=pool, page_candidate=page_candidate,
                current_answer=original_answer, budget=budget,
                allowed_evidence_ids=allowed_answer_ids, max_local_calls=max_local_calls,
                max_verifier_calls=max_verifier_calls, max_tokens=max_tokens,
                response_format=response_format, unresolved=unresolved,
            )
        else:
            return keep_original("unsupported_cascade_mode", decision="not_applicable")
    except (ValueError, OSError, ModelBudgetExceeded) as exc:
        return keep_original(f"strategy_{_safe_error_code(exc)}")

    trace["strategy"] = strategy
    trace["applied"] = True
    trace["decision"] = strategy["decision"]
    trace["answer_source"] = strategy.get("trace", {}).get("answer_source")
    trace["model_usage"] = budget.snapshot()
    decision = strategy["decision"]
    answer = strategy.get("answer")

    if decision in {"answered", "partial"} and answer is not None:
        try:
            checked = validate_chat_answer(answer, allowed_evidence_ids=allowed_answer_ids)
        except ValueError as exc:
            trace["engine_validation_error"] = _safe_error_code(exc)
            trace["decision"] = "fallback"
            trace["answer_source"] = "original_answer_fallback"
            return output
        original_status = output.get("status")
        output["status"] = checked["status"]
        output["answer"] = checked["answer"]
        output["evidence_ids"] = checked["evidence_ids"]
        # 策略产出的答案已通过引用验证，不再保留原回答器失败的 error，避免评分器把策略结果当 run error。
        output.pop("error", None)
        if checked["status"] == "answered":
            if answer_mode == "partial":
                output["answer_promoted_from_partial"] = True
            else:
                output.pop("answer_promoted_from_partial", None)
        else:
            if original_status == "answered" and answer_mode == "answered":
                output["vision_cascade_downgraded_to_partial"] = True
            output.pop("answer_promoted_from_partial", None)
        return output

    trace["decision"] = "fallback"
    trace["answer_source"] = "original_answer_fallback"
    return output
