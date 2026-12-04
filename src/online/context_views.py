"""给复核／回答模型的紧凑证据视图；不复制权限、DSN 或完整检索日志。"""
from __future__ import annotations

from copy import deepcopy
from typing import Any, Mapping, Sequence


def evidence_prompt_view(
    contexts: Sequence[Mapping[str, Any]], *, max_chars: int,
) -> dict[str, Any]:
    if type(max_chars) is not int or max_chars < 1:
        raise ValueError("evidence_view_max_chars_must_be_positive_integer")
    rows_by_context = [list(context.get("evidence") or []) for context in contexts]
    selected: dict[str, dict[str, Any]] = {}
    omitted: set[str] = set()
    used = 0
    max_rows = max((len(rows) for rows in rows_by_context), default=0)
    # 外层重规划轮次之间也轮转，避免第一轮证据耗尽最终回答预算。
    for row_index in range(max_rows):
        for rows in rows_by_context:
            if row_index >= len(rows):
                continue
            row = rows[row_index]
            evidence_id = row.get("evidence_id")
            if not isinstance(evidence_id, str) or not evidence_id:
                continue
            if evidence_id in selected:
                continue
            text = row.get("body_text") or row.get("search_text") or ""
            prefix = row.get("context_prefix") or ""
            cost = len(prefix) + len(text)
            if used + cost > max_chars:
                omitted.add(evidence_id)
                continue
            selected[evidence_id] = {
                "evidence_id": evidence_id,
                "document_id": row.get("document_id"),
                "unit_id": row.get("unit_id"),
                "parent_id": row.get("parent_id"),
                "record_type": row.get("record_type"),
                "context_prefix": prefix,
                "text": text,
                "title_path": deepcopy(row.get("title_path") or []),
                "page_numbers": deepcopy(row.get("page_numbers") or []),
                "source_refs": deepcopy(row.get("source_refs") or []),
                "quality_status": row.get("quality_status"),
            }
            used += cost
    return {
        "evidence": list(selected.values()),
        "used_chars": used,
        "limit_chars": max_chars,
        "omitted_evidence_ids": sorted(omitted),
    }


def context_review_view(contexts: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    result = []
    for context in contexts:
        result.append({
            "task_id": context.get("task_id"),
            "status": context.get("status"),
            "query_plan": deepcopy(context.get("query_plan")),
            "coverage": deepcopy(context.get("coverage")),
            "gaps": deepcopy(context.get("gaps") or []),
            "evidence_groups": [{
                key: deepcopy(group.get(key))
                for key in (
                    "group_id", "required", "depends_on", "accepted_evidence_count",
                    "accepted_document_count", "retrieval_covered", "context_covered",
                    "rejected_candidate_reasons",
                )
            } for group in context.get("evidence_groups") or []],
        })
    return result
