"""给复核／回答模型的紧凑证据视图；不复制权限、DSN 或完整检索日志。"""
from __future__ import annotations

from copy import deepcopy
from typing import Any, Iterable, Mapping, Sequence


PROMPT_SOURCE_REF_LIMIT = 4
_PROMPT_SOURCE_REF_KEYS = (
    "block_id", "unit_id", "unit_index", "unit_type", "page_number",
    "bbox", "polygon", "char_start", "char_end", "source_type", "confidence", "native_id",
)


def _prompt_source_refs(value: Any) -> tuple[list[dict[str, Any]], int]:
    """只给模型必要定位；完整页面元数据和原始 source 保留在 TaskContext。"""
    if not isinstance(value, list):
        return [], 0
    compact = []
    for ref in value[:PROMPT_SOURCE_REF_LIMIT]:
        if not isinstance(ref, Mapping):
            continue
        row = {
            key: deepcopy(ref[key])
            for key in _PROMPT_SOURCE_REF_KEYS
            if key in ref and ref[key] is not None
        }
        if row:
            compact.append(row)
    return compact, max(0, len(value) - len(compact))


def _visible_conflicts(
    contexts: Sequence[Mapping[str, Any]], visible_ids: set[str],
) -> list[dict[str, Any]]:
    """只保留仍能在提示中引用的冲突；被预算挤掉的证据不能要求模型引用。"""
    by_id: dict[str, Mapping[str, Any]] = {}
    for context in contexts:
        for conflict in context.get("conflicts") or []:
            if not isinstance(conflict, Mapping):
                continue
            conflict_id = conflict.get("conflict_id")
            if isinstance(conflict_id, str) and conflict_id and conflict_id not in by_id:
                by_id[conflict_id] = conflict
    result = []
    for conflict_id in sorted(by_id):
        conflict = by_id[conflict_id]
        values = []
        for value in conflict.get("values") or []:
            if not isinstance(value, Mapping):
                continue
            ids = [
                item for item in value.get("evidence_ids") or []
                if isinstance(item, str) and item in visible_ids
            ]
            if not ids:
                continue
            row = deepcopy(dict(value))
            row["evidence_ids"] = ids
            values.append(row)
        if len(values) < 2:
            continue
        row = deepcopy(dict(conflict))
        row["values"] = values
        row["distinct_value_count"] = len(values)
        row["evidence_ids"] = sorted({
            item for value in values for item in value["evidence_ids"]
        })
        result.append(row)
    return result


def evidence_prompt_view(
    contexts: Sequence[Mapping[str, Any]], *, max_chars: int,
    only_ids: Iterable[str] | None = None, priority_ids: Iterable[str] | None = None,
) -> dict[str, Any]:
    if type(max_chars) is not int or max_chars < 1:
        raise ValueError("evidence_view_max_chars_must_be_positive_integer")
    if only_ids is None:
        wanted: set[str] | None = None
    else:
        if isinstance(only_ids, (str, bytes)):
            raise ValueError("evidence_view_only_ids_requires_string_iterable")
        wanted = set()
        for item in only_ids:
            if not isinstance(item, str) or not item.strip():
                raise ValueError("evidence_view_only_ids_item_requires_nonempty_string")
            wanted.add(item.strip())
    if priority_ids is None:
        priority: list[str] = []
    else:
        if isinstance(priority_ids, (str, bytes)):
            raise ValueError("evidence_view_priority_ids_requires_string_iterable")
        priority = []
        for item in priority_ids:
            if not isinstance(item, str) or not item.strip():
                raise ValueError("evidence_view_priority_ids_item_requires_nonempty_string")
            item = item.strip()
            if item not in priority:
                priority.append(item)
    rows_by_context = [list(context.get("evidence") or []) for context in contexts]
    sources = {context.get("evidence_source", "knowledge_units") for context in contexts}
    if len(sources) > 1 or not sources <= {"knowledge_units", "facts", "routed"}:
        raise ValueError("evidence_view_requires_one_consistent_evidence_source")
    evidence_source = next(iter(sources), "knowledge_units")
    selected: dict[str, dict[str, Any]] = {}
    omitted: set[str] = set()
    used = 0
    max_rows = max((len(rows) for rows in rows_by_context), default=0)
    # 外层重规划轮次之间也轮转，避免第一轮证据耗尽最终回答预算。
    round_robin = []
    for row_index in range(max_rows):
        for rows in rows_by_context:
            if row_index < len(rows):
                round_robin.append(rows[row_index])
    rows_by_id = {}
    for row in round_robin:
        evidence_id = row.get("evidence_id")
        if isinstance(evidence_id, str) and evidence_id:
            rows_by_id.setdefault(evidence_id, row)
    # Final Open 等关键证据先进入紧凑视图；其余仍按原轮次顺序补位。
    ordered = [rows_by_id[item] for item in priority if item in rows_by_id]
    ordered.extend(round_robin)
    for row in ordered:
        evidence_id = row.get("evidence_id")
        if not isinstance(evidence_id, str) or not evidence_id:
            continue
        if evidence_id in selected:
            continue
        if wanted is not None and evidence_id not in wanted:
            continue
        text = row.get("body_text") or row.get("search_text") or ""
        prefix = row.get("context_prefix") or ""
        cost = len(prefix) + len(text)
        if used + cost > max_chars:
            omitted.add(evidence_id)
            continue
        prompt_refs, omitted_ref_count = _prompt_source_refs(row.get("source_refs"))
        selected[evidence_id] = {
            "evidence_id": evidence_id,
            "document_id": row.get("document_id"),
            "unit_id": row.get("unit_id"),
            "source_unit_id": row.get("source_unit_id"),
            "parent_id": row.get("parent_id"),
            "record_type": row.get("record_type"),
            "evidence_origin": row.get("evidence_origin", "original_document_text"),
            "source_evidence_ids": deepcopy(row.get("source_evidence_ids") or []),
            "context_prefix": prefix,
            "text": text,
            "title_path": deepcopy(row.get("title_path") or []),
            "page_numbers": deepcopy(row.get("page_numbers") or []),
            "source_refs": prompt_refs,
            "source_ref_omitted_count": omitted_ref_count,
            "quality_status": row.get("quality_status"),
            "evidence_source": row.get("evidence_source"),
            "same_source_unit_as": deepcopy(row.get("same_source_unit_as") or []),
            "derivation": row.get("derivation"),
            "expansion_kind": row.get("expansion_kind"),
            "expanded_from": deepcopy(row.get("expanded_from") or []),
        }
        retrieval = row.get("retrieval") if isinstance(row.get("retrieval"), Mapping) else {}
        if isinstance(retrieval.get("mode"), str) and retrieval["mode"]:
            selected[evidence_id]["retrieval_mode"] = retrieval["mode"]
        if isinstance(retrieval.get("full_scan_kind"), str) and retrieval["full_scan_kind"]:
            selected[evidence_id]["full_scan_kind"] = retrieval["full_scan_kind"]
        if row.get("record_type") == "table_row":
            # 表格行需要把表头与单元格结构一并给模型，否则无法核对行列定位。
            selected[evidence_id]["table_row"] = deepcopy(row.get("table_row") or {})
            selected[evidence_id]["derivation"] = row.get("derivation")
        used += cost
    return {
        "evidence_source": evidence_source,
        "evidence": list(selected.values()),
        "used_chars": used,
        "limit_chars": max_chars,
        "omitted_evidence_ids": sorted(omitted),
        "conflicts": _visible_conflicts(contexts, set(selected)),
        "conflict_policy": "retain_all_values_no_silent_selection",
    }


def context_review_view(contexts: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    result = []
    for context in contexts:
        result.append({
            "task_id": context.get("task_id"),
            "evidence_source": context.get("evidence_source", "knowledge_units"),
            "status": context.get("status"),
            "query_plan": deepcopy(context.get("query_plan")),
            "coverage": deepcopy(context.get("coverage")),
            "gaps": deepcopy(context.get("gaps") or []),
            "conflicts": deepcopy(context.get("conflicts") or []),
            "conflict_detection": context.get("conflict_detection"),
            "conflict_policy": context.get("conflict_policy"),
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
