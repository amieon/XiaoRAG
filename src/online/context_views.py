"""给复核／回答模型的紧凑证据视图；不复制权限、DSN 或完整检索日志。"""
from __future__ import annotations

from copy import deepcopy
import json
import re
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
        prompt_refs, omitted_ref_count = _prompt_source_refs(row.get("source_refs"))
        candidate = {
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
            candidate["retrieval_mode"] = retrieval["mode"]
        if isinstance(retrieval.get("full_scan_kind"), str) and retrieval["full_scan_kind"]:
            candidate["full_scan_kind"] = retrieval["full_scan_kind"]
        if row.get("record_type") == "table_row":
            candidate["table_row"] = deepcopy(row.get("table_row") or {})
            candidate["derivation"] = row.get("derivation")
        # 真实预算记账：按最终发给模型的紧凑 JSON 字符数（含键名、标点与转义）计费，
        # 而不是只记 text 长度导致表格行/坐标元数据把实际载荷撑到预算的 7～25 倍。
        cost = len(json.dumps(model_evidence_row(candidate), ensure_ascii=False)) + 2
        if used + cost > max_chars:
            omitted.add(evidence_id)
            continue
        selected[evidence_id] = candidate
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


def _table_row_display_text(table_row: Mapping[str, Any]) -> str:
    """把 table_row.cells 按“表头：值”渲染成单行可读文本（与索引侧 render_row_text 口径一致）。"""
    headers: dict[int, str] = {}
    for header in table_row.get("headers") or []:
        if isinstance(header, Mapping) and type(header.get("col_index")) is int and isinstance(header.get("text"), str):
            headers[header["col_index"]] = header["text"].strip()
    cells = [
        cell for cell in (table_row.get("cells") or []) if isinstance(cell, Mapping)
    ]
    cells.sort(key=lambda c: c.get("col_index") if type(c.get("col_index")) is int else 0)
    parts: list[str] = []
    for cell in cells:
        raw_text = cell.get("text")
        if not isinstance(raw_text, str):
            continue
        value = " ".join(raw_text.split())
        if not value:
            continue
        col = cell.get("col_index") if type(cell.get("col_index")) is int else 0
        label = headers.get(col, "") or f"第{col + 1}列"
        parts.append(f"{label}：{value}")
    return "；".join(parts)


_OTSL_MARK_RE = re.compile(r"<(?:fcel|ecel|lcel|ucel|xcel|nl)>", re.IGNORECASE)
_OTSL_CELL_SPLIT_RE = re.compile(r"<(?:fcel|ecel|lcel|ucel|xcel)>", re.IGNORECASE)


def _clean_otsl_display_text(text: str) -> str:
    """把模型要读的整表 OTSL 原文渲染成干净的竖线分隔行（只改模型投影，不动原文）。

    优先按已验证行列结构对齐输出（跨行/跨列单元格在其覆盖位置展开同值）；
    行列网格不齐解析失败时退化为只剥离 OTSL 标签按原顺序拼接，不丢数值。
    """
    structure = None
    try:
        from doc_parser.table_structure import parse_table_text

        structure = parse_table_text(text)
    except Exception:
        structure = None
    lines: list[str] = []
    if structure is not None:
        cells = structure.get("cells") or []
        for r in range(structure.get("row_count") or 0):
            row_cells: list[str] = []
            for c in range(structure.get("column_count") or 0):
                value = ""
                for cell in cells:
                    sr, sc = cell.get("row_index", -1), cell.get("col_index", -1)
                    rs, cs = cell.get("row_span", 1), cell.get("col_span", 1)
                    if sr <= r < sr + rs and sc <= c < sc + cs:
                        value = " ".join(str(cell.get("text") or "").split())
                        break
                row_cells.append(value)
            if any(row_cells):
                lines.append(" | ".join(row_cells).rstrip(" |"))
        if lines:
            return "\n".join(lines)
    for raw_line in re.split(r"<nl>", text, flags=re.IGNORECASE):
        parts = [
            " ".join(part.split())
            for part in _OTSL_CELL_SPLIT_RE.split(raw_line)
            if part and part.strip()
        ]
        if parts:
            lines.append(" | ".join(parts))
    return "\n".join(lines).strip() or text


def model_evidence_row(row: Mapping[str, Any]) -> dict[str, Any]:
    """把富视图行转换为真正发给模型的紧凑 JSON 行（内部消费仍用富视图，不丢字段）。

    - 去掉模型用不上的 bbox/polygon 坐标、超长内部 unit_id/parent_id、嵌套 table_row 大字典；
    - 表格行把 cells 渲染成可读的“表头：值”文本放进 text，并附 row_index/table_row_count 供对齐计数；
    - 整表父单元若含 OTSL 标记，把 text 渲染成干净的竖线分隔行，避免模型读 <fcel> 标记流；
    - 保留引用与 prompt 明确引用的字段：evidence_id、text、page_numbers、record_type、
      非默认 evidence_origin、title_path 以及 full_scan 的 retrieval_mode/full_scan_kind。
    """
    record_type = row.get("record_type")
    text = row.get("text") or ""
    if record_type != "table_row" and isinstance(text, str) and _OTSL_MARK_RE.search(text):
        text = _clean_otsl_display_text(text)
    out: dict[str, Any] = {"evidence_id": row.get("evidence_id")}
    if record_type:
        out["record_type"] = record_type
    origin = row.get("evidence_origin")
    if isinstance(origin, str) and origin and origin != "original_document_text":
        out["evidence_origin"] = origin
    if record_type == "table_row" and isinstance(row.get("table_row"), Mapping):
        tr = row["table_row"]
        rendered = _table_row_display_text(tr)
        if rendered:
            text = rendered
        if type(tr.get("row_index")) is int:
            out["row_index"] = tr["row_index"]
        if type(tr.get("table_row_count")) is int:
            out["table_row_count"] = tr["table_row_count"]
    out["text"] = text
    pages = row.get("page_numbers")
    if isinstance(pages, list) and pages:
        out["page_numbers"] = list(pages)
    title_path = row.get("title_path")
    if isinstance(title_path, list) and title_path:
        out["title_path"] = list(title_path)
    for key in ("retrieval_mode", "full_scan_kind"):
        value = row.get(key)
        if isinstance(value, str) and value:
            out[key] = value
    return out


def model_evidence_view(view: Mapping[str, Any]) -> dict[str, Any]:
    """把富 evidence_view 转为发给模型的紧凑视图（去掉 omitted_evidence_ids 等内部审计列表）。"""
    return {
        "evidence_source": view.get("evidence_source", "knowledge_units"),
        "evidence": [
            model_evidence_row(row) for row in (view.get("evidence") or [])
            if isinstance(row, Mapping)
        ],
        "conflicts": deepcopy(view.get("conflicts") or []),
        "conflict_policy": view.get("conflict_policy", "retain_all_values_no_silent_selection"),
    }


ANSWER_VIEW_FILTER_MODES = ("strict", "conservative_append")


def build_reviewer_answer_view(
    contexts: Sequence[Mapping[str, Any]], *,
    view_chars: int, latest_review: Mapping[str, Any] | None,
    final_open_ids: Sequence[str] = (), has_vision_assets: bool,
    filter_mode: str = "strict", max_extra_items: int = 8,
) -> tuple[dict[str, Any], list[str] | None, int, dict[str, Any] | None, dict[str, Any]]:
    """构造最终回答器的证据视图（线上 chat.py 与离线回放共用同一实现）。

    - strict（默认）：reviewer=ready 且点名非空时，只保留点名证据（+ Final Open 资产证据）。
    - conservative_append：reviewer 点名证据优先排在最前，同时允许最多 max_extra_items 条
      当前基础视图里未点名的证据按原顺序补入剩余字符预算，避免“只点 1 条就只给看 1 条”。
    返回 (evidence_view, answer_only_ids, final_view_chars, vision_trace, filter_trace)。
    """
    if filter_mode not in ANSWER_VIEW_FILTER_MODES:
        raise ValueError("answer_view_filter_mode_invalid")
    if type(max_extra_items) is not int or not 0 <= max_extra_items <= 50:
        raise ValueError("answer_view_filter_max_extra_invalid")

    evidence_view = evidence_prompt_view(contexts, max_chars=view_chars)
    answer_only_ids: list[str] | None = None
    selected_ids: list[str] = []
    appended_ids: list[str] = []
    applied = False

    if latest_review is not None and latest_review.get("status") == "ready":
        visible_ids = {row["evidence_id"] for row in evidence_view["evidence"]}
        selected_ids = [
            item for item in (latest_review.get("answer_evidence_ids") or [])
            if isinstance(item, str) and item in visible_ids
        ]
        if has_vision_assets:
            selected_ids.extend(item for item in final_open_ids if item in visible_ids)
            selected_ids = list(dict.fromkeys(selected_ids))
        if selected_ids:
            answer_only_ids = selected_ids
            if filter_mode == "conservative_append":
                chosen = set(selected_ids)
                for row in evidence_view["evidence"]:
                    item = row["evidence_id"]
                    if item not in chosen and len(appended_ids) < max_extra_items:
                        appended_ids.append(item)
                answer_only_ids = list(dict.fromkeys([*selected_ids, *appended_ids]))
                # 点名证据永远排在补入证据前面；预算不足时只会省略补入项，绝不挤掉点名项。
                build_priority = list(dict.fromkeys([*selected_ids, *final_open_ids]))
                evidence_view = evidence_prompt_view(
                    contexts, max_chars=view_chars,
                    only_ids=answer_only_ids, priority_ids=build_priority,
                )
            else:
                evidence_view = evidence_prompt_view(
                    contexts, max_chars=view_chars,
                    only_ids=answer_only_ids, priority_ids=answer_only_ids,
                )
            applied = True

    final_view_chars = view_chars
    vision_trace: dict[str, Any] | None = None
    if has_vision_assets and final_open_ids:
        # 图片及其 evidence_id 优先进视图，随后是 reviewer 点名证据，其余按原顺序补位。
        final_view_chars = max(1, view_chars // 2)
        compact_priority = (
            list(dict.fromkeys([*final_open_ids, *selected_ids]))
            if applied else list(dict.fromkeys(final_open_ids))
        )
        evidence_view = evidence_prompt_view(
            contexts, max_chars=final_view_chars,
            only_ids=answer_only_ids, priority_ids=compact_priority,
        )
        visible_ids = {row["evidence_id"] for row in evidence_view["evidence"]}
        vision_trace = {
            "mode": "vision_priority_compact", "limit_chars": final_view_chars,
            "used_chars": evidence_view["used_chars"],
            "priority_evidence_ids": [item for item in final_open_ids if item in visible_ids],
        }

    final_ids = [row["evidence_id"] for row in evidence_view["evidence"]]
    extra_included = [item for item in appended_ids if item in set(final_ids)]
    filter_trace = {
        "mode": filter_mode,
        "applied": applied,
        "reviewer_selected_count": len(selected_ids),
        "extra_requested_count": len(appended_ids),
        "extra_included_ids": extra_included,
        "final_evidence_count": len(final_ids),
    }
    return evidence_view, answer_only_ids, final_view_chars, vision_trace, filter_trace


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
