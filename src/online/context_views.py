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


EVIDENCE_POOL_MODES = ("baseline", "content_first")


def is_asset_card_row(row: Mapping[str, Any]) -> bool:
    """是否为派生的资产清单卡片（asset inventory: ...），不含图内正文或表格行内容。"""
    if not isinstance(row, Mapping):
        return False
    if row.get("record_type") == "asset":
        return True
    if row.get("evidence_origin") == "derived_asset_inventory_text":
        return True
    retrieval = row.get("retrieval")
    if isinstance(retrieval, Mapping) and retrieval.get("full_scan_kind") == "asset_inventory":
        return True
    return row.get("full_scan_kind") == "asset_inventory"


def is_full_scan_inventory_row(row: Mapping[str, Any]) -> bool:
    """是否为 full_scan 通道枚举出的紧凑资产清单记录（每个视觉块一条，按页序完整枚举）。

    这类行是 service 层为计数/枚举题专门拉取的全量清单，不应被普通检索卡片的
    文本去重、条数上限与 25% 卡片配额截断（否则审稿会看到“只到第 20 页”的残缺清单）。
    """
    if not isinstance(row, Mapping):
        return False
    if row.get("full_scan_kind") == "asset_inventory":
        return True
    retrieval = row.get("retrieval")
    return isinstance(retrieval, Mapping) and retrieval.get("full_scan_kind") == "asset_inventory"


_FULL_SCAN_INVENTORY_CHAR_RATIO = 0.45


def _full_scan_inventory_sort_key(row: Mapping[str, Any]) -> tuple[Any, ...]:
    pages = [p for p in (row.get("page_numbers") or []) if type(p) is int]
    first_page = min(pages) if pages else 10**9
    retrieval = row.get("retrieval") if isinstance(row.get("retrieval"), Mapping) else {}
    rank = retrieval.get("full_scan_rank")
    rank = rank if type(rank) is int else 10**9
    return (first_page, rank, str(row.get("document_id") or ""), str(row.get("unit_id") or ""), str(row.get("evidence_id") or ""))


def _validate_pool_options(
    pool_mode: str, asset_card_max_items: int, asset_card_char_ratio: float,
    protect_full_scan_inventory: bool = False,
) -> None:
    if pool_mode not in EVIDENCE_POOL_MODES:
        raise ValueError("evidence_pool_mode_invalid")
    if not isinstance(protect_full_scan_inventory, bool):
        raise ValueError("protect_full_scan_inventory_must_be_bool")
    if type(asset_card_max_items) is not int or not 0 <= asset_card_max_items <= 500:
        raise ValueError("asset_card_max_items_invalid")
    if (
        isinstance(asset_card_char_ratio, bool)
        or not isinstance(asset_card_char_ratio, (int, float))
        or not 0.0 <= float(asset_card_char_ratio) <= 1.0
    ):
        raise ValueError("asset_card_char_ratio_invalid")


def _candidate_row(row: Mapping[str, Any], page_offset: int | None = None) -> dict[str, Any]:
    text = row.get("body_text") or row.get("search_text") or ""
    prefix = row.get("context_prefix") or ""
    prompt_refs, omitted_ref_count = _prompt_source_refs(row.get("source_refs"))
    candidate = {
        "evidence_id": row.get("evidence_id"),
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
    pages = candidate.get("page_numbers")
    if (
        type(page_offset) is int and page_offset != 0 and isinstance(pages, list)
        and all(type(p) is int for p in pages) and pages
    ):
        candidate["printed_page_numbers"] = [p + page_offset for p in pages]
    return candidate


def _evidence_row_billing_cost(candidate: Mapping[str, Any], for_answer: bool) -> int:
    row_model = model_answer_evidence_row(candidate) if for_answer else model_evidence_row(candidate)
    return len(json.dumps(row_model, ensure_ascii=False)) + 2


def evidence_prompt_view(
    contexts: Sequence[Mapping[str, Any]], *, max_chars: int,
    only_ids: Iterable[str] | None = None, priority_ids: Iterable[str] | None = None,
    pool_mode: str = "baseline", asset_card_max_items: int = 20,
    asset_card_char_ratio: float = 0.25,
    page_offsets: Mapping[str, int] | None = None,
    protect_full_scan_inventory: bool = False,
    for_answer: bool = False,
) -> dict[str, Any]:
    if type(max_chars) is not int or max_chars < 1:
        raise ValueError("evidence_view_max_chars_must_be_positive_integer")
    if not isinstance(for_answer, bool):
        raise ValueError("evidence_view_for_answer_must_be_bool")
    _validate_pool_options(pool_mode, asset_card_max_items, asset_card_char_ratio, protect_full_scan_inventory)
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

    def try_add(row: Mapping[str, Any], char_limit: int) -> bool:
        nonlocal used
        evidence_id = row.get("evidence_id")
        if not isinstance(evidence_id, str) or not evidence_id:
            return False
        if evidence_id in selected:
            return True
        if wanted is not None and evidence_id not in wanted:
            return False
        offset = (
            page_offsets.get(row.get("document_id"))
            if isinstance(page_offsets, Mapping) else None
        )
        candidate = _candidate_row(row, page_offset=offset)
        # 真实预算记账：按最终发给模型的紧凑 JSON 字符数（含键名、标点与转义）计费。
        cost = _evidence_row_billing_cost(candidate, for_answer)
        if used + cost > char_limit:
            omitted.add(evidence_id)
            return False
        selected[evidence_id] = candidate
        used += cost
        omitted.discard(evidence_id)
        return True

    if pool_mode == "baseline":
        for row in ordered:
            try_add(row, max_chars)
    else:
        def eligible(r: Mapping[str, Any]) -> bool:
            eid = r.get("evidence_id")
            return isinstance(eid, str) and bool(eid) and (wanted is None or eid in wanted)

        # 显式点名（priority_ids：审稿人点名证据、Final Open 图片证据 ID）永远优先保住，
        # 其中正文排在点名卡片前面；保证随消息附带的图片其 evidence_id 不会被挤出视图。
        prio_rows = [
            rows_by_id[eid] for eid in priority
            if eid in rows_by_id and eligible(rows_by_id[eid])
        ]
        prio_content = [r for r in prio_rows if not is_asset_card_row(r)]
        if protect_full_scan_inventory:
            prio_prot = [r for r in prio_rows if is_full_scan_inventory_row(r)]
            prio_prot_ids = {
                r["evidence_id"] for r in prio_prot if isinstance(r.get("evidence_id"), str)
            }
            prio_cards = [
                r for r in prio_rows
                if is_asset_card_row(r) and r.get("evidence_id") not in prio_prot_ids
            ]
        else:
            prio_prot = []
            prio_prot_ids = set()
            prio_cards = [r for r in prio_rows if is_asset_card_row(r)]

        rest_rows: list[Mapping[str, Any]] = []
        seen_rest: set[str] = set()
        for r in round_robin:
            eid = r.get("evidence_id")
            if not isinstance(eid, str) or not eid or eid in seen_rest or not eligible(r):
                continue
            seen_rest.add(eid)
            rest_rows.append(r)
        content_rest = [r for r in rest_rows if not is_asset_card_row(r)]

        # 非点名清单卡片：先按文本去重（同页 11 条相同的 "type image; caption: none" 只留 1 张代表），
        # 再受条数上限约束。正文池与清单池分开填充，避免清单卡片吃掉正文的字符预算。
        prio_card_texts = {
            str(r.get("body_text") or r.get("search_text") or "") for r in prio_cards
        }
        seen_card_text = set(prio_card_texts)
        cards_rest: list[Mapping[str, Any]] = []
        for r in rest_rows:
            if len(cards_rest) >= asset_card_max_items:
                break
            if not is_asset_card_row(r):
                continue
            if protect_full_scan_inventory and is_full_scan_inventory_row(r):
                continue
            t = str(r.get("body_text") or r.get("search_text") or "")
            if t in seen_card_text:
                continue
            seen_card_text.add(t)
            cards_rest.append(r)

        # 1) 显式点名的正文与卡片在完整预算内优先落位。
        for r in [*prio_content, *prio_prot, *prio_cards]:
            try_add(r, max_chars)

        if protect_full_scan_inventory:
            # 受保护的全量资产清单（full_scan asset_inventory）按物理页/full_scan_rank 顺序独立装填，
            # 不做跨行文本去重、不受 asset_card_max_items 与 25% 卡片配额截断；预算单列，不抵扣正文额度。
            prot_rows: dict[str, Mapping[str, Any]] = {}
            for r in rest_rows:
                if is_full_scan_inventory_row(r):
                    prot_rows.setdefault(r["evidence_id"], r)
            prot_rest = sorted(
                (r for eid, r in prot_rows.items() if eid not in prio_prot_ids),
                key=_full_scan_inventory_sort_key,
            )
            inv_budget = int(max_chars * _FULL_SCAN_INVENTORY_CHAR_RATIO)
            inv_used = 0
            for r in prot_rest:
                eid = r["evidence_id"]
                if eid in selected:
                    continue
                offset = page_offsets.get(r.get("document_id")) if isinstance(page_offsets, Mapping) else None
                cand = _candidate_row(r, page_offset=offset)
                cost = _evidence_row_billing_cost(cand, for_answer)
                if inv_used + cost > inv_budget:
                    continue
                if try_add(r, max_chars):
                    inv_used += cost
            # 非卡片正文优先吃剩余空间，普通非点名卡片最后只填真正的剩余预算。
            for r in content_rest:
                try_add(r, max_chars)
            for r in cards_rest:
                try_add(r, max_chars)
        else:
            has_cards = bool(prio_cards or cards_rest)
            card_quota = int(max_chars * float(asset_card_char_ratio)) if has_cards else 0
            content_limit = max(1, max_chars - card_quota) if card_quota > 0 else max_chars
            card_stage_limit = min(max_chars, content_limit + card_quota) if card_quota > 0 else max_chars
            # 2) 其余正文先用“正文保底额度”填充，给清单池留出配额。
            for r in content_rest:
                try_add(r, content_limit)
            # 3) 去重限额后的清单卡片在清单配额内补入。
            if card_quota > 0:
                for r in cards_rest:
                    try_add(r, card_stage_limit)
            # 4) 溢出回填：清单池没用完的预留空间，继续给还没进视图的正文使用（绝不浪费预算）。
            for r in content_rest:
                if r["evidence_id"] not in selected:
                    try_add(r, max_chars)
        omitted.update(eid for eid in rows_by_id if eid not in selected)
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


def order_enum_boost_contexts_for_view(
    contexts: Sequence[Mapping[str, Any]], *, max_extra_chars: int = 4500,
) -> list[Mapping[str, Any]]:
    """为枚举增强上下文生成视图用浅拷贝（不改原 contexts）：

    1. 父块行原位保留随 round_robin 正常装填；全文已被该轮父块包含的重复子块在视图中省去，
       用一份完整父块替代重叠碎片（避免父子叠加白占视图预算）；
    2. extra_fill 额外补充检索行放到该轮末尾，并受“同页最多 2 行 + 跨轮总字符上限”约束，
       只填视图剩余空间，绝不挤掉基线金标行。
    """
    out: list[Mapping[str, Any]] = []
    extra_chars_used = 0
    extra_page_counts: dict[tuple[str, int], int] = {}
    any_active = False
    for c in contexts:
        exp = c.get("expansion") if isinstance(c, Mapping) and isinstance(c.get("expansion"), Mapping) else {}
        epb = exp.get("enum_parent_boost") if isinstance(exp.get("enum_parent_boost"), Mapping) else {}
        if epb.get("active"):
            any_active = True
            break
    if not any_active:
        return list(contexts)

    for c in contexts:
        if not isinstance(c, Mapping):
            out.append(c)
            continue
        exp = c.get("expansion") if isinstance(c.get("expansion"), Mapping) else {}
        epb = exp.get("enum_parent_boost") if isinstance(exp.get("enum_parent_boost"), Mapping) else {}
        if not epb.get("active"):
            out.append(c)
            continue
        extra_ids = set(epb.get("extra_fill_ids") or [])
        ev = list(c.get("evidence") or [])
        parent_texts: list[str] = []
        base_part: list[Any] = []
        extra_part: list[Any] = []
        deferred_page_rows: list[Any] = []
        page_row_counts: dict[tuple[str, int], int] = {}
        for r in ev:
            if not isinstance(r, Mapping):
                base_part.append(r)
                continue
            if r.get("evidence_id") in extra_ids:
                continue
            t = (r.get("body_text") or r.get("text") or "").strip()
            if r.get("derivation") == "expanded_parent_context" and r.get("expansion_kind") == "parent":
                if t:
                    parent_texts.append(t)
                base_part.append(r)
                continue
            if t and any(t in pt for pt in parent_texts):
                # 父块已包含该子块全文，视图中不重复放置重叠子块
                continue
            pages = tuple(sorted(p for p in (r.get("page_numbers") or []) if isinstance(p, int))) or (0,)
            pkey = (str(r.get("document_id") or ""), pages[0])
            page_row_counts[pkey] = page_row_counts.get(pkey, 0) + 1
            if page_row_counts[pkey] > 6:
                # 同一页前 6 行优先保留，超出的同页重复块降级到本轮末尾补位，避免单页霸屏挤掉其他页。
                deferred_page_rows.append(r)
            else:
                base_part.append(r)
        base_part.extend(deferred_page_rows)
        for r in ev:
            if not isinstance(r, Mapping) or r.get("evidence_id") not in extra_ids:
                continue
            text = r.get("body_text") or r.get("search_text") or ""
            cost = len(r.get("context_prefix") or "") + len(text)
            if extra_chars_used + cost > max_extra_chars:
                continue
            pages = tuple(sorted(p for p in (r.get("page_numbers") or []) if isinstance(p, int))) or (0,)
            pkey = (str(r.get("document_id") or ""), pages[0])
            if extra_page_counts.get(pkey, 0) >= 2:
                continue
            extra_page_counts[pkey] = extra_page_counts.get(pkey, 0) + 1
            extra_chars_used += cost
            extra_part.append(r)
        cc = dict(c)
        cc["evidence"] = [*base_part, *extra_part]
        out.append(cc)
    return out


def build_enum_page_view(
    contexts: Sequence[Mapping[str, Any]],
    pages: Sequence[Mapping[str, Any]],
    *,
    max_chars: int,
    preserve_ids: Sequence[str] = (),
    extra_keep_ids: Sequence[str] = (),
    page_offsets: Mapping[str, int] | None = None,
    for_answer: bool = False,
) -> dict[str, Any]:
    """枚举题页级原子装填视图：preserve 视觉资产行后，按页序整页装入，装不下整页则跳过试下一页。

    支持按 evidence_ids（整页合成行）或 unit_ids（块行）指定每页成员；剩余预算再用 extra_keep_ids 兜底基线行。
    计费方式与 evidence_prompt_view 完全一致（紧凑 JSON 字符数；for_answer=True 时按回答器精简行计费）。
    """
    if type(max_chars) is not int or max_chars < 1:
        raise ValueError("enum_page_view_max_chars_invalid")
    if not isinstance(for_answer, bool):
        raise ValueError("enum_page_view_for_answer_must_be_bool")
    row_by_unit: dict[str, Mapping[str, Any]] = {}
    row_by_id: dict[str, Mapping[str, Any]] = {}
    for context in contexts:
        for row in (context.get("evidence") or []):
            if not isinstance(row, Mapping):
                continue
            eid = row.get("evidence_id")
            uid = row.get("unit_id")
            if isinstance(eid, str) and eid:
                row_by_id.setdefault(eid, row)
            if isinstance(uid, str) and uid:
                row_by_unit.setdefault(uid, row)

    selected: dict[str, dict[str, Any]] = {}
    used = 0
    omitted: set[str] = set()

    def cost_of(row: Mapping[str, Any]) -> int:
        offset = page_offsets.get(row.get("document_id")) if isinstance(page_offsets, Mapping) else None
        candidate = _candidate_row(row, page_offset=offset)
        return _evidence_row_billing_cost(candidate, for_answer)

    def store(row: Mapping[str, Any]) -> None:
        nonlocal used
        eid = row.get("evidence_id")
        if not isinstance(eid, str) or eid in selected:
            return
        offset = page_offsets.get(row.get("document_id")) if isinstance(page_offsets, Mapping) else None
        candidate = _candidate_row(row, page_offset=offset)
        selected[eid] = candidate
        used += cost_of(row)
        omitted.discard(eid)

    for pid in preserve_ids:
        row = row_by_id.get(pid)
        if row is None or pid in selected:
            continue
        c = cost_of(row)
        if used + c <= max_chars:
            store(row)
        else:
            omitted.add(pid)

    for page in pages:
        eids = page.get("evidence_ids")
        if isinstance(eids, list) and eids:
            page_rows = [row_by_id[e] for e in eids if e in row_by_id]
        else:
            page_rows = [row_by_unit[u] for u in (page.get("unit_ids") or []) if u in row_by_unit]
        new_rows = [r for r in page_rows if r.get("evidence_id") not in selected]
        if not new_rows:
            continue
        new_cost = sum(cost_of(r) for r in new_rows)
        # 整页原子决策：本页剩余块放不下就整页跳过，绝不只装半页列表。
        if used + new_cost <= max_chars:
            for r in new_rows:
                store(r)
        else:
            for r in new_rows:
                if isinstance(r.get("evidence_id"), str):
                    omitted.add(r["evidence_id"])

    # 兜底保留基线视图中尚未进入视图的其他行（不挤占已装入整页，只用剩余预算）。
    for kid in extra_keep_ids:
        row = row_by_id.get(kid)
        if row is None or kid in selected:
            continue
        c = cost_of(row)
        if used + c <= max_chars:
            store(row)

    sources = {c.get("evidence_source", "knowledge_units") for c in contexts}
    source = next(iter(sources)) if len(sources) == 1 else "knowledge_units"
    return {
        "evidence_source": source,
        "evidence": list(selected.values()),
        "used_chars": used,
        "limit_chars": max_chars,
        "omitted_evidence_ids": sorted(omitted),
        "conflicts": _visible_conflicts(contexts, set(selected)),
        "conflict_policy": "retain_all_values_no_silent_selection",
    }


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
    printed = row.get("printed_page_numbers")
    if isinstance(printed, list) and printed and printed != pages:
        out["printed_page_numbers"] = list(printed)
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


_ANSWER_COMPACT_TITLE_MAX_CHARS = 60


def model_answer_evidence_row(row: Mapping[str, Any]) -> dict[str, Any]:
    """回答器专用精简模型行：用于最终回答器视图的装填计费与实际发送。

    - 完整保留 ANSWER_SYSTEM_PROMPT 明确引用的字段（evidence_id、record_type、非默认 evidence_origin、
      text、row_index、table_row_count）以及页码定位字段（page_numbers、printed_page_numbers）；
    - title_path 多级数组压成末级标题 title（截断 60 字符），去掉审稿专用的 retrieval_mode / full_scan_kind；
    - 审稿器视图仍走 model_evidence_row，完全不受影响；table_row 的 cells 仍经 model_evidence_row 渲染。
    """
    m = model_evidence_row(row)
    out: dict[str, Any] = {"evidence_id": m.get("evidence_id")}
    for k in (
        "record_type", "evidence_origin", "row_index", "table_row_count",
        "text", "page_numbers", "printed_page_numbers",
    ):
        if k in m:
            out[k] = m[k]
    tp = m.get("title_path")
    if isinstance(tp, list) and tp and isinstance(tp[-1], str) and tp[-1].strip():
        out["title"] = tp[-1].strip()[:_ANSWER_COMPACT_TITLE_MAX_CHARS]
    return out


def model_answer_evidence_view(view: Mapping[str, Any]) -> dict[str, Any]:
    """回答器视图的标准序列化：与 model_answer_evidence_row 计费严格同源（审稿器仍用 model_evidence_view）。"""
    return {
        "evidence_source": view.get("evidence_source", "knowledge_units"),
        "evidence": [
            model_answer_evidence_row(row) for row in (view.get("evidence") or [])
            if isinstance(row, Mapping)
        ],
        "conflicts": deepcopy(view.get("conflicts") or []),
        "conflict_policy": view.get("conflict_policy", "retain_all_values_no_silent_selection"),
    }


def filter_evidence_ids_by_locked_pages(
    evidence_ids: Iterable[str], contexts: Sequence[Mapping[str, Any]],
    locked_pages: Iterable[int] | None,
) -> list[str]:
    """保留至少一个物理页落在 locked_pages 内的证据 ID（去重保序）；locked_pages 为空时不做范围过滤。"""
    pages = {p for p in (locked_pages or ()) if type(p) is int}
    out: list[str] = []
    if not pages:
        for e in evidence_ids:
            if isinstance(e, str) and e not in out:
                out.append(e)
        return out
    pages_by_id: dict[str, set[int]] = {}
    for c in contexts:
        for row in (c.get("evidence") or []):
            if not isinstance(row, Mapping):
                continue
            eid = row.get("evidence_id")
            if not isinstance(eid, str) or not eid:
                continue
            s = pages_by_id.setdefault(eid, set())
            for p in (row.get("page_numbers") or []):
                if type(p) is int:
                    s.add(p)
    for e in evidence_ids:
        if not isinstance(e, str) or e in out:
            continue
        if pages_by_id.get(e, set()) & pages:
            out.append(e)
    return out


def filter_view_rows_to_locked_pages(
    rows: Sequence[Mapping[str, Any]], locked_pages: Iterable[int] | None, *,
    keep_ids: Iterable[str] = (),
) -> tuple[list[Mapping[str, Any]], list[str]]:
    """把视图行过滤到锁定页范围内：非整页 pack、非豁免 ID（如 Final Open 图锚点）的行须与锁定页相交。

    locked_pages 为空时不做过滤，返回 (原列表浅拷贝, [])。返回 (保留行列表, 被剔除行的 evidence_id 列表)。
    """
    locked = {p for p in (locked_pages or ()) if type(p) is int}
    if not locked:
        return list(rows), []
    keep_set = {e for e in keep_ids if isinstance(e, str)}
    kept: list[Mapping[str, Any]] = []
    dropped: list[str] = []
    for r in rows:
        if not isinstance(r, Mapping):
            kept.append(r)
            continue
        eid = r.get("evidence_id")
        if eid in keep_set or r.get("derivation") == "enum_page_pack":
            kept.append(r)
            continue
        pns = {p for p in (r.get("page_numbers") or []) if type(p) is int}
        if pns & locked:
            kept.append(r)
        else:
            dropped.append(eid if isinstance(eid, str) else "")
    return kept, dropped


ANSWER_VIEW_FILTER_MODES = ("strict", "conservative_append")


def build_reviewer_answer_view(
    contexts: Sequence[Mapping[str, Any]], *,
    view_chars: int, latest_review: Mapping[str, Any] | None,
    final_open_ids: Sequence[str] = (), has_vision_assets: bool,
    filter_mode: str = "strict", max_extra_items: int = 8,
    pool_mode: str = "baseline", asset_card_max_items: int = 20,
    asset_card_char_ratio: float = 0.25,
    page_offsets: Mapping[str, int] | None = None,
    extra_priority_ids: Iterable[str] | None = None,
    protect_full_scan_inventory: bool = False,
) -> tuple[dict[str, Any], list[str] | None, int, dict[str, Any] | None, dict[str, Any]]:
    """构造最终回答器的证据视图（线上 chat.py 与离线回放共用同一实现）。

    - strict（默认）：reviewer=ready 且点名非空时，只保留点名证据（+ Final Open 资产证据）。
    - conservative_append：reviewer 点名证据优先排在最前，同时允许最多 max_extra_items 条
      当前基础视图里未点名的证据按原顺序补入剩余字符预算，避免“只点 1 条就只给看 1 条”。
    - pool_mode="content_first"：正文/表格行与清单卡片分池，非点名卡片按文本去重并限额，
      有图时不再把文本视图预算砍半，确保图片 evidence_id 与点名证据保留在视图内。
    返回 (evidence_view, answer_only_ids, final_view_chars, vision_trace, filter_trace)。
    """
    if filter_mode not in ANSWER_VIEW_FILTER_MODES:
        raise ValueError("answer_view_filter_mode_invalid")
    if type(max_extra_items) is not int or not 0 <= max_extra_items <= 50:
        raise ValueError("answer_view_filter_max_extra_invalid")
    _validate_pool_options(pool_mode, asset_card_max_items, asset_card_char_ratio, protect_full_scan_inventory)

    pool_kwargs = {
        "pool_mode": pool_mode,
        "asset_card_max_items": asset_card_max_items,
        "asset_card_char_ratio": asset_card_char_ratio,
        "page_offsets": page_offsets,
        "protect_full_scan_inventory": protect_full_scan_inventory,
        "for_answer": True,  # 本函数产物只交给回答器：装填计费按回答器紧凑行计
    }
    # 额外优先证据（如题面显式页范围内的资产卡片）：排在点名与 Final Open 之后，
    # 进入 priority 集合从而豁免非点名卡片按文本去重与条数上限，但仍受 only_ids 白名单约束。
    extra_prio: list[str] = []
    if extra_priority_ids is not None:
        for item in extra_priority_ids:
            if isinstance(item, str) and item.strip() and item.strip() not in extra_prio:
                extra_prio.append(item.strip())
    evidence_view = evidence_prompt_view(
        contexts, max_chars=view_chars, priority_ids=extra_prio or None, **pool_kwargs,
    )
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
                extra_pool = list(evidence_view["evidence"])
                if pool_mode == "content_first":
                    # 补位名额优先给正文/表格行，避免少量补位名额又被 asset 卡片占满。
                    extra_pool.sort(key=lambda r: 1 if is_asset_card_row(r) else 0)
                for row in extra_pool:
                    item = row["evidence_id"]
                    if item not in chosen and len(appended_ids) < max_extra_items:
                        appended_ids.append(item)
                answer_only_ids = list(dict.fromkeys([*selected_ids, *appended_ids]))
                if pool_mode == "content_first":
                    # 枚举/计数全量扫描（full_scan）行：放开 only_ids 白名单名额让它们按字符预算竞争，
                    # 但不把它们塞进 priority_ids（非点名 asset 卡片仍受去重与清单池配额约束）。
                    # 解决“full_scan 检索出 45 条、审稿只点 3 条，结果只给看 3+8=11 条”的枚举漏项。
                    scan_whitelist = [
                        row["evidence_id"] for row in evidence_view["evidence"]
                        if row.get("retrieval_mode") == "full_scan" and row["evidence_id"] not in chosen
                    ]
                    answer_only_ids = list(dict.fromkeys([*answer_only_ids, *scan_whitelist]))
                # 点名证据永远排在补入证据前面；预算不足时只会省略补入项，绝不挤掉点名项。
                build_priority = list(dict.fromkeys([*selected_ids, *final_open_ids, *extra_prio]))
                evidence_view = evidence_prompt_view(
                    contexts, max_chars=view_chars,
                    only_ids=answer_only_ids, priority_ids=build_priority, **pool_kwargs,
                )
            else:
                evidence_view = evidence_prompt_view(
                    contexts, max_chars=view_chars,
                    only_ids=answer_only_ids,
                    priority_ids=list(dict.fromkeys([*(answer_only_ids or []), *extra_prio])),
                    **pool_kwargs,
                )
            applied = True

    final_view_chars = view_chars
    vision_trace: dict[str, Any] | None = None
    if has_vision_assets and final_open_ids:
        if pool_mode == "baseline":
            # 图片及其 evidence_id 优先进视图，随后是 reviewer 点名证据，其余按原顺序补位。
            final_view_chars = max(1, view_chars // 2)
            compact_priority = (
                list(dict.fromkeys([*final_open_ids, *selected_ids, *extra_prio]))
                if applied else list(dict.fromkeys([*final_open_ids, *extra_prio]))
            )
        else:
            # content_first：图片正文仍优先保留，但不把文本视图字符预算一刀切砍半。
            final_view_chars = view_chars
            compact_priority = list(dict.fromkeys([*selected_ids, *final_open_ids, *extra_prio]))
        evidence_view = evidence_prompt_view(
            contexts, max_chars=final_view_chars,
            only_ids=answer_only_ids, priority_ids=compact_priority, **pool_kwargs,
        )
        visible_ids = {row["evidence_id"] for row in evidence_view["evidence"]}
        vision_trace = {
            "mode": "vision_priority_compact" if pool_mode == "baseline" else "content_first_vision_compact",
            "limit_chars": final_view_chars,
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
