"""MAGE-Lite：固定上下文预算内的邻页证据候选与相关性门控。

只做确定性的局部结构扩展，不调用模型、不绕过 service 的权限与质量门禁。
邻页新增证据不参与检索覆盖计数；是否能进入上下文由调用方做一对一置换。
"""
from __future__ import annotations

from copy import deepcopy
import re
from typing import Any, Mapping, Sequence


NEIGHBOR_DERIVATION = "page_neighbor_expansion"
NEIGHBOR_EXPANSION_MODES = {"off", "auto"}

_STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "in", "on", "at", "to", "for", "from",
    "by", "with", "is", "are", "was", "were", "be", "been", "what", "which", "who",
    "how", "many", "much", "does", "do", "did", "there", "this", "that", "these",
    "those", "page", "pages", "according", "document", "documents", "it", "its",
    "的", "了", "和", "与", "在", "中", "有", "是", "多少", "哪些", "什么", "第",
}
_CONTINUATION = re.compile(
    r"\b(?:continued|continuation|next\s+page|following\s+page)\b|"
    r"续表|续图|接上页|接下页|上接|下接",
    re.IGNORECASE,
)


def _text(row: Mapping[str, Any]) -> str:
    value = row.get("body_text") or row.get("search_text") or row.get("context_prefix") or ""
    return str(value)


def _tokens(value: str) -> set[str]:
    result: set[str] = set()
    for word in re.findall(r"[A-Za-z][A-Za-z0-9_-]*|\d+(?:\.\d+)?", value.casefold()):
        if word not in _STOPWORDS:
            result.add(word)
    for segment in re.findall(r"[\u4e00-\u9fff]+", value):
        if len(segment) == 1:
            result.add(segment)
        else:
            result.update(segment[i:i + 2] for i in range(len(segment) - 1))
    return result


def _pages(row: Mapping[str, Any]) -> set[int]:
    pages = {item for item in (row.get("page_numbers") or []) if type(item) is int and item > 0}
    pages.update(
        ref["page_number"] for ref in (row.get("source_refs") or [])
        if isinstance(ref, Mapping) and type(ref.get("page_number")) is int
        and ref["page_number"] > 0
    )
    return pages


def _same_section(left: Sequence[str], right: Sequence[str]) -> bool:
    return bool(left and right and list(left) == list(right))


def _related_section(left: Sequence[str], right: Sequence[str]) -> bool:
    if not left or not right:
        return False
    common = 0
    for left_item, right_item in zip(left, right):
        if left_item != right_item:
            break
        common += 1
    return common >= 1 and (common >= 2 or len(left) == 1 or len(right) == 1)


def neighbor_candidate_score(
    question: str,
    anchor: Mapping[str, Any],
    candidate_unit: Mapping[str, Any],
    *,
    already_retrieved: bool,
    continuation_hit: bool | None = None,
) -> tuple[int, dict[str, Any]] | None:
    """返回候选分数；不相关或仅有物理页相邻关系的候选返回 None。"""
    candidate_text = " ".join(filter(None, [
        str(candidate_unit.get("title_path") or ""),
        _text(candidate_unit),
    ]))
    query_tokens = _tokens(question)
    overlap = sorted(query_tokens & _tokens(candidate_text))
    same_section = _same_section(
        anchor.get("title_path") or [], candidate_unit.get("title_path") or [],
    )
    related_section = _related_section(
        anchor.get("title_path") or [], candidate_unit.get("title_path") or [],
    )
    if continuation_hit is None:
        continuation_hit = bool(_CONTINUATION.search(candidate_text))
    kinds = {str(item).casefold() for item in (candidate_unit.get("content_kinds") or [])}
    visual_query = bool(re.search(
        r"\b(?:figures?|images?|photos?|charts?|graphs?|tables?|diagrams?)\b|图|表",
        question, re.IGNORECASE,
    ))
    visual_candidate = bool(kinds & {"image", "figure", "chart", "table", "graphic", "visual"}) or bool(
        candidate_unit.get("asset_refs")
    )

    # 已在检索候选池中的证据可稍宽松；完全从目录补进来的邻页单元必须满足同节或续接信号。
    structural_visual = bool(visual_query and related_section and visual_candidate and (
        same_section or continuation_hit or already_retrieved
    ))
    if already_retrieved:
        accepted = bool(
            (overlap and (related_section or continuation_hit)) or structural_visual
        )
    else:
        # 目录新补的邻居更严格：文本需章节关联与问题词；视觉节点允许同章结构关系补入。
        accepted = bool(
            (related_section and overlap and (len(overlap) >= 2 or continuation_hit))
            or structural_visual
        )
    if not accepted:
        return None
    rank = (candidate_unit.get("retrieval") or {}).get("rank", 10**6) if isinstance(
        candidate_unit.get("retrieval"), Mapping
    ) else 10**6
    rank_bonus = max(0, 30 - rank) if already_retrieved else 0
    score = (
        min(len(overlap), 8) * 8
        + (6 if structural_visual else 0)
        + (14 if same_section else (6 if related_section else 0))
        + (16 if continuation_hit else 0)
        + (8 if already_retrieved else 0)
        + min(rank_bonus // 5, 6)
    )
    return score, {
        "overlap_terms": overlap[:12],
        "same_section": same_section, "related_section": related_section,
        "continuation_signal": continuation_hit,
        "already_retrieved": already_retrieved,
        "visual_candidate": visual_candidate,
    }


def collect_neighbor_candidates(
    *,
    question: str,
    plan: Mapping[str, Any],
    groups: Sequence[Mapping[str, Any]],
    states: Mapping[str, Mapping[str, Any]],
    retained_ids: set[str],
    evidence_by_id: Mapping[str, Mapping[str, Any]],
    retained_by_group: Mapping[str, set[str]],
    service: Any,
    principals: set[str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """构造排序后的邻页候选；不修改任何输入状态。"""
    anchors: list[dict[str, Any]] = []
    anchor_ids: set[str] = set()
    for group in groups:
        group_id = group["group_id"]
        retained = [
            evidence_by_id[item] for item in retained_by_group.get(group_id, ())
            if item in evidence_by_id
        ]
        retained.sort(key=lambda row: service._evidence_priority(row))
        for row in retained:
            if (
                row.get("derivation") or row.get("record_type") == "fact"
                or row.get("evidence_source") == "facts"
            ):
                continue
            pages = sorted(_pages(row))
            document_id = row.get("document_id")
            if not pages or not isinstance(document_id, str):
                continue
            page = pages[0]
            key = (document_id, page)
            if any(item["key"] == key for item in anchors):
                continue
            anchors.append({
                "key": key, "group_id": group_id, "document_id": document_id,
                "page_number": page, "evidence_id": row["evidence_id"], "row": row,
            })
            anchor_ids.add(row["evidence_id"])
            if len(anchors) >= 2:
                break
        if len(anchors) >= 2:
            break

    trace: dict[str, Any] = {
        "anchors": [
            {key: value for key, value in anchor.items() if key != "row"}
            for anchor in anchors
        ],
        "considered_count": 0,
        "rejected_not_relevant": 0,
        "rejected_not_allowed": 0,
        "candidates_before_budget": 0,
    }
    if not anchors:
        return [], trace

    merged: dict[tuple[str, str], dict[str, Any]] = {}
    # 每个组只在自己的数据源、权限和章节范围内寻找邻居。
    for group in groups:
        group_id = group["group_id"]
        group_anchors = [item for item in anchors if item["group_id"] == group_id]
        if not group_anchors:
            continue
        state = states[group_id]
        sources = sorted(set(state.get("sources_used") or []) or [
            item["row"].get("evidence_source", "knowledge_units") for item in group_anchors
        ])
        eligible_cache: dict[str, set[str]] = {}
        page_units_cache: dict[str, dict[int, list[tuple[str, Mapping[str, Any]]]]] = {}
        retrieved_unit_ranks: dict[str, tuple[int, int]] = {}
        for item in state.get("evidence", {}).values():
            unit_id = item.get("unit_id")
            if isinstance(unit_id, str):
                retrieval = item.get("retrieval") or {}
                rank = retrieval.get("rank", 10**6) if isinstance(retrieval, Mapping) else 10**6
                retrieved_unit_ranks.setdefault(unit_id, (rank, 0))

        for source in sources:
            if source not in service.sessions:
                continue
            if source not in eligible_cache:
                eligible_cache[source] = service._eligible_ids(
                    plan, group, principals, source, scoped=True,
                )
            allowed = eligible_cache[source]
            if source not in page_units_cache:
                by_page: dict[int, list[tuple[str, Mapping[str, Any]]]] = {}
                catalog = service.sessions[source].units_by_id
                for unit_id, unit in catalog.items():
                    if unit.get("record_type") == "fact":
                        continue
                    for page in unit.get("page_numbers") or []:
                        if type(page) is int and page > 0:
                            by_page.setdefault(page, []).append((str(unit_id), unit))
                page_units_cache[source] = by_page
            by_page = page_units_cache[source]
            for anchor in group_anchors:
                # 同页也构成包含/局部元素邻居；只排除完全相同的 evidence，不排除整页。
                for neighbor_page in (
                    anchor["page_number"] - 1, anchor["page_number"], anchor["page_number"] + 1,
                ):
                    if neighbor_page < 1:
                        continue
                    for unit_id, unit in by_page.get(neighbor_page, ()):
                        if unit.get("document_id") != anchor["document_id"]:
                            continue
                        if unit_id not in allowed or not service._record_allowed(
                            plan, group, principals, unit,
                        ):
                            trace["rejected_not_allowed"] += 1
                            continue
                        trace["considered_count"] += 1
                        gate = neighbor_candidate_score(
                            question, anchor["row"], unit,
                            already_retrieved=unit_id in retrieved_unit_ranks,
                        )
                        if gate is None:
                            trace["rejected_not_relevant"] += 1
                            continue
                        score, detail = gate
                        evidence, reason = service._accept(
                            {
                                "unit_id": unit_id,
                                "mode": "neighbor_expansion",
                                "rank": retrieved_unit_ranks.get(unit_id, (10**6, 0))[0],
                            },
                            allowed, source,
                        )
                        if evidence is None or evidence["evidence_id"] in retained_ids:
                            continue
                        key = (group_id, evidence["evidence_id"])
                        origin_ids = {anchor["evidence_id"]}
                        existing = merged.get(key)
                        if existing is not None:
                            existing["anchor_ids"].update(origin_ids)
                            existing["score"] = max(existing["score"], score)
                            continue
                        merged[key] = {
                            "group_id": group_id, "evidence": evidence,
                            "document_id": anchor["document_id"], "page_number": neighbor_page,
                            "score": score, "detail": detail, "anchor_ids": origin_ids,
                        }

    candidates = sorted(
        merged.values(),
        key=lambda item: (
            -item["score"], item["page_number"],
            str(item["evidence"]["unit_id"]), item["group_id"],
        ),
    )
    trace["candidates_before_budget"] = len(candidates)
    trace["anchor_ids"] = sorted(anchor_ids)
    return candidates, trace


def neighbor_prompt_metadata(row: Mapping[str, Any]) -> dict[str, Any]:
    """可安全放进 evidence 行的审计元数据。"""
    return deepcopy({
        key: row.get(key) for key in (
            "derivation", "expansion_kind", "expanded_from", "neighbor_page_number",
        )
    })
