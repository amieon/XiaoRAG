"""代码级显式条件一致性门禁（确定性规则，0 LLM 调用，默认关闭）。

动机（GRAB-RAG, AACL 2026）：纯提示词拒答在“存在误导性/邻近替代证据”时主要做充分性检查，
很难做一致性检查，容易把相邻年份/邻近口径当成笔误硬答。这里对审稿 ready 增加一条可审计的
确定性约束：当问题显式指定的公历年份集合与所选答案证据中出现的公历年份集合均非空且交集为空时，
把本地 review 副本由 ready 改写为 impossible，交由下游 partial + 整页图复核（能读图纠正则 promoted_by_vision，
否则诚实拒答），不修改任何外部状态或金标字段。
"""
from __future__ import annotations

from copy import deepcopy
import re
from typing import Any, Mapping, Sequence


CONSTRAINT_GATE_MODES = ("off", "year_consistency")

# 前后不能紧跟数字，避免把 12022、20230 之类的编号/数量误识别为年份。
YEAR_PATTERN = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")


def extract_years(text: Any) -> set[int]:
    if not isinstance(text, str) or not text:
        return set()
    return {int(m.group(0)) for m in YEAR_PATTERN.finditer(text)}


def _evidence_text(row: Mapping[str, Any]) -> str:
    parts: list[str] = []
    for key in ("context_prefix", "body_text", "search_text", "object_text"):
        value = row.get(key)
        if isinstance(value, str) and value:
            parts.append(value)
    return "\n".join(parts)


def apply_constraint_gate(
    *, mode: str, question: str, review: Mapping[str, Any],
    contexts: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """返回 (review 副本, 审计 trace)；输入 review 永不被原地修改。"""
    if mode not in CONSTRAINT_GATE_MODES:
        raise ValueError(f"constraint_gate_mode_invalid:{mode}")

    trace: dict[str, Any] = {
        "mode": mode, "applied": mode != "off", "triggered": False, "reason": None,
    }
    original = deepcopy(dict(review))
    if mode == "off":
        trace["reason"] = "gate_off"
        return original, trace
    if review.get("status") != "ready":
        trace["reason"] = "review_not_ready"
        return original, trace

    qy = extract_years(question)
    answer_ids = [
        item for item in (review.get("answer_evidence_ids") or [])
        if isinstance(item, str) and item
    ]
    answer_id_set = set(answer_ids)
    ey: set[int] = set()
    matched_count = 0
    for context in contexts:
        for row in context.get("evidence") or []:
            if not isinstance(row, Mapping):
                continue
            if row.get("evidence_id") in answer_id_set:
                matched_count += 1
                ey |= extract_years(_evidence_text(row))

    trace.update({
        "question_years": sorted(qy),
        "evidence_years": sorted(ey),
        "answer_evidence_count": len(answer_ids),
        "matched_evidence_count": matched_count,
    })
    if not qy:
        trace["reason"] = "question_has_no_explicit_year"
        return original, trace
    if not ey:
        trace["reason"] = "selected_evidence_has_no_year"
        return original, trace
    if qy & ey:
        trace["reason"] = "year_overlap_present"
        return original, trace

    rewritten = dict(original)
    rewritten.update({
        "status": "impossible",
        "query": "",
        "clarification": "",
        "new_evidence_groups": [],
        "answer_evidence_ids": [],
        "reason": (
            str(original.get("reason") or "")
            + " [constraint_gate:year_consistency] 所选证据年份与问题显式年份无交集，转整页图复核与诚实拒答判断。"
        ).strip(),
    })
    trace.update({
        "triggered": True,
        "reason": "question_evidence_year_disjoint",
        "rejected_answer_evidence_ids": list(answer_ids),
    })
    return rewritten, trace
