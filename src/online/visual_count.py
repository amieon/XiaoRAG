"""独立资产计数聚合，以及 A／B／D 视觉计数策略。

本模块只实现策略，尚未接入 AdaptiveChatEngine。程序求和只使用逐图对象列表长度；
A 与 B 的冲突按资产定位并做有限复核，所有模型调用共用预算。
"""
from __future__ import annotations

import re
from typing import Any, Mapping

from .answering import validate_chat_answer
from .model_client import ModelBudgetExceeded, ModelCallBudget
from .visual_observations import (
    VisualCandidate,
    VisualCandidatePool,
    VisualObservation,
    evaluate_independent_sum_gate,
    load_visual_candidate_image,
    observe_objects_on_image,
)


_CITATION = re.compile(r"\[ev_[A-Za-z0-9_-]+\]")
_CITABLE_ID = re.compile(r"ev_[A-Za-z0-9_-]+\Z")
_ASSET_COUNT_EN = re.compile(
    r"\b(?:how many|number of)\s+(?:pages?|figures?|images?|pictures?|tables?|charts?|"
    r"paragraphs?|sections?|chapters?|words?|characters?|rows?|columns?)\b",
    re.IGNORECASE,
)
_ASSET_COUNT_ZH = re.compile(
    r"(?:多少|几个)(?:张|个|幅|页|行|列)?(?:图片?|照片|图|表格|图表|页|段落|章节|文字|字)"
)
_TIMES_COUNT_EN = re.compile(
    r"\b(?:how many|number of)\s+(?:times|occurrences|mentions)\b", re.IGNORECASE,
)


_VISUAL_SCENE_LOCATOR = re.compile(
    r"\bin\s+(?:the\s+)?(?:example\s+|following\s+|given\s+)?(?:images?|photos?|pictures?|figures?|illustrations?)\b"
    r"|\bon\s+(?:the\s+)?(?:cover|title\s+page)\b"
    r"|图中|图里|图片中|图片里|照片里|封面(?:上|中|里)",
    re.IGNORECASE,
)
_MULTI_PAGE_SCOPE = re.compile(
    # 英文：pages 3-5 / pages 3 and 5 / pages 3 to 5 / page 3 through page 5 / pages 3 or 5
    r"\bpages?\s+\d+\s*(?:-|–|—|,|and|or|to|through|thru)\s*(?:pages?\s+)?\d+\b"
    # 中文：第3-5页 / 第3页到第5页 / 第3页和第5页 / 第3页至第5页 / 第3页与第5页
    r"|第\s*\d+\s*页?\s*(?:-|–|—|、|至|到|和|与|及|以及|跟)\s*第?\s*\d+\s*页",
    re.IGNORECASE,
)


def has_multi_page_scope(question: Any) -> bool:
    """页码范围／多页并列问法：单页独立求和覆盖不了，必须拒绝接管。

    只做门禁：范围问法若只取第一个页码当目标页，会把"只数了第 3 页"当成完整答案交上去。
    """
    return isinstance(question, str) and bool(_MULTI_PAGE_SCOPE.search(question))
_COMPOUND_COUNT_EN = re.compile(r"\bhow\s+many\b[^?]{0,160}\band\b", re.IGNORECASE)
_COMPOUND_COUNT_ZH = re.compile(r"(?:多少|几个)[^?？]{0,40}(?:和|与|以及)")


def visual_count_intent(question: Any) -> dict[str, Any]:
    """保守识别“单页场景实例计数”；统计读数、文本枚举、复合求和与跨页求和不接管。

    只做路由门禁：A/B/D 依赖把物体框出来计数，不能去数柱状图对应的抽象人口统计数，
    也不能把跨页或复合多组问题强行压成单页一次求和。
    """
    if not isinstance(question, str) or not question.strip():
        return {"supported": False, "reason": "question_empty"}
    text = question.strip()
    if _ASSET_COUNT_EN.search(text) or _ASSET_COUNT_ZH.search(text) or _TIMES_COUNT_EN.search(text):
        return {"supported": False, "reason": "document_or_occurrence_count_not_visual_content"}
    lower = text.casefold()
    has_count = "how many" in lower or "number of" in lower or bool(re.search(r"多少|几个|数量", text))
    if not has_count:
        return {"supported": False, "reason": "no_count_pattern"}
    if has_multi_page_scope(text):
        return {"supported": False, "reason": "multi_page_scope_exceeds_single_page_sum"}
    if _COMPOUND_COUNT_EN.search(text) or _COMPOUND_COUNT_ZH.search(text):
        return {"supported": False, "reason": "compound_multi_group_count_exceeds_single_sum"}
    if not _VISUAL_SCENE_LOCATOR.search(text):
        return {"supported": False, "reason": "count_without_visual_scene_locator"}
    return {"supported": True, "reason": "visual_scene_instance_count"}


def _citable(evidence_id: Any) -> bool:
    return isinstance(evidence_id, str) and bool(_CITABLE_ID.fullmatch(evidence_id))


def _sorted_unique(values) -> list[str]:
    return sorted({item for item in values if _citable(item)})


def _chat_answer(
    *, count: int | None, evidence_ids, allowed_ids: set[str],
    partial: bool = False, observed_count: int = 0, expected_count: int = 0,
) -> dict[str, Any] | None:
    ids: list[str] = []
    for item in evidence_ids:
        if item in allowed_ids and _citable(item) and item not in ids:
            ids.append(item)
    if not ids:
        return None
    citations = " ".join(f"[{item}]" for item in ids)
    if partial:
        body = (
            f"证据不足，无法确定完整数量：已观察 {observed_count}/{expected_count} 个候选资产，"
            f"仍有资产未覆盖或结果未决。 {citations}"
        )
        status = "partial"
    else:
        if type(count) is not int or count < 0:
            return None
        body = f"{count} {citations}"
        status = "answered"
    value = {"schema_version": "chat-answer.v1", "status": status, "answer": body, "evidence_ids": ids}
    return validate_chat_answer(value, allowed_evidence_ids=set(allowed_ids))


def _unresolved_mode(value: str) -> str:
    if value not in {"partial", "keep_original"}:
        raise ValueError("visual_count_unresolved_mode_invalid")
    return value


def aggregate_independent_counts(
    observations: Mapping[str, VisualObservation | Mapping[str, Any]], coverage: Mapping[str, Any],
    gate_result: Mapping[str, Any], *, allowed_evidence_ids: set[str] | None = None,
    unresolved: str = "partial",
) -> dict[str, Any]:
    """纯程序聚合；只有门禁完整、观察无不确定且引用合法时才给出 answerable。"""
    unresolved = _unresolved_mode(unresolved)
    if not isinstance(observations, Mapping) or not isinstance(coverage, Mapping) or not isinstance(gate_result, Mapping):
        raise ValueError("visual_count_aggregation_inputs_invalid")
    expected_keys = list(coverage.get("expected_asset_keys") or [])
    observed_keys = list(coverage.get("observed_asset_keys") or [])
    normalized: dict[str, VisualObservation] = {}
    for key, value in observations.items():
        try:
            normalized[key] = VisualObservation.from_value(value)
        except ValueError:
            continue

    items: list[dict[str, Any]] = []
    for key in expected_keys:
        obs = normalized.get(key)
        countable = obs is not None and obs.status in {"observed", "uncertain"}
        items.append({
            "asset_key": key,
            "status": obs.status if obs is not None else "missing",
            "object_count": len(obs.objects) if countable else None,
            "evidence_id": obs.scope.evidence_id if obs is not None else None,
        })

    observed_set = set(observed_keys)
    contributing = [
        item for item in items
        if item["asset_key"] in observed_set and item["object_count"] is not None
    ]
    contributing_ids = [item["evidence_id"] for item in contributing]
    partial_sum = sum(item["object_count"] for item in contributing)
    allowed = (
        set(allowed_evidence_ids) if allowed_evidence_ids is not None
        else set(_sorted_unique(contributing_ids))
    )
    unallowed_ids = [item for item in contributing_ids if item not in allowed or not _citable(item)]
    uncertain_keys = [
        item["asset_key"] for item in contributing
        if normalized[item["asset_key"]].status != "observed"
    ]

    blocking_reasons: list[str] = []
    if gate_result.get("can_sum") is not True:
        blocking_reasons.append("independent_sum_gate_rejected")
        for reason in gate_result.get("reasons") or []:
            if isinstance(reason, str) and reason not in blocking_reasons:
                blocking_reasons.append(reason)
    if coverage.get("complete") is not True:
        if "candidate_coverage_incomplete" not in blocking_reasons:
            blocking_reasons.append("candidate_coverage_incomplete")
    if uncertain_keys:
        blocking_reasons.append("observations_uncertain")
    if unallowed_ids:
        blocking_reasons.append("evidence_outside_allowed_set")

    answer_ids = _sorted_unique(item for item in contributing_ids if item in allowed)
    can_answer = not blocking_reasons
    answer = None
    if can_answer:
        answer = _chat_answer(
            count=partial_sum, evidence_ids=answer_ids, allowed_ids=allowed,
        )
        if answer is None:
            can_answer = False
            blocking_reasons.append("no_citable_evidence")

    if can_answer:
        decision = "answerable"
    elif unresolved == "partial":
        partial_answer = _chat_answer(
            count=None, evidence_ids=answer_ids, allowed_ids=allowed, partial=True,
            observed_count=len(observed_keys), expected_count=len(expected_keys),
        )
        if partial_answer is not None:
            decision = "partial"
            answer = partial_answer
        else:
            decision = "fallback"
    else:
        decision = "fallback"

    return {
        "schema_version": "visual-count-aggregation.v1",
        "decision": decision,
        "count": partial_sum if decision == "answerable" else None,
        "observed_partial_sum": partial_sum,
        "answer": answer,
        "evidence_ids": list(answer["evidence_ids"]) if answer is not None else [],
        "items": items,
        "blocking_reasons": blocking_reasons,
    }


def _usage_delta(before: Mapping[str, int], after: Mapping[str, int]) -> dict[str, int]:
    return {
        "used_calls": int(after.get("used_calls", 0)) - int(before.get("used_calls", 0)),
        "used_tokens": int(after.get("used_tokens", 0)) - int(before.get("used_tokens", 0)),
    }


class _LocalBudgetView:
    """在全局 ModelCallBudget 上叠加硬调用次数上限；每次实际 API 尝试都占本地名额。"""

    def __init__(self, global_budget: ModelCallBudget, max_calls: int) -> None:
        if type(max_calls) is not int or max_calls < 1:
            raise ValueError("visual_count_local_max_calls_invalid")
        self.global_budget = global_budget
        self.max_calls = max_calls
        self.local_calls = 0

    def begin(self, messages, max_output_tokens, *, use_reserved: bool = False) -> int:
        if self.local_calls >= self.max_calls:
            raise ModelBudgetExceeded("visual_cascade_local_call_budget_exceeded")
        prompt_estimate = self.global_budget.begin(
            messages, max_output_tokens, use_reserved=use_reserved,
        )
        self.local_calls += 1
        return prompt_estimate

    def finish(self, prompt_estimate: int, content: str, usage) -> None:
        self.global_budget.finish(prompt_estimate, content, usage)

    def abort(self, prompt_estimate: int) -> None:
        self.global_budget.abort(prompt_estimate)

    def snapshot(self) -> dict[str, int]:
        return self.global_budget.snapshot()

    @staticmethod
    def estimate_messages(messages) -> int:
        return ModelCallBudget.estimate_messages(messages)


def _budget_exhaustion_kind(exc: ModelBudgetExceeded) -> str:
    return "local" if "visual_cascade_local_call_budget_exceeded" in str(exc) else "global"


def _failed_observation(candidate: VisualCandidate, status: str, error: str) -> VisualObservation:
    return VisualObservation(
        scope=candidate.scope, status=status, objects=(), error=error,
    )


def _observation_trace(observation: VisualObservation, usage: Mapping[str, int]) -> dict[str, Any]:
    return {
        "observation": observation.to_dict(),
        "model_usage": {
            "calls": int(usage.get("calls", 0)),
            "tokens": int(usage.get("tokens", 0)),
        },
    }


def _observe_candidate(
    client: Any, *, question: str, candidate: VisualCandidate, budget: _LocalBudgetView,
    mode: str = "observe", max_tokens: int = 1600, response_format: bool = True,
    max_corrections: int = 1,
) -> tuple[VisualObservation, dict[str, Any], str | None]:
    """返回 observation、单条 trace、预算停止类型（无则 None）。"""
    try:
        image = load_visual_candidate_image(candidate)
    except (OSError, ValueError) as exc:
        observation = _failed_observation(candidate, "error", "visual_candidate_image_load_failed")
        return observation, _observation_trace(observation, {}), None
    try:
        run = observe_objects_on_image(
            client, question=question, scope=candidate.scope, image=image,
            budget=budget, mode=mode, max_tokens=max_tokens,
            response_format=response_format, max_corrections=max_corrections,
        )
    except ModelBudgetExceeded as exc:
        kind = _budget_exhaustion_kind(exc)
        observation = _failed_observation(candidate, "not_run", "model_budget_exceeded")
        return observation, _observation_trace(observation, {}), kind
    return run.observation, _observation_trace(run.observation, run.model_usage), None


def _strategy_result(
    *, mode: str, decision: str, count: int | None, answer: Mapping[str, Any] | None,
    evidence_ids: list[str], trace: Mapping[str, Any], fallback_answer: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "schema_version": "visual-count-strategy.v1",
        "mode": mode,
        "decision": decision,
        "count": count,
        "answer": dict(answer) if answer is not None else None,
        "evidence_ids": list(evidence_ids) if answer is not None else [],
        "fallback_answer": dict(fallback_answer) if decision == "fallback" and fallback_answer is not None else None,
        "trace": dict(trace),
    }


def _unresolved_strategy(
    *, mode: str, unresolved: str, reason_codes: list[str], observations: list[VisualObservation],
    expected_count: int, allowed_ids: set[str], trace: dict[str, Any], budget: ModelCallBudget,
    before: Mapping[str, int], local_budget: _LocalBudgetView,
    fallback_answer: Mapping[str, Any] | None, observed_count: int | None = None,
) -> dict[str, Any]:
    unresolved = _unresolved_mode(unresolved)
    trace["reasons"] = list(dict.fromkeys(reason_codes))
    trace["local_model_calls"] = local_budget.local_calls
    trace["model_usage"] = _usage_delta(before, budget.snapshot())
    trace["observations"] = [item.to_dict() for item in observations]
    trace["fallback_policy"] = unresolved
    ids = _sorted_unique(
        item.scope.evidence_id for item in observations if item.status in {"observed", "uncertain"}
    )
    if unresolved == "partial":
        if observed_count is None:
            gate = trace.get("final_gate") or trace.get("gate") or {}
            gate_coverage = gate.get("coverage") if isinstance(gate, Mapping) else None
            if isinstance(gate_coverage, Mapping) and "observed_asset_keys" in gate_coverage:
                observed_count = len(gate_coverage["observed_asset_keys"])
            else:
                observed_count = sum(
                    1 for item in observations
                    if item.scope.source_type == "crop" and item.status in {"observed", "uncertain"}
                )
        answer = _chat_answer(
            count=None, evidence_ids=ids, allowed_ids=allowed_ids, partial=True,
            observed_count=observed_count, expected_count=expected_count,
        )
        if answer is not None:
            trace["answer_source"] = "unresolved_partial"
            return _strategy_result(
                mode=mode, decision="partial", count=None, answer=answer,
                evidence_ids=list(answer["evidence_ids"]), trace=trace,
            )
    trace["answer_source"] = "original_answer_fallback"
    return _strategy_result(
        mode=mode, decision="fallback", count=None, answer=None,
        evidence_ids=[], trace=trace, fallback_answer=fallback_answer,
    )


def run_mode_a(
    client: Any, *, question: str, page_candidate: VisualCandidate,
    budget: ModelCallBudget, allowed_evidence_ids: set[str], max_local_calls: int = 10,
    max_tokens: int = 1600, response_format: bool = True, max_corrections: int = 1,
    unresolved: str = "partial", fallback_answer: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    _unresolved_mode(unresolved)
    local = _LocalBudgetView(budget, max_local_calls)
    before = budget.snapshot()
    observation, obs_trace, budget_stop = _observe_candidate(
        client, question=question, candidate=page_candidate, budget=local,
        mode="observe", max_tokens=max_tokens, response_format=response_format,
        max_corrections=max_corrections,
    )
    trace = {"a": obs_trace, "answer_source": None}
    if budget_stop is None and observation.status == "observed":
        answer = _chat_answer(
            count=len(observation.objects), evidence_ids=[observation.scope.evidence_id],
            allowed_ids=allowed_evidence_ids,
        )
        if answer is not None:
            trace["answer_source"] = "a_direct"
            trace["local_model_calls"] = local.local_calls
            trace["model_usage"] = _usage_delta(before, budget.snapshot())
            trace["observations"] = [observation.to_dict()]
            return _strategy_result(
                mode="a", decision="answered", count=len(observation.objects),
                answer=answer, evidence_ids=list(answer["evidence_ids"]), trace=trace,
            )
    reasons = []
    if budget_stop is not None:
        reasons.append("model_budget_exhausted")
    if observation.status != "observed":
        reasons.append("a_observation_not_certain")
    if not reasons:
        reasons.append("a_answer_contract_unavailable")
    return _unresolved_strategy(
        mode="a", unresolved=unresolved, reason_codes=reasons,
        observations=[observation], expected_count=1, allowed_ids=allowed_evidence_ids,
        trace=trace, budget=budget, before=before, local_budget=local,
        fallback_answer=fallback_answer,
        observed_count=1 if observation.status in {"observed", "uncertain"} else 0,
    )


def _run_b_observations(
    client: Any, *, question: str, pool: VisualCandidatePool, budget_view: _LocalBudgetView,
    overlap_threshold: float, max_tokens: int, response_format: bool, max_corrections: int,
) -> dict[str, Any]:
    observations: dict[str, VisualObservation] = {}
    traces: list[dict[str, Any]] = []
    budget_stop: str | None = None
    for candidate in pool.selected_crop_candidates:
        if budget_stop is not None:
            break
        observation, obs_trace, stop = _observe_candidate(
            client, question=question, candidate=candidate, budget=budget_view,
            mode="observe", max_tokens=max_tokens, response_format=response_format,
            max_corrections=max_corrections,
        )
        observations[candidate.key] = observation
        traces.append({"asset_key": candidate.key, **obs_trace})
        budget_stop = stop
    gate = evaluate_independent_sum_gate(
        pool, observations, overlap_threshold=overlap_threshold,
        budget_limits_respected=budget_stop is None,
    )
    return {
        "observations": observations,
        "trace": {
            "observations": traces,
            "local_budget_stopped": budget_stop,
            "local_model_calls_so_far": budget_view.local_calls,
        },
        "gate": gate,
        "budget_stop": budget_stop,
    }


def run_mode_b(
    client: Any, *, question: str, pool: VisualCandidatePool, budget: ModelCallBudget,
    allowed_evidence_ids: set[str], max_local_calls: int = 10, max_tokens: int = 1600,
    response_format: bool = True, max_corrections: int = 1, overlap_threshold: float = 0.01,
    unresolved: str = "partial", fallback_answer: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    _unresolved_mode(unresolved)
    local = _LocalBudgetView(budget, max_local_calls)
    before = budget.snapshot()
    bundle = _run_b_observations(
        client, question=question, pool=pool, budget_view=local,
        overlap_threshold=overlap_threshold, max_tokens=max_tokens,
        response_format=response_format, max_corrections=max_corrections,
    )
    aggregation = aggregate_independent_counts(
        bundle["observations"], bundle["gate"]["coverage"], bundle["gate"],
        allowed_evidence_ids=allowed_evidence_ids, unresolved="partial",
    )
    trace = {
        "b": bundle["trace"], "gate": bundle["gate"], "aggregation": aggregation,
        "observations": [item.to_dict() for item in bundle["observations"].values()],
    }
    if aggregation["decision"] == "answerable":
        trace["answer_source"] = "b_independent_sum"
        trace["local_model_calls"] = local.local_calls
        trace["model_usage"] = _usage_delta(before, budget.snapshot())
        answer = aggregation["answer"]
        return _strategy_result(
            mode="b", decision="answered", count=aggregation["count"], answer=answer,
            evidence_ids=list(answer["evidence_ids"]), trace=trace,
        )
    reasons = list(aggregation["blocking_reasons"])
    if bundle["budget_stop"] is not None:
        reasons.append("model_budget_exhausted")
    # 让 partial 内容保留“已观察 x/y”的覆盖信息，而非候选部分和。
    partial_result = aggregate_independent_counts(
        bundle["observations"], bundle["gate"]["coverage"], bundle["gate"],
        allowed_evidence_ids=allowed_evidence_ids, unresolved="partial",
    )
    trace["partial_candidate_answer"] = partial_result["answer"]
    if unresolved == "partial" and partial_result["answer"] is not None:
        trace["answer_source"] = "b_unresolved_partial"
        trace["reasons"] = list(dict.fromkeys(reasons))
        trace["local_model_calls"] = local.local_calls
        trace["model_usage"] = _usage_delta(before, budget.snapshot())
        return _strategy_result(
            mode="b", decision="partial", count=None, answer=partial_result["answer"],
            evidence_ids=list(partial_result["answer"]["evidence_ids"]), trace=trace,
        )
    return _unresolved_strategy(
        mode="b", unresolved=unresolved, reason_codes=reasons,
        observations=list(bundle["observations"].values()),
        expected_count=len(pool.expected_crop_keys), allowed_ids=allowed_evidence_ids,
        trace=trace, budget=budget, before=before, local_budget=local,
        fallback_answer=fallback_answer,
    )


def _extract_integer_answer(current_answer: Mapping[str, Any] | None) -> int | None:
    if not isinstance(current_answer, Mapping) or not isinstance(current_answer.get("answer"), str):
        return None
    text = _CITATION.sub("", current_answer["answer"]).strip()
    if re.fullmatch(r"\d+", text):
        return int(text)
    return None


def _rect_overlap_area(a: list[float], b: list[float] | tuple[float, ...]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def map_a_objects_to_assets(
    observation: VisualObservation, candidates: list[VisualCandidate] | tuple[VisualCandidate, ...],
) -> dict[str, Any]:
    """将整页 A 的 0~1000 框映射到独立候选；不做跨资产对象配对或距离合并。"""
    per_asset = {candidate.key: 0 for candidate in candidates}
    details = []
    unassigned = []
    mapping_complete = bool(candidates)
    for candidate in candidates:
        if candidate.page_rect_norm is None:
            mapping_complete = False
    for index, obj in enumerate(observation.objects):
        x1, y1, x2, y2 = (float(value) / 1000.0 for value in obj.bbox_2d)
        box = [x1, y1, x2, y2]
        center_x, center_y = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        area = max(1e-12, (x2 - x1) * (y2 - y1))
        center_hits: list[str] = []
        overlap_hits: list[tuple[str, float]] = []
        for candidate in candidates:
            rect = candidate.page_rect_norm
            if rect is None:
                continue
            if rect[0] <= center_x <= rect[2] and rect[1] <= center_y <= rect[3]:
                center_hits.append(candidate.key)
            overlap_ratio = _rect_overlap_area(box, rect) / area
            if overlap_ratio > 0.05:
                overlap_hits.append((candidate.key, overlap_ratio))
        if len(center_hits) == 1 and len(overlap_hits) <= 1:
            per_asset[center_hits[0]] += 1
            details.append({"object_index": index, "asset_key": center_hits[0], "status": "assigned"})
        else:
            mapping_complete = False
            reason = "center_not_unique" if len(center_hits) != 1 else "crosses_multiple_asset_rects"
            unassigned.append({"object_index": index, "reason": reason})
            details.append({"object_index": index, "asset_key": None, "status": reason})
    return {
        "mapping_complete": mapping_complete and not unassigned,
        "per_asset": per_asset,
        "assignments": details,
        "unassigned": unassigned,
    }


def run_mode_d(
    client: Any, *, question: str, pool: VisualCandidatePool, page_candidate: VisualCandidate,
    current_answer: Mapping[str, Any] | None, budget: ModelCallBudget,
    allowed_evidence_ids: set[str], max_local_calls: int = 10, max_verifier_calls: int = 2,
    max_tokens: int = 1600, response_format: bool = True, max_corrections: int = 1,
    overlap_threshold: float = 0.01, unresolved: str = "partial",
) -> dict[str, Any]:
    unresolved = _unresolved_mode(unresolved)
    if type(max_verifier_calls) is not int or max_verifier_calls < 0:
        raise ValueError("visual_count_max_verifier_calls_invalid")
    local = _LocalBudgetView(budget, max_local_calls)
    before = budget.snapshot()
    trace: dict[str, Any] = {"answer_source": None, "disputed_asset_keys": [], "reviews": []}

    a_obs, a_trace, budget_stop = _observe_candidate(
        client, question=question, candidate=page_candidate, budget=local,
        mode="observe", max_tokens=max_tokens, response_format=response_format,
        max_corrections=max_corrections,
    )
    trace["a"] = a_trace
    a_count = len(a_obs.objects) if a_obs.status in {"observed", "uncertain"} else None
    current_numeric = _extract_integer_answer(current_answer)
    risk_reasons: list[str] = []
    if budget_stop is not None:
        risk_reasons.append("model_budget_exhausted")
    if a_obs.status != "observed":
        risk_reasons.append("a_uncertain_or_invalid")
    if isinstance(current_answer, Mapping) and current_answer.get("status") == "partial":
        risk_reasons.append("current_answer_partial")
    if current_answer is None:
        risk_reasons.append("current_answer_missing")
    elif current_numeric is None:
        risk_reasons.append("current_answer_not_integer")
    if a_count is not None and current_numeric is not None and a_count != current_numeric:
        risk_reasons.append("a_current_answer_disagree")
    trace["risk_reasons"] = list(dict.fromkeys(risk_reasons))

    if budget_stop is None and not risk_reasons and a_count is not None:
        answer = _chat_answer(
            count=a_count, evidence_ids=[a_obs.scope.evidence_id], allowed_ids=allowed_evidence_ids,
        )
        if answer is not None:
            trace["answer_source"] = "d_a_high_confidence_agrees_current"
            trace["local_model_calls"] = local.local_calls
            trace["model_usage"] = _usage_delta(before, budget.snapshot())
            trace["observations"] = [a_obs.to_dict()]
            return _strategy_result(
                mode="d", decision="answered", count=a_count, answer=answer,
                evidence_ids=list(answer["evidence_ids"]), trace=trace,
            )
        risk_reasons.append("a_answer_contract_unavailable")

    if budget_stop is not None:
        trace["risk_reasons"] = risk_reasons
        return _unresolved_strategy(
            mode="d", unresolved=unresolved, reason_codes=risk_reasons,
            observations=[a_obs], expected_count=len(pool.expected_crop_keys),
            allowed_ids=allowed_evidence_ids, trace=trace, budget=budget,
            before=before, local_budget=local, fallback_answer=current_answer,
        )

    bundle = _run_b_observations(
        client, question=question, pool=pool, budget_view=local,
        overlap_threshold=overlap_threshold, max_tokens=max_tokens,
        response_format=response_format, max_corrections=max_corrections,
    )
    trace["b"] = bundle["trace"]
    trace["gate"] = bundle["gate"]
    b_observations = bundle["observations"]
    b_agg = aggregate_independent_counts(
        b_observations, bundle["gate"]["coverage"], bundle["gate"],
        allowed_evidence_ids=allowed_evidence_ids, unresolved="partial",
    )
    trace["b_aggregation"] = b_agg

    def unresolved_now(extra_reasons: list[str], observations_for_trace: list[VisualObservation]):
        trace["b_aggregation"] = b_agg
        return _unresolved_strategy(
            mode="d", unresolved=unresolved,
            reason_codes=risk_reasons + ["b_needs_dispute_resolution"] + extra_reasons,
            observations=observations_for_trace, expected_count=len(pool.expected_crop_keys),
            allowed_ids=allowed_evidence_ids, trace=trace, budget=budget,
            before=before, local_budget=local, fallback_answer=current_answer,
        )

    if not bundle["gate"]["can_sum"] or bundle["budget_stop"] is not None:
        return unresolved_now(["b_structural_gate_incomplete"], [a_obs, *b_observations.values()])

    a_usable = a_obs.status in {"observed", "uncertain"} and a_count is not None
    mapping = (
        map_a_objects_to_assets(a_obs, pool.crop_candidates) if a_usable
        else {"mapping_complete": False, "per_asset": {}, "assignments": [], "unassigned": []}
    )
    trace["a_mapping"] = mapping
    if not a_usable:
        return unresolved_now(["a_observation_unusable_for_dispute"], [a_obs, *b_observations.values()])
    if not mapping["mapping_complete"]:
        return unresolved_now(["a_to_asset_mapping_incomplete"], [a_obs, *b_observations.values()])

    disputed: list[str] = []
    for candidate in pool.crop_candidates:
        obs = b_observations.get(candidate.key)
        if obs is None:
            continue
        b_count = len(obs.objects)
        a_for_asset = mapping["per_asset"].get(candidate.key, 0)
        if a_for_asset != b_count or obs.status != "observed":
            disputed.append(candidate.key)
    trace["disputed_asset_keys"] = disputed

    if not disputed:
        evidence_ids = [a_obs.scope.evidence_id] + [
            obs.scope.evidence_id for obs in b_observations.values()
        ]
        answer = _chat_answer(
            count=a_count, evidence_ids=evidence_ids, allowed_ids=allowed_evidence_ids,
        )
        if answer is not None:
            trace["answer_source"] = "d_ab_asset_consistent"
            trace["local_model_calls"] = local.local_calls
            trace["model_usage"] = _usage_delta(before, budget.snapshot())
            trace["observations"] = [a_obs.to_dict(), *[obs.to_dict() for obs in b_observations.values()]]
            return _strategy_result(
                mode="d", decision="answered", count=a_count, answer=answer,
                evidence_ids=list(answer["evidence_ids"]), trace=trace,
            )
        return unresolved_now(["ab_answer_contract_unavailable"], [a_obs, *b_observations.values()])

    candidates_by_key = {candidate.key: candidate for candidate in pool.crop_candidates}
    reviewed: dict[str, VisualObservation] = {}
    review_traces: list[dict[str, Any]] = []
    review_budget_stop: str | None = None
    for asset_key in disputed[:max_verifier_calls]:
        candidate = candidates_by_key[asset_key]
        observation, obs_trace, stop = _observe_candidate(
            client, question=question, candidate=candidate, budget=local,
            mode="review", max_tokens=max_tokens, response_format=response_format,
            max_corrections=max_corrections,
        )
        review_traces.append({"asset_key": asset_key, **obs_trace})
        reviewed[asset_key] = observation
        if stop is not None:
            review_budget_stop = stop
            break
    trace["reviews"] = review_traces
    unresolved_disputes = [
        key for key in disputed if reviewed.get(key) is None or reviewed[key].status != "observed"
    ]
    # 因为达到 max_verifier_calls 而根本没复核的争议也必须保留，不能被非争议 B 门禁掩盖。
    trace["unresolved_dispute_keys"] = unresolved_disputes
    if unresolved_disputes:
        return unresolved_now(
            ["dispute_review_incomplete_or_uncertain"] + (["review_budget_exhausted"] if review_budget_stop else []),
            [a_obs, *reviewed.values(), *[obs for key, obs in b_observations.items() if key not in reviewed]],
        )

    final_observations = dict(b_observations)
    for key in reviewed:
        if reviewed[key].status == "observed":
            final_observations[key] = reviewed[key]
    final_gate = evaluate_independent_sum_gate(
        pool, final_observations, overlap_threshold=overlap_threshold,
        budget_limits_respected=review_budget_stop is None,
    )
    final_agg = aggregate_independent_counts(
        final_observations, final_gate["coverage"], final_gate,
        allowed_evidence_ids=allowed_evidence_ids, unresolved="partial",
    )
    trace["final_gate"] = final_gate
    trace["final_aggregation"] = final_agg
    if final_agg["decision"] == "answerable":
        trace["answer_source"] = "d_dispute_review_sum"
        trace["local_model_calls"] = local.local_calls
        trace["model_usage"] = _usage_delta(before, budget.snapshot())
        trace["observations"] = [a_obs.to_dict(), *[obs.to_dict() for obs in final_observations.values()]]
        answer = final_agg["answer"]
        return _strategy_result(
            mode="d", decision="answered", count=final_agg["count"], answer=answer,
            evidence_ids=list(answer["evidence_ids"]), trace=trace,
        )
    return unresolved_now(["post_review_gate_incomplete"], [a_obs, *final_observations.values()])
