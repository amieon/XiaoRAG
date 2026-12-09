"""在线查询计划与必要证据组契约；不让模型自由扩大权限或补检预算。"""
from __future__ import annotations

from copy import deepcopy
import json
import math
from typing import Any, Iterable, Mapping

from .query_cleaning import QueryRejectedError, sanitize_query_text


QUERY_PLAN_SCHEMA = "query-plan.v1"
EVIDENCE_SOURCE_CHOICES = {"knowledge_units", "facts", "auto"}
TITLE_PATH_LIMIT = 8
TITLE_SEGMENT_LIMIT = 200
TASK_TYPES = {"generic", "simple_fact", "semantic", "exact_field", "table", "comparison", "multi_hop"}
_GROUP_KEYS = {
    "group_id", "query", "required", "document_ids", "depends_on",
    "min_evidence_count", "min_document_count", "refill_queries", "evidence_source",
    "title_paths",
}
_LIMIT_KEYS = {
    "top_k", "candidate_k", "rrf_k", "dense_weight", "bm25_weight",
    "max_refill_rounds", "context_budget_chars",
}


def _text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name}_requires_nonempty_string")
    return " ".join(value.split())


def _query_text(value: Any, name: str) -> str:
    """查询文本额外做清洗与提示注入过滤；拒绝码保持可匹配。"""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name}_requires_nonempty_string")
    try:
        return sanitize_query_text(value, name=name)
    except QueryRejectedError as exc:
        raise ValueError(str(exc)) from exc


def _query_strings(values: Any, name: str) -> list[str]:
    if not isinstance(values, (list, tuple)):
        raise ValueError(f"{name}_requires_string_list")
    result = [_query_text(value, f"{name}_item") for value in values]
    if len(set(result)) != len(result):
        raise ValueError(f"{name}_must_be_unique")
    return result


def _strings(values: Any, name: str) -> list[str]:
    if not isinstance(values, (list, tuple)):
        raise ValueError(f"{name}_requires_string_list")
    result = [_text(value, f"{name}_item") for value in values]
    if len(set(result)) != len(result):
        raise ValueError(f"{name}_must_be_unique")
    return result


def _positive_int(value: Any, name: str) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name}_must_be_positive_integer")
    return value


def _weight(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name}_must_be_finite_nonnegative")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name}_must_be_finite_nonnegative") from exc
    if not math.isfinite(result) or result < 0:
        raise ValueError(f"{name}_must_be_finite_nonnegative")
    return result


def _limits(value: Mapping[str, Any] | None) -> dict[str, Any]:
    if value is not None and not isinstance(value, Mapping):
        raise ValueError("query_plan_limits_require_object")
    value = dict(value or {})
    unknown = sorted(set(value) - _LIMIT_KEYS)
    if unknown:
        raise ValueError(f"query_plan_unknown_limit_fields:{','.join(unknown)}")
    result: dict[str, Any] = {
        "top_k": _positive_int(value.get("top_k", 10), "top_k"),
        "candidate_k": _positive_int(value.get("candidate_k", 50), "candidate_k"),
        "rrf_k": _positive_int(value.get("rrf_k", 60), "rrf_k"),
        "dense_weight": _weight(value.get("dense_weight", 1.0), "dense_weight"),
        "bm25_weight": _weight(value.get("bm25_weight", 1.0), "bm25_weight"),
        "max_refill_rounds": value.get("max_refill_rounds", 2),
        "context_budget_chars": _positive_int(
            value.get("context_budget_chars", 12000), "context_budget_chars",
        ),
    }
    if result["candidate_k"] < result["top_k"]:
        raise ValueError("candidate_k_must_be_at_least_top_k")
    if type(result["max_refill_rounds"]) is not int or not 0 <= result["max_refill_rounds"] <= 2:
        raise ValueError("max_refill_rounds_must_be_integer_between_0_and_2")
    if result["dense_weight"] == 0 and result["bm25_weight"] == 0:
        raise ValueError("query_plan_requires_at_least_one_positive_retrieval_weight")
    return result


def _title_paths(value: Any, name: str) -> list[list[str]]:
    """章节范围：每条路径是标题层级序列，匹配时按前缀命中（含全部子章节）。"""
    if value is None:
        return []
    if not isinstance(value, (list, tuple)) or len(value) > TITLE_PATH_LIMIT:
        raise ValueError(f"{name}_requires_at_most_{TITLE_PATH_LIMIT}_paths")
    result: list[list[str]] = []
    for path in value:
        if not isinstance(path, (list, tuple)) or not path or len(path) > TITLE_PATH_LIMIT:
            raise ValueError(f"{name}_requires_nonempty_path_with_at_most_{TITLE_PATH_LIMIT}_segments")
        segments = []
        for segment in path:
            if not isinstance(segment, str) or not segment.strip() or len(segment) > TITLE_SEGMENT_LIMIT:
                raise ValueError(f"{name}_requires_nonempty_segment")
            segments.append(" ".join(segment.split()))
        if segments not in result:
            result.append(segments)
    return result


def _evidence_source(value: Any, name: str, fallback: str) -> str:
    if value is None:
        return fallback
    if value not in EVIDENCE_SOURCE_CHOICES:
        raise ValueError(f"{name}_must_be_knowledge_units_facts_or_auto")
    return value


def _groups(
    values: Any, task_type: str, query: str, document_ids: list[str], plan_source: str,
    plan_title_paths: list[list[str]],
) -> list[dict[str, Any]]:
    if values is None:
        if task_type != "semantic":
            raise ValueError(f"{task_type}_requires_explicit_evidence_groups")
        values = [{"group_id": "g1", "query": query, "required": True}]
    if not isinstance(values, list) or not values:
        raise ValueError("evidence_groups_requires_nonempty_list")
    groups = []
    for index, raw in enumerate(values, 1):
        if not isinstance(raw, Mapping):
            raise ValueError("evidence_group_requires_object")
        unknown = sorted(set(raw) - _GROUP_KEYS)
        if unknown:
            raise ValueError(f"evidence_group_unknown_fields:{','.join(unknown)}")
        group_id = raw.get("group_id", f"g{index}")
        group_query = raw.get("query", query)
        required = raw.get("required", True)
        if type(required) is not bool:
            raise ValueError("evidence_group_required_must_be_boolean")
        scoped_documents = _strings(raw.get("document_ids", []), "evidence_group_document_ids")
        if document_ids and scoped_documents and not set(scoped_documents).issubset(document_ids):
            raise ValueError("evidence_group_document_scope_escapes_query_plan")
        refill_queries = _query_strings(
            raw.get("refill_queries", []), "evidence_group_refill_queries",
        )
        if len(refill_queries) > 4:
            raise ValueError("evidence_group_refill_queries_limited_to_4")
        groups.append({
            "group_id": _text(group_id, "evidence_group_id"),
            "query": _query_text(group_query, "evidence_group_query"),
            "required": required,
            "document_ids": scoped_documents,
            "depends_on": _strings(raw.get("depends_on", []), "evidence_group_depends_on"),
            "min_evidence_count": _positive_int(
                raw.get("min_evidence_count", 1), "evidence_group_min_evidence_count",
            ),
            "min_document_count": _positive_int(
                raw.get("min_document_count", 1), "evidence_group_min_document_count",
            ),
            "refill_queries": refill_queries,
            "evidence_source": _evidence_source(
                raw.get("evidence_source"), "evidence_group_evidence_source", plan_source,
            ),
            "title_paths": _title_paths(
                raw.get("title_paths"), "evidence_group_title_paths",
            ),
        })
    ids = [group["group_id"] for group in groups]
    if len(set(ids)) != len(ids):
        raise ValueError("evidence_group_ids_must_be_unique")
    # 组级章节范围必须落在计划级范围之内，模型不能借组级字段扩大范围。
    if plan_title_paths:
        for group in groups:
            for path in group["title_paths"]:
                if not any(path[:len(plan_path)] == plan_path for plan_path in plan_title_paths):
                    raise ValueError("evidence_group_title_scope_escapes_query_plan")
    # 运行时硬约束：表格任务拿不到行列定位，比较任务必须同源，否则无法对齐。
    if task_type == "table" and any(
        group["evidence_source"] == "facts" for group in groups
    ):
        raise ValueError("table_group_requires_knowledge_units")
    if task_type == "comparison":
        required_sources = {group["evidence_source"] for group in groups if group["required"]}
        if len(required_sources) > 1 or (
            "auto" in required_sources and len(required_sources) > 1
        ):
            raise ValueError("comparison_groups_require_single_evidence_source")
    if not any(group["required"] for group in groups):
        raise ValueError("query_plan_requires_at_least_one_required_evidence_group")
    if task_type == "comparison" and len([group for group in groups if group["required"]]) < 2:
        raise ValueError("comparison_requires_at_least_two_required_symmetric_evidence_groups")
    known = set(ids)
    for group in groups:
        if any(parent not in known for parent in group["depends_on"]):
            raise ValueError("evidence_group_dependency_unknown")
        if group["group_id"] in group["depends_on"]:
            raise ValueError("evidence_group_self_dependency")
    # 拓扑检查：依赖未覆盖时执行层会停止该组，绝不跨跳猜测。
    temporary, permanent = set(), set()

    def visit(group_id: str) -> None:
        if group_id in permanent:
            return
        if group_id in temporary:
            raise ValueError("evidence_group_dependency_cycle")
        temporary.add(group_id)
        for parent in groups[ids.index(group_id)]["depends_on"]:
            visit(parent)
        temporary.remove(group_id)
        permanent.add(group_id)

    for group_id in ids:
        visit(group_id)
    return groups


def validate_query_plan(value: Mapping[str, Any]) -> dict[str, Any]:
    """严格校验计划并返回深拷贝规范化结果，拒绝未知字段。"""
    if not isinstance(value, Mapping):
        raise ValueError("query_plan_requires_object")
    allowed = {
        "schema_version", "query", "task_type", "document_ids",
        "evidence_groups", "limits", "evidence_source", "title_paths",
    }
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise ValueError(f"query_plan_unknown_fields:{','.join(unknown)}")
    if value.get("schema_version") != QUERY_PLAN_SCHEMA:
        raise ValueError("unsupported_query_plan_schema")
    query = _query_text(value.get("query"), "query")
    task_type = value.get("task_type", "semantic")
    if task_type not in TASK_TYPES:
        raise ValueError("unsupported_task_type")
    document_ids = _strings(value.get("document_ids", []), "query_plan_document_ids")
    plan_source = _evidence_source(value.get("evidence_source"), "query_plan_evidence_source", "auto")
    plan_title_paths = _title_paths(value.get("title_paths"), "query_plan_title_paths")
    return {
        "schema_version": QUERY_PLAN_SCHEMA,
        "query": query,
        "task_type": task_type,
        "document_ids": document_ids,
        "evidence_source": plan_source,
        "title_paths": plan_title_paths,
        "evidence_groups": _groups(
            value.get("evidence_groups"), task_type, query, document_ids, plan_source,
            plan_title_paths,
        ),
        "limits": _limits(value.get("limits")),
    }


def build_query_plan(
    query: str, *, task_type: str = "semantic",
    evidence_groups: list[dict[str, Any]] | None = None,
    document_ids: Iterable[str] = (), limits: Mapping[str, Any] | None = None,
    evidence_source: str | None = None,
    title_paths: list[list[str]] | None = None,
) -> dict[str, Any]:
    """单语义问题可零配置；比较／多跳等任务必须显式给出证据组。"""
    if isinstance(document_ids, (str, bytes)):
        raise ValueError("query_plan_document_ids_requires_iterable_not_single_string")
    payload = {
        "schema_version": QUERY_PLAN_SCHEMA,
        "query": query,
        "task_type": task_type,
        "document_ids": list(document_ids),
        "evidence_groups": deepcopy(evidence_groups),
        "limits": deepcopy(limits),
    }
    if evidence_source is not None:
        payload["evidence_source"] = evidence_source
    if title_paths is not None:
        payload["title_paths"] = title_paths
    return validate_query_plan(payload)


def canonical_plan_json(plan: Mapping[str, Any]) -> str:
    """供审计和缓存使用的稳定序列化，不包含身份或凭证。"""
    return json.dumps(validate_query_plan(plan), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
