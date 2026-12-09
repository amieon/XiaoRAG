"""回流记录：问题单与审核决策。

追加式 JSONL：issues.jsonl 只追加不修改，issue 的状态由 updates.jsonl 中
最新的决策推导。人工结论不覆盖历史记录，只生成新的决策记录。
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping


ISSUE_SCHEMA = "feedback-issue.v1"
UPDATE_SCHEMA = "feedback-update.v1"
ISSUE_KINDS = {"gap", "conflict", "answer", "retrieval", "other"}
ISSUE_CATEGORIES = {
    "page_quality": "layer1",
    "table_structure": "layer1",
    "unit_boundary": "layer2",
    "fact_extraction": "layer2",
    "index": "layer2",
    "retrieval_eval": "retrieval",
    "permission": "config",
    "other": "other",
}
DECISIONS = {"accepted", "rejected", "deferred"}
ACTIONS = {
    "reprocess_pages", "rebuild_units", "rebuild_facts", "rebuild_index",
    "adjust_rule", "none",
}
_SCOPE_KEYS = (
    "document_ids", "page_numbers", "block_ids", "unit_ids",
    "evidence_ids", "group_ids", "task_ids",
)
_ISSUE_KEYS = {
    "schema_version", "issue_id", "created_at", "reporter", "kind", "category",
    "target_layer", "summary", "why", "scope", "context", "status",
}
_UPDATE_KEYS = {
    "schema_version", "update_id", "created_at", "issue_id", "reviewer",
    "decision", "conclusion", "action", "action_scope", "adopted_version", "notes",
}
_GAP_CATEGORY = {
    "required_evidence_group_not_covered": "retrieval_eval",
    "dependency_evidence_group_not_covered": "retrieval_eval",
    "chapter_scope_excluded_all_candidates": "retrieval_eval",
    "required_evidence_not_retained_within_context_budget": "retrieval_eval",
    "no_permission_and_quality_eligible_candidates": "permission",
    "caller_principals_required": "permission",
}
_CONFLICT_CATEGORY = {
    "fact_value_conflict": "fact_extraction",
    "explicit_key_value_conflict": "unit_boundary",
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name}_requires_nonempty_string")
    return " ".join(value.split())


def _optional_text(value: Any, name: str) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError(f"{name}_requires_string")
    return " ".join(value.split())


def _unique(values: Iterable[Any]) -> list[Any]:
    result: list[Any] = []
    for value in values:
        if value not in result:
            result.append(value)
    return result


def _scope(value: Any) -> dict[str, list[Any]]:
    if value is None:
        return {key: [] for key in _SCOPE_KEYS}
    if not isinstance(value, Mapping):
        raise ValueError("issue_scope_requires_object")
    unknown = sorted(set(value) - set(_SCOPE_KEYS))
    if unknown:
        raise ValueError(f"issue_scope_unknown_fields:{','.join(unknown)}")
    result: dict[str, list[Any]] = {}
    for key in _SCOPE_KEYS:
        items = value.get(key, [])
        if not isinstance(items, list):
            raise ValueError(f"issue_scope_{key}_requires_list")
        cleaned = []
        for item in items:
            if key == "page_numbers":
                if type(item) is not int or item < 1:
                    raise ValueError("issue_scope_page_numbers_require_positive_integers")
            elif not isinstance(item, str) or not item.strip():
                raise ValueError(f"issue_scope_{key}_requires_string_list")
            cleaned.append(item)
        result[key] = _unique(cleaned)
    return result


def _stable_id(prefix: str, payload: Mapping[str, Any]) -> str:
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, allow_nan=False)
    return prefix + hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]


def validate_issue(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError("feedback_issue_requires_object")
    unknown = sorted(set(value) - _ISSUE_KEYS)
    if unknown:
        raise ValueError(f"feedback_issue_unknown_fields:{','.join(unknown)}")
    if value.get("schema_version") != ISSUE_SCHEMA:
        raise ValueError("unsupported_feedback_issue_schema")
    kind = value.get("kind")
    if kind not in ISSUE_KINDS:
        raise ValueError("feedback_issue_kind_invalid")
    category = value.get("category")
    if category not in ISSUE_CATEGORIES:
        raise ValueError("feedback_issue_category_invalid")
    reporter = value.get("reporter")
    if not isinstance(reporter, Mapping) or not isinstance(reporter.get("id"), str) or not reporter["id"].strip():
        raise ValueError("feedback_issue_reporter_requires_id")
    context = value.get("context") or {}
    if not isinstance(context, dict):
        raise ValueError("feedback_issue_context_requires_object")
    json.dumps(context, ensure_ascii=False, allow_nan=False)
    issue_id = _text(value.get("issue_id"), "feedback_issue_id")
    return {
        "schema_version": ISSUE_SCHEMA,
        "issue_id": issue_id,
        "created_at": _text(value.get("created_at"), "feedback_issue_created_at"),
        "reporter": {"kind": str(reporter.get("kind", "user")), "id": reporter["id"].strip()},
        "kind": kind,
        "category": category,
        "target_layer": ISSUE_CATEGORIES[category],
        "summary": _text(value.get("summary"), "feedback_issue_summary"),
        "why": _text(value.get("why"), "feedback_issue_why"),
        "scope": _scope(value.get("scope")),
        "context": deepcopy(context),
        "status": value.get("status", "open"),
    }


def build_issue(
    *, kind: str, category: str, summary: str, why: str, reporter_id: str,
    reporter_kind: str = "user", scope: Mapping[str, Any] | None = None,
    context: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """构造并校验一条问题单；ID 由内容决定，重复采集同一轮不会产生重复记录。"""
    if kind not in ISSUE_KINDS:
        raise ValueError("feedback_issue_kind_invalid")
    if category not in ISSUE_CATEGORIES:
        raise ValueError("feedback_issue_category_invalid")
    normalized_scope = _scope(scope)
    normalized_context = deepcopy(dict(context or {}))
    issue_id = _stable_id("issue_", {
        "kind": kind, "category": category, "summary": " ".join(summary.split()),
        "why": " ".join(why.split()), "reporter": reporter_id,
        "scope": normalized_scope, "context": normalized_context,
    })
    return validate_issue({
        "schema_version": ISSUE_SCHEMA, "issue_id": issue_id, "created_at": _now(),
        "reporter": {"kind": reporter_kind, "id": reporter_id},
        "kind": kind, "category": category, "target_layer": ISSUE_CATEGORIES[category],
        "summary": summary, "why": why, "scope": normalized_scope,
        "context": normalized_context, "status": "open",
    })


def validate_update(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError("feedback_update_requires_object")
    unknown = sorted(set(value) - _UPDATE_KEYS)
    if unknown:
        raise ValueError(f"feedback_update_unknown_fields:{','.join(unknown)}")
    if value.get("schema_version") != UPDATE_SCHEMA:
        raise ValueError("unsupported_feedback_update_schema")
    decision = value.get("decision")
    if decision not in DECISIONS:
        raise ValueError("feedback_update_decision_invalid")
    action = value.get("action", "none")
    if action not in ACTIONS:
        raise ValueError("feedback_update_action_invalid")
    action_scope = value.get("action_scope") or {}
    if not isinstance(action_scope, dict):
        raise ValueError("feedback_update_action_scope_requires_object")
    json.dumps(action_scope, ensure_ascii=False, allow_nan=False)
    adopted = value.get("adopted_version")
    if adopted is not None and (not isinstance(adopted, str) or not adopted.strip()):
        raise ValueError("feedback_update_adopted_version_requires_string")
    return {
        "schema_version": UPDATE_SCHEMA,
        "update_id": _text(value.get("update_id"), "feedback_update_id"),
        "created_at": _text(value.get("created_at"), "feedback_update_created_at"),
        "issue_id": _text(value.get("issue_id"), "feedback_update_issue_id"),
        "reviewer": _text(value.get("reviewer"), "feedback_update_reviewer"),
        "decision": decision,
        "conclusion": _text(value.get("conclusion"), "feedback_update_conclusion"),
        "action": action,
        "action_scope": deepcopy(action_scope),
        "adopted_version": adopted.strip() if isinstance(adopted, str) else None,
        "notes": _optional_text(value.get("notes"), "feedback_update_notes"),
    }


def build_update(
    *, issue_id: str, reviewer: str, decision: str, conclusion: str,
    action: str = "none", action_scope: Mapping[str, Any] | None = None,
    adopted_version: str | None = None, notes: str = "",
) -> dict[str, Any]:
    """记录一次审核决策；不修改 issues.jsonl，只追加新的决策记录。"""
    created_at = _now()
    update_id = _stable_id("update_", {
        "issue_id": issue_id, "reviewer": reviewer, "decision": decision,
        "conclusion": " ".join(conclusion.split()), "created_at": created_at,
    })
    return validate_update({
        "schema_version": UPDATE_SCHEMA, "update_id": update_id, "created_at": created_at,
        "issue_id": issue_id, "reviewer": reviewer, "decision": decision,
        "conclusion": conclusion, "action": action,
        "action_scope": dict(action_scope or {}), "adopted_version": adopted_version,
        "notes": notes,
    })


def _evidence_scope(context: Mapping[str, Any], evidence_ids: Iterable[str]) -> dict[str, list[Any]]:
    wanted = set(evidence_ids)
    scope: dict[str, list[Any]] = {key: [] for key in _SCOPE_KEYS}
    for row in context.get("evidence") or []:
        if not isinstance(row, Mapping) or row.get("evidence_id") not in wanted:
            continue
        if isinstance(row.get("document_id"), str):
            scope["document_ids"].append(row["document_id"])
        if isinstance(row.get("unit_id"), str):
            scope["unit_ids"].append(row["unit_id"])
        scope["evidence_ids"].append(row["evidence_id"])
        for ref in row.get("source_refs") or []:
            if not isinstance(ref, Mapping):
                continue
            for key in ("block_id", "source_block_id"):
                if isinstance(ref.get(key), str):
                    scope["block_ids"].append(ref[key])
            if type(ref.get("page_number")) is int:
                scope["page_numbers"].append(ref["page_number"])
    return {key: _unique(value) for key, value in scope.items()}


def issues_from_context(
    context: Mapping[str, Any], *, reporter_id: str, reporter_kind: str = "system",
) -> list[dict[str, Any]]:
    """把 TaskContext 的缺口与冲突转成问题单草稿；不凭空补定位信息。"""
    issues: list[dict[str, Any]] = []
    task_id = context.get("task_id")
    plan = context.get("query_plan") or {}
    base_context = {
        "task_id": task_id, "index_id": context.get("index_id"),
        "evidence_source": context.get("evidence_source"),
        "status": context.get("status"),
    }
    for gap in context.get("gaps") or []:
        if not isinstance(gap, Mapping):
            continue
        reason = gap.get("reason")
        category = _GAP_CATEGORY.get(reason, "retrieval_eval")
        scope = {
            "group_ids": [gap["group_id"]] if isinstance(gap.get("group_id"), str) else [],
            "document_ids": [item for item in plan.get("document_ids", []) if isinstance(item, str)],
            "task_ids": [task_id] if isinstance(task_id, str) else [],
        }
        issues.append(build_issue(
            kind="gap", category=category,
            summary=f"证据组 {gap.get('group_id')} 未覆盖：{reason}",
            why="必要证据组覆盖不足，需要补充检索、修复解析或补充知识后才能回答",
            reporter_id=reporter_id, reporter_kind=reporter_kind, scope=scope,
            context={**base_context, "gap": deepcopy(dict(gap)),
                     "routing": deepcopy(context.get("routing") or {})},
        ))
    for conflict in context.get("conflicts") or []:
        if not isinstance(conflict, Mapping):
            continue
        category = _CONFLICT_CATEGORY.get(conflict.get("type"), "unit_boundary")
        scope = _evidence_scope(context, conflict.get("evidence_ids") or [])
        scope["task_ids"] = [task_id] if isinstance(task_id, str) else []
        issues.append(build_issue(
            kind="conflict", category=category,
            summary=(
                f"{conflict.get('subject')} {conflict.get('predicate') or ''} "
                f"存在 {conflict.get('distinct_value_count')} 个不同取值"
            ).strip(),
            why="同一对象或属性出现不同取值，需要核对版本或生效时间，不能静默选择",
            reporter_id=reporter_id, reporter_kind=reporter_kind, scope=scope,
            context={**base_context, "conflict": deepcopy(dict(conflict)),
                     "conflict_detection": context.get("conflict_detection")},
        ))
    return issues


def issues_from_turn(
    result: Mapping[str, Any], *, reporter_id: str, reporter_kind: str = "system",
) -> list[dict[str, Any]]:
    """从一轮对话结果采集问题单：缺口、冲突，以及失败轮次。"""
    issues: list[dict[str, Any]] = []
    for context in result.get("task_contexts") or []:
        if isinstance(context, Mapping):
            issues.extend(issues_from_context(
                context, reporter_id=reporter_id, reporter_kind=reporter_kind,
            ))
    if result.get("status") in {"error", "rejected"}:
        issues.append(build_issue(
            kind="answer", category="retrieval_eval",
            summary=f"本轮未产生可用回答：{result.get('stop_reason')}",
            why="对话轮次失败或被安全检查拒绝，需要定位是模型、检索还是输入问题",
            reporter_id=reporter_id, reporter_kind=reporter_kind,
            scope={"task_ids": [
                row.get("task_id") for row in result.get("task_contexts") or []
                if isinstance(row, Mapping) and isinstance(row.get("task_id"), str)
            ]},
            context={
                "status": result.get("status"), "stop_reason": result.get("stop_reason"),
                "error": result.get("error"), "question": result.get("question"),
            },
        ))
    return issues


def scope_from_turn(result: Mapping[str, Any]) -> dict[str, list[Any]]:
    """用户反馈的定位信息：取本轮所有证据、缺口与任务 ID，不凭空补位置。"""
    scope: dict[str, list[Any]] = {key: [] for key in _SCOPE_KEYS}
    for context in result.get("task_contexts") or []:
        if not isinstance(context, Mapping):
            continue
        task_id = context.get("task_id")
        if isinstance(task_id, str):
            scope["task_ids"].append(task_id)
        for gap in context.get("gaps") or []:
            if isinstance(gap, Mapping) and isinstance(gap.get("group_id"), str):
                scope["group_ids"].append(gap["group_id"])
        evidence_ids = [
            row.get("evidence_id") for row in context.get("evidence") or []
            if isinstance(row, Mapping)
        ]
        for key, values in _evidence_scope(context, evidence_ids).items():
            scope[key].extend(values)
    return {key: _unique(value) for key, value in scope.items()}


def context_from_turn(result: Mapping[str, Any]) -> dict[str, Any]:
    """反馈携带的最小证据上下文：问题、状态、停止原因、缺口与冲突摘要。"""
    return {
        "question": result.get("question"),
        "status": result.get("status"),
        "stop_reason": result.get("stop_reason"),
        "error": result.get("error"),
        "evidence_source": result.get("evidence_source"),
        "session_id": result.get("session_id"),
        "gaps": [
            {"group_id": gap.get("group_id"), "reason": gap.get("reason")}
            for context in result.get("task_contexts") or []
            if isinstance(context, Mapping)
            for gap in context.get("gaps") or [] if isinstance(gap, Mapping)
        ],
        "conflicts": [
            {"conflict_id": conflict.get("conflict_id"), "type": conflict.get("type"),
             "subject": conflict.get("subject"), "predicate": conflict.get("predicate")}
            for context in result.get("task_contexts") or []
            if isinstance(context, Mapping)
            for conflict in context.get("conflicts") or [] if isinstance(conflict, Mapping)
        ],
    }


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    target = Path(path)
    if not target.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with target.open("r", encoding="utf-8-sig") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"feedback_invalid_jsonl_line:{line_no}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"feedback_jsonl_record_requires_object:{line_no}")
            rows.append(value)
    return rows


def append_jsonl(path: str | Path, rows: Iterable[Mapping[str, Any]], *, key: str) -> int:
    """追加写入并按 key 去重；已存在的记录不会重复写入。"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    existing = {row.get(key) for row in read_jsonl(target)}
    appended = 0
    with target.open("a", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            if row.get(key) in existing:
                continue
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            existing.add(row.get(key))
            appended += 1
    return appended


def latest_decisions(updates: Iterable[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """每个 issue 取最新一次决策；同时间戳按出现顺序取后者。"""
    latest: dict[str, dict[str, Any]] = {}
    for row in updates:
        issue_id = row.get("issue_id")
        if not isinstance(issue_id, str) or not issue_id:
            continue
        current = latest.get(issue_id)
        if current is None or str(row.get("created_at", "")) >= str(current.get("created_at", "")):
            latest[issue_id] = dict(row)
    return latest


def issue_states(
    issues: Iterable[Mapping[str, Any]], updates: Iterable[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """给每条 issue 附上当前状态：open／accepted／rejected／deferred。"""
    decisions = latest_decisions(updates)
    states: list[dict[str, Any]] = []
    for issue in issues:
        issue_id = issue.get("issue_id")
        decision = decisions.get(issue_id) if isinstance(issue_id, str) else None
        states.append({
            **dict(issue),
            "status": decision["decision"] if decision else "open",
            "latest_update": decision,
        })
    return states


def open_issues(
    issues: Iterable[Mapping[str, Any]], updates: Iterable[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """待审核：还没有决策，或最新决策是 deferred。"""
    return [
        row for row in issue_states(issues, updates)
        if row["status"] in {"open", "deferred"}
    ]
