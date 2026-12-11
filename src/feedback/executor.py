"""按审核决策执行局部重跑，并记录执行结果。

只自动执行真正"局部"的两类动作：页级重解析（reprocess_pages）与单元级事实重抽
（rebuild_facts），且必须由调用方注入处理器。切块与索引重建仍是文档级的重活，
这里只产出明确命令并标记为 planned，不假装执行；规则调整是人工动作，标记 skipped。
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

from .records import append_jsonl, latest_decisions, read_jsonl


EXECUTION_SCHEMA = "feedback-execution.v1"
EXECUTABLE_ACTIONS = {"reprocess_pages", "rebuild_facts"}
PLANNED_ACTIONS = {"rebuild_units", "rebuild_index"}
MANUAL_ACTIONS = {"adjust_rule"}
_EXECUTION_KEYS = {
    "schema_version", "execution_id", "update_id", "issue_id", "executor",
    "started_at", "finished_at", "action", "action_scope", "status",
    "outputs", "error", "note",
}
_EXECUTION_STATUSES = {"succeeded", "failed", "planned", "skipped"}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name}_requires_nonempty_string")
    return value.strip()


def validate_execution(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError("feedback_execution_requires_object")
    unknown = sorted(set(value) - _EXECUTION_KEYS)
    if unknown:
        raise ValueError(f"feedback_execution_unknown_fields:{','.join(unknown)}")
    if value.get("schema_version") != EXECUTION_SCHEMA:
        raise ValueError("unsupported_feedback_execution_schema")
    status = value.get("status")
    if status not in _EXECUTION_STATUSES:
        raise ValueError("feedback_execution_status_invalid")
    outputs = value.get("outputs") or {}
    if not isinstance(outputs, dict):
        raise ValueError("feedback_execution_outputs_requires_object")
    json.dumps(outputs, ensure_ascii=False, allow_nan=False)
    action_scope = value.get("action_scope") or {}
    if not isinstance(action_scope, dict):
        raise ValueError("feedback_execution_action_scope_requires_object")
    error = value.get("error")
    if error is not None and not isinstance(error, str):
        raise ValueError("feedback_execution_error_requires_string")
    return {
        "schema_version": EXECUTION_SCHEMA,
        "execution_id": _text(value.get("execution_id"), "feedback_execution_id"),
        "update_id": _text(value.get("update_id"), "feedback_execution_update_id"),
        "issue_id": _text(value.get("issue_id"), "feedback_execution_issue_id"),
        "executor": _text(value.get("executor"), "feedback_execution_executor"),
        "started_at": _text(value.get("started_at"), "feedback_execution_started_at"),
        "finished_at": _text(value.get("finished_at"), "feedback_execution_finished_at"),
        "action": _text(value.get("action"), "feedback_execution_action"),
        "action_scope": dict(action_scope),
        "status": status,
        "outputs": dict(outputs),
        "error": error,
        "note": value.get("note") or "",
    }


def build_execution(
    *, update: Mapping[str, Any], executor: str, status: str, started_at: str,
    outputs: Mapping[str, Any] | None = None, error: str | None = None, note: str = "",
) -> dict[str, Any]:
    finished_at = _now()
    execution_id = "exec_" + hashlib.sha256(
        json.dumps({
            "update_id": update.get("update_id"), "executor": executor,
            "started_at": started_at, "status": status,
        }, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()[:24]
    return validate_execution({
        "schema_version": EXECUTION_SCHEMA, "execution_id": execution_id,
        "update_id": update.get("update_id"), "issue_id": update.get("issue_id"),
        "executor": executor, "started_at": started_at, "finished_at": finished_at,
        "action": update.get("action", "none"),
        "action_scope": dict(update.get("action_scope") or {}),
        "status": status, "outputs": dict(outputs or {}), "error": error, "note": note,
    })


def accepted_updates(
    issues: Iterable[Mapping[str, Any]], updates: Iterable[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """最新决策为 accepted 的更新；被拒绝或延后的不进入执行。"""
    known = {row.get("issue_id") for row in issues if isinstance(row.get("issue_id"), str)}
    decisions = latest_decisions(updates)
    return [
        dict(row) for issue_id, row in decisions.items()
        if row.get("decision") == "accepted" and issue_id in known
    ]


def pending_updates(
    issues: Iterable[Mapping[str, Any]], updates: Iterable[Mapping[str, Any]],
    executions: Iterable[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """已接受且尚未成功执行过的更新；planned／skipped／failed 允许重试。"""
    succeeded = {
        row.get("update_id") for row in executions if row.get("status") == "succeeded"
    }
    return [row for row in accepted_updates(issues, updates) if row.get("update_id") not in succeeded]


def plan_update(update: Mapping[str, Any]) -> dict[str, Any]:
    """判断动作类型与可执行性；不执行任何副作用。"""
    action = update.get("action", "none")
    scope = dict(update.get("action_scope") or {})
    if action in EXECUTABLE_ACTIONS:
        return {"action": action, "mode": "executable", "command": None, "reason": None}
    if action in PLANNED_ACTIONS:
        required = {
            "rebuild_units": ("document_ir", "chunks_out"),
            "rebuild_index": ("chunks", "export_dir", "index_dir"),
        }[action]
        missing = [key for key in required if not isinstance(scope.get(key), str) or not scope[key]]
        if missing:
            return {
                "action": action, "mode": "planned", "command": None,
                "reason": f"missing_action_scope_paths:{','.join(missing)}",
            }
        if action == "rebuild_units":
            command = (
                f"python scripts/offline/build_chunks.py --input {scope['document_ir']} "
                f"--output {scope['chunks_out']}"
            )
        else:
            command = (
                f"python scripts/offline/export_retrieval_units.py --input {scope['chunks']} "
                f"--output {scope['export_dir']} && "
                f"python scripts/offline/build_retrieval_index.py --export {scope['export_dir']} "
                f"--output {scope['index_dir']}"
            )
        return {"action": action, "mode": "planned", "command": command, "reason": None}
    if action in MANUAL_ACTIONS:
        return {
            "action": action, "mode": "manual", "command": None,
            "reason": "requires_manual_change",
        }
    return {"action": action, "mode": "none", "command": None, "reason": "no_action_requested"}


def apply_updates(
    issues: Iterable[Mapping[str, Any]], updates: Iterable[Mapping[str, Any]],
    executions_path: str | Path, *, executor: str,
    handlers: Mapping[str, Callable[[Mapping[str, Any]], Mapping[str, Any]]] | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """执行待处理更新并追加执行记录；dry_run 只返回计划，不写任何文件。"""
    issue_list = list(issues)
    update_list = list(updates)
    executions = read_jsonl(executions_path)
    pending = pending_updates(issue_list, update_list, executions)
    handlers = dict(handlers or {})
    plans = [dict(plan_update(update), update_id=update.get("update_id")) for update in pending]
    if dry_run:
        return {"dry_run": True, "pending_count": len(pending), "plans": plans, "executions": []}

    records: list[dict[str, Any]] = []
    for update in pending:
        plan = plan_update(update)
        started_at = _now()
        if plan["mode"] == "executable":
            handler = handlers.get(plan["action"])
            if handler is None:
                records.append(build_execution(
                    update=update, executor=executor, status="skipped",
                    started_at=started_at, note="no_handler_for_action",
                ))
                continue
            try:
                outputs = handler(update)
                records.append(build_execution(
                    update=update, executor=executor, status="succeeded",
                    started_at=started_at, outputs=outputs,
                ))
            except Exception as exc:  # 处理器失败不阻断其他更新
                records.append(build_execution(
                    update=update, executor=executor, status="failed",
                    started_at=started_at, error=f"{type(exc).__name__}:{exc}",
                ))
            continue
        if plan["mode"] == "planned":
            records.append(build_execution(
                update=update, executor=executor, status="planned", started_at=started_at,
                outputs={"command": plan["command"]}, note=plan["reason"] or "",
            ))
            continue
        records.append(build_execution(
            update=update, executor=executor, status="skipped", started_at=started_at,
            note=plan["reason"] or "",
        ))
    appended = append_jsonl(executions_path, records, key="execution_id") if records else 0
    return {
        "dry_run": False, "pending_count": len(pending), "plans": plans,
        "executions": records, "appended": appended,
    }
