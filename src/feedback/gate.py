"""回归门禁：改动在采用前必须证明没有把原来对的东西弄坏。

三道检查：
1. 既有测试全绿；
2. 目标 issue 确实消除；
3. 关键指标不劣化超过阈值。

任何"未验证"在策略要求时都按阻断处理——门禁默认失败关闭，不给"没跑所以算过"的路径。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
from typing import Any, Iterable, Mapping


GATE_SCHEMA = "regression-gate.v1"
CHECK_STATUSES = {"pass", "fail", "not_verified"}
DIRECTIONS = {"higher_better", "lower_better"}
_GATE_KEYS = {
    "schema_version", "gate_id", "evaluated_at", "policy", "passed",
    "checks", "blocking", "candidate_label", "baseline_label",
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class GatePolicy:
    require_tests: bool = True
    require_issues_resolved: bool = True
    require_metrics: bool = False
    max_metric_regression: float = 0.02

    def __post_init__(self) -> None:
        for name in ("require_tests", "require_issues_resolved", "require_metrics"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"gate_policy_{name}_must_be_boolean")
        value = self.max_metric_regression
        if type(value) not in (int, float) or isinstance(value, bool) or value < 0:
            raise ValueError("gate_policy_max_metric_regression_must_be_nonnegative_number")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _check(name: str, status: str, blocking: bool, detail: str) -> dict[str, Any]:
    if status not in CHECK_STATUSES:
        raise ValueError("gate_check_status_invalid")
    return {"name": name, "status": status, "blocking": blocking, "detail": detail}


def _tests_check(tests: Mapping[str, Any] | None, policy: GatePolicy) -> dict[str, Any]:
    if tests is None:
        return _check("tests", "not_verified", policy.require_tests, "未提供测试结果")
    passed = tests.get("passed")
    exit_code = tests.get("exit_code")
    if passed is True and exit_code == 0:
        return _check("tests", "pass", True, f"测试通过：{tests.get('command', '')}")
    return _check(
        "tests", "fail", True,
        f"测试未通过：exit_code={exit_code}；{str(tests.get('output_tail', ''))[:200]}",
    )


def _issue_checks(checks: Iterable[Mapping[str, Any]], policy: GatePolicy) -> list[dict[str, Any]]:
    rows = list(checks)
    if not rows:
        return [_check("issues", "not_verified", policy.require_issues_resolved, "未提供 issue 复核结果")]
    results = []
    for row in rows:
        issue_id = str(row.get("issue_id", ""))
        resolved = row.get("resolved")
        if resolved is True:
            results.append(_check(f"issue:{issue_id}", "pass", False, str(row.get("detail", ""))))
        elif resolved is False:
            results.append(_check(
                f"issue:{issue_id}", "fail", policy.require_issues_resolved,
                f"目标 issue 未消除：{row.get('detail', '')}",
            ))
        else:
            results.append(_check(
                f"issue:{issue_id}", "not_verified", policy.require_issues_resolved,
                "issue 复核结果缺少 resolved 字段",
            ))
    return results


def _metric_checks(metrics: Iterable[Mapping[str, Any]], policy: GatePolicy) -> list[dict[str, Any]]:
    rows = list(metrics)
    if not rows:
        return [_check("metrics", "not_verified", policy.require_metrics, "未提供指标对比")]
    results = []
    for row in rows:
        name = str(row.get("name", ""))
        direction = row.get("direction", "higher_better")
        if direction not in DIRECTIONS:
            raise ValueError("gate_metric_direction_invalid")
        baseline, candidate = row.get("baseline"), row.get("candidate")
        if any(type(value) not in (int, float) or isinstance(value, bool) for value in (baseline, candidate)):
            results.append(_check(f"metric:{name}", "not_verified", policy.require_metrics, "指标缺少数值"))
            continue
        regression = (
            baseline - candidate if direction == "higher_better" else candidate - baseline
        )
        if regression > policy.max_metric_regression:
            results.append(_check(
                f"metric:{name}", "fail", True,
                f"指标劣化 {regression:.4f} 超过阈值 {policy.max_metric_regression}"
                f"（baseline={baseline}, candidate={candidate}）",
            ))
        else:
            results.append(_check(
                f"metric:{name}", "pass", False,
                f"baseline={baseline}, candidate={candidate}, 变化={-regression:+.4f}",
            ))
    return results


def evaluate_gate(
    *, tests: Mapping[str, Any] | None = None,
    issue_checks: Iterable[Mapping[str, Any]] = (),
    metrics: Iterable[Mapping[str, Any]] = (),
    policy: GatePolicy | None = None,
    candidate_label: str = "", baseline_label: str = "",
) -> dict[str, Any]:
    """评估是否允许采用改动；任何阻断项未通过都返回 passed=False。"""
    policy = policy or GatePolicy()
    checks = [_tests_check(tests, policy)]
    checks.extend(_issue_checks(issue_checks, policy))
    checks.extend(_metric_checks(metrics, policy))
    blocking = [row["name"] for row in checks if row["blocking"] and row["status"] != "pass"]
    payload = {
        "schema_version": GATE_SCHEMA,
        "evaluated_at": _now(),
        "policy": policy.to_dict(),
        "passed": not blocking,
        "checks": checks,
        "blocking": blocking,
        "candidate_label": candidate_label,
        "baseline_label": baseline_label,
    }
    payload["gate_id"] = "gate_" + hashlib.sha256(
        json.dumps(
            {key: value for key, value in payload.items() if key != "evaluated_at"},
            ensure_ascii=False, sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()[:24]
    return validate_gate(payload)


def validate_gate(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError("gate_report_requires_object")
    unknown = sorted(set(value) - _GATE_KEYS)
    if unknown:
        raise ValueError(f"gate_report_unknown_fields:{','.join(unknown)}")
    if value.get("schema_version") != GATE_SCHEMA:
        raise ValueError("unsupported_gate_report_schema")
    checks = value.get("checks")
    if not isinstance(checks, list) or not checks:
        raise ValueError("gate_report_requires_checks")
    for row in checks:
        if not isinstance(row, Mapping) or row.get("status") not in CHECK_STATUSES:
            raise ValueError("gate_report_check_invalid")
    if type(value.get("passed")) is not bool:
        raise ValueError("gate_report_passed_must_be_boolean")
    return dict(value)
