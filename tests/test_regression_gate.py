from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from feedback import GATE_SCHEMA, GatePolicy, evaluate_gate, validate_gate


def passing_tests():
    return {"command": "pytest -q", "exit_code": 0, "passed": True, "output_tail": ""}


def test_policy_validation():
    with pytest.raises(ValueError, match="require_tests_must_be_boolean"):
        GatePolicy(require_tests="yes")
    with pytest.raises(ValueError, match="max_metric_regression_must_be_nonnegative_number"):
        GatePolicy(max_metric_regression=-0.1)


def test_all_green_passes_and_gate_id_is_stable():
    first = evaluate_gate(
        tests=passing_tests(),
        issue_checks=[{"issue_id": "issue_1", "resolved": True}],
        metrics=[{"name": "coverage", "baseline": 0.85, "candidate": 0.86}],
    )
    second = evaluate_gate(
        tests=passing_tests(),
        issue_checks=[{"issue_id": "issue_1", "resolved": True}],
        metrics=[{"name": "coverage", "baseline": 0.85, "candidate": 0.86}],
    )
    assert first["passed"] is True and first["blocking"] == []
    assert first["gate_id"] == second["gate_id"]
    assert validate_gate(first) == first


def test_failing_tests_and_unresolved_issue_block():
    report = evaluate_gate(
        tests={"command": "pytest", "exit_code": 1, "passed": False, "output_tail": "boom"},
        issue_checks=[{"issue_id": "issue_1", "resolved": False, "detail": "仍缺"}],
    )
    assert report["passed"] is False
    assert "tests" in report["blocking"] and "issue:issue_1" in report["blocking"]


def test_missing_evidence_is_not_verified_and_blocks_by_default():
    report = evaluate_gate()
    assert report["passed"] is False
    assert set(report["blocking"]) == {"tests", "issues"}

    relaxed = evaluate_gate(policy=GatePolicy(require_tests=False, require_issues_resolved=False))
    assert relaxed["passed"] is True


def test_metric_regression_respects_direction_and_tolerance():
    worse = evaluate_gate(
        tests=passing_tests(), issue_checks=[{"issue_id": "i", "resolved": True}],
        metrics=[{"name": "coverage", "baseline": 0.85, "candidate": 0.80}],
    )
    assert "metric:coverage" in worse["blocking"]

    latency = evaluate_gate(
        tests=passing_tests(), issue_checks=[{"issue_id": "i", "resolved": True}],
        metrics=[{"name": "latency_p95", "baseline": 12.0, "candidate": 12.1,
                  "direction": "lower_better"}],
        policy=GatePolicy(max_metric_regression=0.2),
    )
    assert latency["passed"] is True

    improved = evaluate_gate(
        tests=passing_tests(), issue_checks=[{"issue_id": "i", "resolved": True}],
        metrics=[{"name": "latency_p95", "baseline": 12.0, "candidate": 9.0,
                  "direction": "lower_better"}],
    )
    assert improved["passed"] is True


def test_metric_without_values_is_not_verified_only_when_required():
    rows = [{"name": "coverage", "baseline": None, "candidate": 0.8}]
    optional = evaluate_gate(tests=passing_tests(),
                             issue_checks=[{"issue_id": "i", "resolved": True}], metrics=rows)
    assert optional["passed"] is True
    required = evaluate_gate(
        tests=passing_tests(), issue_checks=[{"issue_id": "i", "resolved": True}],
        metrics=rows, policy=GatePolicy(require_metrics=True),
    )
    assert required["passed"] is False


def test_invalid_direction_and_report_shape_are_rejected():
    with pytest.raises(ValueError, match="direction_invalid"):
        evaluate_gate(metrics=[{"name": "x", "baseline": 1, "candidate": 1, "direction": "up"}])
    report = evaluate_gate(tests=passing_tests())
    with pytest.raises(ValueError, match="unknown_fields"):
        validate_gate({**report, "extra": 1})
    with pytest.raises(ValueError, match="unsupported_gate_report_schema"):
        validate_gate({**report, "schema_version": "regression-gate.v0"})


def test_cli_runs_tests_and_blocks_with_exit_code_three(tmp_path):
    issues = tmp_path / "issues.json"
    issues.write_text(json.dumps([{"issue_id": "issue_1", "resolved": False, "detail": "仍缺"}]),
                      encoding="utf-8")
    report_path = tmp_path / "gate.json"
    blocked = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "feedback" / "regression_gate.py"),
         "--test-command", f"{sys.executable} -c pass",
         "--issue-checks", str(issues), "--report", str(report_path)],
        capture_output=True, text=True,
    )
    assert blocked.returncode == 3
    assert json.loads(report_path.read_text(encoding="utf-8"))["passed"] is False

    issues.write_text(json.dumps([{"issue_id": "issue_1", "resolved": True}]), encoding="utf-8")
    passed = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "feedback" / "regression_gate.py"),
         "--test-command", f"{sys.executable} -c pass",
         "--issue-checks", str(issues)],
        capture_output=True, text=True,
    )
    assert passed.returncode == 0
