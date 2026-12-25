from __future__ import annotations

import json
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from evaluation.io import read_json, write_json, write_jsonl


def test_build_full_comparison_counts_wins_regressions_and_fixed_errors():
    ns = runpy.run_path("scripts/eval/compare_full_runs.py")
    tasks = [
        {"task_id": "d:1", "question": "q1"},
        {"task_id": "d:2", "question": "q2"},
        {"task_id": "d:3", "question": "q3"},
    ]
    b_scores = {
        "d:1": {"run_status": "answered", "answer": {"correct": False}},
        "d:2": {"run_status": "answered", "answer": {"correct": True}},
        "d:3": {"run_status": "error", "answer": {"correct": False}},
    }
    n_scores = {
        "d:1": {"run_status": "answered", "answer": {"correct": True}},
        "d:2": {"run_status": "answered", "answer": {"correct": True}},
        "d:3": {"run_status": "answered", "answer": {"correct": False}},
    }
    b_runs = {k: {"status": v["run_status"]} for k, v in b_scores.items()}
    n_runs = {k: {"status": v["run_status"]} for k, v in n_scores.items()}
    b_turns = {
        "d:1": {"model_usage": {"used_tokens": 100, "used_calls": 2}},
        "d:2": {"model_usage": {"used_tokens": 100, "used_calls": 2}},
        "d:3": {},
    }
    n_turns = {
        "d:1": {"model_usage": {"used_tokens": 120, "used_calls": 3}, "stop_reason": "ready",
                "answer_context_page_delivery": {"status": "applied", "attached_delivery_pages": [4]}},
        "d:2": {"model_usage": {"used_tokens": 90, "used_calls": 2}, "stop_reason": "vision_cascade_answered"},
        "d:3": {"model_usage": {"used_tokens": 80, "used_calls": 2}, "answer_retry_count": 1,
                "answer_retry_strategy": "disable_thinking_keep_view",
                "answer_context_page_delivery": {"status": "not_applicable"}},
    }
    b_judges = {"d:1": {"correct": False}}
    res = ns["build_full_comparison"](
        tasks=tasks, baseline_scores=b_scores, new_scores=n_scores,
        baseline_judges=b_judges, new_judges={},  # 未提供新裁判：回退确定性
        baseline_runs=b_runs, new_runs=n_runs, baseline_turns=b_turns, new_turns=n_turns,
    )
    s = res["summary"]
    assert s["baseline_merged_correct"] == 1 and s["new_merged_correct"] == 2
    assert s["merged_wins"] == 1 and s["merged_regressions"] == 0 and s["merged_net_gain"] == 1
    assert s["fixed_baseline_error_short_ids"] == ["3"]
    assert s["new_judge_supplied"] is False
    assert s["new_pipeline_trace_stats"]["delivery_status_counts"] == {
        "applied": 1, "exited_before_delivery_module": 1, "not_applicable": 1,
    }
    assert s["new_pipeline_trace_stats"]["retry_recovered_correct_count"] == 0  # d:3 det=False

    res_j = ns["build_full_comparison"](
        tasks=tasks, baseline_scores=b_scores, new_scores=n_scores,
        baseline_judges=b_judges, new_judges={"d:3": {"correct": True}},
        baseline_runs=b_runs, new_runs=n_runs, baseline_turns=b_turns, new_turns=n_turns,
    )
    assert res_j["summary"]["new_merged_correct"] == 3
    assert res_j["summary"]["new_pipeline_trace_stats"]["retry_recovered_correct_count"] == 1


def test_cli_writes_json_and_utf8_bom_csv(tmp_path):
    ns = runpy.run_path("scripts/eval/compare_full_runs.py")
    tasks = tmp_path / "tasks.jsonl"
    write_jsonl(tasks, [{"task_id": "d:1", "question": "测试问题"}])
    for name, correct, status in [("b-score", False, "answered"), ("n-score", True, "answered")]:
        d = tmp_path / name
        d.mkdir()
        write_jsonl(d / "scores.jsonl", [{"task_id": "d:1", "run_status": status, "answer": {"correct": correct}}])
        write_json(d / "summary.json", {"overall": {"tasks": 1}})
    for name in ["b-run", "n-run"]:
        d = tmp_path / name
        d.mkdir()
        write_jsonl(d / "runs.jsonl", [{"task_id": "d:1", "status": "answered"}])
    out = tmp_path / "cmp"
    sys_argv = [
        "compare_full_runs.py", "--tasks", str(tasks),
        "--baseline-score", str(tmp_path / "b-score"), "--baseline-run", str(tmp_path / "b-run"),
        "--new-score", str(tmp_path / "n-score"), "--new-run", str(tmp_path / "n-run"),
        "--output-dir", str(out),
    ]
    import sys as _sys
    old = _sys.argv
    try:
        _sys.argv = sys_argv
        assert ns["main"]() == 0
    finally:
        _sys.argv = old
    data = read_json(out / "comparison.json")
    assert data["summary"]["new_det_correct"] == 1 and data["summary"]["new_judge_supplied"] is False
    assert (out / "per_task.csv").read_bytes().startswith(b"\xef\xbb\xbf")
