#!/usr/bin/env python3
"""免费离线对比两次全量评测（如 v3 vs v2 基线）；不调用任何模型。

合并语义口径与此前一致：judge 行有布尔 correct 时优先采用，否则回退确定性评分。
未提供新裁判时，new_merged_correct 会退化为确定性口径，summary 中明确用 new_judge_supplied 标出。
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from evaluation.io import prepare_empty_output_directory, read_json, read_jsonl, write_json


def _load_turn_map(run_dir: Path | None) -> dict[str, dict[str, Any]]:
    turns: dict[str, dict[str, Any]] = {}
    if run_dir is None or not (run_dir / "turns").is_dir():
        return turns
    for path in sorted((run_dir / "turns").glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        result = data.get("result")
        if isinstance(data.get("task_id"), str) and isinstance(result, dict):
            turns[data["task_id"]] = result
    return turns


def _load_rows(path: Path) -> dict[str, dict[str, Any]]:
    return {row["task_id"]: row for row in read_jsonl(path)} if path.is_file() else {}


def _det_correct(score_row: Mapping[str, Any] | None) -> bool:
    return ((score_row or {}).get("answer") or {}).get("correct") is True


def _merged_correct(score_row: Mapping[str, Any] | None, judge_row: Mapping[str, Any] | None) -> bool:
    if judge_row is not None and isinstance(judge_row.get("correct"), bool):
        return bool(judge_row["correct"])
    return _det_correct(score_row)


def build_full_comparison(
    *, tasks: list[dict[str, Any]],
    baseline_scores: dict[str, dict[str, Any]], new_scores: dict[str, dict[str, Any]],
    baseline_judges: dict[str, dict[str, Any]], new_judges: dict[str, dict[str, Any]],
    baseline_runs: dict[str, dict[str, Any]], new_runs: dict[str, dict[str, Any]],
    baseline_turns: dict[str, dict[str, Any]], new_turns: dict[str, dict[str, Any]],
    baseline_score_overall: dict[str, Any] | None = None,
    new_score_overall: dict[str, Any] | None = None,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    delivery_status_counts: dict[str, int] = {}
    answer_retry_strategy_counts: dict[str, int] = {}
    reviewer_retry_strategy_counts: dict[str, int] = {}

    for task in tasks:
        tid = task["task_id"]
        short = tid.split(":")[-1]
        b_sc, n_sc = baseline_scores.get(tid), new_scores.get(tid)
        b_missing, n_missing = b_sc is None, n_sc is None
        b_r, n_r = baseline_runs.get(tid) or {}, new_runs.get(tid) or {}
        b_t, n_t = baseline_turns.get(tid) or {}, new_turns.get(tid) or {}
        b_det = _det_correct(b_sc)
        n_det = _det_correct(n_sc)
        b_ok = _merged_correct(b_sc, baseline_judges.get(tid))
        n_ok = _merged_correct(n_sc, new_judges.get(tid))
        b_status = b_r.get("status") or (b_sc or {}).get("run_status")
        n_status = n_r.get("status") or (n_sc or {}).get("run_status")

        d_trace = n_t.get("answer_context_page_delivery")
        d_status = d_trace.get("status") if isinstance(d_trace, dict) else "exited_before_delivery_module"
        delivery_status_counts[d_status] = delivery_status_counts.get(d_status, 0) + 1
        if n_t.get("answer_retry_strategy"):
            k = n_t["answer_retry_strategy"]
            answer_retry_strategy_counts[k] = answer_retry_strategy_counts.get(k, 0) + 1
        if n_t.get("reviewer_retry_strategy"):
            k = n_t["reviewer_retry_strategy"]
            reviewer_retry_strategy_counts[k] = reviewer_retry_strategy_counts.get(k, 0) + 1

        b_usage = b_t.get("model_usage") or {}
        n_usage = n_t.get("model_usage") or {}
        any_retry = any(n_t.get(key) for key in ("planner_retry_count", "reviewer_retry_count", "answer_retry_count"))
        rows.append({
            "task_id": tid, "short_id": short, "question": task.get("question"),
            "baseline_score_row_missing": b_missing, "new_score_row_missing": n_missing,
            "baseline_det_correct": b_det, "new_det_correct": n_det,
            "baseline_merged_correct": b_ok, "new_merged_correct": n_ok,
            "baseline_run_status": b_status, "new_run_status": n_status,
            "baseline_answer": b_r.get("prediction") if "prediction" in b_r else b_t.get("answer"),
            "new_answer": n_r.get("prediction") if "prediction" in n_r else n_t.get("answer"),
            "baseline_tokens": int(b_usage.get("used_tokens") or 0),
            "new_tokens": int(n_usage.get("used_tokens") or 0),
            "baseline_calls": int(b_usage.get("used_calls") or 0),
            "new_calls": int(n_usage.get("used_calls") or 0),
            "delivery_status": d_status,
            "delivery_pages": (d_trace or {}).get("attached_delivery_pages") or [],
            "stop_reason": n_t.get("stop_reason"),
            "cascade_answered": n_t.get("stop_reason") == "vision_cascade_answered",
            "promoted_from_partial": bool(n_t.get("answer_promoted_from_partial")),
            "planner_retry": int(n_t.get("planner_retry_count") or 0),
            "reviewer_retry": int(n_t.get("reviewer_retry_count") or 0),
            "answer_retry": int(n_t.get("answer_retry_count") or 0),
            "any_retry": any_retry,
            "retry_recovered_correct": any_retry and n_status != "error" and n_ok,
        })

    n_tasks = len(rows)
    # 缺评分行的题不能算"基线答错"：否则部分跑完的基线会凭空多出胜场。
    comparable = [
        r for r in rows
        if not r["baseline_score_row_missing"] and not r["new_score_row_missing"]
    ]
    wins = [r for r in comparable if not r["baseline_merged_correct"] and r["new_merged_correct"]]
    regressions = [r for r in comparable if r["baseline_merged_correct"] and not r["new_merged_correct"]]
    summary = {
        "tasks": n_tasks,
        "compared_tasks": len(comparable),
        "baseline_missing_score_rows": sum(r["baseline_score_row_missing"] for r in rows),
        "new_missing_score_rows": sum(r["new_score_row_missing"] for r in rows),
        "baseline_score_rows": len(baseline_scores), "new_score_rows": len(new_scores),
        "partial_new_scores": len(new_scores) != n_tasks,
        "partial_baseline_scores": len(baseline_scores) != n_tasks,
        "baseline_judge_supplied": bool(baseline_judges), "new_judge_supplied": bool(new_judges),
        "baseline_det_correct": sum(r["baseline_det_correct"] for r in rows),
        "new_det_correct": sum(r["new_det_correct"] for r in rows),
        "det_wins": sum(r["new_det_correct"] and not r["baseline_det_correct"] for r in rows),
        "det_regressions": sum(r["baseline_det_correct"] and not r["new_det_correct"] for r in rows),
        "baseline_merged_correct": sum(r["baseline_merged_correct"] for r in rows),
        "new_merged_correct": sum(r["new_merged_correct"] for r in rows),
        "merged_wins": len(wins), "merged_regressions": len(regressions),
        "merged_net_gain": sum(r["new_merged_correct"] for r in comparable) - sum(r["baseline_merged_correct"] for r in comparable),
        "merged_wins_short_ids": [r["short_id"] for r in wins],
        "merged_regressions_short_ids": [r["short_id"] for r in regressions],
        "baseline_run_errors": sum(r["baseline_run_status"] == "error" for r in rows),
        "new_run_errors": sum(r["new_run_status"] == "error" for r in rows),
        "fixed_baseline_error_short_ids": [
            r["short_id"] for r in rows if r["baseline_run_status"] == "error" and r["new_run_status"] != "error"
        ],
        "newly_error_short_ids": [
            r["short_id"] for r in rows if r["baseline_run_status"] != "error" and r["new_run_status"] == "error"
        ],
        "baseline_tokens": sum(r["baseline_tokens"] for r in rows),
        "new_tokens": sum(r["new_tokens"] for r in rows),
        "baseline_calls": sum(r["baseline_calls"] for r in rows),
        "new_calls": sum(r["new_calls"] for r in rows),
        "baseline_score_overall": baseline_score_overall,
        "new_score_overall": new_score_overall,
        "new_pipeline_trace_stats": {
            "delivery_status_counts": delivery_status_counts,
            "cascade_answered_count": sum(r["cascade_answered"] for r in rows),
            "promoted_from_partial_count": sum(r["promoted_from_partial"] for r in rows),
            "planner_retry_task_count": sum(r["planner_retry"] > 0 for r in rows),
            "reviewer_retry_task_count": sum(r["reviewer_retry"] > 0 for r in rows),
            "answer_retry_task_count": sum(r["answer_retry"] > 0 for r in rows),
            "answer_retry_strategy_counts": answer_retry_strategy_counts,
            "reviewer_retry_strategy_counts": reviewer_retry_strategy_counts,
            "any_retry_task_count": sum(r["any_retry"] for r in rows),
            "retry_recovered_correct_count": sum(r["retry_recovered_correct"] for r in rows),
        },
        "notes": [
            "合并口径：judge 布尔 correct 优先，否则回退确定性评分；与此前 66/116 合并口径一致。",
            "若 new_judge_supplied=false，则 new_merged_correct 只是确定性分数，不能当作完整语义准确率。",
            "retry_recovered_correct_count 只统计发生过重试且最终非 error 且合并语义判对的题，作参考而非单独因果证明。",
        ],
    }
    return {"schema_version": "full-run-comparison.v1", "summary": summary, "rows": rows}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--baseline-score", type=Path, required=True)
    parser.add_argument("--baseline-judge", type=Path)
    parser.add_argument("--baseline-run", type=Path)
    parser.add_argument("--new-score", type=Path, required=True)
    parser.add_argument("--new-judge", type=Path)
    parser.add_argument("--new-run", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    def read_summary_overall(score_dir: Path):
        p = score_dir / "summary.json"
        if not p.is_file():
            return None
        data = read_json(p)
        return data.get("overall") if isinstance(data, dict) else None

    result = build_full_comparison(
        tasks=read_jsonl(args.tasks),
        baseline_scores=_load_rows(args.baseline_score / "scores.jsonl"),
        new_scores=_load_rows(args.new_score / "scores.jsonl"),
        baseline_judges=_load_rows(args.baseline_judge / "judge.jsonl") if args.baseline_judge else {},
        new_judges=_load_rows(args.new_judge / "judge.jsonl") if args.new_judge else {},
        baseline_runs=_load_rows(args.baseline_run / "runs.jsonl") if args.baseline_run else {},
        new_runs=_load_rows(args.new_run / "runs.jsonl") if args.new_run else {},
        baseline_turns=_load_turn_map(args.baseline_run), new_turns=_load_turn_map(args.new_run),
        baseline_score_overall=read_summary_overall(args.baseline_score),
        new_score_overall=read_summary_overall(args.new_score),
    )
    out = prepare_empty_output_directory(args.output_dir)
    write_json(out / "comparison.json", result)
    fieldnames = [
        "task_id", "short_id", "baseline_det_correct", "new_det_correct",
        "baseline_merged_correct", "new_merged_correct", "baseline_run_status", "new_run_status",
        "delivery_status", "stop_reason", "any_retry", "retry_recovered_correct",
        "baseline_tokens", "new_tokens", "baseline_answer", "new_answer", "question",
    ]
    with (out / "per_task.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in result["rows"]:
            writer.writerow(row)
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
