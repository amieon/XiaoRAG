#!/usr/bin/env python3
"""离线比较新 combined 运行与同题 v2 基线；不调用模型。"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from evaluation.io import read_json, read_jsonl, write_json


def turn_result(run_dir: Path, index: int, task_id: str):
    digest = hashlib.sha256(task_id.encode()).hexdigest()[:12]
    path = run_dir / "turns" / f"{index:06d}-{digest}.json"
    if not path.is_file():
        return None
    payload = read_json(path)
    return payload.get("result") if isinstance(payload.get("result"), dict) else None


def usage_for(run_dir: Path, task_index: int, task_id: str):
    result = turn_result(run_dir, task_index, task_id) or {}
    usage = result.get("model_usage") or {}
    return (
        int(usage.get("used_tokens") or 0), int(usage.get("used_calls") or 0), result,
    )


def judge_correct(deterministic: bool, judge_row):
    if judge_row is not None and isinstance(judge_row.get("correct"), bool):
        return judge_row["correct"]
    return deterministic


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subset-dir", type=Path, default=Path("outputs/eval/mmlong-lite20-frozen-v1"))
    parser.add_argument("--new-run", type=Path, required=True)
    parser.add_argument("--new-score", type=Path, required=True)
    parser.add_argument("--new-judge", type=Path)
    parser.add_argument("--baseline-run", type=Path, default=Path("outputs/eval/mmlong-exp-116-v2-run"))
    parser.add_argument("--baseline-score", type=Path, default=Path("outputs/eval/mmlong-exp-116-v2-score"))
    parser.add_argument("--baseline-judge", type=Path, default=Path("outputs/eval/mmlong-exp-116-v2-judge"))
    parser.add_argument("--baseline-tasks", type=Path, default=Path("outputs/eval/mmlong-exp-116/tasks.jsonl"))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    tasks = read_jsonl(args.subset_dir / "tasks.jsonl")
    selection = read_json(args.subset_dir / "selection.json")
    strata = {row["task_id"]: row["stratum"] for row in selection["tasks"]}
    base_tasks = read_jsonl(args.baseline_tasks)
    base_index = {row["task_id"]: index for index, row in enumerate(base_tasks)}
    new_scores = {row["task_id"]: row for row in read_jsonl(args.new_score / "scores.jsonl")}
    base_scores = {row["task_id"]: row for row in read_jsonl(args.baseline_score / "scores.jsonl")}
    base_judges = {
        row["task_id"]: row for row in read_jsonl(args.baseline_judge / "judge.jsonl")
    } if args.baseline_judge.is_dir() else {}
    new_judges = {
        row["task_id"]: row for row in read_jsonl(args.new_judge / "judge.jsonl")
    } if args.new_judge and args.new_judge.is_dir() else {}

    rows = []
    for task in tasks:
        tid = task["task_id"]
        base_det = base_scores[tid]["answer"]["correct"] is True
        new_det = new_scores[tid]["answer"]["correct"] is True
        base_ok = judge_correct(base_det, base_judges.get(tid))
        new_ok = judge_correct(new_det, new_judges.get(tid))
        base_tokens, base_calls, _ = usage_for(args.baseline_run, base_index[tid], tid)
        new_tokens, new_calls, new_turn = usage_for(args.new_run, tasks.index(task), tid)
        new_context = new_turn.get("task_contexts") or []
        neighbor_added = sum(
            int((context.get("neighbor_expansion") or {}).get("added_count") or 0)
            for context in new_context
        )
        cascade = new_turn.get("vision_cascade") or {}
        synthesis = new_turn.get("evidence_synthesis") or {}
        rows.append({
            "task_id": tid, "stratum": strata[tid], "question": task["question"],
            "baseline_det_correct": base_det, "new_det_correct": new_det,
            "baseline_semantic_correct": base_ok, "new_semantic_correct": new_ok,
            "baseline_prediction": (base_judges.get(tid) or {}).get("prediction"),
            "new_prediction": new_scores[tid].get("answer"),
            "new_run_status": new_scores[tid].get("run_status"),
            "baseline_tokens": base_tokens, "new_tokens": new_tokens,
            "baseline_calls": base_calls, "new_calls": new_calls,
            "neighbor_added_count": neighbor_added,
            "cascade_decision": cascade.get("decision"),
            "cascade_answer_source": cascade.get("answer_source"),
            "synthesis_status": synthesis.get("status"),
            "synthesis_applied": synthesis.get("status") == "applied",
        })

    def rates(items, key):
        return round(sum(bool(row[key]) for row in items) / len(items), 4) if items else None

    has_new_judge = bool(args.new_judge and args.new_judge.is_dir())

    def summarize(items):
        return {
            "tasks": len(items),
            "baseline_det_correct": sum(row["baseline_det_correct"] for row in items),
            "new_det_correct": sum(row["new_det_correct"] for row in items),
            "baseline_semantic_correct": sum(row["baseline_semantic_correct"] for row in items),
            "new_semantic_correct": sum(row["new_semantic_correct"] for row in items) if has_new_judge else None,
            "det_wins": sum(row["new_det_correct"] and not row["baseline_det_correct"] for row in items),
            "det_regressions": sum(row["baseline_det_correct"] and not row["new_det_correct"] for row in items),
            "semantic_wins": (
                sum(row["new_semantic_correct"] and not row["baseline_semantic_correct"] for row in items)
                if has_new_judge else None
            ),
            "semantic_regressions": (
                sum(row["baseline_semantic_correct"] and not row["new_semantic_correct"] for row in items)
                if has_new_judge else None
            ),
            "baseline_tokens": sum(row["baseline_tokens"] for row in items),
            "new_tokens": sum(row["new_tokens"] for row in items),
            "baseline_calls": sum(row["baseline_calls"] for row in items),
            "new_calls": sum(row["new_calls"] for row in items),
            "neighbor_added": sum(row["neighbor_added_count"] for row in items),
            "b_answered": sum(row["cascade_decision"] == "answered" for row in items),
            "synthesis_applied": sum(row["synthesis_applied"] for row in items),
        }

    by_stratum = {}
    for name in sorted(set(strata.values())):
        by_stratum[name] = summarize([row for row in rows if row["stratum"] == name])
    summary = {
        "overall": summarize(rows),
        "by_stratum": by_stratum,
        "semantic_comparison_note": (
            "new_semantic_correct 使用 new_judge（若提供）；未提供时等于新确定性评分，不能直接当成完整语义准确率。"
        ),
        "new_judge_supplied": has_new_judge,
        "error_tasks": [row["task_id"] for row in rows if row["new_run_status"] == "error"],
        "flips": [
            {
                "task_id": row["task_id"], "stratum": row["stratum"],
                "baseline_semantic_correct": row["baseline_semantic_correct"],
                "new_semantic_correct": row["new_semantic_correct"] if has_new_judge else None,
                "new_det_correct": row["new_det_correct"],
                "neighbor_added": row["neighbor_added_count"],
                "cascade_decision": row["cascade_decision"],
                "synthesis_status": row["synthesis_status"],
            }
            for row in rows
            if (
                has_new_judge and row["baseline_semantic_correct"] != row["new_semantic_correct"]
            ) or row["baseline_det_correct"] != row["new_det_correct"]
        ],
    }
    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=False)
        write_json(args.output_dir / "comparison.json", {"summary": summary, "rows": rows})
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
