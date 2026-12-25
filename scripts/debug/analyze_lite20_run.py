#!/usr/bin/env python3
"""分析已完成的 lite20 combined 运行；只读本地文件。"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from evaluation.io import prepare_empty_output_directory, read_json, read_jsonl, write_json


def turn_at(run_dir: Path, index: int, task_id: str):
    digest = hashlib.sha256(task_id.encode()).hexdigest()[:12]
    data = read_json(run_dir / "turns" / f"{index:06d}-{digest}.json")
    return data.get("result") or {}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    root = Path("outputs/eval")
    subset = root / "mmlong-lite20-frozen-v1"
    new_run_dir = root / "mmlong-lite20-combined-run-v1"
    tasks = read_jsonl(subset / "tasks.jsonl")
    selection = {row["task_id"]: row["stratum"] for row in read_json(subset / "selection.json")["tasks"]}
    new_runs = {row["task_id"]: row for row in read_jsonl(new_run_dir / "runs.jsonl")}
    scores = {row["task_id"]: row for row in read_jsonl(root / "mmlong-lite20-combined-score-v1/scores.jsonl")}
    base_runs = {row["task_id"]: row for row in read_jsonl(root / "mmlong-exp-116-v2-run/runs.jsonl")}
    base_tasks = read_jsonl(root / "mmlong-exp-116/tasks.jsonl")
    base_scores = {row["task_id"]: row for row in read_jsonl(root / "mmlong-exp-116-v2-score/scores.jsonl")}
    base_judges = {row["task_id"]: row for row in read_jsonl(root / "mmlong-exp-116-v2-judge/judge.jsonl")}
    base_index = {row["task_id"]: index for index, row in enumerate(base_tasks)}

    rows = []
    for task in tasks:
        tid = task["task_id"]
        run = new_runs[tid]
        turn = turn_at(new_run_dir, tasks.index(task), tid)
        base_turn = turn_at(root / "mmlong-exp-116-v2-run", base_index[tid], tid)
        context_rows = [
            row for context in turn.get("task_contexts") or [] for row in context.get("evidence") or []
        ]
        neighbor_ids = {
            row["evidence_id"] for row in context_rows
            if row.get("derivation") == "page_neighbor_expansion"
        }
        cited = set(turn.get("evidence_ids") or [])
        neighbor_added_unique = sorted(neighbor_ids)
        cascade = turn.get("vision_cascade") or {}
        synthesis = turn.get("evidence_synthesis") or {}
        rows.append({
            "task_id": tid, "short_id": tid[-6:], "stratum": selection[tid],
            "question": task["question"], "gold": task["answer_spec"].get("value"),
            "gold_unit": task["answer_spec"].get("unit"), "gold_type": task["answer_spec"]["type"],
            "baseline_prediction": base_runs[tid].get("prediction"),
            "baseline_det_correct": base_scores[tid]["answer"]["correct"] is True,
            "baseline_semantic_correct": (
                base_judges[tid]["correct"]
                if isinstance(base_judges.get(tid, {}).get("correct"), bool)
                else base_scores[tid]["answer"]["correct"] is True
            ),
            "new_prediction": run.get("prediction"), "new_status": run.get("status"),
            "new_error": run.get("error") or turn.get("error"),
            "new_det_correct": scores[tid]["answer"]["correct"] is True,
            "score_method": scores[tid]["answer"]["method"],
            "score_status": scores[tid]["answer"]["status"],
            "human_review_required": scores[tid]["answer"].get("needs_human_review"),
            "page_recall": scores[tid]["page"].get("page_recall"),
            "complete_page_recall": scores[tid]["page"].get("complete_page_recall"),
            "stop_reason": turn.get("stop_reason"), "answer_status": turn.get("status"),
            "model_usage": turn.get("model_usage"),
            "baseline_usage": base_turn.get("model_usage"),
            "neighbor_added_unique_count": len(neighbor_added_unique),
            "neighbor_cited_ids": sorted(cited & neighbor_ids),
            "cited_evidence_ids": sorted(cited),
            "cascade_decision": cascade.get("decision"),
            "cascade_reason": cascade.get("reason"),
            "cascade_answer_source": cascade.get("answer_source"),
            "cascade_fast_path": cascade.get("fast_path"),
            "cascade_final_source": cascade.get("final_answer_source"),
            "synthesis_status": synthesis.get("status"),
            "synthesis_reason": synthesis.get("reason"),
            "synthesis_operation": synthesis.get("operation"),
            "synthesis_calculation": synthesis.get("calculation"),
            "synthesis_rows": synthesis.get("reconciled_row_count"),
            "synthesis_conflicts": len(synthesis.get("conflicts") or []),
            "review_statuses": [review.get("status") for review in turn.get("reviews") or []],
            "answer_promoted_from_partial": turn.get("answer_promoted_from_partial", False),
        })

    prepare_empty_output_directory(args.output_dir)
    write_json(args.output_dir / "analysis.json", {"tasks": rows})
    for row in rows:
        print(json.dumps(row, ensure_ascii=False))


if __name__ == "__main__":
    main()
