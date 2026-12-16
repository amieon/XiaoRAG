"""离线评分 eval-run.v1，输出逐题 JSONL、summary.csv 和 summary.json。

本命令不调用模型。默认要求每条任务恰好一条运行记录；只有显式 --allow-partial
才允许子集评分，并会在 summary.json 标记 partial=true。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from evaluation.io import (
    prepare_empty_output_directory,
    read_json,
    read_jsonl,
    sha256_file,
    write_json,
    write_jsonl,
)
from evaluation.report import score_evaluation, summarize_scores, write_summary_csv


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=Path, required=True, help="标准化 tasks.jsonl")
    parser.add_argument("--runs", type=Path, required=True, help="eval-run.v1 JSONL")
    parser.add_argument("--output-dir", type=Path, required=True, help="新的空输出目录")
    parser.add_argument("--task-manifest", type=Path, help="可选 manifest.json，用于校验冻结任务哈希")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    try:
        tasks_hash = sha256_file(args.tasks)
        if args.task_manifest:
            manifest = read_json(args.task_manifest)
            if manifest.get("schema_version") != "eval-task-set-manifest.v1":
                raise ValueError("unsupported_eval_task_set_manifest")
            if manifest.get("task_set_sha256") != tasks_hash:
                raise ValueError("frozen_task_set_sha256_mismatch")
        tasks = read_jsonl(args.tasks)
        runs = read_jsonl(args.runs)
        rows = score_evaluation(tasks, runs, top_k=args.top_k, allow_partial=args.allow_partial)
        summary = summarize_scores(rows)
        output = prepare_empty_output_directory(args.output_dir)
        write_jsonl(output / "scores.jsonl", rows)
        write_summary_csv(output / "summary.csv", summary["buckets"], top_k=args.top_k)
        write_json(output / "summary.json", {
            "schema_version": "eval-summary.v1",
            "scorer_version": "deterministic-eval-v1",
            "top_k": args.top_k,
            "partial": bool(args.allow_partial and len(runs) < len(tasks)),
            "task_count": len(tasks),
            "run_count": len(runs),
            "task_set_sha256": tasks_hash,
            "run_set_sha256": sha256_file(args.runs),
            **summary,
        })
        print(json.dumps(summary["overall"], ensure_ascii=False))
        return 0
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
