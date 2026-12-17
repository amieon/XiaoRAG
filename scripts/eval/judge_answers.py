#!/usr/bin/env python3
"""用 LLM 裁判补充评分自由文本答案；需要模型密钥，确定性评分保持不变。

默认只对 text/claims 中确定性精确匹配未判对的运行调用裁判模型；
integer/number/list/unanswerable 继续使用 score_run.py 的规则。
输出 judge.jsonl、judge.csv、summary.json；支持 --resume 复用缓存。
"""
from __future__ import annotations

import argparse
import csv
import json
import os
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
from evaluation.judge import build_judge_cache, judge_evaluation
from online import OpenAICompatibleChatClient


JUDGE_CSV_FIELDS = [
    "task_id", "answer_type", "run_status", "status", "verdict",
    "extracted_answer", "prediction", "gold_answer", "reason", "error",
]


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=JUDGE_CSV_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in JUDGE_CSV_FIELDS})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=Path, required=True, help="标准化 tasks.jsonl")
    parser.add_argument("--runs", type=Path, required=True, help="eval-run.v1 JSONL")
    parser.add_argument("--output-dir", type=Path, required=True, help="新的空输出目录")
    parser.add_argument("--resume", action="store_true", help="复用输出目录中同 cache_key 的裁判结果")
    parser.add_argument("--task-manifest", type=Path, help="可选 manifest.json，用于校验冻结任务哈希")
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--base-url", default=os.environ.get("XIAORAG_LLM_BASE_URL"))
    parser.add_argument("--model", default=os.environ.get("XIAORAG_LLM_MODEL"))
    parser.add_argument("--api-key-env", default="XIAORAG_LLM_API_KEY")
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--without-response-format", action="store_true")
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument("--judge-max-tokens", type=int, default=4096)
    args = parser.parse_args()

    if not args.base_url:
        parser.error("--base_url_or_XIAORAG_LLM_BASE_URL_required")
    if not args.model:
        parser.error("--model_or_XIAORAG_LLM_MODEL_required")
    if not os.environ.get(args.api_key_env):
        parser.error(f"required_api_key_environment_variable_missing:{args.api_key_env}")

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

        if args.resume:
            if args.output_dir.exists() and not args.output_dir.is_dir():
                raise ValueError("eval_output_path_requires_directory")
            args.output_dir.mkdir(parents=True, exist_ok=True)
            judge_path = args.output_dir / "judge.jsonl"
            existing_rows = read_jsonl(judge_path) if judge_path.exists() else []
        else:
            prepare_empty_output_directory(args.output_dir)
            existing_rows = []

        cache = build_judge_cache(existing_rows)
        client = OpenAICompatibleChatClient(
            base_url=args.base_url,
            model=args.model,
            api_key_env=args.api_key_env,
            timeout=args.timeout,
            require_api_key=True,
            disable_thinking=args.disable_thinking,
        )
        rows, summary = judge_evaluation(
            tasks, runs,
            client=client,
            judge_model=args.model,
            base_url=args.base_url,
            response_format=not args.without_response_format,
            disable_thinking=args.disable_thinking,
            max_tokens=args.judge_max_tokens,
            allow_partial=args.allow_partial,
            cache=cache,
        )
        write_jsonl(args.output_dir / "judge.jsonl", rows)
        _write_csv(args.output_dir / "judge.csv", rows)
        write_json(args.output_dir / "summary.json", {
            "schema_version": "eval-answer-judge-summary.v1",
            "task_set_sha256": tasks_hash,
            "run_set_sha256": sha256_file(args.runs),
            "partial": bool(args.allow_partial and len(runs) < len(tasks)),
            **summary,
        })
        print(json.dumps({
            key: summary[key] for key in (
                "task_count", "text_like_tasks", "deterministic_exact_correct",
                "judge_correct", "judge_incorrect", "judge_uncertain",
                "judge_errors", "semantic_decided", "semantic_accuracy_on_decided",
                "semantic_accuracy_on_text_tasks", "api_calls_this_run",
                "cached_judgements", "tokens_used_this_run",
            )
        }, ensure_ascii=False))
        return 0
    except (ValueError, RuntimeError, OSError, KeyError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
