#!/usr/bin/env python3
"""只用真实接口跑一题，把“是不是密钥/接口/参数被拒”在几秒内暴露出来。

只调用 1 题的模型请求；不开 --resume，不写正式评测目录（写到 var/debug 下）。
用法:
  $env:XIAORAG_LLM_API_KEY = "sk-..."
  .venv\\Scripts\\python.exe scripts\\debug\\run_one_task.py --task 000009
  .venv\\Scripts\\python.exe scripts\\debug\\run_one_task.py --task 000009 --reviewer-max-tokens 8192
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from evaluation.io import read_json, read_jsonl
from evaluation.runner import (
    LocalBm25TaskSession, _engine_for_task, empty_history, run_from_chat_result,
)
from online import EvidenceTaskService, OpenAICompatibleChatClient, fingerprint_index


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="000009", help="task_id 末尾数字")
    parser.add_argument("--index", default="var/mmlong-dev-30-build-v12/unit-index")
    parser.add_argument("--tasks", default="outputs/eval/mmlong-dev-30/tasks.jsonl")
    parser.add_argument("--base-url", default="https://api.deepseek.com/v1")
    parser.add_argument("--model", default="deepseek-flash")
    parser.add_argument("--reviewer-max-tokens", type=int, default=16384)
    parser.add_argument("--answer-max-tokens", type=int, default=8192)
    parser.add_argument("--api-key-env", default="XIAORAG_LLM_API_KEY")
    args = parser.parse_args()

    api_key = os.environ.get(args.api_key_env, "")
    print(f"env {args.api_key_env}: {'SET len=' + str(len(api_key)) if api_key else 'MISSING'}")
    if not api_key:
        print("=> 密钥没设，先在本 PowerShell 里 $env:XIAORAG_LLM_API_KEY = \"sk-...\" 再跑")
        return 2

    tasks = [t for t in read_jsonl(ROOT / args.tasks) if t["task_id"].endswith(args.task)]
    if len(tasks) != 1:
        print("找不到唯一匹配的任务:", args.task)
        return 2
    task = tasks[0]
    config = {
        "base_url": args.base_url, "model": args.model, "response_format": True,
        "disable_thinking": False, "timeout": 120.0,
        "principals": ["group:engineering"], "accepted_quality_statuses": ["unknown"],
        "planner_max_tokens": 2400, "reviewer_max_tokens": args.reviewer_max_tokens,
        "answer_max_tokens": args.answer_max_tokens, "concise_answers": True,
        "direct_plan": True,
        "guardrails": {
            "max_groups": 8, "max_top_k": 20, "max_candidate_k": 50,
            "max_context_budget_chars": 20000, "max_refill_rounds": 2,
        },
        "chat": {
            "max_replan_rounds": 1, "max_search_calls": 24, "max_model_calls": 12,
            "max_model_tokens": 200000, "evidence_view_chars": 20000,
        },
    }
    index_dir = ROOT / args.index
    session = LocalBm25TaskSession(index_dir)
    index_id = fingerprint_index(index_dir)
    service = EvidenceTaskService(
        session, index_id=index_id, accepted_quality_statuses=("unknown",),
        evidence_source="knowledge_units",
    )
    client = OpenAICompatibleChatClient(
        base_url=args.base_url, model=args.model, api_key_env=args.api_key_env,
        timeout=120.0, require_api_key=True,
    )
    engine = _engine_for_task(service=service, client=client, task=task, config=config)
    try:
        result = engine.run_turn(task["question"], empty_history())
        run = run_from_chat_result(task, result, session.observations)
        print("status:", result.get("status"), "| stop_reason:", result.get("stop_reason"))
        print("error:", result.get("error"))
        print("mapped run status:", run.get("status"), "| mapped error:", run.get("error"))
        print("prediction:", str(run.get("prediction"))[:300])
    except Exception as exc:  # noqa: BLE001
        print("未捕获异常:", type(exc).__name__, str(exc)[:800])
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
