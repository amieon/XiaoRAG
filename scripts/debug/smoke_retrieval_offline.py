#!/usr/bin/env python3
"""离线复现一次评测（不花钱）：用假 LLM 客户端跑一遍 v12 索引，看每题是在
“检索阶段”还是“调模型阶段”停下的；同时对照 v11 索引确认新代码没有把检索弄挂。

用法:
  .venv\\Scripts\\python.exe scripts\\debug\\smoke_retrieval_offline.py
  .venv\\Scripts\\python.exe scripts\\debug\\smoke_retrieval_offline.py --index var\\mmlong-dev-30-build-v12\\unit-index
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from evaluation.io import read_json, read_jsonl
from evaluation.runner import LocalBm25TaskSession, empty_history, run_from_chat_result
from online import (
    AdaptiveChatEngine, EvidenceAnswerer, EvidenceReviewer, EvidenceTaskService,
    PlanGuardrails, build_query_plan, fingerprint_index,
)
from hybrid_retrieval.hybrid import LocalBm25Session


class _StubClient:
    """第一次被调用就抛哨兵异常：能走到这里说明检索/规划已通过。"""

    def __init__(self) -> None:
        self.calls = 0

    def complete(self, *args, **kwargs):
        self.calls += 1
        raise RuntimeError("STUB_LLM_REACHED")


class _DirectPlanner:
    def __init__(self, task: dict, guardrails: PlanGuardrails) -> None:
        self.task = task
        self.guardrails = guardrails

    def plan(self, question: str, history, *, budget):
        top_k = min(self.guardrails.max_top_k, self.guardrails.max_candidate_k)
        plan = build_query_plan(
            question, task_type="semantic",
            document_ids=[row["document_id"] for row in self.task["documents"]],
            limits={
                "top_k": top_k, "candidate_k": min(max(top_k, 50), self.guardrails.max_candidate_k),
                "max_refill_rounds": self.guardrails.max_refill_rounds,
                "context_budget_chars": self.guardrails.max_context_budget_chars,
            },
        )
        return self.guardrails.constrain(plan)


class _Session(LocalBm25TaskSession):
    pass


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", default="var/mmlong-dev-30-build-v12/unit-index")
    parser.add_argument("--tasks", default="outputs/eval/mmlong-dev-30/tasks.jsonl")
    parser.add_argument("--task", default="", help="只跑某个 task_id 末尾数字，如 000009")
    parser.add_argument("--print-evidence", action="store_true")
    args = parser.parse_args()

    index_dir = ROOT / args.index
    tasks = read_jsonl(ROOT / args.tasks)
    if args.task:
        tasks = [t for t in tasks if t["task_id"].endswith(args.task)]
    if not (index_dir / "manifest.json").is_file():
        print("索引不存在:", index_dir)
        return 2
    manifest = read_json(index_dir / "manifest.json")
    print("index:", args.index, "| tokenizer:", manifest.get("tokenizer"),
          "| units:", manifest.get("unit_count"), "| searchable_assets:", manifest.get("searchable_asset_count"))

    session = _Session(index_dir)
    index_id = fingerprint_index(index_dir)
    print("index_id:", index_id, "| units.jsonl 加载:", len(session.units_by_id))
    service = EvidenceTaskService(
        session, index_id=index_id, accepted_quality_statuses=("unknown",),
        evidence_source="knowledge_units",
    )

    reached_llm = 0
    retrieval_failed = 0
    for task in tasks:
        guard = PlanGuardrails(
            max_groups=8, max_top_k=20, max_candidate_k=50,
            max_context_budget_chars=20000, max_refill_rounds=2,
            allowed_document_ids=tuple(row["document_id"] for row in task["documents"]),
        )
        client = _StubClient()
        engine = AdaptiveChatEngine(
            service=service, principals={"group:engineering"},
            planner=_DirectPlanner(task, guard),
            reviewer=EvidenceReviewer(client, max_tokens=16384, response_format=True, guardrails=guard),
            answerer=EvidenceAnswerer(client, max_tokens=8192, response_format=True),
            guardrails=guard, max_replan_rounds=1, max_search_calls=24,
            evidence_view_chars=20000, max_model_calls=12, max_model_tokens=200000,
        )
        try:
            result = engine.run_turn(task["question"], empty_history())
            run = run_from_chat_result(task, result, [])
            err = run.get("error")
            if err and "STUB_LLM_REACHED" in str(err):
                reached_llm += 1
                print(f"{task['task_id'].split(':')[-1]} 检索OK 命中证据 -> 到达模型调用")
                if args.print_evidence:
                    for ctx in result.get("task_contexts", []):
                        print("   evidence:", len(ctx.get("evidence", [])), "gaps:",
                              json.dumps(ctx.get("gaps", []), ensure_ascii=False)[:300])
            else:
                retrieval_failed += 1
                print(f"{task['task_id'].split(':')[-1]} 检索/流程异常: {err}")
        except Exception as exc:  # noqa: BLE001
            retrieval_failed += 1
            print(f"{task['task_id'].split(':')[-1]} 未捕获异常: {type(exc).__name__}: {exc}")
            traceback.print_exc(limit=3)
    print(f"\n总计 {len(tasks)} 题：检索OK并到达模型 {reached_llm} 题，检索/流程失败 {retrieval_failed} 题")
    return 0 if retrieval_failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
