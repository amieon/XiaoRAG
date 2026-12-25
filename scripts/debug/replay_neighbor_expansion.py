#!/usr/bin/env python3
"""纯本地回放邻页扩展：不加载 LLM 客户端，不发起任何 API 请求。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from evaluation.io import read_jsonl
from evaluation.runner import LocalHybridTaskSession
from online import EvidenceTaskService, build_query_plan


def context_pages(context):
    return {
        page for row in context.get("evidence") or [] for page in row.get("page_numbers") or []
        if isinstance(page, int)
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--index", type=Path, default=Path("var/mmlong-exp-116-bgem3/unit-index"))
    args = parser.parse_args()
    tasks = read_jsonl(args.tasks)
    session = LocalHybridTaskSession(args.index, device="cpu")

    def make_service(mode):
        return EvidenceTaskService(
            session, index_id="offline-neighbor-replay",
            accepted_quality_statuses=("unknown",),
            routing={"neighbor_expansion": mode, "parent_expansion": "off"},
        )

    off, auto = make_service("off"), make_service("auto")
    rows = []
    for task in tasks:
        document_ids = [row["document_id"] for row in task["documents"]]
        plan = build_query_plan(
            task["question"], task_type="semantic", document_ids=document_ids,
            limits={"top_k": 10, "candidate_k": 50, "max_refill_rounds": 2, "context_budget_chars": 20000},
        )
        base = off.build_task_context(plan, principals={"group:engineering"}, question=task["question"])
        expanded = auto.build_task_context(plan, principals={"group:engineering"}, question=task["question"])
        gold = {
            page for group in task["evidence"]["groups"] for alt in group.get("alternatives") or []
            for page in alt.get("pages") or []
        }
        base_pages, new_pages = context_pages(base), context_pages(expanded)
        trace = expanded["neighbor_expansion"]
        row = {
            "task_id": task["task_id"], "added_count": trace.get("added_count", 0),
            "added_evidence_ids": trace.get("added_evidence_ids", []),
            "base_gold_pages_in_context": sorted(base_pages & gold),
            "new_gold_pages_in_context": sorted(new_pages & gold),
            "gained_gold_pages": sorted((new_pages - base_pages) & gold),
            "lost_gold_pages": sorted((base_pages - new_pages) & gold),
            "base_context_chars": base["context_budget"]["used_chars"],
            "new_context_chars": expanded["context_budget"]["used_chars"],
        }
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    summary = {
        "tasks": len(rows), "tasks_with_added": sum(row["added_count"] > 0 for row in rows),
        "total_added": sum(row["added_count"] for row in rows),
        "tasks_gained_gold": sum(bool(row["gained_gold_pages"]) for row in rows),
        "tasks_lost_gold": sum(bool(row["lost_gold_pages"]) for row in rows),
        "total_gained_gold_pages": sum(len(row["gained_gold_pages"]) for row in rows),
        "total_lost_gold_pages": sum(len(row["lost_gold_pages"]) for row in rows),
    }
    print("SUMMARY=" + json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
