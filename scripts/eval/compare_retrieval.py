#!/usr/bin/env python3
"""零 API 检索实验：比较 RRF、Cross-Encoder 与最终脚注降权的页级召回。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from evaluation.evidence import score_page_evidence
from evaluation.io import prepare_empty_output_directory, read_jsonl, write_json, write_jsonl
from evaluation.runner import _record_observations
from hybrid_retrieval.hybrid import LocalDenseHybridSession
from hybrid_retrieval.noise import demote_boilerplate_hits, learn_boilerplate_lines
from hybrid_retrieval.reranking import CrossEncoderReranker, rerank_rrf_hits


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reranker-model", default="models/bge-reranker-v2-m3")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--candidate-k", type=int, default=50)
    parser.add_argument("--rerank-k", type=int, default=50)
    parser.add_argument("--top-k", type=int, nargs="+", default=[10, 20])
    parser.add_argument("--task-id", action="append", help="可重复；允许 000225 或完整 task_id")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--without-reranker", action="store_true")
    parser.add_argument("--without-boilerplate-demotion", action="store_true")
    return parser


def _allowed(session, task):
    documents = {row["document_id"] for row in task["documents"]}
    result = set()
    for unit_id, unit in session.units_by_id.items():
        if unit.get("document_id") not in documents:
            continue
        if unit.get("quality_status", "unknown") != "unknown":
            continue
        security = unit.get("security") or {}
        if "group:engineering" in (security.get("allowed_principals") or []):
            result.add(unit_id)
    return result


def _score(task, hits, top_k):
    observations = []
    _record_observations(observations, hits)
    return score_page_evidence(task, {"retrieved": observations}, top_k=top_k)


def _metrics(rows, variant, top_k):
    scores = [row["variants"][variant][str(top_k)] for row in rows]
    scored = [row for row in scores if row["status"] == "scored"]
    gold = sum(row["gold_pages"] for row in scored)
    matched = sum(row["matched_pages"] for row in scored)
    complete = [bool(row["complete_page_recall"]) for row in scored]
    return {
        "top_k": top_k, "tasks": len(scored), "gold_pages": gold,
        "matched_pages": matched, "page_recall": matched / gold if gold else None,
        "complete_page_recalled": sum(complete),
        "complete_page_recall": sum(complete) / len(complete) if complete else None,
    }


def main() -> int:
    args = build_parser().parse_args()
    if args.candidate_k < 1 or args.rerank_k < 1 or args.rerank_k > args.candidate_k:
        raise ValueError("require_1_<=_rerank_k_<=_candidate_k")
    if not args.top_k or any(k < 1 or k > args.rerank_k for k in args.top_k):
        raise ValueError("top_k_must_be_between_1_and_rerank_k")
    tasks = read_jsonl(args.tasks)
    if args.task_id:
        wanted = set(args.task_id)
        tasks = [task for task in tasks if any(
            task["task_id"] == item or task["task_id"].endswith(":" + item) for item in wanted
        )]
    if args.limit is not None:
        tasks = tasks[:args.limit]
    if not tasks:
        raise ValueError("offline_retrieval_no_tasks_selected")
    output = Path(args.output_dir)
    prepare_empty_output_directory(output)
    session = LocalDenseHybridSession(args.index, device=args.device, batch_size=16)
    reranker = None if args.without_reranker else CrossEncoderReranker(
        args.reranker_model, device=args.device, batch_size=args.batch_size,
        max_length=args.max_length, allow_download=False,
    )
    repeated = learn_boilerplate_lines(session.units_by_id.values())
    variants = ["rrf"]
    if not args.without_boilerplate_demotion:
        variants.append("rrf_boilerplate_demotion")
    if reranker is not None:
        variants.append("cross_encoder")
        if not args.without_boilerplate_demotion:
            variants.append("cross_encoder_boilerplate_demotion")
    rows = []
    for index, task in enumerate(tasks, 1):
        rrf = session.search(
            task["question"], top_k=args.rerank_k, candidate_k=args.candidate_k,
            allowed_unit_ids=_allowed(session, task),
        )
        ordered = {"rrf": rrf}
        if not args.without_boilerplate_demotion:
            ordered["rrf_boilerplate_demotion"] = demote_boilerplate_hits(
                task["question"], rrf, repeated=repeated,
            )
        if reranker is not None:
            ce = rerank_rrf_hits(
                task["question"], rrf, reranker=reranker, top_k=args.rerank_k,
            )
            ordered["cross_encoder"] = ce
            if not args.without_boilerplate_demotion:
                ordered["cross_encoder_boilerplate_demotion"] = demote_boilerplate_hits(
                    task["question"], ce, repeated=repeated,
                )
        row = {
            "task_id": task["task_id"], "question": task["question"],
            "variants": {
                name: {str(k): _score(task, hits, k) for k in args.top_k}
                for name, hits in ordered.items()
            },
            "hits": {
                name: [{
                    "unit_id": hit["unit_id"], "page_numbers": hit.get("page_numbers") or [],
                    "rank": hit.get("rank"), "rrf_rank": hit.get("rrf_rank"),
                    "rerank_rank": hit.get("rerank_rank"), "final_rank": hit.get("final_rank"),
                    "rerank_score": hit.get("rerank_score"),
                    "boilerplate_demoted": hit.get("boilerplate_demoted", False),
                    "boilerplate_lines": hit.get("boilerplate_lines", []),
                } for hit in hits[:max(args.top_k)]]
                for name, hits in ordered.items()
            },
        }
        rows.append(row)
        write_jsonl(output / "task-scores.jsonl", rows)
        if index % 10 == 0 or index == len(tasks):
            print(f"offline retrieval {index}/{len(tasks)}", flush=True)
    summary = {
        "schema_version": "offline-retrieval-comparison.v1",
        "index": str(args.index), "embedding_model": session.model_id,
        "reranker_model": reranker.model_id if reranker is not None else None,
        "task_count": len(rows), "candidate_k": args.candidate_k, "rerank_k": args.rerank_k,
        "boilerplate_document_count": len(repeated),
        "boilerplate_line_count": sum(len(lines) for lines in repeated.values()),
        "metrics": {
            name: [_metrics(rows, name, k) for k in args.top_k] for name in variants
        },
        "online_model_calls": 0,
    }
    write_json(output / "summary.json", summary)
    print(json.dumps(summary["metrics"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
