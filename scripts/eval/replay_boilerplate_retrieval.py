#!/usr/bin/env python3
"""离线纯检索回放：对比 boilerplate_demotion 开关对 116 题检索 Recall 的影响（0 模型 API）。

做法：
- 从已有 run 目录的 turns/*.json 读取每题实际执行过的 query_plan（检索式与 limits 完全来自历史运行）；
- 调用生产 EvidenceTaskService.build_task_context 重放纯检索（不经过 planner/reviewer/answerer，0 模型调用）；
- off 臂与 on 臂共享同一份 RRF 候选缓存：session.search(top_k=10, candidate_k=50) 与 top_k=50 的前 10 条
  完全等价，因此只编码一次查询向量、取回 50 候选，再由生产 service._search 分别截断或做末端降权；
- 同时报告 first_search（首次检索 Top-10）与 all_searches（本题全部检索 Top-10 并集）两套页级指标。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from evaluation.evidence import score_page_evidence  # noqa: E402
from evaluation.io import prepare_empty_output_directory, read_jsonl, write_json, write_jsonl  # noqa: E402
from evaluation.runner import LocalHybridTaskSession, _record_observations  # noqa: E402
from hybrid_retrieval.noise import matched_boilerplate_lines  # noqa: E402
from online.service import EvidenceTaskService  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True, help="历史 run 目录（提供 frozen 配置与 turns）")
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--limit", type=int)
    return parser


def _load_turns(run_dir: Path) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for path in sorted((run_dir / "turns").glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload.get("result"), dict):
            result[payload["task_id"]] = payload["result"]
    return result


def _metrics(rows: list[dict[str, Any]], arm: str, stage: str) -> dict[str, Any]:
    scores = [row[arm][stage] for row in rows if row[arm][stage]["status"] == "scored"]
    gold = sum(s["gold_pages"] for s in scores)
    matched = sum(s["matched_pages"] for s in scores)
    macro = sum(s["matched_pages"] / s["gold_pages"] for s in scores) / len(scores) if scores else None
    complete = sum(1 for s in scores if s["complete_page_recall"]) / len(scores) if scores else None
    return {
        "scored_tasks": len(scores),
        "micro_page_recall": matched / gold if gold else None,
        "macro_page_recall": macro,
        "complete_page_recall": complete,
        "complete_page_recalled_tasks": round(complete * len(scores)) if complete is not None else 0,
    }


def main() -> int:
    args = build_parser().parse_args()
    output = Path(args.output_dir)
    prepare_empty_output_directory(output)
    manifest = json.loads((args.run_dir / "run-manifest.json").read_text(encoding="utf-8"))
    frozen = manifest["frozen"]
    tasks = read_jsonl(args.tasks)
    if args.limit is not None:
        tasks = tasks[:args.limit]
    turns = _load_turns(args.run_dir)

    session = LocalHybridTaskSession(
        args.index,
        rrf_k=frozen["retrieval_rrf_k"],
        dense_weight=frozen["retrieval_dense_weight"],
        bm25_weight=frozen["retrieval_bm25_weight"],
        device=args.device,
        batch_size=frozen.get("embedding_batch_size", 16),
    )
    principals = list(frozen["principals"])
    top_k = 10

    # 跨两臂共享的 RRF 候选缓存：键含 (query, candidate_k, allowed)，值为完整 50 候选。
    raw_cache: dict[tuple[str, int, frozenset[str]], list[dict[str, Any]]] = {}
    original_session_search = session.search

    def cached_search(query, *, top_k=10, candidate_k=50, rrf_k=60, dense_weight=1.0, bm25_weight=1.0, allowed_unit_ids=None):
        key = (query, max(candidate_k, top_k), frozenset(allowed_unit_ids or ()))
        if key not in raw_cache:
            raw_cache[key] = original_session_search(
                query, top_k=max(candidate_k, top_k), candidate_k=max(candidate_k, top_k),
                rrf_k=rrf_k, dense_weight=dense_weight, bm25_weight=bm25_weight,
                allowed_unit_ids=allowed_unit_ids,
            )
        return [dict(hit) for hit in raw_cache[key][:top_k]]

    session.search = cached_search  # type: ignore[method-assign]
    arms: dict[bool, dict[str, Any]] = {}
    for flag in (False, True):
        service = EvidenceTaskService(
            session, index_id=frozen["index_id"], reranker=None,
            rerank_k=int(frozen.get("rerank_k", 50)), boilerplate_demotion=flag,
            accepted_quality_statuses=frozen["accepted_quality_statuses"],
            evidence_source="knowledge_units",
            routing={"neighbor_expansion": frozen.get("neighbor_expansion", "off")},
        )
        arms[flag] = {"service": service, "boilerplate_lines": service.boilerplate_lines.get("knowledge_units", {})}

    shared_repeated = arms[True]["service"].boilerplate_lines["knowledge_units"]
    for flag in (False, True):
        arms[flag]["boilerplate_lines"] = shared_repeated

    rows = []
    boilerplate_top10_counts = {False: 0, True: 0}
    first_hits_total = {False: 0, True: 0}

    for index, task in enumerate(tasks, 1):
        res = turns.get(task["task_id"]) or {}
        contexts = res.get("task_contexts") or []
        row: dict[str, Any] = {"task_id": task["task_id"], "context_count": len(contexts)}
        for flag in (False, True):
            key = str(flag).lower()
            service = arms[flag]["service"]
            repeated = arms[flag]["boilerplate_lines"]
            search_log: list[list[dict[str, Any]]] = []
            original_internal = service._search

            def recording_search(query, *, limits, allowed, candidate_k, source, _orig=original_internal):
                hits = _orig(query, limits=limits, allowed=allowed, candidate_k=candidate_k, source=source)
                search_log.append(hits)
                return hits

            service._search = recording_search  # type: ignore[method-assign]
            for ctx in contexts:
                plan = ctx.get("query_plan")
                if not plan:
                    continue
                service.build_task_context(plan, principals=principals, question=task["question"])
            service._search = original_internal  # type: ignore[method-assign]

            first_obs: list[dict[str, Any]] = []
            all_obs: list[dict[str, Any]] = []
            for hits in search_log:
                _record_observations(all_obs, hits)
            if search_log:
                _record_observations(first_obs, search_log[0])
                for hit in search_log[0][:top_k]:
                    matched, _cov = matched_boilerplate_lines(hit, repeated)
                    is_bp = bool(matched) or hit.get("boilerplate_demoted", False)
                    boilerplate_top10_counts[flag] += int(is_bp)
                    first_hits_total[flag] += 1

            row[key] = {
                "first_search": score_page_evidence(task, {"retrieved": first_obs}, top_k=top_k),
                "all_searches": score_page_evidence(task, {"retrieved": all_obs}, top_k=top_k),
                "first_search_unit_ids": [h["unit_id"] for h in (search_log[0] if search_log else [])],
            }
        rows.append(row)
        if index % 10 == 0 or index == len(tasks):
            print(f"offline retrieval replay {index}/{len(tasks)}", flush=True)

    summary = {
        "schema_version": "boilerplate-retrieval-replay.v1",
        "source_run_dir": str(args.run_dir),
        "index": str(args.index),
        "task_count": len(rows),
        "top_k": top_k,
        "unique_rrf_queries_encoded": len(raw_cache),
        "first_search_boilerplate_share": {
            "off": boilerplate_top10_counts[False] / first_hits_total[False] if first_hits_total[False] else 0.0,
            "on": boilerplate_top10_counts[True] / first_hits_total[True] if first_hits_total[True] else 0.0,
        },
        "metrics": {
            "first_search": {arm: _metrics(rows, arm, "first_search") for arm in ("false", "true")},
            "all_searches": {arm: _metrics(rows, arm, "all_searches") for arm in ("false", "true")},
        },
        "online_model_calls": 0,
    }
    write_json(output / "summary.json", summary)
    write_jsonl(output / "task-comparison.jsonl", rows)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
