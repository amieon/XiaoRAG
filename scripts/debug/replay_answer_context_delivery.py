#!/usr/bin/env python3
"""离线回放 Answer-Context Page Delivery，并冻结“输入确实变化”的最小验证子集。

不调用模型、不重跑检索。off 臂模拟现有 open_evidence_ids 图片，on 臂调用生产
apply_answer_context_delivery。只把图片集合确实改变的题放入配对实验子集。
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from online.answer_context_delivery import apply_answer_context_delivery
from evaluation.io import canonical_json, jsonl_bytes, prepare_empty_output_directory, read_json, read_jsonl, write_json, write_jsonl
from evaluation.tasks import validate_eval_tasks
from online.context_views import evidence_prompt_view
from online.vision import build_final_open_images


def _refs_from_groups(score):
    matched = set()
    missing = set()
    for group in score["page"].get("groups") or []:
        matched.update(tuple(pair) for pair in (group.get("matched_pages") or []))
        missing.update(tuple(pair) for pair in (group.get("missing_pages") or []))
    return matched | missing


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-dir", type=Path, default=ROOT / "outputs/eval/mmlong-exp-116")
    parser.add_argument("--baseline-run-dir", type=Path, default=ROOT / "outputs/eval/mmlong-exp-116-v2-run")
    parser.add_argument("--baseline-score-dir", type=Path, default=ROOT / "outputs/eval/mmlong-exp-116-v2-score")
    parser.add_argument("--baseline-judge-dir", type=Path, default=ROOT / "outputs/eval/mmlong-exp-116-v2-judge")
    parser.add_argument("--asset-root", type=Path, default=ROOT / "var/mmlong-exp-116-v2/unit-index")
    parser.add_argument("--page-root", type=Path, default=ROOT / "var/mmlong-exp-116-v2/parsed/documents")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--subset-dir", type=Path, required=True)
    args = parser.parse_args()

    tasks = validate_eval_tasks(read_jsonl(args.task_dir / "tasks.jsonl"))
    task_manifest = read_json(args.task_dir / "manifest.json")
    manifest = read_json(args.baseline_run_dir / "run-manifest.json")
    view_default = int((manifest.get("frozen", {}).get("chat") or {}).get("evidence_view_chars") or 20000)
    scores = {row["task_id"]: row for row in read_jsonl(args.baseline_score_dir / "scores.jsonl")}
    judges = {
        row["task_id"]: row for row in read_jsonl(args.baseline_judge_dir / "judge.jsonl")
    } if args.baseline_judge_dir.is_dir() else {}
    turns = {}
    for path in (args.baseline_run_dir / "turns").glob("*.json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data.get("result"), dict):
            turns[data.get("task_id") or path.stem] = data["result"]

    class OfflineService:
        sessions = {}

    service = OfflineService()
    rows = []
    for task in tasks:
        tid = task["task_id"]
        turn = turns.get(tid)
        if turn is None:
            continue
        contexts = turn.get("task_contexts") or []
        reviews = turn.get("reviews") or []
        latest = reviews[-1] if reviews else {}
        view_chars = max(1, view_default // (2 if turn.get("reviewer_retry_count") else 1))
        evidence_view = evidence_prompt_view(contexts, max_chars=view_chars)
        if latest.get("status") == "ready":
            visible = {row["evidence_id"] for row in evidence_view["evidence"]}
            selected = [x for x in (latest.get("answer_evidence_ids") or []) if x in visible]
            if selected:
                evidence_view = evidence_prompt_view(contexts, max_chars=view_chars, only_ids=selected)
        visible_ids = {row["evidence_id"] for row in evidence_view["evidence"]}
        final_open_ids = list(dict.fromkeys(
            eid for review in reviews for eid in (review.get("open_evidence_ids") or [])
        ))
        current_images, open_trace = build_final_open_images(
            contexts, [x for x in final_open_ids if x in visible_ids], service=service,
            asset_root=args.asset_root, page_root=args.page_root, max_crops=4, max_pages=2,
        )
        on_images, delivery_trace, delivery_prompt = apply_answer_context_delivery(
            mode="conservative_append", question=task["question"], contexts=contexts,
            evidence_view=evidence_view, reviews=reviews, current_images=current_images,
            service=service, asset_root=str(args.asset_root), page_root=str(args.page_root),
            max_crops=4, max_pages=2,
        )
        gold = _refs_from_groups(scores[tid])
        off_pairs = {(i["audit"].get("document_id"), i["audit"].get("page_number")) for i in current_images}
        on_pairs = {(i["audit"].get("document_id"), i["audit"].get("page_number")) for i in on_images}
        score = scores[tid]
        judge = judges.get(tid) or {}
        baseline_semantic = judge["correct"] if isinstance(judge.get("correct"), bool) else score["answer"]["correct"] is True
        gate = delivery_trace.get("gate") or {}
        rows.append({
            "task_id": tid, "baseline_semantic_correct": baseline_semantic,
            "gate_trigger": bool(gate.get("trigger")), "gate": gate,
            "delivery_status": delivery_trace.get("status"), "delivery_reason": delivery_trace.get("reason"),
            "image_set_changed": bool(delivery_trace.get("image_set_changed")),
            "off_image_count": len(current_images), "on_image_count": len(on_images),
            "delivery_pages": delivery_trace.get("attached_delivery_pages") or [],
            "off_gold_pages_covered": len(off_pairs & gold), "on_gold_pages_covered": len(on_pairs & gold),
            "gold_page_count": len(gold),
            "delivery_prompt_attached": delivery_prompt is not None,
            "baseline_answer": turn.get("answer"), "baseline_prediction_in_runs": score.get("prediction"),
        })

    changed = [row for row in rows if row["image_set_changed"]]
    gate_triggered = [row for row in rows if row["gate_trigger"]]
    summary = {
        "schema_version": "answer-context-delivery-replay.v1", "network_calls": 0,
        "normal_turns": len(rows), "gate_triggered_total": len(gate_triggered),
        "gate_triggered_baseline_correct": sum(r["baseline_semantic_correct"] for r in gate_triggered),
        "gate_triggered_baseline_wrong": sum(not r["baseline_semantic_correct"] for r in gate_triggered),
        "image_set_changed_total": len(changed),
        "image_set_changed_baseline_correct": sum(r["baseline_semantic_correct"] for r in changed),
        "image_set_changed_baseline_wrong": sum(not r["baseline_semantic_correct"] for r in changed),
        "changed_task_ids": [row["task_id"] for row in changed],
        "gate_triggered_task_ids": [row["task_id"] for row in gate_triggered],
        "note": "on 候选只进入 changed_task_ids（图片集合实际变化）；gate 触发但图片集合不变的题不需要重复跑。输入选择与 gold 无关。",
    }

    prepare_empty_output_directory(args.output_dir)
    write_json(args.output_dir / "replay.json", {"summary": summary, "tasks": rows})

    # 冻结 changed 子集，兼容 compare_lite20_runs.py 的 selection.tasks.stratum 字段。
    subset_dir = args.subset_dir
    prepare_empty_output_directory(subset_dir)
    chosen = [task for task in tasks if task["task_id"] in set(summary["changed_task_ids"])]
    chosen = validate_eval_tasks(chosen)
    doc_ids = {doc["document_id"] for task in chosen for doc in task["documents"]}
    documents = [doc for doc in task_manifest["documents"] if doc["document_id"] in doc_ids]
    task_hash = hashlib.sha256(jsonl_bytes(chosen)).hexdigest()
    subset_manifest = {
        key: value for key, value in task_manifest.items()
        if key not in {
            "task_count", "task_set_sha256", "documents", "documents_sha256", "document_count",
            "parent_task_set_sha256", "selection_reason", "answer_format_annotations_normalized",
            "answerable_without_evidence_pages",
        }
    }
    subset_manifest.update({
        "task_count": len(chosen), "task_set_sha256": task_hash, "documents": documents,
        "document_count": len(documents),
        "documents_sha256": hashlib.sha256(canonical_json(documents).encode("utf-8")).hexdigest(),
        "parent_task_set_sha256": task_manifest["task_set_sha256"],
        "selection_reason": "answer_context_delivery_offline_input_changed_tasks_for_paired_off_on_ablation",
        "answer_format_annotations_normalized": sum(bool(t["source_metadata"].get("answer_format_normalized")) for t in chosen),
        "answerable_without_evidence_pages": sum(t["should_reject"] for t in chosen),
    })
    write_jsonl(subset_dir / "tasks.jsonl", chosen)
    write_json(subset_dir / "manifest.json", subset_manifest)
    write_json(subset_dir / "selection.json", {
        "schema_version": "answer-context-delivery-selection.v1",
        "tasks": [
            {
                "task_id": row["task_id"],
                "stratum": "changed_baseline_correct_control" if row["baseline_semantic_correct"] else "changed_baseline_wrong_candidate",
                "off_image_count": row["off_image_count"], "on_image_count": row["on_image_count"],
                "delivery_pages": row["delivery_pages"], "on_gold_pages_covered": row["on_gold_pages_covered"],
                "gold_page_count": row["gold_page_count"],
            } for row in rows if row["image_set_changed"]
        ],
        "selection_rule": "only tasks where production delivery policy changes final image sha256 set in offline replay; no gold used for policy",
    })
    assert hashlib.sha256((subset_dir / "tasks.jsonl").read_bytes()).hexdigest() == task_hash
    print(json.dumps({"summary": summary, "subset_dir": str(subset_dir)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
