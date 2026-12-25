#!/usr/bin/env python3
"""离线冻结 36 题干净提示词诊断子集（0 API，不硬编码题号、不挑预期赢的题）。

三组互斥规则：
- false_refusal（12）：v3 可回答题中官方抽取 pred == Not answerable 且原文以“证据不足”开头（池恰好 12 题）；
- una_calibration（12）：36 道 UNA 拆成旧“证据不足”前缀拒答池与其他 UNA 池，各按 sha256(task_id) 排序取前 6；
- format_loss（12）：v3 本地 det/judge 合并判对、但官方规则分 < 1 的全部可回答题（池恰好 12 题）。
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from evaluation.io import (  # noqa: E402
    canonical_json, jsonl_bytes, prepare_empty_output_directory, read_json, read_jsonl, write_json, write_jsonl,
)
from evaluation.tasks import validate_eval_tasks  # noqa: E402


def _hash_key(task_id: str) -> str:
    return hashlib.sha256(task_id.encode("utf-8")).hexdigest()


def select_strata(
    tasks: list[dict[str, Any]], runs: dict[str, dict[str, Any]],
    det: dict[str, dict[str, Any]], judges: dict[str, dict[str, Any]],
    official: dict[str, dict[str, Any]],
) -> dict[str, str]:
    assigned: dict[str, str] = {}
    for task in tasks:
        tid = task["task_id"]
        is_una = task["answer_spec"]["type"] == "unanswerable"
        row = official[tid]
        if not is_una and row["pred"] == "Not answerable" and row["prediction"].startswith("证据不足"):
            assigned[tid] = "false_refusal"

    una_partial = sorted(
        (t["task_id"] for t in tasks if t["answer_spec"]["type"] == "unanswerable"
         and t["task_id"] not in assigned and official[t["task_id"]]["prediction"].startswith("证据不足")),
        key=_hash_key,
    )
    una_other = sorted(
        (t["task_id"] for t in tasks if t["answer_spec"]["type"] == "unanswerable"
         and t["task_id"] not in assigned and not official[t["task_id"]]["prediction"].startswith("证据不足")),
        key=_hash_key,
    )
    for tid in una_partial[:6] + una_other[:6]:
        assigned[tid] = "una_calibration"

    format_pool = []
    for task in tasks:
        tid = task["task_id"]
        if task["answer_spec"]["type"] == "unanswerable" or tid in assigned:
            continue
        d = det[tid].get("answer", {}).get("correct") is True
        j = judges.get(tid, {}).get("correct")
        merged = j if isinstance(j, bool) else d
        if merged and float(official[tid]["score"]) < 1.0:
            format_pool.append(tid)
    for tid in sorted(format_pool):
        assigned[tid] = "format_loss"

    counts = Counter(assigned.values())
    expected = {"false_refusal": 12, "una_calibration": 12, "format_loss": 12}
    if dict(counts) != expected:
        raise ValueError(f"clean36_strata_pool_size_mismatch:expected={expected},got={dict(counts)}")
    return assigned


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-dir", type=Path, default=Path("outputs/eval/mmlong-exp-116"))
    parser.add_argument("--baseline-run-dir", type=Path, default=Path("outputs/eval/mmlong-v3-full116-run-v1"))
    parser.add_argument("--baseline-score-dir", type=Path, default=Path("outputs/eval/mmlong-v3-full116-score-v1"))
    parser.add_argument("--baseline-judge-dir", type=Path, default=Path("outputs/eval/mmlong-v3-full116-judge-v1"))
    parser.add_argument("--baseline-official-dir", type=Path, default=Path("outputs/eval/mmlong-v3-official-ext-flash-v1"))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    tasks = validate_eval_tasks(read_jsonl(args.task_dir / "tasks.jsonl"))
    parent_manifest = read_json(args.task_dir / "manifest.json")
    official_rows = read_jsonl(args.baseline_official_dir / "official_scores.jsonl")
    official = {row["task_id"]: row for row in official_rows}
    runs = {r["task_id"]: r for r in read_jsonl(args.baseline_run_dir / "runs.jsonl")}
    det = {r["task_id"]: r for r in read_jsonl(args.baseline_score_dir / "scores.jsonl")}
    judges = {r["task_id"]: r for r in read_jsonl(args.baseline_judge_dir / "judge.jsonl")}

    selected = select_strata(tasks, runs, det, judges, official)
    chosen = validate_eval_tasks([t for t in tasks if t["task_id"] in selected])
    prepare_empty_output_directory(args.output_dir)
    write_jsonl(args.output_dir / "tasks.jsonl", chosen)

    selected_doc_ids = {doc["document_id"] for t in chosen for doc in t["documents"]}
    documents = [d for d in parent_manifest["documents"] if d["document_id"] in selected_doc_ids]
    manifest = {
        k: v for k, v in parent_manifest.items()
        if k not in {
            "task_count", "task_set_sha256", "documents", "documents_sha256",
            "document_count", "parent_task_set_sha256", "selection_reason",
            "answer_format_annotations_normalized", "answerable_without_evidence_pages",
        }
    }
    manifest.update({
        "task_count": len(chosen),
        "task_set_sha256": hashlib.sha256(jsonl_bytes(chosen)).hexdigest(),
        "documents": documents,
        "document_count": len(documents),
        "documents_sha256": hashlib.sha256(canonical_json(documents).encode("utf-8")).hexdigest(),
        "parent_task_set_sha256": parent_manifest["task_set_sha256"],
        "selection_reason": "frozen_clean_contract36_diagnostic_strata_no_cherry_pick",
        "answer_format_annotations_normalized": sum(
            bool(t["source_metadata"].get("answer_format_normalized")) for t in chosen
        ),
        "answerable_without_evidence_pages": sum(t["should_reject"] for t in chosen),
    })
    write_json(args.output_dir / "manifest.json", manifest)
    write_json(args.output_dir / "selection.json", {
        "schema_version": "clean-contract36-selection.v1",
        "strata_rules": {
            "false_refusal": "v3 可回答题 pred=Not answerable 且原文以证据不足开头（全量 12 题）",
            "una_calibration": "UNA 中旧前缀拒答池与剩余 UNA 池各按 sha256(task_id) 排序取前 6",
            "format_loss": "v3 本地 det/judge 合并判对但官方规则分<1 的全部可回答题（全量 12 题）",
        },
        "strata": selected,
        "baseline_official_dir": str(args.baseline_official_dir),
        "baseline_official_scores": {
            tid: {"score": float(official[tid]["score"]), "pred": official[tid]["pred"], "prediction": official[tid]["prediction"]}
            for tid in selected
        },
    })
    base_summary = {}
    for name in ("false_refusal", "una_calibration", "format_loss"):
        rows = [official[tid] for tid, s in selected.items() if s == name]
        base_summary[name] = {
            "n": len(rows),
            "score_mean": round(sum(float(r["score"]) for r in rows) / len(rows), 4),
            "full_score": sum(1 for r in rows if float(r["score"]) == 1.0),
            "pred_not_answerable": sum(1 for r in rows if r["pred"] == "Not answerable"),
        }
    print({"tasks": len(chosen), "strata": dict(Counter(selected.values())), "baseline_v3": base_summary})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
