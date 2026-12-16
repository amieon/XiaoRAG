"""离线评分与带覆盖数的 CSV 聚合；不重新调用任何模型。"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Iterable, Mapping

from .answers import score_answer
from .evidence import score_page_evidence, validate_eval_run
from .tasks import validate_eval_tasks


TASK_SCORE_SCHEMA = "eval-task-score.v1"
SUMMARY_SCHEMA = "eval-summary.v1"
SUMMARY_FIELDS = [
    "scope", "scope_value", "tasks", "runs", "errors", "human_review_required",
    "answer_scored", "answer_score_mean", "answer_deterministic_count", "deterministic_answer_accuracy",
    "page_recall_tasks", "gold_pages", "matched_pages", "page_recall_at_k",
    "complete_page_recall_tasks", "complete_page_recalled", "complete_page_recall_at_k",
]


def score_evaluation(
    tasks: Iterable[Mapping[str, Any]],
    runs: Iterable[Mapping[str, Any]],
    *,
    top_k: int = 10,
    allow_partial: bool = False,
) -> list[dict[str, Any]]:
    tasks = validate_eval_tasks(list(tasks))
    by_id = {task["task_id"]: task for task in tasks}
    runs = list(runs)
    run_ids = []
    for run in runs:
        if not isinstance(run, Mapping) or not isinstance(run.get("task_id"), str):
            raise ValueError("eval_run_requires_task_id")
        run_ids.append(run["task_id"])
    if len(set(run_ids)) != len(run_ids):
        raise ValueError("duplicate_eval_run_task_id")
    unknown = sorted(set(run_ids) - set(by_id))
    if unknown:
        raise ValueError(f"unknown_eval_run_task_id:{','.join(unknown)}")
    missing = sorted(set(by_id) - set(run_ids))
    if missing and not allow_partial:
        raise ValueError(f"missing_eval_runs:{','.join(missing)}")
    runs_by_id = {run["task_id"]: run for run in runs}
    selected_ids = [task["task_id"] for task in tasks if task["task_id"] in runs_by_id]
    rows = []
    for task_id in selected_ids:
        task = by_id[task_id]
        run = validate_eval_run(runs_by_id[task_id], task)
        answer = score_answer(task["answer_spec"], run["prediction"], status=run["status"])
        page = score_page_evidence(task, run, top_k=top_k)
        rows.append({
            "schema_version": TASK_SCORE_SCHEMA,
            "task_id": task_id,
            "source_dataset": task["source"]["dataset"],
            "task_type": task["task_type"],
            "complexity_tags": task["complexity_tags"],
            "document_type": task["source_metadata"].get("doc_type", ""),
            "evidence_sources": task["source_metadata"].get("evidence_sources", []),
            "run_status": run["status"],
            "error": run["error"],
            "answer": answer,
            "page": page,
        })
    return rows


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _metrics(rows: list[Mapping[str, Any]]) -> dict[str, Any]:
    answer_scores = [row["answer"]["score"] for row in rows if row["answer"]["score"] is not None]
    deterministic = [row["answer"]["correct"] for row in rows if row["answer"]["correct"] is not None]
    page_rows = [row for row in rows if row["page"]["status"] == "scored"]
    complete = [row["page"]["complete_page_recall"] for row in page_rows]
    gold_pages = sum(row["page"]["gold_pages"] for row in page_rows)
    matched_pages = sum(row["page"]["matched_pages"] for row in page_rows)
    return {
        "tasks": len(rows),
        "runs": len(rows),
        "errors": sum(row["run_status"] == "error" for row in rows),
        "human_review_required": sum(row["answer"]["needs_human_review"] for row in rows),
        "answer_scored": len(answer_scores),
        "answer_score_mean": _mean(answer_scores),
        "answer_deterministic_count": len(deterministic),
        "deterministic_answer_accuracy": _mean([float(value) for value in deterministic]),
        "page_recall_tasks": len(page_rows),
        "gold_pages": gold_pages,
        "matched_pages": matched_pages,
        "page_recall_at_k": matched_pages / gold_pages if gold_pages else None,
        "complete_page_recall_tasks": len(complete),
        "complete_page_recalled": sum(bool(value) for value in complete),
        "complete_page_recall_at_k": _mean([float(value) for value in complete]),
    }


def summarize_scores(rows: list[Mapping[str, Any]]) -> dict[str, Any]:
    buckets: dict[tuple[str, str], list[Mapping[str, Any]]] = {("overall", "all"): list(rows)}
    for row in rows:
        values = [
            ("dataset", row["source_dataset"]),
            ("task_type", row["task_type"]),
        ]
        if row["document_type"]:
            values.append(("document_type", row["document_type"]))
        values.extend(("complexity_tag", tag) for tag in row["complexity_tags"])
        values.extend(("evidence_source", source) for source in row["evidence_sources"])
        for scope, value in values:
            buckets.setdefault((scope, str(value)), []).append(row)
    summary_rows = [
        {"scope": scope, "scope_value": value, **_metrics(bucket)}
        for (scope, value), bucket in sorted(buckets.items())
    ]
    return {"overall": _metrics(rows), "buckets": summary_rows}


def write_summary_csv(path: str | Path, buckets: list[Mapping[str, Any]], *, top_k: int) -> None:
    destination = Path(path)
    with destination.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        for row in buckets:
            output = {key: row.get(key) for key in SUMMARY_FIELDS}
            output["page_recall_at_k"] = row["page_recall_at_k"]
            output["complete_page_recall_at_k"] = row["complete_page_recall_at_k"]
            writer.writerow(output)
