#!/usr/bin/env python3
"""离线冻结 MAGE-Lite / SLIDERS-Lite 联合验证的 20 题子集；不调用模型。"""
from __future__ import annotations

import argparse
import re
from collections import Counter
import hashlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from evaluation.io import canonical_json, jsonl_bytes, prepare_empty_output_directory, read_json, read_jsonl, write_json, write_jsonl
from evaluation.tasks import validate_eval_tasks
from online.visual_count import visual_count_intent


QUOTAS = {
    "mage": 7,
    "sliders": 4,
    "b_visual": 3,
    "control_wrong": 3,
    "control_correct": 3,
}


def gold_pages(task) -> list[int]:
    pages: set[int] = set()
    for group in task["evidence"]["groups"]:
        if not group.get("required", True):
            continue
        for alternative in group.get("alternatives") or []:
            pages.update(alternative.get("pages") or [])
    return sorted(pages)


def retrieved_pages(run) -> set[int]:
    return {
        row["page_number"] for row in (run.get("retrieved") or [])
        if isinstance(row.get("page_number"), int)
    } | {
        row["page_number"] for row in (run.get("context_evidence") or [])
        if isinstance(row.get("page_number"), int)
    }


def has_adjacent_missing(gold: list[int], retrieved: set[int]) -> bool:
    # 至少一页检索证据与某个未命中金标页物理相邻；不要求两页都必须在金标内。
    return any(
        page not in retrieved and (page - 1 in retrieved or page + 1 in retrieved)
        for page in gold
    )


def evidence_synthesis_intent(question: str, evidence_view: dict) -> dict:
    """历史 SLIDERS-Lite 子集分桶用的纯规则操作意图判定（仅用于离线子集复现，不在线调用）。"""
    evidence = evidence_view.get("evidence") or []
    if visual_count_intent(question).get("supported"):
        return {"trigger": False, "reason": "visual_count_handled_elsewhere"}
    if len(evidence) < 2:
        return {"trigger": False, "reason": "fewer_than_two_evidence_items"}
    text = question.casefold()

    operation = None
    if re.search(r"\b(?:average|mean)\b|平均", text):
        operation = "mean"
    elif re.search(r"\b(?:total|sum|altogether|combined|in\s+total)\b|总计|合计|求和", text):
        if not re.search(r"\bhow\s+many\b", text):
            operation = "sum"
    elif re.search(r"\b(?:percentage\s+change|percent\s+change|what\s+percentage)\b|百分比变化|变化率", text):
        operation = "percentage"
    elif re.search(r"\b(?:ratio|proportion)\b|比例", text):
        operation = "ratio"
    elif re.search(
        r"\b(?:difference|gap|how\s+much\s+(?:more|less|higher|lower)|how\s+many\s+more|"
        r"higher\s+by|lower\s+by|increase\s+by|decrease\s+by)\b|相差|差多少|多多少|少多少",
        text,
    ) or re.search(r"\bgap\b|差距", text):
        operation = "difference"
    elif re.search(r"\b(?:highest|maximum|max|largest)\b|最高|最大", text):
        operation = "max"
    elif re.search(r"\b(?:lowest|minimum|min|smallest)\b|最低|最小", text):
        operation = "min"
    elif re.search(r"\bcompare\b|\bcomparison\b|\bwhich\b.*\b(?:higher|lower|greater|more|less)\b|比较|对比", text):
        operation = "comparison"

    if operation is not None:
        return {
            "trigger": True, "record_kind": "numeric", "operation": operation,
            "reason": "numeric_operation_intent",
        }
    if re.search(
        r"\b(?:list\s+(?:all|the)|name\s+all|enumerate)\b|列出全部|逐一列出|枚举",
        question, re.IGNORECASE,
    ):
        return {
            "trigger": True, "record_kind": "list", "operation": "list_consolidate",
            "reason": "explicit_list_consolidation_intent",
        }
    return {"trigger": False, "reason": "no_supported_synthesis_intent"}


def intent_for_question(task, run):
    evidence_count = max(2, len(run.get("context_evidence") or []))
    return evidence_synthesis_intent(question=task["question"], evidence_view={
        "evidence": [{"evidence_id": f"e{i}"} for i in range(evidence_count)],
    })


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-dir", type=Path, default=Path("outputs/eval/mmlong-exp-116"))
    parser.add_argument("--baseline-score", type=Path, default=Path("outputs/eval/mmlong-exp-116-v2-score"))
    parser.add_argument("--baseline-run", type=Path, default=Path("outputs/eval/mmlong-exp-116-v2-run"))
    parser.add_argument("--baseline-judge", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.baseline_judge is None:
        args.baseline_judge = args.baseline_score.parent / "mmlong-exp-116-v2-judge"

    tasks = validate_eval_tasks(read_jsonl(args.task_dir / "tasks.jsonl"))
    parent_manifest = read_json(args.task_dir / "manifest.json")
    score_rows = read_jsonl(args.baseline_score / "scores.jsonl")
    run_rows = read_jsonl(args.baseline_run / "runs.jsonl")
    judge_rows = read_jsonl(args.baseline_judge / "judge.jsonl")
    scores = {row["task_id"]: row for row in score_rows}
    runs = {row["task_id"]: row for row in run_rows}
    judges = {row["task_id"]: row for row in judge_rows}
    if set(scores) != {task["task_id"] for task in tasks} or set(runs) != set(scores):
        raise ValueError("baseline_rows_do_not_cover_exact_parent_tasks")

    previous_10 = {
        "mmlongbench-doc:000389", "mmlongbench-doc:000390", "mmlongbench-doc:000448",
        "mmlongbench-doc:000509", "mmlongbench-doc:000413", "mmlongbench-doc:000732",
        "mmlongbench-doc:000511", "mmlongbench-doc:000740", "mmlongbench-doc:000910",
        "mmlongbench-doc:000452",
    }
    info = {}
    for task in tasks:
        tid = task["task_id"]
        score, run, judge = scores[tid], runs[tid], judges.get(tid, {})
        det_correct = score["answer"]["correct"] is True
        baseline_correct = (
            judge["correct"] if isinstance(judge.get("correct"), bool) else det_correct
        )
        synth = intent_for_question(task, run)
        visual = visual_count_intent(task["question"])
        gold = gold_pages(task)
        retrieved = retrieved_pages(run)
        context_pages = {
            row["page_number"] for row in (run.get("context_evidence") or [])
            if isinstance(row.get("page_number"), int)
        }
        info[tid] = {
            "task_id": tid, "task": task, "baseline_correct": baseline_correct,
            "baseline_deterministic_correct": det_correct,
            "gold_pages": gold, "retrieved_pages": sorted(retrieved),
            "context_pages": sorted(context_pages),
            "mage_candidate": (not baseline_correct and has_adjacent_missing(gold, context_pages)),
            "sliders_candidate": (
                not baseline_correct and synth["trigger"]
                and task["answer_spec"]["type"] in {"integer", "number", "list"}
                and score["page"]["page_recall"] is not None
                and score["page"]["page_recall"] >= 0.75
            ),
            "b_candidate": bool(visual.get("supported")),
            "synthesis_intent": synth, "visual_count_intent": visual,
        }

    selected: dict[str, str] = {}
    doc_counts: Counter[str] = Counter()

    def ordered_pool(pool_kind):
        key = {
            "mage": "mage_candidate", "sliders": "sliders_candidate",
            "b_visual": "b_candidate",
        }[pool_kind]
        rows = [value for tid, value in info.items() if tid not in selected and value[key]]
        # 优先新文档、此前 10 题之外的题；之后按题号确定性排序。
        rows.sort(key=lambda value: (
            value["task"]["documents"][0]["document_id"] in {
                doc["document_id"] for doc in selected_docs()
            },
            doc_counts[value["task"]["documents"][0]["document_id"]],
            value["task_id"] in previous_10,
            value["task_id"],
        ))
        return rows

    def selected_docs():
        return [doc for doc in parent_manifest["documents"] if doc["document_id"] in {
            info[tid]["task"]["documents"][0]["document_id"] for tid in selected
        }]

    def take(pool_kind, limit):
        taken = 0
        for value in ordered_pool(pool_kind):
            doc_id = value["task"]["documents"][0]["document_id"]
            # 第一轮尽量覆盖不同文档；第二轮仍可补同一文档。
            if doc_counts[doc_id] >= 2 and sum(doc_counts.values()) < 12:
                continue
            selected[value["task_id"]] = pool_kind
            doc_counts[doc_id] += 1
            taken += 1
            if taken >= limit:
                break
        return taken

    # 主场分组先于视觉回归和对照。
    # 先保留最稀少的专属路由题，再选 MAGE，避免 MAGE 把视觉/综合题先抢走。
    take("b_visual", QUOTAS["b_visual"])
    take("sliders", QUOTAS["sliders"])
    take("mage", QUOTAS["mage"])

    for control_kind, baseline_flag in (("control_wrong", False), ("control_correct", True)):
        controls = [
            value for value in info.values()
            if value["task_id"] not in selected and value["baseline_correct"] is baseline_flag
            and not value["visual_count_intent"].get("supported")
            and not value["synthesis_intent"].get("trigger")
            and not value["mage_candidate"]
            and not value["task"]["should_reject"]
        ]
        controls.sort(key=lambda value: (
            doc_counts[value["task"]["documents"][0]["document_id"]], value["task_id"],
        ))
        for value in controls[:QUOTAS[control_kind]]:
            tid = value["task_id"]
            selected[tid] = control_kind
            doc_counts[value["task"]["documents"][0]["document_id"]] += 1

    achieved = Counter(selected.values())
    if dict(achieved) != QUOTAS:
        raise ValueError(f"stratified_quotas_not_filled:expected={QUOTAS},achieved={dict(achieved)}")

    chosen_tasks = [task for task in tasks if task["task_id"] in selected]
    chosen_tasks = validate_eval_tasks(chosen_tasks)
    selected_doc_ids = {
        doc["document_id"] for task in chosen_tasks for doc in task["documents"]
    }
    documents = [doc for doc in parent_manifest["documents"] if doc["document_id"] in selected_doc_ids]
    prepare_empty_output_directory(args.output_dir)
    write_jsonl(args.output_dir / "tasks.jsonl", chosen_tasks)
    manifest = {
        key: value for key, value in parent_manifest.items()
        if key not in {
            "task_count", "task_set_sha256", "documents", "documents_sha256",
            "document_count", "parent_task_set_sha256", "selection_reason",
            "answer_format_annotations_normalized", "answerable_without_evidence_pages",
        }
    }
    manifest.update({
        "task_count": len(chosen_tasks),
        "task_set_sha256": hashlib.sha256(jsonl_bytes(chosen_tasks)).hexdigest(),
        "documents": documents,
        "document_count": len(documents),
        "documents_sha256": hashlib.sha256(canonical_json(documents).encode("utf-8")).hexdigest(),
        "parent_task_set_sha256": parent_manifest["task_set_sha256"],
        "selection_reason": "frozen_stratified_20_mage_lite_sliders_lite_combined_validation_no_online_tuning",
        "answer_format_annotations_normalized": sum(
            bool(task["source_metadata"].get("answer_format_normalized")) for task in chosen_tasks
        ),
        "answerable_without_evidence_pages": sum(
            task["should_reject"] for task in chosen_tasks
        ),
    })
    write_json(args.output_dir / "manifest.json", manifest)
    write_json(args.output_dir / "selection.json", {
        "schema_version": "lite20-selection.v1",
        "baseline_correct_merge_count": sum(value["baseline_correct"] for value in info.values()),
        "quota": QUOTAS,
        "stratum_counts": dict(Counter(selected.values())),
        "document_counts": dict(doc_counts),
        "tasks": [
            {
                key: value for key, value in info[task["task_id"]].items() if key != "task"
            } | {"stratum": selected[task["task_id"]], "question": task["question"]}
            for task in chosen_tasks
        ],
    })
    print({"tasks": len(chosen_tasks), "documents": len(documents), "strata": dict(Counter(selected.values()))})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
