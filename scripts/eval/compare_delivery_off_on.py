#!/usr/bin/env python3
"""免费离线比较 Answer-Context Page Delivery 的配对 off/on 运行；不调用任何模型。

用法（裁判目录可选；即使路径不存在也不会报错，只表示未提供裁判）：
  python scripts/eval/compare_delivery_off_on.py \
    --subset-dir outputs/eval/mmlong-answer-context-delivery-fresh-frozen-v2 \
    --off-run outputs/eval/mmlong-answer-context-delivery-off-run-v2 \
    --off-score outputs/eval/mmlong-answer-context-delivery-off-score-v2 \
    --on-run outputs/eval/mmlong-answer-context-delivery-on-run-v2 \
    --on-score outputs/eval/mmlong-answer-context-delivery-on-score-v2 \
    --output-dir outputs/eval/mmlong-answer-context-delivery-comparison-v2
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from evaluation.io import prepare_empty_output_directory, read_json, read_jsonl, write_json


def load_turn_map(run_dir: Path) -> dict[str, dict[str, Any]]:
    """按 task_id 索引轮次结果，兼容中断续跑或部分完成的运行目录。"""
    turns: dict[str, dict[str, Any]] = {}
    turn_dir = run_dir / "turns"
    if not turn_dir.is_dir():
        return turns
    for path in sorted(turn_dir.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        result = data.get("result")
        task_id = data.get("task_id")
        if isinstance(task_id, str) and isinstance(result, dict):
            turns[task_id] = result
    return turns


def _load_judges(judge_dir: Path | None) -> dict[str, dict[str, Any]] | None:
    if judge_dir is None:
        return None
    judge_file = judge_dir / "judge.jsonl"
    if not judge_file.is_file():
        return None
    return {row["task_id"]: row for row in read_jsonl(judge_file)}


def _semantic_correct(det_correct: bool, judge_row: Mapping[str, Any] | None) -> bool:
    if judge_row is not None and isinstance(judge_row.get("correct"), bool):
        return bool(judge_row["correct"])
    return det_correct


def build_comparison(
    *, tasks: Sequence[Mapping[str, Any]], selection_rows: Sequence[Mapping[str, Any]],
    off_scores: Mapping[str, Mapping[str, Any]], on_scores: Mapping[str, Mapping[str, Any]],
    off_runs: Mapping[str, Mapping[str, Any]], on_runs: Mapping[str, Mapping[str, Any]],
    off_turns: Mapping[str, Mapping[str, Any]], on_turns: Mapping[str, Mapping[str, Any]],
    off_judges: Mapping[str, Mapping[str, Any]] | None,
    on_judges: Mapping[str, Mapping[str, Any]] | None,
) -> dict[str, Any]:
    strata = {row["task_id"]: row.get("stratum", "unknown") for row in selection_rows}
    groups = {row["task_id"]: row.get("group", "unknown") for row in selection_rows}
    has_both_judges = off_judges is not None and on_judges is not None

    rows: list[dict[str, Any]] = []
    for task in tasks:
        tid = task["task_id"]
        os_row = off_scores.get(tid) or {}
        ns_row = on_scores.get(tid) or {}
        ot = off_turns.get(tid) or {}
        nt = on_turns.get(tid) or {}
        off_det = (os_row.get("answer") or {}).get("correct") is True
        on_det = (ns_row.get("answer") or {}).get("correct") is True
        off_sem = _semantic_correct(off_det, (off_judges or {}).get(tid)) if has_both_judges else None
        on_sem = _semantic_correct(on_det, (on_judges or {}).get(tid)) if has_both_judges else None

        # chat.py 只有在真正走到 delivery 调用点时才会写入 answer_context_page_delivery 键；
        # 键缺失说明该轮在 B 快速通道、clarify 或 insufficient 等位置提前返回。
        on_has_delivery_key = "answer_context_page_delivery" in nt
        delivery_trace = nt.get("answer_context_page_delivery") or {}
        delivery_status = delivery_trace.get("status") if on_has_delivery_key else "exited_before_delivery_module"
        off_usage = ot.get("model_usage") or {}
        on_usage = nt.get("model_usage") or {}
        off_pred = off_runs.get(tid, {}).get("prediction") or ot.get("answer")
        on_pred = on_runs.get(tid, {}).get("prediction") or nt.get("answer")

        rows.append({
            "task_id": tid, "short_id": tid.split(":")[-1],
            "group": groups.get(tid, "unknown"), "stratum": strata.get(tid, "unknown"),
            "question": task.get("question"),
            "off_run_status": os_row.get("run_status") or off_runs.get(tid, {}).get("status"),
            "on_run_status": ns_row.get("run_status") or on_runs.get(tid, {}).get("status"),
            "off_det_correct": off_det, "on_det_correct": on_det,
            "off_semantic_correct": off_sem, "on_semantic_correct": on_sem,
            "off_prediction": off_pred, "on_prediction": on_pred,
            "off_turn_status": ot.get("status"), "on_turn_status": nt.get("status"),
            "off_stop_reason": ot.get("stop_reason"), "on_stop_reason": nt.get("stop_reason"),
            "answer_text_identical": off_pred == on_pred,
            "off_reviews": [r.get("status") for r in (ot.get("reviews") or [])],
            "on_reviews": [r.get("status") for r in (nt.get("reviews") or [])],
            "on_delivery_status": delivery_status,
            "on_delivery_reason": delivery_trace.get("reason"),
            "on_gate_trigger": bool((delivery_trace.get("gate") or {}).get("trigger")),
            "on_image_set_changed": bool(delivery_trace.get("image_set_changed")),
            "on_delivery_pages": delivery_trace.get("attached_delivery_pages") or [],
            "on_delivery_candidate_pages": delivery_trace.get("delivery_candidate_pages") or [],
            "off_vision_image_count": (ot.get("vision_final_open") or {}).get("image_count"),
            "off_tokens": int(off_usage.get("used_tokens") or 0),
            "on_tokens": int(on_usage.get("used_tokens") or 0),
            "off_calls": int(off_usage.get("used_calls") or 0),
            "on_calls": int(on_usage.get("used_calls") or 0),
            "off_cascade_source": (ot.get("vision_cascade") or {}).get("answer_source"),
            "on_cascade_source": (nt.get("vision_cascade") or {}).get("answer_source"),
        })

    def summarize(items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        n = len(items)
        summary = {
            "tasks": n,
            "off_det_correct": sum(r["off_det_correct"] for r in items),
            "on_det_correct": sum(r["on_det_correct"] for r in items),
            "det_wins": sum(r["on_det_correct"] and not r["off_det_correct"] for r in items),
            "det_regressions": sum(r["off_det_correct"] and not r["on_det_correct"] for r in items),
            "off_tokens": sum(r["off_tokens"] for r in items),
            "on_tokens": sum(r["on_tokens"] for r in items),
            "off_calls": sum(r["off_calls"] for r in items),
            "on_calls": sum(r["on_calls"] for r in items),
            "answer_text_identical_count": sum(r["answer_text_identical"] for r in items),
            "delivery_status_counts": dict(Counter(r["on_delivery_status"] for r in items)),
            "on_gate_trigger_count": sum(r["on_gate_trigger"] for r in items),
            "on_image_set_changed_count": sum(r["on_image_set_changed"] for r in items),
        }
        if has_both_judges:
            summary.update({
                "off_semantic_correct": sum(bool(r["off_semantic_correct"]) for r in items),
                "on_semantic_correct": sum(bool(r["on_semantic_correct"]) for r in items),
                "semantic_wins": sum(bool(r["on_semantic_correct"]) and not bool(r["off_semantic_correct"]) for r in items),
                "semantic_regressions": sum(bool(r["off_semantic_correct"]) and not bool(r["on_semantic_correct"]) for r in items),
            })
        else:
            summary.update({
                "off_semantic_correct": None, "on_semantic_correct": None,
                "semantic_wins": None, "semantic_regressions": None,
            })
        return summary

    by_group: dict[str, Any] = {}
    for group_name in sorted({r["group"] for r in rows}):
        by_group[group_name] = summarize([r for r in rows if r["group"] == group_name])

    changed_rows = [
        r for r in rows
        if r["off_det_correct"] != r["on_det_correct"]
        or (has_both_judges and r["off_semantic_correct"] != r["on_semantic_correct"])
        or not r["answer_text_identical"]
    ]
    summary = {
        "overall": summarize(rows),
        "by_group": by_group,
        "both_judges_supplied": has_both_judges,
        "off_judge_supplied": off_judges is not None,
        "on_judge_supplied": on_judges is not None,
        "notes": [
            "两臂除 --answer-context-page-delivery 外配置一致，temperature=0。",
            "delivery_status=exited_before_delivery_module 表示该轮在到达模块前已被 B 快速通道或其他早退分支处理，不归因于新开关。",
            "delivery_status=no_op 或 not_applicable 时模块不改变图片，也不附带 delivery_prompt（no_op 严格保持原输入）。",
            "未同时提供两臂 judge 时只把 det 指标当硬结论；非精确格式题需裁判或人工核对。",
        ],
        "error_task_ids": [
            r["task_id"] for r in rows
            if r["off_run_status"] == "error" or r["on_run_status"] == "error"
        ],
    }
    return {
        "schema_version": "answer-context-delivery-comparison.v1",
        "summary": summary, "rows": rows,
        "changed_tasks": [
            {k: r[k] for k in (
                "task_id", "short_id", "group", "stratum", "off_det_correct", "on_det_correct",
                "off_semantic_correct", "on_semantic_correct", "off_prediction", "on_prediction",
                "off_stop_reason", "on_stop_reason", "on_delivery_status", "on_gate_trigger",
                "on_image_set_changed", "on_delivery_pages",
            )}
            for r in changed_rows
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subset-dir", type=Path, required=True)
    parser.add_argument("--off-run", type=Path, required=True)
    parser.add_argument("--off-score", type=Path, required=True)
    parser.add_argument("--on-run", type=Path, required=True)
    parser.add_argument("--on-score", type=Path, required=True)
    parser.add_argument("--off-judge", type=Path)
    parser.add_argument("--on-judge", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    tasks = read_jsonl(args.subset_dir / "tasks.jsonl")
    selection_path = args.subset_dir / "selection.json"
    selection_rows = read_json(selection_path)["tasks"] if selection_path.is_file() else []

    result = build_comparison(
        tasks=tasks, selection_rows=selection_rows,
        off_scores={r["task_id"]: r for r in read_jsonl(args.off_score / "scores.jsonl")},
        on_scores={r["task_id"]: r for r in read_jsonl(args.on_score / "scores.jsonl")},
        off_runs={r["task_id"]: r for r in read_jsonl(args.off_run / "runs.jsonl")},
        on_runs={r["task_id"]: r for r in read_jsonl(args.on_run / "runs.jsonl")},
        off_turns=load_turn_map(args.off_run), on_turns=load_turn_map(args.on_run),
        off_judges=_load_judges(args.off_judge), on_judges=_load_judges(args.on_judge),
    )
    if args.output_dir is not None:
        out = prepare_empty_output_directory(args.output_dir)
        write_json(out / "comparison.json", result)
    # 控制台输出摘要 + 翻转题清单，完整逐题明细写入 comparison.json。
    print(json.dumps({"summary": result["summary"], "changed_tasks": result["changed_tasks"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
