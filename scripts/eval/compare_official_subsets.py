#!/usr/bin/env python3
"""离线对比两套 score_official_mmlong.py 产物在同一子集上的官方规则分（0 API）。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from evaluation.io import prepare_empty_output_directory, read_jsonl, write_json, write_jsonl  # noqa: E402


def _stratum_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if not n:
        return {}
    return {
        "n": n,
        "score_mean": round(sum(float(r["score"]) for r in rows) / n, 4),
        "full_score": sum(1 for r in rows if float(r["score"]) == 1.0),
        "full_score_rate": round(sum(1 for r in rows if float(r["score"]) == 1.0) / n, 4),
        "score_gt0": sum(1 for r in rows if float(r["score"]) > 0),
        "pred_not_answerable": sum(1 for r in rows if r["pred"] == "Not answerable"),
        "pred_not_answerable_rate": round(sum(1 for r in rows if r["pred"] == "Not answerable") / n, 4),
        "pred_fail_to_answer": sum(1 for r in rows if r["pred"] == "Fail to answer"),
    }


def build_comparison(
    tasks: list[dict[str, Any]], strata: dict[str, str],
    baseline_official: dict[str, dict[str, Any]], new_official: dict[str, dict[str, Any]],
    new_runs: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    tids = [t["task_id"] for t in tasks]
    names = sorted(set(strata.values()))
    summary_groups: dict[str, Any] = {}
    for group in [*names, "__all__"]:
        group_tids = tids if group == "__all__" else [tid for tid in tids if strata[tid] == group]
        old_rows = [baseline_official[t] for t in group_tids]
        new_rows = [new_official[t] for t in group_tids]
        wins = sum(1 for t in group_tids if float(new_official[t]["score"]) > float(baseline_official[t]["score"]))
        losses = sum(1 for t in group_tids if float(new_official[t]["score"]) < float(baseline_official[t]["score"]))
        summary_groups[group] = {
            "baseline": _stratum_stats(old_rows),
            "new": _stratum_stats(new_rows),
            "score_mean_delta": round(
                sum(float(r["score"]) for r in new_rows) / len(group_tids)
                - sum(float(r["score"]) for r in old_rows) / len(group_tids), 4,
            ),
            "score_wins": wins, "score_losses": losses,
        }

    flips = []
    for t in tasks:
        tid = t["task_id"]
        b, n = baseline_official[tid], new_official[tid]
        delta = round(float(n["score"]) - float(b["score"]), 4)
        run = (new_runs or {}).get(tid, {})
        flips.append({
            "task_id": tid,
            "short_id": tid.split(":")[-1],
            "stratum": strata.get(tid, "unknown"),
            "question": t.get("question", ""),
            "gold_answer": n.get("answer"),
            "baseline_score": float(b["score"]), "new_score": float(n["score"]), "delta": delta,
            "baseline_pred": b.get("pred"), "new_pred": n.get("pred"),
            "new_run_status": run.get("status"),
            "new_prediction": (run.get("prediction") or "")[:500],
        })
    flips.sort(key=lambda r: (r["delta"], r["short_id"]))
    return {"schema_version": "official-subset-comparison.v1", "groups": summary_groups, "tasks": flips}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True, help="子集目录下的 selection.json")
    parser.add_argument("--baseline-official-dir", type=Path, required=True)
    parser.add_argument("--new-official-dir", type=Path, required=True)
    parser.add_argument("--new-run-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    tasks = read_jsonl(args.tasks)
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    strata = selection.get("strata")
    if not isinstance(strata, dict) or not strata:
        # lite20 之类只有 task_ids 的 selection.json 没有分层：整体作为一个组比较，不该 KeyError。
        strata = {str(t["task_id"]): "unstratified" for t in tasks}
    baseline = {r["task_id"]: r for r in read_jsonl(args.baseline_official_dir / "official_scores.jsonl")}
    new = {r["task_id"]: r for r in read_jsonl(args.new_official_dir / "official_scores.jsonl")}
    missing = [t["task_id"] for t in tasks if t["task_id"] not in baseline or t["task_id"] not in new]
    if missing:
        raise ValueError(f"official_scores_missing_subset_tasks:{missing[:5]}")
    new_runs = None
    if args.new_run_dir and (args.new_run_dir / "runs.jsonl").is_file():
        new_runs = {r["task_id"]: r for r in read_jsonl(args.new_run_dir / "runs.jsonl")}

    result = build_comparison(tasks, strata, baseline, new, new_runs)
    prepare_empty_output_directory(args.output_dir)
    write_json(args.output_dir / "summary.json", {k: v for k, v in result.items() if k != "tasks"})
    write_jsonl(args.output_dir / "task_flips.jsonl", result["tasks"])

    lines = ["# 干净提示词契约 36 题前后对比（官方规则分，同抽取器）", "", "| 分组 | 题数 | 基线均分→新均分 | 满分(基线→新) | 非零得分(基线→新) | Not answerable(基线→新) | 净胜题数 |", "|---|---:|---:|---:|---:|---:|---:|"]
    for group, stats in result["groups"].items():
        b, n = stats["baseline"], stats["new"]
        label = {"__all__": "整体子集", "false_refusal": "A 误拒可回答组", "una_calibration": "B UNA 校准组", "format_loss": "C 格式损失组"}.get(group, group)
        lines.append(
            f"| {label} | {b['n']} | {b['score_mean']:.3f} → {n['score_mean']:.3f}（{stats['score_mean_delta']:+.3f}） "
            f"| {b['full_score']} → {n['full_score']} | {b['score_gt0']} → {n['score_gt0']} "
            f"| {b['pred_not_answerable']} → {n['pred_not_answerable']} | {stats['score_wins']} 胜 {stats['score_losses']} 负 |"
        )
    (args.output_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(result["groups"], ensure_ascii=False, indent=2))
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
