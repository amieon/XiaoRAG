#!/usr/bin/env python3
"""查看一次评测运行的失败原因：汇总 runs.jsonl 里的 error，并给出首个失败 turn 的细节。

用法:
  .venv\\Scripts\\python.exe scripts\\debug\\diagnose_eval_run.py outputs\\eval\\<run-dir>
  .venv\\Scripts\\python.exe scripts\\debug\\diagnose_eval_run.py outputs\\eval\\<run-dir> --task 000009
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from evaluation.io import read_json, read_jsonl


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run_dir", type=Path)
    p.add_argument("--task", default="", help="只看某个 task_id 的末尾数字，如 000009")
    p.add_argument("--full-turns", action="store_true", help="打印匹配题目的完整 turn JSON")
    return p


def main() -> int:
    args = build_parser().parse_args()
    run_dir = args.run_dir
    if not run_dir.is_dir():
        print(f"目录不存在: {run_dir}")
        print("outputs/eval 下最近修改的目录:")
        eval_dir = ROOT / "outputs/eval"
        for path in sorted(eval_dir.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True)[:8]:
            if path.is_dir():
                print("  ", path.name)
        return 2

    manifest_path = run_dir / "run-manifest.json"
    if manifest_path.is_file():
        manifest = read_json(manifest_path)
        frozen = manifest.get("frozen", {})
        print("== run-manifest ==")
        print("status:", manifest.get("status"), "| error_count:", manifest.get("error_count"))
        print("index_id:", frozen.get("index_id"))
        print("reviewer_max_tokens:", frozen.get("reviewer_max_tokens"),
              "| answer_max_tokens:", frozen.get("answer_max_tokens"),
              "| max_model_tokens:", (frozen.get("chat") or {}).get("max_model_tokens"))

    runs_path = run_dir / "runs.jsonl"
    if not runs_path.is_file():
        print("找不到 runs.jsonl:", runs_path)
        return 2
    runs = read_jsonl(runs_path)
    print(f"\n== runs.jsonl ({len(runs)} 条) ==")
    status_count = Counter(run.get("status") for run in runs)
    print("status 分布:", dict(status_count))

    errors = [run.get("error") for run in runs if run.get("status") == "error"]
    if errors:
        print("\n== error 去重汇总 ==")
        for message, count in Counter(errors).most_common(10):
            print(f"  x{count}: {str(message)[:500]}")

    print("\n== 逐题状态 ==")
    for run in runs:
        task_id = run.get("task_id", "")
        short = task_id.split(":")[-1]
        line = f"{short} {run.get('status')}"
        pred = str(run.get("prediction") or "").replace("\n", " ")[:60]
        if pred:
            line += f" | pred={pred!r}"
        if run.get("error"):
            line += f" | err={str(run['error'])[:160]}"
        print(line)

    # 首个 error 对应的 turn 文件
    turns_dir = run_dir / "turns"
    target_task = None
    if args.task:
        target_task = args.task
    else:
        for run in runs:
            if run.get("status") == "error":
                target_task = str(run.get("task_id", "")).split(":")[-1]
                break
    if target_task and turns_dir.is_dir():
        matches = sorted(turns_dir.glob(f"*{target_task}*.json"))
        print(f"\n== turn 文件（{target_task}）: {[m.name for m in matches]} ==")
        for match in matches[:1]:
            payload = read_json(match)
            if args.full_turns:
                print(json.dumps(payload, ensure_ascii=False, indent=2)[:8000])
            else:
                result = payload.get("result") if isinstance(payload, dict) else payload
                print(json.dumps(result, ensure_ascii=False, indent=2)[:4000] if not isinstance(result, str) else str(payload)[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
