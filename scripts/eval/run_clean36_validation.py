#!/usr/bin/env python3
"""一键运行 36 题干净提示词诊断实验（纯 Python subprocess，不依赖 .ps1 签名策略）。

流程（全部自动断点保护，绝不重复扣已完成任务的费用）：
1. 子集不存在时离线生成（0 API）；主跑配置与 v3 完全一致，仅启用新的干净评测契约与紧凑视图；
2. 本地规则分 score_run.py（0 API）；
3. 官方抽取提示词 + 官方 eval_score 规则评分 score_official_mmlong.py（复用 deepseek-flash 抽取器，始终带 --resume 缓存）；
4. 离线对比 v3 在同一 36 题上的官方分（compare_official_subsets.py，0 API）。

默认 --view-filter-mode strict 与 v3 一致，用于单独观察提示词/视图紧凑化效果；也可显式传 conservative_append。
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime

ROOT = Path(__file__).resolve().parents[2]
PY = ROOT / ".venv" / "Scripts" / "python.exe"
PY_BIN = str(PY if PY.is_file() else Path(sys.executable))


def run_step(cmd: list[str], *, dry_run: bool) -> None:
    print("\n>>>", subprocess.list2cmdline(cmd), flush=True)
    if dry_run:
        return
    subprocess.run(cmd, cwd=str(ROOT), check=True)


def fresh_dir(base: Path, *, dry_run: bool) -> Path:
    if not base.exists() or not any(base.iterdir()):
        return base
    alt = Path(f"{base}-{datetime.now().strftime('%Y%m%d-%H%M%S')}")
    print(f"[info] 目录已存在，改用新目录避免覆盖: {alt}", flush=True)
    return alt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="v1", help="输出目录标签；改标签可另开一套目录")
    parser.add_argument("--subset-dir", type=Path, default=Path("outputs/eval/mmlong-clean-contract36-v1"))
    parser.add_argument("--base-url", default="https://api.deepseek.com/v1")
    parser.add_argument("--model", default="deepseek-flash")
    parser.add_argument("--extractor-model", default="deepseek-flash", help="官方抽取器模型；建议与 v3 基线同为 deepseek-flash 保证同口径")
    parser.add_argument("--view-filter-mode", choices=("strict", "conservative_append"), default="strict")
    parser.add_argument("--resume", action="store_true", help="主跑存在未完成前缀 runs.jsonl 时允许断点续跑")
    parser.add_argument("--dry-run", action="store_true", help="只打印将要执行的命令，不调用任何 API")
    args = parser.parse_args()

    subset_dir = args.subset_dir
    run_dir = Path(f"outputs/eval/mmlong-clean36-run-{args.tag}")
    score_dir = Path(f"outputs/eval/mmlong-clean36-score-{args.tag}")
    official_dir = Path(f"outputs/eval/mmlong-clean36-official-flash-{args.tag}")
    cmp_dir = fresh_dir(Path(f"outputs/eval/mmlong-clean36-compare-{args.tag}"), dry_run=args.dry_run)

    # ---- 0. 离线预检与子集准备 ----
    required = [
        Path("var/mmlong-exp-116-bgem3/unit-index"),
        Path("var/mmlong-exp-116-v2/parsed/documents"),
        Path("models/bge-m3"),
    ]
    if args.extractor_model == "deepseek-flash":
        # 与 v3 官方基线对比必须确认基线文件在
        required.append(Path("outputs/eval/mmlong-v3-official-ext-flash-v1/official_scores.jsonl"))
    for p in required:
        if not p.exists():
            raise SystemExit(f"预检失败，缺少路径: {p}")

    if not (subset_dir / "manifest.json").is_file():
        build_cmd = [
            PY_BIN, "scripts/eval/build_clean_contract36_subset.py",
            "--output-dir", str(subset_dir),
        ]
        run_step(build_cmd, dry_run=args.dry_run)
    if not args.dry_run:
        manifest = json.loads((subset_dir / "manifest.json").read_text(encoding="utf-8"))
        import hashlib
        actual = hashlib.sha256((subset_dir / "tasks.jsonl").read_bytes()).hexdigest()
        if manifest.get("task_set_sha256") != actual:
            raise SystemExit("预检失败：子集 task_set_sha256 不匹配")

    key_set = bool(os.environ.get("XIAORAG_LLM_API_KEY"))
    if not args.dry_run and not key_set:
        raise SystemExit("预检失败：当前终端未设置环境变量 XIAORAG_LLM_API_KEY。请先在 PowerShell 执行 $env:XIAORAG_LLM_API_KEY='你的key'")

    # ---- 1. 主跑（默认 strict，与 v3 参数完全对齐） ----
    run_manifest_path = run_dir / "run-manifest.json"
    main_done = False
    if run_manifest_path.is_file():
        rm = json.loads(run_manifest_path.read_text(encoding="utf-8"))
        if rm.get("status") == "completed" and int(rm.get("completed_tasks", 0)) == 36:
            main_done = True

    run_args = [
        PY_BIN, "scripts/eval/run_xiaorag.py",
        "--tasks", str(subset_dir / "tasks.jsonl"),
        "--task-manifest", str(subset_dir / "manifest.json"),
        "--index", "var/mmlong-exp-116-bgem3/unit-index",
        "--output-dir", str(run_dir),
        "--retrieval-backend", "local_hybrid",
        "--principal", "group:engineering",
        "--accept-quality", "unknown",
        "--base-url", args.base_url, "--model", args.model, "--timeout", "180",
        "--max-replan-rounds", "1", "--max-refill-rounds", "2",
        "--max-top-k", "10", "--max-candidate-k", "50",
        "--max-context-budget-chars", "20000",
        "--max-model-calls", "24", "--max-model-tokens", "300000",
        "--max-search-calls", "24", "--evidence-view-chars", "20000",
        "--planner-max-tokens", "2400", "--reviewer-max-tokens", "16384", "--answer-max-tokens", "8192",
        "--direct-plan", "--concise-answers",
        "--vision-final-open", "--vision-page-root", "var/mmlong-exp-116-v2/parsed/documents",
        "--vision-max-crops", "4", "--vision-max-pages", "2",
        "--vision-cascade-mode", "b", "--vision-cascade-max-images", "10",
        "--vision-cascade-max-calls", "24", "--vision-cascade-max-verifier-calls", "2",
        "--vision-cascade-max-tokens", "1600", "--vision-cascade-unresolved", "keep_original",
        "--neighbor-expansion", "auto",
        "--evidence-synthesis", "off", "--evidence-synthesis-max-tokens", "1600",
        "--answer-context-page-delivery", "conservative_append",
        "--answer-view-filter-mode", args.view_filter_mode,
    ]

    if main_done:
        print(f"[info] 主跑已完成 36/36，直接复用 {run_dir}，绝不重复调用主跑 API。", flush=True)
    else:
        partial = (run_dir / "runs.jsonl").is_file()
        if partial and not args.resume and not args.dry_run:
            raise SystemExit(
                f"预检停止（未扣费）：{run_dir} 已有未完成的 runs.jsonl。\n"
                f"请确认续跑后加 --resume 重跑同一命令（已完成题不重复扣费）；或加 --tag v2 另起新目录。"
            )
        if partial and args.resume:
            run_args.append("--resume")
        run_step(run_args, dry_run=args.dry_run)

    # ---- 2. 本地规则分（0 API） ----
    score_done = (score_dir / "scores.jsonl").is_file()
    if not score_done:
        target_score = fresh_dir(score_dir, dry_run=args.dry_run)
        run_step([
            PY_BIN, "scripts/eval/score_run.py",
            "--tasks", str(subset_dir / "tasks.jsonl"),
            "--task-manifest", str(subset_dir / "manifest.json"),
            "--runs", str(run_dir / "runs.jsonl"),
            "--output-dir", str(target_score), "--top-k", "10",
        ], dry_run=args.dry_run)
    else:
        print(f"[info] 本地评分已存在，跳过: {score_dir}", flush=True)

    # ---- 3. 官方抽取 + 规则评分（小额 API，--resume 缓存防重扣） ----
    official_args = [
        PY_BIN, "scripts/eval/score_official_mmlong.py",
        "--tasks", str(subset_dir / "tasks.jsonl"),
        "--task-manifest", str(subset_dir / "manifest.json"),
        "--runs", str(run_dir / "runs.jsonl"),
        "--output-dir", str(official_dir),
        "--base-url", args.base_url, "--model", args.extractor_model,
        "--resume",
    ]
    run_step(official_args, dry_run=args.dry_run)

    # ---- 4. 离线对比 v3 基线（0 API） ----
    run_step([
        PY_BIN, "scripts/eval/compare_official_subsets.py",
        "--tasks", str(subset_dir / "tasks.jsonl"),
        "--selection", str(subset_dir / "selection.json"),
        "--baseline-official-dir", "outputs/eval/mmlong-v3-official-ext-flash-v1",
        "--new-official-dir", str(official_dir),
        "--new-run-dir", str(run_dir),
        "--output-dir", str(cmp_dir),
    ], dry_run=args.dry_run)
    print(f"\n[done] 对比报告将保存在: {cmp_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
