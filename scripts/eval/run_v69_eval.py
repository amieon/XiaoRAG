"""干净基线验证跑批：恢复 v6.8 回答视图口径 + 页码严格解析/范围守卫（无开关参数）。

当前默认代码路径口径（精简 JSON、估算页码保留与页眉回退已按复盘结论移除）：
- 显式页码子句完整解析（修复 "10, 11, and 12" 只锁前两页的问题；实测全库检索差异为 0），并保留范围守卫；
- 页脚页码只写真实页脚标签，无真实标签的行清除全部线性估算（不给模型未核实估算页码）；
- 回答器与审稿器统一使用 model_evidence_row / model_evidence_view，完整保留章节树 title_path，计费与发送同源；
- ANSWER_SYSTEM_PROMPT 等提示词常量完全不变。

默认输出目录为 holdout-v68view-restored（与旧 v6.9 精简 JSON 目录隔离），并与 v6.8（holdout-v68-p0）配对对比。
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "eval"))

import run_holdout100 as hrun  # noqa: E402
import run_ledger_subset_eval as subset_mod  # noqa: E402
from enum_pack_eval_common import (  # noqa: E402
    FULL_MANIFEST, FULL_TASKS, INDEX_DIR, VISION_PAGE_ROOT,
    _flag_value, resolve_default_baseline,
)

V68_BASE_FLAGS = (
    "--v68-scope-page-lock",
    "--v68-footer-page-labels",
    "--v68-aligned-page-images",
    "--v68-ledger-discipline",
)


def build_v69_run_args(
    *, tasks: Path, task_manifest: Path, run_dir: Path, resume: bool,
    model: str = "deepseek-flash", base_url: str = "https://api.deepseek.com/v1",
    enum_page_view_chars: int = 40000, enum_page_max_pages: int = 80,
    v68_image_max_pages: int = 10, reviewer_disable_thinking: bool = False,
    dense_weight: float | None = None,
) -> list[str]:
    extra_args: list[str] = []
    for flag in V68_BASE_FLAGS:
        extra_args.extend([flag, "on"])
    extra_args.extend(["--v68-image-max-pages", str(v68_image_max_pages)])
    if dense_weight is not None:
        extra_args.extend(["--dense-weight", str(dense_weight)])
    run_args = hrun.build_holdout_run_args(
        tasks=tasks, task_manifest=task_manifest, index_dir=INDEX_DIR, run_dir=run_dir,
        vision_page_root=VISION_PAGE_ROOT, arm="improved",
        model=model, base_url=base_url, resume=resume,
        enum_page_boost=True,
        enum_page_view_chars=enum_page_view_chars,
        enum_page_max_pages=enum_page_max_pages,
        extra_args=extra_args,
    )
    assert _flag_value(run_args, "--candidate-ledger") == "on"
    assert _flag_value(run_args, "--retrieval-enumeration-boost") == "on"
    assert _flag_value(run_args, "--enum-page-boost") == "on"
    for flag in V68_BASE_FLAGS:
        assert _flag_value(run_args, flag) == "on"
    assert not any(str(a).startswith("--v69-") for a in run_args)
    if reviewer_disable_thinking:
        run_args = [*run_args, "--reviewer-disable-thinking"]
    return run_args


def resolve_v69_baseline(scope: str) -> tuple[str, Path, Path]:
    tag = "holdout-v68-p0" if scope == "subset" else "holdout-v68-p0-full"
    off = ROOT / f"outputs/eval/mmlong-{tag}-official-flash"
    run = ROOT / f"outputs/eval/mmlong-{tag}-run"
    if (off / "official_summary.json").is_file() and (off / "official_scores.jsonl").is_file():
        return ("v6.8 同 scope 落盘基线", off, run)
    return resolve_default_baseline("v68", scope)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="干净基线（v6.8 回答视图 + 页码严格解析/范围守卫）验证跑批（默认 52 题子集，配对 v6.8 基线）",
    )
    ap.add_argument("--scope", choices=("subset", "full"), default="subset", help="subset=52题子集（默认）；full=全量100题")
    ap.add_argument("--tag", default=None, help="输出标识，默认 holdout-v68view-restored（subset）/ holdout-v68view-restored-full（full）")
    ap.add_argument("--enum-page-view-chars", type=int, default=40000)
    ap.add_argument("--enum-page-max-pages", type=int, default=80)
    ap.add_argument("--v68-image-max-pages", type=int, default=10)
    ap.add_argument("--dense-weight", type=float, default=None,
                    help="可选透传 RRF dense 权重（默认不传=线上 1.0；传 2 时未指定 --tag 会自动加 -dw2 后缀防止覆盖基线目录）")
    ap.add_argument("--baseline-official-dir", type=Path, default=None)
    ap.add_argument("--baseline-run-dir", type=Path, default=None)
    ap.add_argument("--model", default="deepseek-flash")
    ap.add_argument("--base-url", default="https://api.deepseek.com/v1")
    ap.add_argument("--extractor-model", default="deepseek-flash")
    ap.add_argument("--skip-main", action="store_true")
    ap.add_argument("--skip-official", action="store_true")
    ap.add_argument("--reviewer-disable-thinking", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="0 API 预检并打印命令，不发起任何付费调用")
    args = ap.parse_args(argv)

    if args.scope == "subset":
        subset_dir = subset_mod.DEFAULT_SUBSET_DIR
        n_tasks, n_active = subset_mod.build_subset(subset_dir)
        tasks_path = subset_dir / "tasks.jsonl"
        manifest_path = subset_dir / "manifest.json"
    else:
        n_tasks = len(subset_mod.read_jsonl(FULL_TASKS))
        n_active = -1
        tasks_path = FULL_TASKS
        manifest_path = FULL_MANIFEST

    tag = args.tag or ("holdout-v68view-restored" if args.scope == "subset" else "holdout-v68view-restored-full")
    if args.dense_weight is not None and not args.tag:
        tag = f"{tag}-dw{args.dense_weight:g}"
    run_dir = ROOT / f"outputs/eval/mmlong-{tag}-run"
    score_dir = ROOT / f"outputs/eval/mmlong-{tag}-score"
    official_dir = ROOT / f"outputs/eval/mmlong-{tag}-official-flash"
    cmp_dir = ROOT / f"outputs/eval/mmlong-{tag}-comparison"

    if args.baseline_official_dir is not None:
        base_label = "自定义基准"
        base_off_dir = args.baseline_official_dir
        base_run_dir = args.baseline_run_dir
    else:
        base_label, base_off_dir, base_run_dir = resolve_v69_baseline(args.scope)

    preflight = hrun.preflight(
        tasks=tasks_path, task_manifest=manifest_path, index_dir=INDEX_DIR,
        model_dir=ROOT / "models/bge-m3", vision_page_root=VISION_PAGE_ROOT,
        dry_run=(args.dry_run or args.skip_main),
    )
    expected = int(preflight.get("task_count") or n_tasks)
    if expected != n_tasks:
        raise RuntimeError(f"preflight_task_count_mismatch:{expected}!={n_tasks}")

    print("=== 干净基线（v6.8 完整 title_path 回答视图与真实页脚标签 + 页码完整解析与范围守卫）===")
    print(f"  scope: {args.scope}（{n_tasks} 题" + (f"，其中意图可激活 {n_active} 题）" if n_active >= 0 else "）"))
    print(f"  run_dir: {run_dir.relative_to(ROOT)}")
    print(f"  默认配对基准: {base_label}（{base_off_dir.relative_to(ROOT) if base_off_dir else None}）")

    completed = hrun.is_main_run_completed(run_dir, n_tasks)
    use_resume = (run_dir / "runs.jsonl").is_file() and not completed

    run_args = build_v69_run_args(
        tasks=tasks_path, task_manifest=manifest_path, run_dir=run_dir,
        resume=use_resume, model=args.model, base_url=args.base_url,
        enum_page_view_chars=args.enum_page_view_chars,
        enum_page_max_pages=args.enum_page_max_pages,
        v68_image_max_pages=args.v68_image_max_pages,
        reviewer_disable_thinking=args.reviewer_disable_thinking,
        dense_weight=args.dense_weight,
    )

    python = Path(sys.executable).resolve()
    if args.skip_main:
        print("\n[1. 主跑] --skip-main 指定跳过。")
    elif completed:
        print(f"\n[1. 主跑] 已完成 {n_tasks}/{n_tasks}，跳过主跑模型调用：{run_dir}")
        if args.dry_run:
            hrun._run_step(python, run_args, dry_run=True, label="1. 主跑命令预览（已完成未执行）")
    else:
        print(f"\n[1. 主跑] 将{'前缀续跑' if use_resume else '全新开始'}：{run_dir}")
        hrun._run_step(python, run_args, dry_run=args.dry_run, label="1. 主跑（v6.9，付费 API，支持中断同命令续跑）")
        if not args.dry_run and not hrun.is_main_run_completed(run_dir, n_tasks):
            print("v6.9 主跑未全部完成，请检查报错后用相同命令续跑；已停止后续步骤避免浪费抽取器费用。")
            return 2

    if not args.dry_run and not args.skip_main and (score_dir / "scores.jsonl").is_file():
        print(f"\n[2. 本地离线评分] 已存在 scores.jsonl，跳过：{score_dir}")
    else:
        hrun._run_step(
            python,
            [
                str(ROOT / "scripts/eval/score_run.py"),
                "--tasks", str(tasks_path), "--task-manifest", str(manifest_path),
                "--runs", str(run_dir / "runs.jsonl"), "--output-dir", str(score_dir), "--top-k", "10",
            ],
            dry_run=args.dry_run, label="2. 本地离线评分（v6.9，0 API）",
        )

    if not args.skip_official:
        hrun._run_step(
            python,
            [
                str(ROOT / "scripts/eval/score_official_mmlong.py"),
                "--tasks", str(tasks_path), "--task-manifest", str(manifest_path),
                "--runs", str(run_dir / "runs.jsonl"), "--output-dir", str(official_dir),
                "--base-url", args.base_url, "--model", args.extractor_model, "--resume",
            ],
            dry_run=args.dry_run, label=f"3. 官方规则评分（v6.9，抽取器 {args.extractor_model}，带缓存 resume）",
        )
        if not args.dry_run:
            hrun.write_standalone_or_ab_report(
                arm_label="v6.9", new_official_dir=official_dir, new_run_dir=run_dir,
                baseline_official_dir=base_off_dir if (base_off_dir and (base_off_dir / "official_summary.json").is_file()) else None,
                baseline_run_dir=base_run_dir, output_dir=cmp_dir,
            )

    print(f"\nv6.9 流程结束。对比报告目录：{cmp_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
