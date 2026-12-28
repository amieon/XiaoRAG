"""v6.6 与 v6.7 对称跑批公共逻辑：同一 improved 底座，唯一差异是 v6.7 开关 enum_page_boost。

设计目标：
- v6.6 臂：纯净 v6.6（candidate-ledger on + retrieval-enumeration-boost on，enum-page-boost 强制 off）。
- v6.7 臂：在完全相同的 v6.6 参数之上只打开 --enum-page-boost on（kNN 页序扩展 + 最终视图整页原子装填）。
- 默认跑 52 题高信号子集（List/Integer 全集 ∪ ledger 意图可触达全集，省钱且覆盖机制触达面）；
  --scope full 切到全量 Holdout-100。支持中断后同命令续跑与 --dry-run 0 API 预检。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "eval"))

import run_holdout100 as hrun  # noqa: E402
import run_ledger_subset_eval as subset_mod  # noqa: E402

INDEX_DIR = ROOT / "var/mmlong-holdout100/unit-index"
VISION_PAGE_ROOT = ROOT / "var/mmlong-holdout100/parsed/documents"
FULL_TASKS = ROOT / "outputs/eval/mmlong-holdout100/tasks.jsonl"
FULL_MANIFEST = ROOT / "outputs/eval/mmlong-holdout100/manifest.json"

V63_OFFICIAL_DIR = ROOT / "outputs/eval/mmlong-holdout-v63-improved-official-flash"
V63_RUN_DIR = ROOT / "outputs/eval/mmlong-holdout-v63-improved-run"

V66_DEFAULT_TAG = "holdout-v66-clean"
# 默认 tag 区分「仅 List 激活」修复版，避免与首轮全枚举激活的 holdout-v67-page-boost 目录混淆。
V67_DEFAULT_TAG = "holdout-v67-listonly"
V68_DEFAULT_TAG = "holdout-v68-p0"


def _flag_value(args: list[str], flag: str) -> str:
    idx = args.index(flag)
    return args[idx + 1]


def build_pack_run_args(
    *, version: str, tasks: Path, task_manifest: Path, run_dir: Path,
    resume: bool, model: str = "deepseek-flash", base_url: str = "https://api.deepseek.com/v1",
    enum_page_view_chars: int = 40000, enum_page_max_pages: int = 80,
    reviewer_disable_thinking: bool = False, v68_image_max_pages: int = 10,
) -> list[str]:
    if version not in {"v66", "v67", "v68"}:
        raise ValueError(f"pack_version_invalid:{version}")
    extra_args: list[str] = []
    if version == "v68":
        # v6.8 = v6.7-listonly 整页底座 + 四个独立通用模块全开（页码锁定/真实页脚页码/图文对齐交付/笔记本纪律与线索卡）。
        extra_args = [
            "--v68-scope-page-lock", "on",
            "--v68-footer-page-labels", "on",
            "--v68-aligned-page-images", "on",
            "--v68-ledger-discipline", "on",
            "--v68-image-max-pages", str(v68_image_max_pages),
        ]
    run_args = hrun.build_holdout_run_args(
        tasks=tasks, task_manifest=task_manifest, index_dir=INDEX_DIR, run_dir=run_dir,
        vision_page_root=VISION_PAGE_ROOT, arm="improved",
        model=model, base_url=base_url, resume=resume,
        enum_page_boost=(version in {"v67", "v68"}),
        enum_page_view_chars=enum_page_view_chars,
        enum_page_max_pages=enum_page_max_pages,
        extra_args=extra_args,
    )
    # 归因硬断言：两臂共享底座完全一致，唯一预期差异为 --enum-page-boost。
    assert _flag_value(run_args, "--candidate-ledger") == "on"
    assert _flag_value(run_args, "--retrieval-enumeration-boost") == "on"
    expected_page = "off" if version == "v66" else "on"
    assert _flag_value(run_args, "--enum-page-boost") == expected_page
    if version == "v68":
        for flag in ("--v68-scope-page-lock", "--v68-footer-page-labels", "--v68-aligned-page-images", "--v68-ledger-discipline"):
            assert _flag_value(run_args, flag) == "on"
    if reviewer_disable_thinking:
        run_args = [*run_args, "--reviewer-disable-thinking"]
    return run_args


def resolve_default_baseline(version: str, scope: str) -> tuple[str, Path, Path]:
    """v6.6 默认配 v6.3；v6.7 优先配 v6.6；v6.8 优先配 v6.7-listonly，未出分则逐级回退。"""
    if version == "v68":
        v67_tag = V67_DEFAULT_TAG if scope == "subset" else "holdout-v67-full"
        v67_off = ROOT / f"outputs/eval/mmlong-{v67_tag}-official-flash"
        v67_run = ROOT / f"outputs/eval/mmlong-{v67_tag}-run"
        if (v67_off / "official_summary.json").is_file() and (v67_off / "official_scores.jsonl").is_file():
            return ("v6.7-listonly 同 scope 对照臂", v67_off, v67_run)
    if version in {"v67", "v68"}:
        v66_tag = V66_DEFAULT_TAG if scope == "subset" else "holdout-v66-full"
        v66_off = ROOT / f"outputs/eval/mmlong-{v66_tag}-official-flash"
        v66_run = ROOT / f"outputs/eval/mmlong-{v66_tag}-run"
        if (v66_off / "official_summary.json").is_file() and (v66_off / "official_scores.jsonl").is_file():
            return ("v6.6 同 scope 对照臂", v66_off, v66_run)
    return ("v6.3 improved 基准", V63_OFFICIAL_DIR, V63_RUN_DIR)


def run_pack(version: str, argv: list[str] | None = None) -> int:
    default_tag = {"v66": V66_DEFAULT_TAG, "v67": V67_DEFAULT_TAG, "v68": V68_DEFAULT_TAG}[version]
    ap = argparse.ArgumentParser(
        description=f"{version.upper()} 验证跑批（默认 52 题高信号子集；--scope full 跑全量 Holdout-100）",
    )
    ap.add_argument("--scope", choices=("subset", "full"), default="subset", help="subset=52题子集（默认）；full=全量100题")
    ap.add_argument("--tag", default=None, help="输出标识，生成 outputs/eval/mmlong-<tag>-{run,score,official-flash,comparison}")
    ap.add_argument("--enum-page-view-chars", type=int, default=40000, help="v6.7 枚举题最终视图字符预算（默认 40000；v6.6 忽略）")
    ap.add_argument("--enum-page-max-pages", type=int, default=80, help="v6.7 最多候选页数（默认 80）")
    ap.add_argument("--v68-image-max-pages", type=int, default=10, help="v6.8 同步交付页原图的最大页数上限（默认 10）")
    ap.add_argument("--baseline-official-dir", type=Path, default=None, help="自定义配对基准 official 目录（含 official_summary.json）")
    ap.add_argument("--baseline-run-dir", type=Path, default=None, help="自定义配对基准 run 目录")
    ap.add_argument("--model", default="deepseek-flash")
    ap.add_argument("--base-url", default="https://api.deepseek.com/v1")
    ap.add_argument("--extractor-model", default="deepseek-flash")
    ap.add_argument("--skip-main", action="store_true", help="跳过主跑，只对已有 runs.jsonl 重跑评分与报告")
    ap.add_argument("--skip-official", action="store_true", help="跳过官方规则抽取评分（只跑本地 0 API 评分）")
    ap.add_argument("--reviewer-disable-thinking", action="store_true", help="额外给主跑加 --reviewer-disable-thinking")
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

    if args.tag:
        tag = args.tag
    else:
        if args.scope == "subset":
            tag = default_tag
        else:
            tag = {"v66": "holdout-v66-full", "v67": "holdout-v67-full", "v68": "holdout-v68-p0-full"}[version]

    run_dir = ROOT / f"outputs/eval/mmlong-{tag}-run"
    score_dir = ROOT / f"outputs/eval/mmlong-{tag}-score"
    official_dir = ROOT / f"outputs/eval/mmlong-{tag}-official-flash"
    cmp_dir = ROOT / f"outputs/eval/mmlong-{tag}-comparison"

    if args.baseline_official_dir is not None:
        base_label = "自定义基准"
        base_off_dir = args.baseline_official_dir
        base_run_dir = args.baseline_run_dir
    else:
        base_label, base_off_dir, base_run_dir = resolve_default_baseline(version, args.scope)

    preflight = hrun.preflight(
        tasks=tasks_path, task_manifest=manifest_path, index_dir=INDEX_DIR,
        model_dir=ROOT / "models/bge-m3", vision_page_root=VISION_PAGE_ROOT,
        dry_run=(args.dry_run or args.skip_main),
    )

    expected = int(preflight.get("task_count") or n_tasks)
    if expected != n_tasks:
        raise RuntimeError(f"preflight_task_count_mismatch:{expected}!={n_tasks}")

    label = {
        "v66": "v6.6（纯净枚举预算装满+父块补全+拒答核对）",
        "v67": "v6.7（在 v6.6 基础上开启 List 限定 kNN 页序扩展+整页原子装填）",
        "v68": "v6.8（在 v6.7-listonly 上叠加：页码锁定 + 真实页脚页码 + 图文同页对齐交付 + 候选纪律与 unsure 线索卡）",
    }[version]
    print(f"=== {label} ===")
    print(f"  scope: {args.scope}（{n_tasks} 题" + (f"，其中意图可激活 {n_active} 题）" if n_active >= 0 else "）"))
    print(f"  run_dir: {run_dir.relative_to(ROOT)}")
    print(f"  默认配对基准: {base_label}（{base_off_dir.relative_to(ROOT) if base_off_dir else None}）")

    completed = hrun.is_main_run_completed(run_dir, n_tasks)
    use_resume = (run_dir / "runs.jsonl").is_file() and not completed

    run_args = build_pack_run_args(
        version=version, tasks=tasks_path, task_manifest=manifest_path, run_dir=run_dir,
        resume=use_resume, model=args.model, base_url=args.base_url,
        enum_page_view_chars=args.enum_page_view_chars, enum_page_max_pages=args.enum_page_max_pages,
        reviewer_disable_thinking=args.reviewer_disable_thinking,
        v68_image_max_pages=args.v68_image_max_pages,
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
        hrun._run_step(python, run_args, dry_run=args.dry_run, label=f"1. 主跑（{version}，付费 API，支持中断同命令续跑）")
        if not args.dry_run and not hrun.is_main_run_completed(run_dir, n_tasks):
            print(f"{version} 主跑未全部完成，请检查报错后用相同命令续跑；已停止后续步骤避免浪费抽取器费用。")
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
            dry_run=args.dry_run, label=f"2. 本地离线评分（{version}，0 API）",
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
            dry_run=args.dry_run, label=f"3. 官方规则评分（{version}，抽取器 {args.extractor_model}，带缓存 resume）",
        )
        if not args.dry_run:
            hrun.write_standalone_or_ab_report(
                arm_label=version, new_official_dir=official_dir, new_run_dir=run_dir,
                baseline_official_dir=base_off_dir if (base_off_dir and (base_off_dir / "official_summary.json").is_file()) else None,
                baseline_run_dir=base_run_dir, output_dir=cmp_dir,
            )
            if base_off_dir is not None and not (base_off_dir / "official_summary.json").is_file():
                print(f"\n提示：配对基准目录尚无 official_summary.json（{base_off_dir}），本次仅输出单臂汇总。")
                print(f"若需补配对，跑完基准后用 --baseline-official-dir 指定再执行 --skip-main 即可。")

    print(f"\n{version.upper()} 流程结束。对比报告目录：{cmp_dir}")
    return 0
