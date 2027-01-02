"""v7 集大成版在老 116 题（exp-116）上的在线评测脚本（与 v1~v6.3 同题集、同索引、同模型、同官方评分器）。

v7 默认配方（只叠加有正收益证据的组件，剔除实测负优化）：
1. 底座：best_scope（v68view-scope 满配参数，含 v6.3 全套 + v6.4 全量清单保护 + candidate_ledger
   + retrieval_enumeration_boost + enum_page_boost(40k/80页) + v6.8 四模块）；
2. 剔除 search_scope（065f185 引入，52 题实测 70.51%→62.82% 跌 7.69pp）：传 --search-scope-boost off，
   精确回退 ac04524（70.51% 版本）原生枚举分支；
3. 融合核：quantile_linear（离线 657 陌生题找齐 +16，McNemar p=0.0113，macro p=0.0264；跨 5 个 embedding 5/5 净增；
   在线 new100 Acc +3.01pp、Token -3.53%）；
4. 视图装填：--context-view-content-page-cap 1（离线 657 题原生视图口径 QL 找齐 443→463，+20/-0，p=2e-6，
   字符数变化约 0.02% 几乎不增加 Token；纯非点名正文顺序重排，不影响整页原子装填）；
5. 审稿答案视觉补交付（63f5460）：保持默认开启（把审稿 answer_evidence_ids 引用图表行漏发的局部 crop 补给回答器，
   0 额外 LLM 调用、不增删文本证据），补发图计数可用 --visual-answer-crop-delivery off 关闭做消融；
6. Embedding 保持 bge-m3（5 个向量模型混合检索 QL 对比中 bge-m3 找齐 466 全场第一），重排器保持关闭
   （8 组实测无一显著为正且慢 20~500 倍），不启用 DocAtlas / ready_page_fill / 精简 JSON 等已证负收益逻辑。

用法（PowerShell，项目根目录）：
  # 0 API 预检（不花钱，随时可跑）：
  .\\.venv\\Scripts\\python.exe scripts\\eval\\run_v7_exp116.py --dry-run
  # 正式跑 v7（默认输出 outputs/eval/v7-full-exp116-run 与 -official-flash）：
  .\\.venv\\Scripts\\python.exe scripts\\eval\\run_v7_exp116.py
  # 中断后续跑：同命令（会自动检测已有 run-manifest 并 --resume）
  # v7.1（P0-1 视图非点名补位 max_extra=50 纯预算填充 + P0-2 数值尾括号剥离）：
  .\\.venv\\Scripts\\python.exe scripts\\eval\\run_v7_exp116.py --preset v71 --dry-run
  .\\.venv\\Scripts\\python.exe scripts\\eval\\run_v7_exp116.py --preset v71
  # v8（在 v7 基础上开启审稿条件门控 review_condition_gate=on，叠加内建 Final Open 开图误吞补漏修复与 E 条 million 后缀保留，G 条回滚 v7 原版）：
  .\\.venv\\Scripts\\python.exe scripts\\eval\\run_v7_exp116.py --preset v8 --dry-run
  .\\.venv\\Scripts\\python.exe scripts\\eval\\run_v7_exp116.py --preset v8
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/eval"))

from run_qlinear_main import _scan_run_errors, write_sliced_inputs  # noqa: E402
from run_fusion_ab30 import load_official_scores, load_token_usage  # noqa: E402
import run_holdout100 as hrun  # noqa: E402

KERNEL_CHOICES = ("quantile_linear", "rrf", "exp_decay")

# 与 mmlong-holdout-v68view-scope（52 题 70.51%）逐键核对一致的 v6.8 四模块参数
V68_FULL_FLAGS = [
    "--v68-scope-page-lock", "on",
    "--v68-footer-page-labels", "on",
    "--v68-aligned-page-images", "on",
    "--v68-ledger-discipline", "on",
    "--v68-image-max-pages", "10",
]


def preset_116_paths() -> dict[str, Path]:
    return {
        "tasks": ROOT / "outputs/eval/mmlong-exp-116/tasks.jsonl",
        "manifest": ROOT / "outputs/eval/mmlong-exp-116/manifest.json",
        "index": ROOT / "var/mmlong-exp-116-v4-hfix/unit-index",
        "vision_page_root": ROOT / "var/mmlong-exp-116-v2/parsed/documents",
    }


def build_v7_run_cmd(
    *, tasks: Path, task_manifest: Path, index_dir: Path, run_dir: Path,
    vision_page_root: Path, base_url: str, model: str, api_key_env: str,
    fusion_kernel: str = "quantile_linear", content_page_cap: int = 1,
    search_scope_boost: bool = False, visual_answer_crop_delivery: bool = True,
    answer_view_filter_max_extra: int = 8,
    review_condition_gate: bool = False,
    resume: bool = False,
) -> list[str]:
    if type(answer_view_filter_max_extra) is not int or not 0 <= answer_view_filter_max_extra <= 50:
        raise ValueError("answer_view_filter_max_extra_invalid")
    extra = [
        *V68_FULL_FLAGS,
        "--fusion-kernel", fusion_kernel,
        "--search-scope-boost", "on" if search_scope_boost else "off",
        "--visual-answer-crop-delivery", "on" if visual_answer_crop_delivery else "off",
        "--api-key-env", api_key_env,
    ]
    if content_page_cap > 0:
        extra += ["--context-view-content-page-cap", str(content_page_cap)]
    if answer_view_filter_max_extra != 8:
        # hrun 基础参数里写死了 8，extra_args 追加在末尾，argparse 同名参数取最后一次出现值，故精确覆盖为指定值。
        extra += ["--answer-view-filter-max-extra", str(answer_view_filter_max_extra)]
    if review_condition_gate:
        extra += ["--review-condition-gate", "on"]
    raw = hrun.build_holdout_run_args(
        tasks=tasks, task_manifest=task_manifest, index_dir=index_dir, run_dir=run_dir,
        vision_page_root=vision_page_root, arm="improved", model=model, base_url=base_url,
        resume=resume, enum_page_boost=True, enum_page_view_chars=40000, enum_page_max_pages=80,
        extra_args=extra,
    )
    return [sys.executable, *raw]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p = preset_116_paths()
    ap.add_argument("--tasks", type=Path, default=p["tasks"])
    ap.add_argument("--task-manifest", type=Path, default=p["manifest"])
    ap.add_argument("--index", type=Path, default=p["index"])
    ap.add_argument("--vision-page-root", type=Path, default=p["vision_page_root"])
    ap.add_argument("--preset", choices=("v7", "v71", "v8"), default="v7",
                    help="v7=历史 v7 原样复现（max_extra=8，默认 tag v7-full-exp116）；"
                         "v71=v7 + 非点名补位纯预算填充 max_extra=50（默认 tag v71-full-exp116）；"
                         "v8=v7 + 条件门控 review_condition_gate=on + 内建开图误吞补漏与 E 条 million（默认 tag v8-full-exp116）")
    ap.add_argument("--tag", default=None,
                    help="运行标识（决定输出目录名与续跑身份）；默认随 --preset 取 v7-full-exp116 / v71-full-exp116 / v8-full-exp116")
    ap.add_argument("--review-condition-gate", choices=("off", "on"), default=None,
                    help="审稿条件门控开关；默认随 --preset（v8 默认 on，v7/v71 默认 off），可显式覆盖做消融")
    ap.add_argument("--max-extra", type=int, default=None,
                    help="conservative_append 非点名补位条数上限（0~50），默认随 --preset 取 8 或 50")
    ap.add_argument("--fusion-kernel", choices=KERNEL_CHOICES, default="quantile_linear")
    ap.add_argument("--content-page-cap", type=int, default=1, help="默认 1（开启页级多样性装填）；0 关闭")
    ap.add_argument("--search-scope-boost", choices=("off", "on"), default="off",
                    help="默认 off（关闭 065f185 的 search_scope 负优化，对齐 70.51% 代码逻辑）")
    ap.add_argument("--visual-answer-crop-delivery", choices=("on", "off"), default="on",
                    help="默认 on（保留审稿答案证据视觉补交付，0 额外 LLM 调用）")
    ap.add_argument("--limit", type=int, help="只跑前 N 题（用于极小规模链路冒烟）")
    ap.add_argument("--base-url", default=os.environ.get("XIAORAG_LLM_BASE_URL", "https://api.deepseek.com/v1"))
    ap.add_argument("--model", default=os.environ.get("XIAORAG_LLM_MODEL", "deepseek-flash"))
    ap.add_argument("--extractor-model", default="deepseek-flash")
    ap.add_argument("--api-key-env", default="XIAORAG_LLM_API_KEY")
    ap.add_argument("--resume", action="store_true", help="显式指定续跑（默认检测到已有 manifest 也会自动续跑）")
    ap.add_argument("--no-auto-resume", action="store_true", help="不自动续跑（输出目录已存在时会报错，防误覆盖）")
    ap.add_argument("--skip-main", action="store_true", help="跳过主跑，只跑官方评分与对比（要求 runs 已存在）")
    ap.add_argument("--skip-official", action="store_true", help="只主跑，不跑官方评分")
    ap.add_argument("--dry-run", action="store_true", help="0 API：预检路径/哈希/参数并打印完整命令")
    args = ap.parse_args()

    if args.content_page_cap < 0:
        raise SystemExit("--content-page-cap 必须是非负整数")
    default_tags = {"v7": "v7-full-exp116", "v71": "v71-full-exp116", "v8": "v8-full-exp116"}
    tag = args.tag or default_tags[args.preset]
    max_extra = args.max_extra if args.max_extra is not None else (50 if args.preset == "v71" else 8)
    cg_enabled = (args.preset == "v8") if args.review_condition_gate is None else (args.review_condition_gate == "on")
    if not 0 <= max_extra <= 50:
        raise SystemExit("--max-extra 必须在 0~50 之间")

    tasks_src = args.tasks.resolve()
    manifest_src = args.task_manifest.resolve()
    index_dir = args.index.resolve()
    vision_page_root = args.vision_page_root.resolve()

    for fp in (tasks_src, manifest_src, index_dir / "embeddings.npy", index_dir / "bm25-index.json"):
        if not fp.is_file():
            raise SystemExit(f"缺少必要文件: {fp}")
    if not vision_page_root.is_dir():
        raise SystemExit(f"vision_page_root 不存在: {vision_page_root}")

    out_root = (ROOT / "outputs/eval").resolve()
    run_dir = out_root / f"{tag}-run"
    off_dir = out_root / f"{tag}-official-flash"

    if args.limit:
        eff_tasks, eff_manifest = write_sliced_inputs(tasks_src, manifest_src, args.limit, run_dir / "_sliced_inputs")
    else:
        eff_tasks, eff_manifest = tasks_src, manifest_src

    t_objs = [json.loads(l) for l in eff_tasks.read_text(encoding="utf-8").splitlines() if l.strip()]
    import hashlib
    from evaluation.io import jsonl_bytes  # noqa: E402
    sys.path.insert(0, str(ROOT / "src"))
    t_hash = hashlib.sha256(jsonl_bytes(t_objs)).hexdigest()
    m_hash = json.loads(eff_manifest.read_text(encoding="utf-8")).get("task_set_sha256")
    if t_hash != m_hash:
        raise SystemExit(f"task_set_sha256 不一致: {t_hash[:12]} vs {str(m_hash)[:12]}")

    task_ids = [t["task_id"] for t in t_objs]
    do_resume = bool(
        (args.resume or not args.no_auto_resume)
        and (run_dir / "run-manifest.json").is_file()
    )

    run_cmd = build_v7_run_cmd(
        tasks=eff_tasks, task_manifest=eff_manifest, index_dir=index_dir, run_dir=run_dir,
        vision_page_root=vision_page_root, base_url=args.base_url, model=args.model,
        api_key_env=args.api_key_env, fusion_kernel=args.fusion_kernel,
        content_page_cap=args.content_page_cap,
        search_scope_boost=(args.search_scope_boost == "on"),
        visual_answer_crop_delivery=(args.visual_answer_crop_delivery == "on"),
        answer_view_filter_max_extra=max_extra,
        review_condition_gate=cg_enabled,
        resume=do_resume,
    )
    score_cmd = [
        sys.executable, str(ROOT / "scripts/eval/score_official_mmlong.py"),
        "--tasks", str(eff_tasks), "--task-manifest", str(eff_manifest),
        "--runs", str(run_dir / "runs.jsonl"), "--output-dir", str(off_dir),
        "--base-url", args.base_url, "--model", args.extractor_model,
        "--api-key-env", args.api_key_env, "--resume",
    ]

    print(f"=== {tag}（preset={args.preset}，题数 {len(t_objs)}，fusion={args.fusion_kernel}，"
          f"content_page_cap={args.content_page_cap}，max_extra={max_extra}，"
          f"review_condition_gate={'on' if cg_enabled else 'off'}，"
          f"search_scope={args.search_scope_boost}，visual_crop_delivery={args.visual_answer_crop_delivery}） ===")
    print("[主跑]", subprocess.list2cmdline(run_cmd))
    if not args.skip_official:
        print("[官方评分]", subprocess.list2cmdline(score_cmd))

    if args.dry_run:
        print(f"\n--dry-run 预检全部通过（0 API 调用）：preset={args.preset}，题数 {len(t_objs)}，run_dir={run_dir}，off_dir={off_dir}")
        return 0

    need_key = (not args.skip_main) or (not args.skip_official)
    if need_key and not os.environ.get(args.api_key_env):
        raise SystemExit(
            f"未检测到环境变量 {args.api_key_env}。请先在当前 PowerShell 会话设置：\n"
            f'  $env:{args.api_key_env}="你的DeepSeek密钥"'
        )

    if not args.skip_main:
        subprocess.run(run_cmd, check=True, cwd=str(ROOT))
        rscan = _scan_run_errors(run_dir, task_ids)
        if rscan["n_turns_with_402"] > 0 or rscan["n_fatal_402_401"] > 0:
            raise SystemExit(
                f"\n[止损中止] 检测到 {max(rscan['n_turns_with_402'], rscan['n_fatal_402_401'])} 道题出现 "
                "HTTP 402 余额不足或 401 密钥错误！已停止后续评分避免继续浪费。\n"
                f"记录保留在 {run_dir}。充值后请先将该目录改名备份（勿直接带 402 续跑），再重新执行。"
            )

    if args.skip_official:
        return 0

    subprocess.run(score_cmd, check=True, cwd=str(ROOT))

    # 汇总官方评分（0 API）+ 与历史 v6.3 同 116 题配对对比（0 API）
    scores = load_official_scores(off_dir)
    valid = {t: s for t, s in scores.items() if s.get("status") == "scored"}
    n = len(task_ids)
    mean_valid = sum(float(valid[t]["score"] or 0.0) for t in task_ids if t in valid) / max(1, len(valid)) * 100
    mean_all = sum(float(scores[t]["score"] or 0.0) for t in task_ids if t in scores) / n * 100
    full_rate = sum(1 for t in task_ids if t in valid and float(valid[t]["score"] or 0.0) >= 0.999) / n * 100
    usage = load_token_usage(run_dir)
    print("\n=== v7 官方评分结果 ===")
    print(f"成功评分题数: {len(valid)}/{n} | 均分(按全部题口径): {mean_all:.4f}% | 均分(仅成功题): {mean_valid:.4f}% | 严格满分率: {full_rate:.2f}%")
    print(f"主跑 Token 消耗: {usage['tokens']} | 模型调用次数: {usage['calls']}")
    if len(valid) < n:
        print("⚠️ 警告：存在未成功评分的题目（上面已同时给出全部题记0口径均分）！")

    v7_off = ROOT / "outputs/eval/v7-full-exp116-official-flash/official_scores.jsonl"
    cur_off = off_dir / "official_scores.jsonl"
    if v7_off.is_file() and cur_off.resolve() != v7_off.resolve():
        print(f"\n=== 与 v7（同 116 题、同索引、同模型）0 API 配对对比：v7 vs {tag} ===")
        subprocess.run([
            sys.executable, str(ROOT / "scripts/eval/compare_two_official.py"),
            "--base-a", str(v7_off), "--base-b", str(cur_off),
            "--label-a", "v7", "--label-b", tag,
        ], cwd=str(ROOT), check=False)

    v63_off = ROOT / "outputs/eval/v63-full-exp116-v6fix-official-flash/official_scores.jsonl"
    if v63_off.is_file() and cur_off.resolve() != v63_off.resolve():
        print("\n=== 与历史 v6.3（同 116 题、同索引、同模型）0 API 配对对比 ===")
        subprocess.run([
            sys.executable, str(ROOT / "scripts/eval/compare_two_official.py"),
            "--base-a", str(v63_off), "--base-b", str(off_dir / "official_scores.jsonl"),
            "--label-a", "v6.3", "--label-b", tag,
        ], cwd=str(ROOT), check=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
