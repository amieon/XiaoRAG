"""随机 120 题防过拟合验证集评测脚本（默认使用 outputs/eval/random120-seed20270102 与终版 114 篇索引）。

- 检索索引：终版 114 篇完整索引（FINAL_COMPLETE_INDEX.json），原图页根：ready_parsed（覆盖全部 114 篇）；
- 业务与模型参数：与 v8 / G4 验证切片完全一致的 frozen 配方（deepseek-flash、quantile_linear、cap1、条件门控 on、契约 v3、当前 G3+G4 代码）；
- 抽样子集由 scripts/eval/sample_random120_full_index.py 生成（120 题覆盖 76 篇文档，其中 104 题从未在线跑过）；
- 带 HTTP 402/401 自动止损、--resume 原子续跑与 --summarize-only 纯本地汇总。

用法（项目根目录，先确认账户余额充足，预算粗估约 6~8 元量级）：
  # 0 API 预检（核对与 v8 非路径参数完全一致）：
  ./.venv/Scripts/python.exe scripts/eval/run_random120_eval.py --dry-run
  # 正式运行 120 题并自动官方评分（中断加 --resume）：
  ./.venv/Scripts/python.exe scripts/eval/run_random120_eval.py
  # 0 API 随时查看当前落盘评分报告：
  ./.venv/Scripts/python.exe scripts/eval/run_random120_eval.py --summarize-only
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/eval"))
sys.path.insert(0, str(ROOT / "src"))

from run_qlinear_main import _scan_run_errors  # noqa: E402
from run_fusion_ab30 import load_token_usage  # noqa: E402
from run_v7_exp116 import build_v7_run_cmd  # noqa: E402
from sample_random120_full_index import FINAL_PAGE_ROOT, FINAL_INDEX_META  # noqa: E402


def verify_non_path_flags_match_v8(run_cmd: list[str]) -> list[str]:
    """核对除路径与 resume 外的所有命令行 flag 与 v8 标准生成函数输出完全一致。"""
    from run_v7_exp116 import preset_116_paths
    p116 = preset_116_paths()
    ref_cmd = build_v7_run_cmd(
        tasks=p116["tasks"].resolve(), task_manifest=p116["manifest"].resolve(),
        index_dir=p116["index"].resolve(), run_dir=Path("ref-run"),
        vision_page_root=p116["vision_page_root"].resolve(),
        base_url="https://api.deepseek.com/v1", model="deepseek-flash",
        api_key_env="XIAORAG_LLM_API_KEY", fusion_kernel="quantile_linear", content_page_cap=1,
        search_scope_boost=False, visual_answer_crop_delivery=True,
        answer_view_filter_max_extra=8, review_condition_gate=True, resume=False,
    )
    ignore = {"tasks", "task-manifest", "index", "output-dir", "vision-page-root", "base-url", "resume"}

    def parse_flags(cmd: list[str]) -> dict[str, object]:
        flags: dict[str, object] = {}
        i = 0
        while i < len(cmd):
            tok = cmd[i]
            if tok.startswith("--"):
                key = tok[2:]
                if i + 1 < len(cmd) and not cmd[i + 1].startswith("--"):
                    flags[key] = cmd[i + 1]
                    i += 2
                else:
                    flags[key] = True
                    i += 1
            else:
                i += 1
        return flags

    cur_f = parse_flags(run_cmd)
    ref_f = parse_flags(ref_cmd)
    diffs = []
    for k in sorted((set(cur_f) | set(ref_f)) - ignore):
        if cur_f.get(k) != ref_f.get(k):
            diffs.append(f"--{k}: 本次={cur_f.get(k)} != 基准={ref_f.get(k)}")
    return diffs


def print_summary(run_dir: Path, off_dir: Path, tasks_path: Path) -> dict:
    task_type_by_short: dict[str, str] = {}
    for line in tasks_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            t = json.loads(line)
            task_type_by_short[str(t["task_id"])[-6:]] = str((t.get("answer_spec") or {}).get("type") or "?")

    scores: dict[str, float] = {}
    preds: dict[str, str] = {}
    p = off_dir / "official_scores.jsonl"
    if p.is_file():
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("status") == "scored" and r.get("score") is not None:
                    s = str(r["task_id"])[-6:]
                    scores[s] = float(r["score"])
                    preds[s] = str(r.get("pred"))

    print("\n=== 随机 120 题防过拟合验证集官方评分汇总（0 API） ===")
    n_expected = len(task_type_by_short)
    n_scored = len(scores)
    if n_scored == 0:
        print(f"尚未找到已评分记录（目录 {off_dir}），预期 {n_expected} 题。跑完评分后重看本报告即可。")
        return {}

    mean_all = sum(scores.values()) / n_expected * 100
    mean_scored = sum(scores.values()) / n_scored * 100
    full_n = sum(1 for v in scores.values() if v >= 0.999)
    print(f"已评分 {n_scored}/{n_expected} 题 | 全部题口径均分（未评分记0）: {mean_all:.2f}% | 仅已评分均分: {mean_scored:.2f}% | 满分率: {full_n/n_expected*100:.2f}%")

    by_type: dict[str, list[float]] = {}
    for suf, ttype in task_type_by_short.items():
        by_type.setdefault(ttype, []).append(scores.get(suf, 0.0))
    print("\n按题面答案类型细分（未评分记 0）：")
    for ttype, vals in sorted(by_type.items()):
        avg = sum(vals) / len(vals) * 100
        f_n = sum(1 for v in vals if v >= 0.999)
        print(f"  {ttype:<12} 题数={len(vals):<3} 均分={avg:5.2f}%  满分={f_n}/{len(vals)}")

    u = load_token_usage(run_dir)
    print(f"\n主跑 Token 消耗: {u['tokens']} | 模型调用次数: {u['calls']}")
    print("提醒：本集共 76 篇文档、其中多数从未在线测过，结果可反映当前单轮管线的跨文档泛化水平；不再针对本集逐题调参。")
    return {"scored": n_scored, "expected": n_expected, "mean_all": mean_all, "mean_scored": mean_scored}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input-dir", type=Path, default=ROOT / "outputs/eval/random120-seed20270102")
    ap.add_argument("--tag", default="random120-seed20270102-g4")
    ap.add_argument("--base-url", default=os.environ.get("XIAORAG_LLM_BASE_URL", "https://api.deepseek.com/v1"))
    ap.add_argument("--model", default=os.environ.get("XIAORAG_LLM_MODEL", "deepseek-flash"))
    ap.add_argument("--extractor-model", default="deepseek-flash")
    ap.add_argument("--api-key-env", default="XIAORAG_LLM_API_KEY")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--no-auto-resume", action="store_true")
    ap.add_argument("--skip-main", action="store_true")
    ap.add_argument("--skip-official", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args()

    tasks_p = args.input_dir.resolve() / "tasks.jsonl"
    man_p = args.input_dir.resolve() / "manifest.json"
    if not tasks_p.is_file() or not man_p.is_file():
        raise SystemExit(f"未找到抽样子集文件：{tasks_p} / {man_p}（请先运行 sample_random120_full_index.py）")

    idx_meta = json.loads(FINAL_INDEX_META.read_text(encoding="utf-8"))
    index_dir = Path(idx_meta["index_dir"]).resolve()
    vision_page_root = FINAL_PAGE_ROOT.resolve()
    sub = [json.loads(l) for l in tasks_p.read_text(encoding="utf-8").splitlines() if l.strip()]
    task_ids = [t["task_id"] for t in sub]

    run_dir = (ROOT / "outputs/eval" / f"{args.tag}-run").resolve()
    off_dir = (ROOT / "outputs/eval" / f"{args.tag}-official-flash").resolve()
    do_resume = bool(
        (args.resume or not args.no_auto_resume)
        and (run_dir / "run-manifest.json").is_file()
    )
    run_cmd = build_v7_run_cmd(
        tasks=tasks_p, task_manifest=man_p, index_dir=index_dir, run_dir=run_dir,
        vision_page_root=vision_page_root, base_url=args.base_url, model=args.model,
        api_key_env=args.api_key_env, fusion_kernel="quantile_linear", content_page_cap=1,
        search_scope_boost=False, visual_answer_crop_delivery=True,
        answer_view_filter_max_extra=8, review_condition_gate=True, resume=do_resume,
    )
    score_cmd = [
        sys.executable, str(ROOT / "scripts/eval/score_official_mmlong.py"),
        "--tasks", str(tasks_p), "--task-manifest", str(man_p),
        "--runs", str(run_dir / "runs.jsonl"), "--output-dir", str(off_dir),
        "--base-url", args.base_url, "--model", args.extractor_model,
        "--api-key-env", args.api_key_env, "--resume",
    ]

    diffs = verify_non_path_flags_match_v8(run_cmd)
    if diffs:
        raise SystemExit("非路径运行参数与 v8 基准不一致，拒绝运行：\n  " + "\n  ".join(diffs))

    print(f"=== 随机 120 题防过拟合验证集（tag={args.tag}，题数={len(sub)}） ===")
    print(f"索引: {index_dir}")
    print(f"原图页根: {vision_page_root}")
    print("已核对：除路径参数外，全部非路径运行 flag 与 v8 标准 frozen 配方 100% 一致。")
    print("预算粗估：120 题跨 76 篇文档，主跑预计 6~8 元量级（含 120 次抽取评分），请确认余额充足。")
    print("[主跑]", subprocess.list2cmdline(run_cmd))
    print("[官方评分]", subprocess.list2cmdline(score_cmd))

    if args.dry_run:
        print(f"\n--dry-run 预检全部通过（0 API 调用）：run_dir={run_dir}，off_dir={off_dir}")
        return 0
    if args.summarize_only:
        print_summary(run_dir, off_dir, tasks_p)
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
                "HTTP 402 余额不足或 401 密钥错误！已停止后续评分避免继续浪费（已完成的题目已原子落盘，可用 --resume 续跑）。"
            )
    if args.skip_official:
        return 0
    subprocess.run(score_cmd, check=True, cwd=str(ROOT))
    print_summary(run_dir, off_dir, tasks_p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
