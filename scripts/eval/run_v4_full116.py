#!/usr/bin/env python3
"""MMLongBench 干净 v4 全量 116 题一键跑批与对比（纯 Python 子进程，不依赖 ps1 签名）。

默认与 v3 全量参数保持冻结一致，差异点（均可在命令行显式覆盖）：
1. 默认索引指向离线表格结构刷新后的新索引 var/mmlong-exp-116-v4-hfix/unit-index；
   代码侧自动生效的还有：去金标泄漏/去强制脏前缀、紧凑真实预算视图、OTSL 表格清洗、
   门控/重试修复与多轮 retrieved 观测累计修复。
2. answer_view_filter_mode 默认 conservative_append（离线 Context 组保留率 95.08%，
   证据 JSON token 仍比旧版省 42.6%）；如需只改代码其他项，可显式传 --answer-view-filter-mode strict。

费用与安全约定：
- 预检阶段（任务哈希、索引完整性、模型路径、API key）0 API；
- 主跑若已完成全部任务则直接跳过，绝不重复扣费；存在部分 runs.jsonl 时自动 --resume 前缀续跑；
- 本地 score_run.py 0 API；官方规则评分使用 deepseek-flash 抽取器（与 v3 同口径）并带 --resume 缓存；
- --dry-run 只打印将执行的命令，不调用任何模型 API、不要求 key。
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[2]


def is_main_run_completed(run_dir: Path, expected_tasks: int = 116) -> bool:
    manifest = run_dir / "run-manifest.json"
    if not manifest.is_file():
        return False
    try:
        data = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return data.get("status") == "completed" and int(data.get("completed_tasks") or 0) == expected_tasks


def build_run_args(
    *, tasks: Path, task_manifest: Path, index_dir: Path, run_dir: Path,
    vision_page_root: Path, answer_view_filter_mode: str, answer_view_filter_max_extra: int,
    model: str = "deepseek-flash", base_url: str = "https://api.deepseek.com/v1",
    resume: bool = False,
) -> list[str]:
    if answer_view_filter_mode not in ("strict", "conservative_append"):
        raise ValueError("answer_view_filter_mode_invalid")
    args = [
        str(ROOT / "scripts" / "eval" / "run_xiaorag.py"),
        "--tasks", str(tasks),
        "--task-manifest", str(task_manifest),
        "--index", str(index_dir),
        "--output-dir", str(run_dir),
        "--retrieval-backend", "local_hybrid",
        "--principal", "group:engineering",
        "--accept-quality", "unknown",
        "--base-url", base_url,
        "--model", model,
        "--timeout", "180",
        "--max-replan-rounds", "1",
        "--max-refill-rounds", "2",
        "--max-top-k", "10",
        "--max-candidate-k", "50",
        "--max-context-budget-chars", "20000",
        "--max-model-calls", "24",
        "--max-model-tokens", "300000",
        "--max-search-calls", "24",
        "--evidence-view-chars", "20000",
        "--planner-max-tokens", "2400",
        "--reviewer-max-tokens", "16384",
        "--answer-max-tokens", "8192",
        "--direct-plan",
        "--concise-answers",
        "--vision-final-open",
        "--vision-page-root", str(vision_page_root),
        "--vision-max-crops", "4",
        "--vision-max-pages", "2",
        "--vision-cascade-mode", "b",
        "--vision-cascade-max-images", "10",
        "--vision-cascade-max-calls", "24",
        "--vision-cascade-max-verifier-calls", "2",
        "--vision-cascade-max-tokens", "1600",
        "--vision-cascade-unresolved", "keep_original",
        "--neighbor-expansion", "auto",
        "--evidence-synthesis", "off",
        "--evidence-synthesis-max-tokens", "1600",
        "--answer-context-page-delivery", "conservative_append",
        "--answer-view-filter-mode", answer_view_filter_mode,
        "--answer-view-filter-max-extra", str(answer_view_filter_max_extra),
    ]
    if resume:
        args.append("--resume")
    return args


def _fmt_cmd(cmd: list[str]) -> str:
    parts = []
    for item in cmd:
        parts.append(f'"{item}"' if any(ch in item for ch in " \t") else item)
    return " ".join(parts)


def _run_step(python: Path, script_args: list[str], *, dry_run: bool, label: str) -> None:
    cmd = [str(python), *script_args]
    print(f"\n[{label}]\n{_fmt_cmd(cmd)}", flush=True)
    if dry_run:
        return
    subprocess.run(cmd, cwd=str(ROOT), check=True)


def preflight(
    *, tasks: Path, task_manifest: Path, index_dir: Path, model_dir: Path,
    vision_page_root: Path, dry_run: bool, with_official: bool,
) -> dict[str, Any]:
    problems: list[str] = []
    for p in (tasks, task_manifest, index_dir, model_dir, vision_page_root):
        if not p.exists():
            problems.append(f"路径不存在：{p}")
    if not dry_run:
        import os
        if not (os.environ.get("XIAORAG_LLM_API_KEY") or "").strip():
            problems.append("当前环境变量缺少 XIAORAG_LLM_API_KEY（请在已设置 key 的 PowerShell 窗口运行）")
    if task_manifest.is_file() and tasks.is_file():
        m = json.loads(task_manifest.read_text(encoding="utf-8"))
        actual = hashlib.sha256(tasks.read_bytes()).hexdigest()
        if m.get("task_set_sha256") != actual:
            problems.append(f"任务集 sha256 与 manifest 不一致：{actual}")
    im = index_dir / "manifest.json"
    if im.is_file():
        data = json.loads(im.read_text(encoding="utf-8"))
        if not data.get("index_complete"):
            problems.append(f"索引未完成（index_complete!=true）：{im}")
    else:
        problems.append(f"缺少索引 manifest：{im}")
    if problems:
        raise SystemExit("预检未通过（0 API 已停止）：\n- " + "\n- ".join(problems))
    return json.loads(task_manifest.read_text(encoding="utf-8"))


def _load_official_bundle(folder: Path) -> dict[str, Any] | None:
    summary_p = folder / "official_summary.json"
    scores_p = folder / "official_scores.jsonl"
    if not summary_p.is_file() or not scores_p.is_file():
        return None
    summary = json.loads(summary_p.read_text(encoding="utf-8"))
    rows = [json.loads(l) for l in scores_p.read_text(encoding="utf-8").splitlines() if l.strip()]
    return {"summary": summary, "rows": {r["task_id"]: r for r in rows}}


def _subset_stats(rows: Mapping[str, dict[str, Any]], task_ids: list[str]) -> dict[str, float | int]:
    vals = [rows[tid].get("score") or 0.0 for tid in task_ids if tid in rows]
    n = len(vals)
    if not n:
        return {"n": 0, "mean": 0.0, "full": 0, "partial": 0, "zero": 0}
    full = sum(1 for v in vals if v >= 1.0 - 1e-9)
    zero = sum(1 for v in vals if v <= 1e-9)
    return {
        "n": n, "mean": round(sum(vals) / n, 4),
        "full": full, "partial": n - full - zero, "zero": zero,
    }


def write_comparison(
    *, tag: str, new_official_dir: Path, new_run_dir: Path, output_dir: Path,
    dry_run: bool,
) -> dict[str, Any] | None:
    new_bundle = _load_official_bundle(new_official_dir)
    if new_bundle is None:
        print("官方评分产物尚未齐全，跳过官方对比汇总。")
        return None
    baselines = {
        "v2_merged": Path("outputs/eval/mmlong-v2-merged-official-ext-flash-v1"),
        "v3_leaky": Path("outputs/eval/mmlong-v3-official-ext-flash-v1"),
    }
    bundles = {"v4_new": new_bundle}
    for name, folder in baselines.items():
        b = _load_official_bundle(folder)
        if b is not None:
            bundles[name] = b

    # token 与调用量来自 turns 记录
    usage_total = 0
    calls_total = 0
    turns_dir = new_run_dir / "turns"
    if turns_dir.is_dir():
        for f in turns_dir.glob("*.json"):
            try:
                r = json.loads(f.read_text(encoding="utf-8"))["result"]["model_usage"]
                usage_total += r.get("used_tokens", 0)
                calls_total += r.get("used_calls", 0)
            except (OSError, KeyError, ValueError, json.JSONDecodeError):
                pass

    table_rows = []
    for label, b in bundles.items():
        s = b["summary"]
        table_rows.append({
            "label": label,
            "overall_acc": s.get("overall_acc"),
            "overall_f1": s.get("overall_f1"),
            "full_rate": s.get("overall_strict_full_score_rate"),
            "sin": (s.get("single_page") or {}).get("accuracy"),
            "mul": (s.get("cross_page") or {}).get("accuracy"),
            "una": (s.get("unanswerable") or {}).get("accuracy"),
            "table_acc": (s.get("evidence_sources", {}).get("Table") or {}).get("accuracy"),
            "chart_acc": (s.get("evidence_sources", {}).get("Chart") or {}).get("accuracy"),
        })

    new_ids = sorted(new_bundle["rows"])
    na_ids = [tid for tid in new_ids if new_bundle["rows"][tid].get("answer_format") == "None"]
    ans_ids = [tid for tid in new_ids if tid not in set(na_ids)]
    buckets = {
        "answerable": _subset_stats(new_bundle["rows"], ans_ids),
        "unanswerable": _subset_stats(new_bundle["rows"], na_ids),
    }

    report = {
        "tag": tag,
        "extractor_model": new_bundle["summary"].get("protocol_meta", {}).get("extractor_model"),
        "note": "官方规则分+deepseek-flash 抽取（非官方默认 GPT-4o）；v3_leaky 含金标类型泄漏与强制前缀水分，v4 相比它的 UNA 回落属挤水分。",
        "table": table_rows,
        "v4_buckets": buckets,
        "v4_model_usage": {"used_tokens": usage_total, "used_calls": calls_total},
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = [
        f"# v4 对比汇总（{tag}）",
        "",
        f"抽取器：`{report['extractor_model']}`（官方规则分 + 替代抽取器口径）。v3_leaky 含金标泄漏与强制前缀水分。",
        "",
        "| 版本 | 总 Acc | 总 F1 | 满分率 | 单页 | 跨页 | 不可答 | Table | Chart |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in table_rows:
        def pct(v: Any) -> str:
            return f"{v*100:.2f}%" if isinstance(v, (int, float)) else "-"
        lines.append(
            f"| {r['label']} | {pct(r['overall_acc'])} | {pct(r['overall_f1'])} | {pct(r['full_rate'])} "
            f"| {pct(r['sin'])} | {pct(r['mul'])} | {pct(r['una'])} | {pct(r['table_acc'])} | {pct(r['chart_acc'])} |"
        )
    b = buckets["answerable"]
    lines += [
        "",
        f"- v4 可回答子集（{b['n']} 题）均分 {b['mean']}：满分 {b['full']}、部分分 {b['partial']}、零分 {b['zero']}。",
        f"- v4 模型侧 token 消耗（不含官方抽取器）：used_tokens = {usage_total:,}，used_calls = {calls_total}。",
    ]
    (output_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines), flush=True)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="v4-full116-hfix-v1", help="实验标识，决定默认输出目录名")
    parser.add_argument("--index", type=Path, default=Path("var/mmlong-exp-116-v4-hfix/unit-index"))
    parser.add_argument("--answer-view-filter-mode", choices=("strict", "conservative_append"), default="conservative_append")
    parser.add_argument("--answer-view-filter-max-extra", type=int, default=8)
    parser.add_argument("--model", default="deepseek-flash")
    parser.add_argument("--base-url", default="https://api.deepseek.com/v1")
    parser.add_argument("--extractor-model", default="deepseek-flash", help="官方规则评分的抽取模型")
    parser.add_argument("--resume", action="store_true", help="显式要求断点续跑（存在部分 runs.jsonl 时也会自动续跑）")
    parser.add_argument("--skip-official", action="store_true", help="只跑本地 0 API 评分，不跑官方抽取器评分")
    parser.add_argument("--dry-run", action="store_true", help="只做预检并打印命令，不发起任何 API 调用")
    args = parser.parse_args()

    tasks = Path("outputs/eval/mmlong-exp-116/tasks.jsonl")
    task_manifest = Path("outputs/eval/mmlong-exp-116/manifest.json")
    model_dir = Path("models/bge-m3")
    vision_page_root = Path("var/mmlong-exp-116-v2/parsed/documents")
    run_dir = Path(f"outputs/eval/mmlong-{args.tag}-run")
    score_dir = Path(f"outputs/eval/mmlong-{args.tag}-score")
    official_dir = Path(f"outputs/eval/mmlong-{args.tag}-official-flash")
    cmp_dir = Path(f"outputs/eval/mmlong-{args.tag}-comparison")

    task_info = preflight(
        tasks=tasks, task_manifest=task_manifest, index_dir=args.index, model_dir=model_dir,
        vision_page_root=vision_page_root, dry_run=args.dry_run,
        with_official=not args.skip_official,
    )
    expected = int(task_info.get("task_count") or 116)
    python = Path(sys.executable)
    completed = is_main_run_completed(run_dir, expected)

    use_resume = args.resume or (run_dir / "runs.jsonl").is_file()
    run_args = build_run_args(
        tasks=tasks, task_manifest=task_manifest, index_dir=args.index, run_dir=run_dir,
        vision_page_root=vision_page_root,
        answer_view_filter_mode=args.answer_view_filter_mode,
        answer_view_filter_max_extra=args.answer_view_filter_max_extra,
        model=args.model, base_url=args.base_url, resume=use_resume and not completed,
    )
    if completed:
        print(f"主跑已完成 {expected}/{expected}，跳过主跑模型调用：{run_dir}")
    else:
        print(f"主跑将{'前缀续跑' if use_resume else '全新开始'}：{run_dir}")
    if args.dry_run:
        _run_step(python, run_args, dry_run=True, label="1. 主跑（dry-run 未执行）")
    elif not completed:
        _run_step(python, run_args, dry_run=False, label="1. 主跑（付费 API，自动断点续跑保护）")
        if not is_main_run_completed(run_dir, expected):
            print("主跑未全部完成，请先处理报错并用相同命令 --resume 续跑，本次跳过评分。")
            return 2

    if not args.dry_run and (score_dir / "scores.jsonl").is_file():
        print(f"\n[2. 本地离线评分] 已存在 scores.jsonl，跳过不重复生成：{score_dir}")
    else:
        _run_step(
            python,
            [
                str(ROOT / "scripts" / "eval" / "score_run.py"),
                "--tasks", str(tasks), "--task-manifest", str(task_manifest),
                "--runs", str(run_dir / "runs.jsonl"), "--output-dir", str(score_dir), "--top-k", "10",
            ],
            dry_run=args.dry_run, label="2. 本地离线评分（0 API；注意 retrieved 为多轮累计新口径）",
        )

    if not args.skip_official:
        _run_step(
            python,
            [
                str(ROOT / "scripts" / "eval" / "score_official_mmlong.py"),
                "--tasks", str(tasks), "--task-manifest", str(task_manifest),
                "--runs", str(run_dir / "runs.jsonl"), "--output-dir", str(official_dir),
                "--base-url", args.base_url, "--model", args.extractor_model, "--resume",
            ],
            dry_run=args.dry_run, label=f"3. 官方规则评分（抽取器 {args.extractor_model}，带缓存 resume）",
        )
        if not args.dry_run:
            write_comparison(
                tag=args.tag, new_official_dir=official_dir, new_run_dir=run_dir,
                output_dir=cmp_dir, dry_run=False,
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
