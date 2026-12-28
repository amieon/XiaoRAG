#!/usr/bin/env python3
"""Holdout-100（未见 12 篇新文档、100 题）v4 基线 vs v6.2 最优配置配对验证（纯 Python，无 ps1 依赖）。

两臂设计（frozen config 自动记录，支持 --resume 前缀续跑）：
- baseline（--arm baseline）：精确复现 exp-116 上的 v4 基线（evidence_pool_mode=baseline、hard 页码、
  baseline 交付选页、promotion_gate=baseline、无审稿交接与契约 v2），在未见文档上给出公平基线。
- improved（--arm improved）：v6.3 配置 = exp-116 达 63.17% 的 v6.2 全部组件（content_first 证据池、id_sync 引用对齐、
  strict_image_citation 上浮门控、soft_union 页码软并集、candidate_pages 选页交付、review_handoff、契约 v2）
  + 审稿自证冲突护栏（--review-self-consistency-gate on）。

费用保护：
- 主跑已完成 expected_tasks 时直接跳过；部分完成自动 --resume；
- score_run.py 本地 0 API；官方规则评分用 deepseek-flash 抽取器并带 --resume 缓存；
- --dry-run 只跑预检（不要求 API key）并打印命令，不发起任何付费请求。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[2]


def build_holdout_run_args(
    *, tasks: Path, task_manifest: Path, index_dir: Path, run_dir: Path,
    vision_page_root: Path, arm: str = "improved", model: str = "deepseek-flash",
    base_url: str = "https://api.deepseek.com/v1", resume: bool = False,
    enum_page_boost: bool = False, enum_page_view_chars: int = 40000,
    enum_page_max_pages: int = 80, extra_args: tuple[str, ...] | list[str] = (),
) -> list[str]:
    if arm not in {"baseline", "improved"}:
        raise ValueError(f"holdout_arm_invalid:{arm}")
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
        "--vision-cascade-max-tokens", "1600",
        "--vision-cascade-unresolved", "keep_original",
        "--neighbor-expansion", "auto",
        "--answer-context-page-delivery", "conservative_append",
        "--answer-view-filter-mode", "conservative_append",
        "--answer-view-filter-max-extra", "8",
    ]
    if arm == "baseline":
        args.extend([
            "--evidence-pool-mode", "baseline",
            "--citation-repair", "off",
            "--promotion-gate", "baseline",
            "--page-hint-mode", "hard",
            "--delivery-page-mode", "baseline",
            "--review-handoff", "off",
            "--review-self-consistency-gate", "off",
            "--ready-list-count-delivery", "off",
            "--protect-full-scan-inventory", "off",
            "--candidate-ledger", "off",
            "--retrieval-enumeration-boost", "off",
        ])
    else:
        args.extend([
            "--evidence-pool-mode", "content_first",
            "--citation-repair", "id_sync",
            "--promotion-gate", "strict_image_citation",
            "--page-hint-mode", "soft_union",
            "--page-direct-max-units", "24",
            "--delivery-page-mode", "candidate_pages",
            "--review-handoff", "on",
            "--review-self-consistency-gate", "on",
            "--ready-list-count-delivery", "on",
            "--protect-full-scan-inventory", "on",
            "--candidate-ledger", "on",
            "--retrieval-enumeration-boost", "on",
            "--eval-contract-v3",
            "--eval-contract-v2",
        ])
    args.extend([
        "--enum-page-boost", "on" if enum_page_boost else "off",
        "--enum-page-view-chars", str(enum_page_view_chars),
        "--enum-page-max-pages", str(enum_page_max_pages),
    ])
    if extra_args:
        args.extend(str(a) for a in extra_args)
    if resume:
        args.append("--resume")
    return args


def is_main_run_completed(run_dir: Path, expected_tasks: int) -> bool:
    manifest = run_dir / "run-manifest.json"
    if not manifest.is_file():
        return False
    try:
        data = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return data.get("status") == "completed" and int(data.get("completed_tasks") or 0) == expected_tasks


def sign_test_p_value(improved_pairs: int, degraded_pairs: int) -> float:
    """精确双侧二项符号检验（p=0.5，n=不一致对数）。纯标准库实现。"""
    n = improved_pairs + degraded_pairs
    if n == 0:
        return 1.0
    k = min(improved_pairs, degraded_pairs)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def _fmt_cmd(cmd: list[str]) -> str:
    return " ".join(f'"{item}"' if any(ch in item for ch in " \t") else item for item in cmd)


def _run_step(python: Path, script_args: list[str], *, dry_run: bool, label: str) -> None:
    cmd = [str(python), *script_args]
    print(f"\n[{label}]\n{_fmt_cmd(cmd)}", flush=True)
    if not dry_run:
        subprocess.run(cmd, cwd=str(ROOT), check=True)


def preflight(
    *, tasks: Path, task_manifest: Path, index_dir: Path, model_dir: Path,
    vision_page_root: Path, dry_run: bool,
) -> dict[str, Any]:
    problems: list[str] = []
    for p in (tasks, task_manifest, index_dir, model_dir, vision_page_root):
        if not p.exists():
            problems.append(f"路径不存在：{p}")
    if not dry_run and not (os.environ.get("XIAORAG_LLM_API_KEY") or "").strip():
        problems.append("缺少环境变量 XIAORAG_LLM_API_KEY（请在已设置 key 的 PowerShell 窗口运行）")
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
    rows = {
        r["task_id"]: r
        for r in (json.loads(l) for l in scores_p.read_text(encoding="utf-8").splitlines() if l.strip())
    }
    return {"summary": summary, "rows": rows}


def _run_stats(run_dir: Path) -> dict[str, Any]:
    used_tokens = 0
    used_calls = 0
    turns_files = 0
    delivery_applied_tasks = 0
    delivery_added_images = 0
    promoted_by_vision = 0
    turns_dir = run_dir / "turns"
    if turns_dir.is_dir():
        for f in turns_dir.glob("*.json"):
            try:
                r = json.loads(f.read_text(encoding="utf-8"))["result"]
            except (OSError, KeyError, ValueError, json.JSONDecodeError):
                continue
            turns_files += 1
            mu = r.get("model_usage") or {}
            used_tokens += int(mu.get("used_tokens") or 0)
            used_calls += int(mu.get("used_calls") or 0)
            d = r.get("answer_context_page_delivery") or {}
            if d.get("status") == "applied":
                delivery_applied_tasks += 1
                delivery_added_images += int(d.get("added_image_count") or 0)
            if r.get("answer_promoted_from_partial"):
                promoted_by_vision += 1
    return {
        "turns": turns_files,
        "used_tokens": used_tokens,
        "used_calls": used_calls,
        "delivery_applied_tasks": delivery_applied_tasks,
        "delivery_added_images": delivery_added_images,
        "answer_promoted_from_partial": promoted_by_vision,
    }


def _subset_stats(rows: Mapping[str, dict[str, Any]], task_ids: list[str]) -> dict[str, Any]:
    vals = [rows[tid].get("score") or 0.0 for tid in task_ids if tid in rows]
    n = len(vals)
    full = sum(1 for v in vals if v >= 1.0 - 1e-9)
    zero = sum(1 for v in vals if v <= 1e-9)
    return {
        "n": n, "mean": round(sum(vals) / n, 4) if n else 0.0,
        "full": full, "partial": n - full - zero, "zero": zero,
    }


def _metrics_row(label: str, b: Mapping[str, Any]) -> dict[str, Any]:
    s = b["summary"]
    ids = sorted(b["rows"])
    una_ids = [t for t in ids if b["rows"][t].get("answer_format") == "None"]
    ans_ids = [t for t in ids if t not in set(una_ids)]
    return {
        "label": label,
        "acc": s.get("overall_acc"),
        "f1": s.get("overall_f1"),
        "full_rate": s.get("overall_strict_full_score_rate"),
        "sin": (s.get("single_page") or {}).get("accuracy"),
        "mul": (s.get("cross_page") or {}).get("accuracy"),
        "una": (s.get("unanswerable") or {}).get("accuracy"),
        "table": ((s.get("evidence_sources") or {}).get("Table") or {}).get("accuracy"),
        "chart": ((s.get("evidence_sources") or {}).get("Chart") or {}).get("accuracy"),
        "answerable_mean": _subset_stats(b["rows"], ans_ids)["mean"],
        "answerable_full": _subset_stats(b["rows"], ans_ids)["full"],
        "una_n": len(una_ids),
        "ans_n": len(ans_ids),
    }


def write_standalone_or_ab_report(
    *, arm_label: str, new_official_dir: Path, new_run_dir: Path,
    baseline_official_dir: Path | None, baseline_run_dir: Path | None,
    output_dir: Path,
) -> dict[str, Any]:
    new_b = _load_official_bundle(new_official_dir)
    if new_b is None:
        print("官方评分产物尚未齐全，跳过汇总。")
        return {}
    base_b = _load_official_bundle(baseline_official_dir) if baseline_official_dir else None
    new_u = _run_stats(new_run_dir)
    base_u = _run_stats(baseline_run_dir) if baseline_run_dir and baseline_run_dir.is_dir() else None

    bundles: dict[str, dict[str, Any]] = {arm_label: new_b}
    if base_b is not None:
        bundles["baseline"] = base_b

    metrics = [_metrics_row(name, b) for name, b in bundles.items()]
    report: dict[str, Any] = {
        "arm_label": arm_label,
        "extractor_model": new_b["summary"].get("protocol_meta", {}).get("extractor_model"),
        "extractor_is_official_default_gpt4o": new_b["summary"].get("protocol_meta", {}).get("extractor_is_official_default_gpt4o"),
        "metrics": metrics,
        "usage": {arm_label: new_u, "baseline": base_u},
    }

    def pct(v: Any) -> str:
        return f"{v * 100:.2f}%" if isinstance(v, (int, float)) else "-"

    lines = [
        f"# Holdout-100 评测报告（{arm_label}）",
        "",
        f"口径：官方评分规则 + `{report['extractor_model']}` 抽取器（非官方默认 GPT-4o）。",
        "",
        "| 臂 | 总 Acc | 总 F1 | 满分率 | 单页 | 跨页 | UNA | Table | Chart | 可答均分 | 可答满分/题数 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in metrics:
        lines.append(
            f"| {m['label']} | {pct(m['acc'])} | {pct(m['f1'])} | {pct(m['full_rate'])} "
            f"| {pct(m['sin'])} | {pct(m['mul'])} | {pct(m['una'])} | {pct(m['table'])} | {pct(m['chart'])} "
            f"| {m['answerable_mean']} | {m['answerable_full']}/{m['ans_n']} |"
        )
    lines.append("")
    lines.append(f"- 模型侧用量：used_tokens={new_u['used_tokens']:,}，used_calls={new_u['used_calls']}；"
                 f"整页交付触发 {new_u['delivery_applied_tasks']} 题、追加页图 {new_u['delivery_added_images']} 张；"
                 f"由 partial 经图复核改为 answered 共 {new_u['answer_promoted_from_partial']} 题。")

    if base_b is not None:
        common = sorted(set(new_b["rows"]) & set(base_b["rows"]))
        new_ids = set(new_b["rows"])
        base_ids = set(base_b["rows"])
        if new_ids != base_ids:
            lines.append(f"\n> 注意：两臂题目集合不完全一致（交集 {len(common)}，新臂 {len(new_ids)}，基线 {len(base_ids)}），配对检验仅在交集上进行。")
        improved_pairs = sum(
            1 for t in common
            if (new_b["rows"][t].get("score") or 0) - (base_b["rows"][t].get("score") or 0) > 1e-6
        )
        degraded_pairs = sum(
            1 for t in common
            if (base_b["rows"][t].get("score") or 0) - (new_b["rows"][t].get("score") or 0) > 1e-6
        )
        p_val = sign_test_p_value(improved_pairs, degraded_pairs)
        report["paired"] = {
            "common_tasks": len(common),
            "improved_tasks": improved_pairs,
            "degraded_tasks": degraded_pairs,
            "unchanged_tasks": len(common) - improved_pairs - degraded_pairs,
            "sign_test_p_value": round(p_val, 6),
        }
        lines += [
            "",
            f"## 同题配对检验（交集 {len(common)} 题）",
            "",
            f"- 分数提升：{improved_pairs} 题；分数下降：{degraded_pairs} 题；不变：{len(common) - improved_pairs - degraded_pairs} 题。",
            f"- 精确双侧符号检验 p 值：`{p_val:.4f}`（p < 0.05 表示差异在 5% 水平统计显著）。",
        ]
        # 变化明细（按分数提升幅度降序，再按下降幅度排序）
        changes = []
        for t in common:
            b0 = base_b["rows"][t]
            b1 = new_b["rows"][t]
            delta = (b1.get("score") or 0.0) - (b0.get("score") or 0.0)
            if abs(delta) > 1e-6:
                changes.append((delta, t, b0, b1))
        changes.sort(key=lambda x: (-x[0], x[1]))
        report["paired"]["changes"] = [
            {
                "task_id": t,
                "delta": round(delta, 4),
                "base_score": b0.get("score"),
                "new_score": b1.get("score"),
                "gold": b1.get("answer"),
                "base_pred": b0.get("pred"),
                "new_pred": b1.get("pred"),
            }
            for delta, t, b0, b1 in changes
        ]
        lines += ["", "### 逐题分数变化（提升在前）", ""]
        for delta, t, b0, b1 in changes:
            lines.append(
                f"- `{t[-6:]}`：{b0.get('score'):.2f} → {b1.get('score'):.2f}（Δ={delta:+.2f}）｜"
                f"金标 `{str(b1.get('answer'))[:60]}`｜原答 `{str(b0.get('pred'))[:60]}` → 新答 `{str(b1.get('pred'))[:60]}`"
            )

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines), flush=True)
    return report


def _run_single_arm(arm: str, *, args: argparse.Namespace, task_info: Mapping[str, Any]) -> int:
    tag = args.tag or ("holdout-v4-baseline" if arm == "baseline" else "holdout-v65-improved")
    run_dir = Path(f"outputs/eval/mmlong-{tag}-run")
    score_dir = Path(f"outputs/eval/mmlong-{tag}-score")
    official_dir = Path(f"outputs/eval/mmlong-{tag}-official-flash")
    cmp_dir = Path(f"outputs/eval/mmlong-{tag}-comparison")

    if arm == "baseline":
        cmp_base_official = None
        cmp_base_run = None
    else:
        cmp_base_official = Path("outputs/eval/mmlong-holdout-v4-baseline-official-flash")
        cmp_base_run = Path("outputs/eval/mmlong-holdout-v4-baseline-run")

    expected = int(task_info.get("task_count") or 100)
    python = Path(sys.executable).resolve()
    completed = is_main_run_completed(run_dir, expected)
    use_resume = (run_dir / "runs.jsonl").is_file() and not completed

    run_args = build_holdout_run_args(
        tasks=args.tasks, task_manifest=args.task_manifest, index_dir=args.index, run_dir=run_dir,
        vision_page_root=args.vision_page_root, arm=arm,
        model=args.model, base_url=args.base_url, resume=use_resume,
    )
    if completed:
        print(f"[1. 主跑] 已完成 {expected}/{expected}，跳过主跑模型调用：{run_dir}")
        if args.dry_run:
            _run_step(python, run_args, dry_run=True, label="1. 主跑命令预览（已完成未执行）")
    else:
        print(f"[1. 主跑] 将{'前缀续跑' if use_resume else '全新开始'}：{run_dir}（arm={arm}）")
        _run_step(python, run_args, dry_run=args.dry_run, label=f"1. 主跑（{arm}，付费 API，带续跑保护）")
        if not args.dry_run and not is_main_run_completed(run_dir, expected):
            print(f"{arm} 主跑未全部完成，请检查错误后用相同命令续跑；已停止后续步骤避免浪费费用。")
            return 2

    if not args.dry_run and (score_dir / "scores.jsonl").is_file():
        print(f"\n[2. 本地离线评分] 已存在 scores.jsonl，跳过：{score_dir}")
    else:
        _run_step(
            python,
            [
                str(ROOT / "scripts" / "eval" / "score_run.py"),
                "--tasks", str(args.tasks), "--task-manifest", str(args.task_manifest),
                "--runs", str(run_dir / "runs.jsonl"), "--output-dir", str(score_dir), "--top-k", "10",
            ],
            dry_run=args.dry_run, label=f"2. 本地离线评分（{arm}，0 API）",
        )

    if not args.skip_official:
        _run_step(
            python,
            [
                str(ROOT / "scripts" / "eval" / "score_official_mmlong.py"),
                "--tasks", str(args.tasks), "--task-manifest", str(args.task_manifest),
                "--runs", str(run_dir / "runs.jsonl"), "--output-dir", str(official_dir),
                "--base-url", args.base_url, "--model", args.extractor_model, "--resume",
            ],
            dry_run=args.dry_run, label=f"3. 官方规则评分（{arm}，抽取器 {args.extractor_model}，带缓存 resume）",
        )
        if not args.dry_run:
            write_standalone_or_ab_report(
                arm_label=arm, new_official_dir=official_dir, new_run_dir=run_dir,
                baseline_official_dir=cmp_base_official, baseline_run_dir=cmp_base_run,
                output_dir=cmp_dir,
            )
            if arm == "improved" and not (cmp_base_official / "official_summary.json").is_file():
                print("\n提示：尚未找到 v4 基线官方分，暂只输出改进臂单臂汇总；"
                      "补跑 `--arm baseline` 后即可看到完整配对检验表。")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--arm", choices=("baseline", "improved", "both"), required=True,
        help="baseline=跑 v4 基线臂；improved=跑 v6.2 最优配置臂；both=依次跑两臂并自动输出配对检验报告",
    )
    parser.add_argument("--tag", help="自定义实验标识（默认 holdout-v4-baseline / holdout-v65-improved，输出到 outputs/eval/mmlong-<tag>-*；不可与 --arm both 同用）")
    parser.add_argument("--tasks", type=Path, default=Path("outputs/eval/mmlong-holdout100/tasks.jsonl"))
    parser.add_argument("--task-manifest", type=Path, default=Path("outputs/eval/mmlong-holdout100/manifest.json"))
    parser.add_argument("--index", type=Path, default=Path("var/mmlong-holdout100/unit-index"))
    parser.add_argument("--vision-page-root", type=Path, default=Path("var/mmlong-holdout100/parsed/documents"))
    parser.add_argument("--model", default="deepseek-flash")
    parser.add_argument("--base-url", default="https://api.deepseek.com/v1")
    parser.add_argument("--extractor-model", default="deepseek-flash")
    parser.add_argument("--skip-official", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.arm == "both" and args.tag:
        parser.error("--tag 不可与 --arm both 同时使用（both 固定使用两臂默认目录以便自动配对）")

    task_info = preflight(
        tasks=args.tasks, task_manifest=args.task_manifest, index_dir=args.index,
        model_dir=Path("models/bge-m3"), vision_page_root=args.vision_page_root,
        dry_run=args.dry_run,
    )
    arms = ("baseline", "improved") if args.arm == "both" else (args.arm,)
    for arm in arms:
        rc = _run_single_arm(arm, args=args, task_info=task_info)
        if rc != 0:
            return rc
    return 0


if __name__ == "__main__":
    sys.exit(main())
