"""List/计数候选登记簿（v6.5）高信号验证子集：构建 + 主跑 + 官方评分 + 与 v6.3 同题配对报告。

子集选取规则（纯确定性、不使用任何实验结果挑题）：
    answer_spec.type ∈ {list, integer}  OR  ledger_question_intent(question) is not None
即「全部 List/Integer 金标题」与「全部会被笔记本机制激活题面的题」的并集（当前 Holdout-100 上共 52 题），
覆盖机制可触达题目的全集，同时包含原本已答对的 List/Integer 题以检验防退步。

用法（在仓库根目录、已设置 $env:XIAORAG_LLM_API_KEY 的 PowerShell 中）：
    # 只构建子集（0 API，生成后即可检查）
    .venv\\Scripts\\python.exe scripts\\eval\\run_ledger_subset_eval.py --build-only
    # 0 API 预检（核对哈希、打印主跑命令）
    .venv\\Scripts\\python.exe scripts\\eval\\run_ledger_subset_eval.py --dry-run
    # 付费主跑 + 本地评分 + deepseek-flash 官方规则抽取评分 + 配对报告（支持中断后同命令续跑）
    .venv\\Scripts\\python.exe scripts\\eval\\run_ledger_subset_eval.py
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "eval"))
sys.path.insert(0, str(ROOT / "src"))

import run_holdout100 as hrun  # noqa: E402
from evaluation.io import jsonl_bytes, write_jsonl  # noqa: E402
from online.ledger import ledger_question_intent  # noqa: E402


DEFAULT_SOURCE_TASKS = ROOT / "outputs/eval/mmlong-holdout100/tasks.jsonl"
DEFAULT_SOURCE_MANIFEST = ROOT / "outputs/eval/mmlong-holdout100/manifest.json"
DEFAULT_SUBSET_DIR = ROOT / "outputs/eval/mmlong-holdout100-v65-ledger"
DEFAULT_V63_OFFICIAL = ROOT / "outputs/eval/mmlong-holdout-v63-improved-official-flash/official_scores.jsonl"
DEFAULT_V63_RUN_TURNS = ROOT / "outputs/eval/mmlong-holdout-v63-improved-run/turns"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_subset(
    subset_dir: Path, *, source_tasks: Path = DEFAULT_SOURCE_TASKS,
    source_manifest: Path = DEFAULT_SOURCE_MANIFEST,
) -> tuple[int, int]:
    rows = read_jsonl(source_tasks)
    selected = [
        t for t in rows
        if (t.get("answer_spec") or {}).get("type") in {"list", "integer"}
        or ledger_question_intent(str(t.get("question") or "")) is not None
    ]
    selected.sort(key=lambda t: str(t.get("task_id")))
    if not selected:
        raise RuntimeError("ledger_subset_empty_check_source_tasks")

    subset_dir.mkdir(parents=True, exist_ok=True)
    tasks_path = subset_dir / "tasks.jsonl"
    write_jsonl(tasks_path, selected)

    manifest = deepcopy(json.loads(source_manifest.read_text(encoding="utf-8")))
    task_bytes = jsonl_bytes(selected)
    assert hashlib.sha256(task_bytes).hexdigest() == hashlib.sha256(tasks_path.read_bytes()).hexdigest()
    manifest["task_count"] = len(selected)
    manifest["task_set_sha256"] = hashlib.sha256(task_bytes).hexdigest()
    (subset_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8",
    )
    active_n = sum(1 for t in selected if ledger_question_intent(str(t.get("question") or "")) is not None)
    return len(selected), active_n


def _load_turns(turns_dir: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not turns_dir.is_dir():
        return out
    for p in sorted(turns_dir.glob("*.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        tid = d.get("task_id")
        if isinstance(tid, str):
            out[tid] = d.get("result") or {}
    return out


def _bucket_of(task: dict[str, Any]) -> str:
    sp = (task.get("answer_spec") or {}).get("type")
    if sp == "list":
        return "List"
    if sp == "integer":
        return "Integer"
    return "其他触达题"


def write_paired_report(
    *, tasks: list[dict[str, Any]], new_scores_path: Path, new_turns_dir: Path,
    baseline_official: Path, baseline_turns_dir: Path, out_path: Path,
) -> str:
    new_rows = {r["task_id"]: r for r in read_jsonl(new_scores_path)}
    base_rows = {r["task_id"]: r for r in read_jsonl(baseline_official)}
    new_turns = _load_turns(new_turns_dir)
    base_turns = _load_turns(baseline_turns_dir)

    def score_of(row: dict[str, Any] | None) -> float:
        if not row:
            return 0.0
        val = row.get("score")
        return float(val) if isinstance(val, (int, float)) else 0.0

    common = [t for t in tasks if t["task_id"] in new_rows and t["task_id"] in base_rows]
    lines: list[str] = []
    lines.append(f"# v6.5 候选登记簿子集配对报告（同 {len(common)}/{len(tasks)} 题 vs v6.3 improved）")
    lines.append("")
    lines.append("口径：官方规则 + deepseek-flash 抽取器（非官方默认 GPT-4o）。子集为 List/Integer 全集 ∪ 机制可触达全集，非随机抽样。")

    def bucket_line(name: str, sub: list[dict[str, Any]]) -> str:
        if not sub:
            return f"| {name} | 0 | - | - | - | - |"
        old_sum = sum(score_of(base_rows[t["task_id"]]) for t in sub)
        new_sum = sum(score_of(new_rows[t["task_id"]]) for t in sub)
        old_full = sum(1 for t in sub if score_of(base_rows[t["task_id"]]) >= 0.999)
        new_full = sum(1 for t in sub if score_of(new_rows[t["task_id"]]) >= 0.999)
        return (
            f"| {name} | {len(sub)} | {old_sum / len(sub):.4f} | {new_sum / len(sub):.4f} "
            f"| {new_sum - old_sum:+.2f} | {old_full}→{new_full} |"
        )

    lines += [
        "",
        "| 分桶 | 题数 | v6.3 均分 | v6.5 均分 | 总分差 | 满分题数变化 |",
        "|---|---:|---:|---:|---:|---:|",
        bucket_line("全体", common),
    ]
    for b in ("List", "Integer", "其他触达题"):
        lines.append(bucket_line(b, [t for t in common if _bucket_of(t) == b]))

    active_tasks = [
        t for t in common
        if (new_turns.get(t["task_id"], {}).get("candidate_ledger") or {}).get("active") is True
    ]
    inactive_tasks = [t for t in common if t not in active_tasks]
    lines += [
        "",
        "| 机制触达分组（按 v6.5 实际运行 candidate_ledger.active） | 题数 | v6.3 均分 | v6.5 均分 | 总分差 | 满分题数变化 |",
        "|---|---:|---:|---:|---:|---:|",
        bucket_line("机制已激活", active_tasks),
        bucket_line("未激活（意图外对照）", inactive_tasks),
    ]

    improved = [t for t in common if score_of(new_rows[t["task_id"]]) - score_of(base_rows[t["task_id"]]) > 1e-6]
    degraded = [t for t in common if score_of(new_rows[t["task_id"]]) - score_of(base_rows[t["task_id"]]) < -1e-6]
    p_val = hrun.sign_test_p_value(len(improved), len(degraded))
    lines += [
        "",
        f"- 配对涨分 {len(improved)} 题、降分 {len(degraded)} 题、不变 {len(common) - len(improved) - len(degraded)} 题；双侧符号检验 p={p_val:.4f}。",
    ]

    rec_attempted = 0
    rec_accepted = 0
    for t in active_tasks:
        rec = ((new_turns.get(t["task_id"], {}).get("candidate_ledger") or {}).get("reconcile") or {})
        if rec.get("attempted"):
            rec_attempted += 1
        if rec.get("accepted"):
            rec_accepted += 1
    lines.append(f"- 交卷完备性核对：触发尝试 {rec_attempted} 题，实际采纳替换 {rec_accepted} 题。")

    def usage_sum(turns_map: dict[str, dict[str, Any]], sub: list[dict[str, Any]]) -> tuple[int, int]:
        tok = 0
        calls = 0
        for t in sub:
            mu = (turns_map.get(t["task_id"], {}).get("model_usage") or {})
            tok += int(mu.get("used_tokens") or 0)
            calls += int(mu.get("used_calls") or 0)
        return tok, calls

    old_tok, old_calls = usage_sum(base_turns, common)
    new_tok, new_calls = usage_sum(new_turns, common)
    lines.append(
        f"- 模型侧用量（同 {len(common)} 题）：v6.3 {old_tok:,} tokens / {old_calls} calls → "
        f"v6.5 {new_tok:,} tokens / {new_calls} calls（tokens 变化 {(new_tok - old_tok) / max(1, old_tok) * 100:+.1f}%）。"
    )

    def section(title: str, items: list[dict[str, Any]]) -> None:
        lines.extend(["", f"## {title}"])
        for t in items:
            tid = t["task_id"]
            nr, br = new_rows[tid], base_rows[tid]
            b = _bucket_of(t)
            lines.append(
                f"- `{tid[-6:]}` [{b}]：{score_of(br):.4f} → {score_of(nr):.4f}"
                f"｜金标 `{str(br.get('answer'))[:70]}`｜v6.3 答 `{str(br.get('pred'))[:90]}` → v6.5 答 `{str(nr.get('pred'))[:90]}`"
            )
            rec = ((new_turns.get(tid, {}).get("candidate_ledger") or {}).get("reconcile") or {})
            if rec.get("attempted") or rec.get("skip_reason"):
                lines.append(
                    f"    - 核对 trace：attempted={rec.get('attempted')} accepted={rec.get('accepted')} "
                    f"code={rec.get('code')} skip={rec.get('skip_reason')} reject={rec.get('reject_reason')}"
                )

    section("涨分题", improved)
    section("降分题", degraded)
    text = "\n".join(lines) + "\n"
    out_path.write_text(text, encoding="utf-8")
    return text


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build-only", action="store_true", help="只生成子集 tasks.jsonl 与 manifest.json（0 API）")
    ap.add_argument("--dry-run", action="store_true", help="校验子集并打印命令（0 API，不跑模型）")
    ap.add_argument("--skip-main", action="store_true", help="跳过主跑，只重跑评分与配对报告")
    ap.add_argument("--subset-dir", type=Path, default=DEFAULT_SUBSET_DIR)
    ap.add_argument("--tag", default="holdout-v651-ledger", help="输出标识，生成 outputs/eval/mmlong-<tag>-{run,score,official-flash}（默认 holdout-v651-ledger）")
    ap.add_argument("--baseline-official", type=Path, default=DEFAULT_V63_OFFICIAL, help="主配对基准 official_scores.jsonl（默认 v6.3 improved）")
    ap.add_argument("--reviewer-disable-thinking", action="store_true",
                    help="额外给主跑加上 --reviewer-disable-thinking（审稿关思考省钱模式）；默认不加，保持审稿思考设置不变")
    args = ap.parse_args()

    subset_dir = args.subset_dir if args.subset_dir.is_absolute() else (ROOT / args.subset_dir)
    n_tasks, n_active = build_subset(subset_dir)
    tasks_path = subset_dir / "tasks.jsonl"
    manifest_path = subset_dir / "manifest.json"

    tasks = read_jsonl(tasks_path)
    m_obj = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert m_obj["task_set_sha256"] == hashlib.sha256(jsonl_bytes(tasks)).hexdigest()
    assert m_obj["task_count"] == len(tasks) == n_tasks

    index_dir = ROOT / "var/mmlong-holdout100/unit-index"
    vision_page_root = ROOT / "var/mmlong-holdout100/parsed/documents"
    run_dir = ROOT / f"outputs/eval/mmlong-{args.tag}-run"
    score_dir = ROOT / f"outputs/eval/mmlong-{args.tag}-score"
    official_dir = ROOT / f"outputs/eval/mmlong-{args.tag}-official-flash"

    run_args = hrun.build_holdout_run_args(
        tasks=tasks_path, task_manifest=manifest_path, index_dir=index_dir, run_dir=run_dir,
        vision_page_root=vision_page_root, arm="improved",
        model="deepseek-flash", base_url="https://api.deepseek.com/v1",
        resume=(run_dir / "runs.jsonl").is_file() and not hrun.is_main_run_completed(run_dir, n_tasks),
    )
    if args.reviewer_disable_thinking:
        run_args = [*run_args, "--reviewer-disable-thinking"]

    py = sys.executable
    score_cmd = [
        py, str(ROOT / "scripts/eval/score_run.py"),
        "--tasks", str(tasks_path), "--task-manifest", str(manifest_path),
        "--runs", str(run_dir / "runs.jsonl"), "--output-dir", str(score_dir), "--top-k", "10",
    ]
    official_cmd = [
        py, str(ROOT / "scripts/eval/score_official_mmlong.py"),
        "--tasks", str(tasks_path), "--task-manifest", str(manifest_path),
        "--runs", str(run_dir / "runs.jsonl"), "--output-dir", str(official_dir),
        "--base-url", "https://api.deepseek.com/v1", "--model", "deepseek-flash", "--resume",
    ]

    print(f"子集已构建：{n_tasks} 题（其中机制意图可激活 {n_active} 题，未激活对照 {n_tasks - n_active} 题）")
    print(f"  tasks: {tasks_path.relative_to(ROOT)}")
    print(f"  run_dir: {run_dir.relative_to(ROOT)}")
    has_ledger = "--candidate-ledger" in run_args and run_args[run_args.index("--candidate-ledger") + 1] == "on"
    assert has_ledger, "improved 主跑参数未开启 --candidate-ledger on"
    if args.build_only:
        print("BUILD ONLY OK：子集与 manifest 已生成，未发起任何 API 调用。")
        return 0
    if args.dry_run:
        print("DRY RUN OK：--candidate-ledger on 已确认，清单哈希通过，未发起任何 API 调用。")
        return 0

    if not args.skip_main:
        if not os.environ.get("XIAORAG_LLM_API_KEY"):
            raise RuntimeError("未检测到环境变量 XIAORAG_LLM_API_KEY，请先在当前 PowerShell 设置后再运行")
        # build_holdout_run_args 首元素是 run_xiaorag.py 脚本路径，必须显式用当前 Python 解释器拉起。
        subprocess.run([py, *run_args], cwd=ROOT, check=True)

    subprocess.run(score_cmd, cwd=ROOT, check=True)
    subprocess.run(official_cmd, cwd=ROOT, check=True)

    new_official_path = official_dir / "official_scores.jsonl"
    report_path = run_dir / "v65_ledger_paired_report.txt"
    report_text = write_paired_report(
        tasks=tasks,
        new_scores_path=new_official_path,
        new_turns_dir=run_dir / "turns",
        baseline_official=args.baseline_official if args.baseline_official.is_absolute() else ROOT / args.baseline_official,
        baseline_turns_dir=DEFAULT_V63_RUN_TURNS,
        out_path=report_path,
    )
    # 若存在首轮 v6.5 跑批结果且不是当前输出本身，自动追加“与首轮 v6.5 同题配对”小节便于观察小修净变化。
    prev_v65_off = ROOT / "outputs/eval/mmlong-holdout-v65-ledger-official-flash/official_scores.jsonl"
    if prev_v65_off.is_file() and prev_v65_off.resolve() != new_official_path.resolve():
        prev_section = write_paired_report(
            tasks=tasks,
            new_scores_path=new_official_path,
            new_turns_dir=run_dir / "turns",
            baseline_official=prev_v65_off,
            baseline_turns_dir=ROOT / "outputs/eval/mmlong-holdout-v65-ledger-run/turns",
            out_path=run_dir / "v651_vs_v65_paired_report.txt",
        )
        prev_lines = prev_section.splitlines()
        prev_lines[0] = "# 附：与首轮 v6.5 同题配对报告（观察本次小修净变化）"
        extra = "\n" + "\n".join(prev_lines) + "\n"
        with report_path.open("a", encoding="utf-8") as fh:
            fh.write(extra)
        report_text += extra
    print("\n" + report_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
