#!/usr/bin/env python3
"""v6.1 31 题排雷切片一键验证脚本（先花小钱排雷，再决定是否跑全量 116）。

切片构成（固定可复现，顺序与 exp-116 tasks.jsonl 保持一致）：
1. 抢救组（14 题）：v6fix 相对 v4 降分的全部题目；
2. 保护组（5 题）：v6fix 新救回的高价值满分/近满分题（000451/000515/000526/000530/000364），
   专门检查审稿交接 `review_handoff` 是否把它们又劝成拒答；
3. 随机满分对照组（12 题）：v4 与 v6fix 均为满分（score==1.0）的题目中按固定种子 20261227 抽取，
   检查审稿新规则（缺失≠0、防顶替）是否误伤原本正确的题。

默认跑“免费修复包”（review_handoff=on，promotion_verify=off）；
传 --promotion-verify on 可在同一脚本中测带定向核验的版本（默认自动使用独立 tag 目录，不会混续跑）。

用法（PowerShell，先设好 $env:XIAORAG_LLM_API_KEY）：
  .venv\\Scripts\\python.exe scripts/eval/run_v61_probe31.py --dry-run
  .venv\\Scripts\\python.exe scripts/eval/run_v61_probe31.py
  # 或带核验版：
  .venv\\Scripts\\python.exe scripts/eval/run_v61_probe31.py --promotion-verify on
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "eval"))

from evaluation.io import jsonl_bytes, write_jsonl  # noqa: E402
from run_v4_full116 import (  # noqa: E402
    build_run_args, is_main_run_completed, preflight, _run_step,
)
from run_v6fix_exp116 import NEW_FROZEN_DEFAULTS, build_v6fix_run_args  # noqa: E402

BASE_TASKS = Path("outputs/eval/mmlong-exp-116/tasks.jsonl")
BASE_MANIFEST = Path("outputs/eval/mmlong-exp-116/manifest.json")
SLICE_DIR = Path("outputs/eval/v61-probe31")
V6FIX_OFFICIAL = Path("outputs/eval/v6fix-full-exp116-v1-v6fix-official-flash")
V6FIX_RUN = Path("outputs/eval/v6fix-full-exp116-v1-v6fix-run")
V4_OFFICIAL = Path("outputs/eval/mmlong-v4-full116-hfix-v1-official-flash")
V4_RUN = Path("outputs/eval/mmlong-v4-full116-hfix-v1-run")

PROTECT_SHORT_IDS = ["000451", "000515", "000526", "000530", "000364"]
CONTROL_SEED = 20261227
CONTROL_N = 12


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def ensure_probe_slice() -> tuple[Path, Path, dict[str, list[str]]]:
    """生成（或核对已存在的）31 题切片 tasks/manifest，并返回分组 task_id 列表。"""
    tasks = _read_jsonl(BASE_TASKS)
    v4_rows = {r["task_id"]: r for r in _read_jsonl(V4_OFFICIAL / "official_scores.jsonl")}
    v6_rows = {r["task_id"]: r for r in _read_jsonl(V6FIX_OFFICIAL / "official_scores.jsonl")}

    drops = [
        t["task_id"] for t in tasks
        if (v6_rows[t["task_id"]].get("score") or 0.0) < (v4_rows[t["task_id"]].get("score") or 0.0) - 1e-6
    ]
    protect = [
        next(t["task_id"] for t in tasks if t["task_id"].endswith(sid))
        for sid in PROTECT_SHORT_IDS
    ]
    chosen = set(drops) | set(protect)
    control_pool = sorted(
        t["task_id"] for t in tasks
        if t["task_id"] not in chosen
        and (v4_rows[t["task_id"]].get("score") or 0.0) >= 1.0 - 1e-9
        and (v6_rows[t["task_id"]].get("score") or 0.0) >= 1.0 - 1e-9
    )
    control = random.Random(CONTROL_SEED).sample(control_pool, CONTROL_N)

    selected_ids = set(drops) | set(protect) | set(control)
    slice_tasks = [t for t in tasks if t["task_id"] in selected_ids]
    groups = {"drops": drops, "protect": protect, "control": control}

    SLICE_DIR.mkdir(parents=True, exist_ok=True)
    tasks_p = SLICE_DIR / "tasks.jsonl"
    manifest_p = SLICE_DIR / "manifest.json"
    groups_p = SLICE_DIR / "slice_groups.json"
    write_jsonl(tasks_p, slice_tasks)

    manifest = json.loads(BASE_MANIFEST.read_text(encoding="utf-8"))
    doc_map = {d["document_id"]: d for t in slice_tasks for d in t["documents"]}
    task_hash = hashlib.sha256(tasks_p.read_bytes()).hexdigest()
    assert task_hash == hashlib.sha256(jsonl_bytes(slice_tasks)).hexdigest()
    manifest.update({
        "task_count": len(slice_tasks),
        "task_set_sha256": task_hash,
        "documents": [doc_map[k] for k in sorted(doc_map)],
        "document_count": len(doc_map),
        "probe_slice_note": "v6.1 31 题排雷切片（抢救/保护/对照），非完整数据集，不可单独作为论文全量指标",
        "source_full_task_set_sha256": json.loads(BASE_MANIFEST.read_text(encoding="utf-8"))["task_set_sha256"],
    })
    manifest_p.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    groups_p.write_text(json.dumps(groups, ensure_ascii=False, indent=2), encoding="utf-8")
    return tasks_p, manifest_p, groups


def _turn_usage(run_dir: Path) -> dict[str, Any]:
    used_tokens = used_calls = 0
    pv_triggered = pv_supported = pv_rejected = pv_error = 0
    abstain_extracted_note = 0
    for f in (run_dir / "turns").glob("*.json"):
        try:
            r = json.loads(f.read_text(encoding="utf-8"))["result"]
        except (OSError, KeyError, ValueError):
            continue
        mu = r.get("model_usage") or {}
        used_tokens += mu.get("used_tokens", 0) or 0
        used_calls += mu.get("used_calls", 0) or 0
        pv = r.get("promotion_verify_trace") or {}
        st = pv.get("status")
        if st == "completed":
            pv_triggered += 1
            if pv.get("supported") is True:
                pv_supported += 1
            elif pv.get("supported") is False:
                pv_rejected += 1
        elif st == "verify_error":
            pv_error += 1
        if r.get("answer_promotion_verify_abstained"):
            abstain_extracted_note += 1
    return {
        "used_tokens": used_tokens, "used_calls": used_calls,
        "pv_triggered": pv_triggered, "pv_supported": pv_supported,
        "pv_rejected": pv_rejected, "pv_error": pv_error,
        "abstain_count": abstain_extracted_note,
    }


def write_report(
    *, tag: str, groups: dict[str, list[str]], new_official: Path, new_run: Path, out_dir: Path,
) -> None:
    new_sum = json.loads((new_official / "official_summary.json").read_text(encoding="utf-8"))
    new_rows = {r["task_id"]: r for r in _read_jsonl(new_official / "official_scores.jsonl")}
    v6_rows = {r["task_id"]: r for r in _read_jsonl(V6FIX_OFFICIAL / "official_scores.jsonl")}
    v4_rows = {r["task_id"]: r for r in _read_jsonl(V4_OFFICIAL / "official_scores.jsonl")}

    def stats(ids: list[str], table: dict) -> tuple[float, int, int]:
        vals = [table[t].get("score") or 0.0 for t in ids if t in table]
        n = len(vals) or 1
        full = sum(1 for v in vals if v >= 1.0 - 1e-9)
        nz = sum(1 for v in vals if v > 1e-9)
        return round(sum(vals) / n, 4), full, nz

    labels = {
        "drops": "抢救组（v6fix 相对 v4 降分的 14 题）",
        "protect": "保护组（v6fix 新救回的满分/近满分 5 题，检查是否被劝拒）",
        "control": "随机满分对照组（v4 与 v6fix 双满分的 12 题，检查误伤）",
    }
    all_ids = [t for ids in groups.values() for t in ids]

    lines = [
        f"# v6.1 31 题排雷切片结果（tag={tag}）",
        "",
        "> **注意**：以下百分比是这 31 道指定切片内统计，**不能直接当作全量 116 题的 overall_acc**。",
        f"- 口径：官方规则 + `{new_sum.get('protocol_meta', {}).get('extractor_model')}` 抽取器（非官方 GPT-4o 口径）。",
        "",
        "| 分组 | 题数 | v4 均分 → v6fix → 本次 | 满分题数（v4 → v6fix → 本次） |",
        "|---|---:|---:|---:|",
    ]
    summary_groups: dict[str, Any] = {}
    for gkey in ("drops", "protect", "control"):
        ids = groups[gkey]
        m4 = stats(ids, v4_rows)
        m6 = stats(ids, v6_rows)
        mn = stats(ids, new_rows)
        summary_groups[gkey] = {"n": len(ids), "v4": m4, "v6fix": m6, "v61": mn}
        lines.append(
            f"| {labels[gkey]} | {len(ids)} | {m4[0]} → {m6[0]} → **{mn[0]}** | {m4[1]} → {m6[1]} → **{mn[1]}** |"
        )
    m4, m6, mn = stats(all_ids, v4_rows), stats(all_ids, v6_rows), stats(all_ids, new_rows)
    lines.append(f"| **切片整体（仅参考）** | {len(all_ids)} | {m4[0]} → {m6[0]} → **{mn[0]}** | {m4[1]} → {m6[1]} → **{mn[1]}** |")

    usage_new = _turn_usage(new_run)
    usage_v6 = _turn_usage(V6FIX_RUN)
    usage_v4 = _turn_usage(V4_RUN)
    lines += [
        "",
        f"- 本次切片模型主跑用量（不含抽取器）：**{usage_new['used_calls']} calls / {usage_new['used_tokens']:,} tokens**；官方抽取调用 {new_sum.get('api_calls_this_run')} 次。",
    ]

    if usage_new["pv_triggered"] or usage_new["pv_rejected"]:
        lines.append(
            f"- 定向核验统计：触发 {usage_new['pv_triggered']} 次，放行 {usage_new['pv_supported']} 次，"
            f"拦截 {usage_new['pv_rejected']} 次，核验调用异常 {usage_new['pv_error']} 次。"
        )
        abstain_rows = []
        # 直接按 task_id 索引轮次结果，简洁可靠
        for f in (new_run / "turns").glob("*.json"):
            d = json.loads(f.read_text(encoding="utf-8"))
            r = d["result"]
            tid = d.get("task_id") or ""
            if tid in new_rows and r.get("answer_promotion_verify_abstained"):
                abstain_rows.append(
                    f"  - `{tid.split(':')[-1]}`：新得分 {new_rows[tid]['score']}，"
                    f"新抽取 pred=`{new_rows[tid]['pred']}`，金标 `{new_rows[tid]['answer']}`"
                )
        if abstain_rows:
            lines.append("- 被复核拦截后转为拒答的题目明细：")
            lines.extend(sorted(abstain_rows))

    lines.append("")
    for gkey in ("drops", "protect", "control"):
        lines.append(f"## {labels[gkey]} 逐题对照")
        for t in groups[gkey]:
            sid = t.split(":")[-1]
            b4 = v4_rows[t].get("score") or 0.0
            b6 = v6_rows[t].get("score") or 0.0
            bn = new_rows[t].get("score") or 0.0
            mark = "📈" if bn > b6 + 1e-6 else ("📉" if bn < b6 - 1e-6 else "➖")
            lines.append(
                f"- {mark} `{sid}`：v4={round(b4, 4)} → v6fix={round(b6, 4)} → **本次={round(bn, 4)}**"
                f"｜金标 `{v6_rows[t].get('answer')}`｜v6fix答 `{v6_rows[t].get('pred')}` → 本次答 `{new_rows[t].get('pred')}`"
            )
        lines.append("")

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps({
        "note": "31 题排雷切片结果，不可直接当作全量 116 overall_acc",
        "tag": tag, "groups": summary_groups,
        "slice_overall": {"v4": m4, "v6fix": m6, "v61": mn},
        "model_usage": {"v61_slice": usage_new},
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines), flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", default=None, help="输出目录前缀；默认按是否开启 promotion_verify 自动命名")
    ap.add_argument("--promotion-verify", choices=("off", "on"), default="off")
    ap.add_argument("--review-handoff", choices=("off", "on"), default="on")
    ap.add_argument("--index", type=Path, default=Path("var/mmlong-exp-116-v4-hfix/unit-index"))
    ap.add_argument("--model", default="deepseek-flash")
    ap.add_argument("--base-url", default="https://api.deepseek.com/v1")
    ap.add_argument("--extractor-model", default="deepseek-flash")
    ap.add_argument("--skip-official", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="0 API 生成切片并预检打印命令，不调用任何模型")
    args = ap.parse_args()

    tag = args.tag or ("v61-probe31-verify" if args.promotion_verify == "on" else "v61-probe31-free")
    tasks, manifest, groups = ensure_probe_slice()
    n_tasks = len(groups["drops"]) + len(groups["protect"]) + len(groups["control"])
    print(f"切片已就绪：{tasks}（共 {n_tasks} 题：抢救 {len(groups['drops'])} / 保护 {len(groups['protect'])} / 对照 {len(groups['control'])}）")

    preflight(
        tasks=tasks, task_manifest=manifest, index_dir=args.index,
        model_dir=Path("models/bge-m3"),
        vision_page_root=Path("var/mmlong-exp-116-v2/parsed/documents"),
        dry_run=args.dry_run, with_official=not args.skip_official,
    )
    python = Path(sys.executable)
    run_dir = Path(f"outputs/eval/{tag}-run")
    score_dir = Path(f"outputs/eval/{tag}-score")
    official_dir = Path(f"outputs/eval/{tag}-official-flash")

    completed = is_main_run_completed(run_dir, n_tasks)
    use_resume = (run_dir / "runs.jsonl").is_file() and not completed
    run_args = build_run_args(
        tasks=tasks, task_manifest=manifest, index_dir=args.index, run_dir=run_dir,
        vision_page_root=Path("var/mmlong-exp-116-v2/parsed/documents"),
        answer_view_filter_mode="conservative_append", answer_view_filter_max_extra=8,
        model=args.model, base_url=args.base_url, resume=use_resume,
    )
    run_args = build_v6fix_run_args(
        run_args,
        evidence_pool_mode="content_first", citation_repair="id_sync",
        promotion_gate="strict_image_citation",
        asset_card_max_items=20, asset_card_char_ratio=0.25,
        page_hint_mode="soft_union", page_direct_max_units=24,
        delivery_page_mode="candidate_pages", eval_contract_v2=True,
        review_handoff=args.review_handoff, promotion_verify=args.promotion_verify,
    )

    if completed:
        print(f"主跑已完成 {n_tasks}/{n_tasks}，跳过主跑模型调用：{run_dir}")
    else:
        _run_step(python, run_args, dry_run=args.dry_run, label="31 题切片主跑（付费 API，支持断点续跑）")
        if not args.dry_run and not is_main_run_completed(run_dir, n_tasks):
            print("主跑未全部完成；请用同一命令重跑本脚本自动 --resume 续跑。")
            return 2

    if not args.dry_run and (score_dir / "scores.jsonl").is_file():
        print(f"本地离线评分已存在，跳过：{score_dir}")
    else:
        _run_step(
            python,
            [
                str(ROOT / "scripts" / "eval" / "score_run.py"),
                "--tasks", str(tasks), "--task-manifest", str(manifest),
                "--runs", str(run_dir / "runs.jsonl"), "--output-dir", str(score_dir), "--top-k", "10",
            ],
            dry_run=args.dry_run, label="切片本地离线评分（0 API）",
        )

    if not args.skip_official:
        _run_step(
            python,
            [
                str(ROOT / "scripts" / "eval" / "score_official_mmlong.py"),
                "--tasks", str(tasks), "--task-manifest", str(manifest),
                "--runs", str(run_dir / "runs.jsonl"), "--output-dir", str(official_dir),
                "--base-url", args.base_url, "--model", args.extractor_model, "--resume",
            ],
            dry_run=args.dry_run, label=f"切片官方规则评分（抽取器 {args.extractor_model}，带缓存）",
        )

    if not args.dry_run and not args.skip_official:
        write_report(
            tag=tag, groups=groups, new_official=official_dir,
            new_run=run_dir, out_dir=Path(f"outputs/eval/{tag}-report"),
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
