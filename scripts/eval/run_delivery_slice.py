#!/usr/bin/env python3
"""整页交付去关键词门槛的小切片验证（纯 Python 子进程，不依赖 ps1 签名）。

切片规则确定、不看新跑结果、不挑预期赢家（基线均为 v4 已有离线记录）：
- ans_partial_v4（全量池 14 题）：v4 可回答题中最终本地状态为 partial 或 clarify 的全部题；
- una_nonready_control（抽 10 题）：36 道 UNA 中 v4 最后一轮审稿非 ready 的题，
  按 sha256(task_id) 升序取前 10 题，用于检验“补页图是否诱导读图在不可答题上硬答”的安全对照。

与 v4 的差异只有新合入的代码改动（交付门控不再卡 visual_or_table_question 词表）：
- 同一冻结任务与 manifest 哈希；同一索引 var/mmlong-exp-116-v4-hfix/unit-index；
- 同一 conservative_append 视图过滤与 max_extra=8、同一页交付模式与视觉参数；
- 官方评分用同一抽取器 deepseek-flash（带 --resume 缓存）。
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "eval"))

from evaluation.io import (  # noqa: E402
    canonical_json, jsonl_bytes, prepare_empty_output_directory, write_json, write_jsonl,
)
from evaluation.tasks import validate_eval_tasks  # noqa: E402
from run_v4_full116 import build_run_args, is_main_run_completed  # noqa: E402

EXPECTED_UNA_CONTROL = 10


def _hash_key(task_id: str) -> str:
    return hashlib.sha256(task_id.encode("utf-8")).hexdigest()


def select_slice(
    tasks: list[Mapping[str, Any]], turns: Mapping[str, Mapping[str, Any]],
) -> dict[str, str]:
    """返回 task_id -> 分组名的确定映射（保持 tasks 原顺序由调用方写文件保证）。"""
    assigned: dict[str, str] = {}
    for task in tasks:
        tid = task["task_id"]
        status = (turns.get(tid) or {}).get("status")
        if not task.get("should_reject") and status in ("partial", "clarify"):
            assigned[tid] = "ans_partial_v4"
    una_pool = []
    for task in tasks:
        if not task.get("should_reject"):
            continue
        tid = task["task_id"]
        revs = (turns.get(tid) or {}).get("reviews") or []
        if revs and revs[-1].get("status") != "ready":
            una_pool.append(tid)
    una_pool.sort(key=_hash_key)
    for tid in una_pool[:EXPECTED_UNA_CONTROL]:
        assigned[tid] = "una_nonready_control"
    return assigned


def build_subset(
    *, task_dir: Path, v4_turns_dir: Path, output_dir: Path,
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    if (output_dir / "manifest.json").is_file() and (output_dir / "tasks.jsonl").is_file():
        chosen = validate_eval_tasks([
            json.loads(l) for l in (output_dir / "tasks.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()
        ])
        # 重算分组保证对比一致
        turns = {}
        for f in v4_turns_dir.glob("*.json"):
            d = json.loads(f.read_text(encoding="utf-8"))
            turns[d["task_id"]] = d["result"]
        return chosen, select_slice(chosen, turns)

    tasks = validate_eval_tasks([
        json.loads(l) for l in (task_dir / "tasks.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()
    ])
    parent_manifest = json.loads((task_dir / "manifest.json").read_text(encoding="utf-8"))
    turns = {}
    for f in v4_turns_dir.glob("*.json"):
        d = json.loads(f.read_text(encoding="utf-8"))
        turns[d["task_id"]] = d["result"]
    assigned = select_slice(tasks, turns)
    chosen = validate_eval_tasks([t for t in tasks if t["task_id"] in assigned])

    prepare_empty_output_directory(output_dir)
    write_jsonl(output_dir / "tasks.jsonl", chosen)
    selected_doc_ids = {doc["document_id"] for t in chosen for doc in t["documents"]}
    documents = [d for d in parent_manifest["documents"] if d["document_id"] in selected_doc_ids]
    manifest = {
        k: v for k, v in parent_manifest.items()
        if k not in {
            "task_count", "task_set_sha256", "documents", "documents_sha256",
            "document_count", "parent_task_set_sha256", "selection_reason",
            "answer_format_annotations_normalized", "answerable_without_evidence_pages",
        }
    }
    manifest.update({
        "task_count": len(chosen),
        "task_set_sha256": hashlib.sha256(jsonl_bytes(chosen)).hexdigest(),
        "documents": documents,
        "document_count": len(documents),
        "documents_sha256": hashlib.sha256(canonical_json(documents).encode("utf-8")).hexdigest(),
        "parent_task_set_sha256": parent_manifest["task_set_sha256"],
        "selection_reason": "frozen_delivery_slice_14_ans_partial_all_plus_10_una_nonready_sha256_order",
        "answer_format_annotations_normalized": sum(
            bool(t["source_metadata"].get("answer_format_normalized")) for t in chosen
        ),
        "answerable_without_evidence_pages": sum(bool(t["should_reject"]) for t in chosen),
    })
    write_json(output_dir / "manifest.json", manifest)
    write_json(output_dir / "selection.json", {
        "schema_version": "delivery-slice-selection.v1",
        "strata": assigned,
        "rule": "ans_partial_v4=全部 v4 ANS partial/clarify；una_nonready_control=v4 UNA 末轮非 ready 按 sha256(task_id) 前 10",
    })
    return chosen, assigned


def _usage_stats(turns_dir: Path) -> dict[str, int]:
    used_tokens = used_calls = delivery_applied = delivery_added_imgs = error_cnt = 0
    if turns_dir.is_dir():
        for f in turns_dir.glob("*.json"):
            try:
                r = json.loads(f.read_text(encoding="utf-8"))["result"]
            except (OSError, ValueError, json.JSONDecodeError):
                continue
            mu = r.get("model_usage") or {}
            used_tokens += mu.get("used_tokens", 0)
            used_calls += mu.get("used_calls", 0)
            acd = r.get("answer_context_page_delivery") or {}
            if acd.get("status") == "applied":
                delivery_applied += 1
                delivery_added_imgs += int(acd.get("added_image_count") or 0)
            if r.get("error"):
                error_cnt += 1
    return {
        "used_tokens": used_tokens, "used_calls": used_calls,
        "delivery_applied_tasks": delivery_applied,
        "delivery_added_images": delivery_added_imgs,
        "turn_errors": error_cnt,
    }


def write_slice_comparison(
    *, tag: str, chosen: list[dict[str, Any]], assigned: Mapping[str, str],
    new_official_dir: Path, new_turns_dir: Path, baseline_official_dir: Path,
    v4_turns_dir: Path,
) -> Path | None:
    new_rows = [json.loads(l) for l in (new_official_dir / "official_scores.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    base_rows = [json.loads(l) for l in (baseline_official_dir / "official_scores.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    new_by_id = {r["task_id"]: r for r in new_rows}
    base_by_id = {r["task_id"]: r for r in base_rows}
    ids = [t["task_id"] for t in chosen]
    if any(tid not in new_by_id for tid in ids):
        print("切片官方评分尚未覆盖全部题目，跳过对比报告。")
        return None

    strata_names = sorted(set(assigned.values()))
    strata_summary = {}
    lines = [
        f"# 整页交付去关键词门槛切片对比（{tag}）",
        "",
        f"切片共 {len(ids)} 题；基线为 v4 全量同题已有官方分（同一 deepseek-flash 抽取器、同新索引与同一视图过滤参数）。",
        "",
        "| 分组 | 题数 | v4 均分 → 新均分 | 满分(v4→新) | 非零得分(v4→新) |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in strata_names + ["__all__"]:
        sids = [tid for tid in ids if (name == "__all__" or assigned.get(tid) == name)]
        if not sids:
            continue
        b_vals = [float(base_by_id[t].get("score") or 0.0) for t in sids]
        n_vals = [float(new_by_id[t].get("score") or 0.0) for t in sids]
        b_full = sum(1 for v in b_vals if v >= 1 - 1e-9)
        n_full = sum(1 for v in n_vals if v >= 1 - 1e-9)
        b_nz = sum(1 for v in b_vals if v > 1e-9)
        n_nz = sum(1 for v in n_vals if v > 1e-9)
        label = "整体切片" if name == "__all__" else name
        lines.append(f"| {label} | {len(sids)} | {sum(b_vals)/len(sids):.3f} → {sum(n_vals)/len(sids):.3f} | {b_full}→{n_full} | {b_nz}→{n_nz} |")
        strata_summary[name] = {
            "n": len(sids), "baseline_mean": round(sum(b_vals) / len(sids), 4),
            "new_mean": round(sum(n_vals) / len(sids), 4),
            "baseline_full": b_full, "new_full": n_full,
            "flips": [
                {"task_id": t, "base_score": round(bv, 3), "new_score": round(nv, 3),
                 "base_pred": base_by_id[t].get("pred"), "new_pred": new_by_id[t].get("pred")}
                for t, bv, nv in zip(sids, b_vals, n_vals) if abs(nv - bv) > 1e-9
            ],
        }
    usage = _usage_stats(new_turns_dir)
    lines += [
        "",
        f"- 新切片模型侧用量：used_tokens = {usage['used_tokens']:,}，used_calls = {usage['used_calls']}，turn error = {usage['turn_errors']}。",
        f"- 新切片整页交付实际触发并补图：{usage['delivery_applied_tasks']} 题，共补 {usage['delivery_added_images']} 张整页图（v4 同指标为 0 题、0 张）。",
        "",
        "## 逐题分数变化",
        "",
    ]
    for name, info in strata_summary.items():
        if name == "__all__":
            continue
        for f in info["flips"]:
            lines.append(f"- `{f['task_id'][-6:]}` ({name})：{f['base_score']} → {f['new_score']}｜v4 pred=`{f['base_pred']}` → 新 pred=`{f['new_pred']}`")

    cmp_dir = Path(f"outputs/eval/mmlong-delivery-slice-compare-{tag}")
    if cmp_dir.exists() and any(cmp_dir.iterdir()):
        import datetime
        cmp_dir = Path(f"{cmp_dir}-{datetime.datetime.now().strftime('%H%M%S')}")
    write_json(cmp_dir / "summary.json", {
        "tag": tag, "task_count": len(ids), "strata": strata_summary,
        "new_usage": usage, "new_official_dir": str(new_official_dir),
    })
    (cmp_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines), flush=True)
    return cmp_dir


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="v1")
    parser.add_argument("--subset-dir", type=Path, default=Path("outputs/eval/mmlong-delivery24-frozen-v1"))
    parser.add_argument("--index", type=Path, default=Path("var/mmlong-exp-116-v4-hfix/unit-index"))
    parser.add_argument("--base-url", default="https://api.deepseek.com/v1")
    parser.add_argument("--model", default="deepseek-flash")
    parser.add_argument("--extractor-model", default="deepseek-flash")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-official", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    task_dir = Path("outputs/eval/mmlong-exp-116")
    v4_turns_dir = Path("outputs/eval/mmlong-v4-full116-hfix-v1-run/turns")
    baseline_official_dir = Path("outputs/eval/mmlong-v4-full116-hfix-v1-official-flash")
    vision_page_root = Path("var/mmlong-exp-116-v2/parsed/documents")
    for p in (task_dir, v4_turns_dir, baseline_official_dir, args.index, vision_page_root, Path("models/bge-m3")):
        if not p.exists():
            raise SystemExit(f"预检失败，缺少路径（0 API）：{p}")
    if not args.dry_run and not (os.environ.get("XIAORAG_LLM_API_KEY") or "").strip():
        raise SystemExit("预检失败：当前 PowerShell 环境缺少 XIAORAG_LLM_API_KEY（0 API 停止）")

    chosen, assigned = build_subset(
        task_dir=task_dir, v4_turns_dir=v4_turns_dir, output_dir=args.subset_dir,
    )
    expected = len(chosen)
    manifest = json.loads((args.subset_dir / "manifest.json").read_text(encoding="utf-8"))
    actual_hash = hashlib.sha256((args.subset_dir / "tasks.jsonl").read_bytes()).hexdigest()
    if manifest.get("task_set_sha256") != actual_hash or int(manifest.get("task_count") or 0) != expected:
        raise SystemExit("预检失败：子集 tasks.jsonl 与 manifest 哈希或题数不一致")
    print(f"预检通过（0 API）：子集 {expected} 题，分组统计 {dict(Counter(assigned.values()))}", flush=True)

    run_dir = Path(f"outputs/eval/mmlong-delivery-slice-run-{args.tag}")
    score_dir = Path(f"outputs/eval/mmlong-delivery-slice-score-{args.tag}")
    official_dir = Path(f"outputs/eval/mmlong-delivery-slice-official-flash-{args.tag}")
    py = Path(sys.executable)

    main_done = is_main_run_completed(run_dir, expected)
    use_resume = (args.resume or (run_dir / "runs.jsonl").is_file()) and not main_done
    run_args = build_run_args(
        tasks=args.subset_dir / "tasks.jsonl",
        task_manifest=args.subset_dir / "manifest.json",
        index_dir=args.index, run_dir=run_dir, vision_page_root=vision_page_root,
        answer_view_filter_mode="conservative_append", answer_view_filter_max_extra=8,
        model=args.model, base_url=args.base_url, resume=use_resume,
    )
    if main_done:
        print(f"切片主跑已完成 {expected}/{expected}，跳过主跑扣费。")
    else:
        cmd = [str(py), *run_args]
        print("\n>>>", subprocess.list2cmdline(cmd), flush=True)
        if not args.dry_run:
            subprocess.run(cmd, cwd=str(ROOT), check=True)
        if not args.dry_run and not is_main_run_completed(run_dir, expected):
            print("主跑未全部完成，重敲本命令可自动 --resume 续跑，不重复扣已完成题。")
            return 2

    if not args.dry_run and not (score_dir / "scores.jsonl").is_file():
        subprocess.run([
            str(py), "scripts/eval/score_run.py",
            "--tasks", str(args.subset_dir / "tasks.jsonl"),
            "--task-manifest", str(args.subset_dir / "manifest.json"),
            "--runs", str(run_dir / "runs.jsonl"), "--output-dir", str(score_dir), "--top-k", "10",
        ], cwd=str(ROOT), check=True)

    if not args.skip_official and not args.dry_run:
        subprocess.run([
            str(py), "scripts/eval/score_official_mmlong.py",
            "--tasks", str(args.subset_dir / "tasks.jsonl"),
            "--task-manifest", str(args.subset_dir / "manifest.json"),
            "--runs", str(run_dir / "runs.jsonl"), "--output-dir", str(official_dir),
            "--base-url", args.base_url, "--model", args.extractor_model, "--resume",
        ], cwd=str(ROOT), check=True)
        write_slice_comparison(
            tag=args.tag, chosen=chosen, assigned=assigned,
            new_official_dir=official_dir, new_turns_dir=run_dir / "turns",
            baseline_official_dir=baseline_official_dir, v4_turns_dir=v4_turns_dir,
        )
    elif args.dry_run:
        print("[dry-run] 预检与子集准备完成，未发起任何付费 API 请求。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
