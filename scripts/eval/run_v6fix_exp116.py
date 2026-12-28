#!/usr/bin/env python3
"""v6fix 完整验证包（批次 1 + 选项 A）在 exp-116 开发集上的一键验证脚本。

完整 v6fix 默认开启的机制（全部有独立开关，基线/baseline 默认全部保持原行为）：
- 批次 1：视图正文优先分池（--evidence-pool-mode content_first）、引用 ID 对齐（--citation-repair id_sync）、
  严格视觉上浮门控（--promotion-gate strict_image_citation）；
- 选项 A 页码与封面：页码线索软并集 + 前置页/目标页正文直取（--page-hint-mode soft_union --page-direct-max-units N）；
- 选项 A 页图交付：按审稿 open IDs / 问题实体命中页 / 封面页 1 选真实候选页补图，并同步锚点证据进回答视图
  （--delivery-page-mode candidate_pages），同时视图透传 printed_page_numbers 印刷页码；
- 选项 A 评测契约 v2（仅评测 prompt，不动日常对话 prompt，绝不读金标 answer_spec）：--eval-contract-v2
  （去强制人数换算、百分点写纯数字、短标签零后缀、多并列项强制数组、补检拆短并行子查询且不写位置页码硬条件）。
- v6.3 三件套（本脚本默认全开；分别传 --review-self-consistency-gate off、--no-eval-contract-v3、
  --ready-list-count-delivery off 可逐项关闭做消融，三个全关即复现纯 v6.2）：
  1) --review-self-consistency-gate on：拦截审稿自认笔误换条件、年份冲突仍采信或所问页码不存在却判 ready 的自相矛盾审稿；
  2) --eval-contract-v3：用契约 v3 替代 v2 段（明确人数按分母 n 换算、区分合计单值与分别计数数组、禁否定头给数值、
     动词按钮短语短句点明、原文空格标点照抄），审稿 prompt 与 v6.2 完全一致；
  3) --ready-list-count-delivery on：清单/条目计数题若审稿 ready 但未附任何图，窄触发只增不减补至多 2 页原图核对漏项。

特点：
- 复用 scripts/eval/run_v4_full116.py 已验证的检索/视觉/评分参数，保证除指定开关外与 v4 基线一致；
- 纯 Python subprocess 串联，不依赖 PowerShell .ps1 签名；由用户自己在设好 XIAORAG_LLM_API_KEY 的 PowerShell 执行；
- 默认只跑 v6fix 一臂（省钱），复用磁盘上现成的 v4 基线官方评分，并自动比对 run-manifest frozen 差异；
  也可传 --arm both 用同一份代码同时跑 base 与 v6fix 两臂做严格同代码配对；
- 主跑已完成则跳过主跑模型调用；部分完成自动 --resume；官方抽取带 --resume 缓存；
- --dry-run 只做 0 API 预检并打印全部将执行的命令，不需要 API key、不花一分钱。

用法示例（PowerShell，先设好 $env:XIAORAG_LLM_API_KEY）：
  .venv\\Scripts\\python.exe scripts/eval/run_v6fix_exp116.py --dry-run
  .venv\\Scripts\\python.exe scripts/eval/run_v6fix_exp116.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "eval"))

from run_v4_full116 import (  # noqa: E402
    build_run_args, is_main_run_completed, preflight, _run_step,
)

# 本包新增的 frozen 配置键（旧 manifest 没有这些键时，默认值等价于 baseline/off/hard/False）
NEW_FROZEN_DEFAULTS = {
    "evidence_pool_mode": "baseline",
    "asset_card_max_items": 20,
    "asset_card_char_ratio": 0.25,
    "citation_repair": "off",
    "promotion_gate": "baseline",
    "page_hint_mode": "hard",
    "page_direct_max_units": 24,
    "delivery_page_mode": "baseline",
    "eval_contract_v2": False,
    # 老 v4 manifest 尚未记录审稿交接键时的语义默认值（off 与现默认完全一致）
    "review_handoff": "off",
    "review_self_consistency_gate": "off",
    "eval_contract_v3": False,
    "ready_list_count_delivery": "off",
    "protect_full_scan_inventory": False,
    "candidate_ledger": "off",
    "retrieval_enumeration_boost": False,
    "reviewer_disable_thinking": False,
}


REMOVED_FROZEN_KEYS = {
    "reranker_model", "reranker_device", "reranker_batch_size", "reranker_max_length",
    "rerank_k", "boilerplate_demotion", "evidence_synthesis", "evidence_synthesis_max_tokens",
    "constraint_gate", "condition_fidelity_prompt", "promotion_verify",
    "vision_cascade_max_verifier_calls",
}


def build_v6fix_run_args(
    base_args: list[str], *, evidence_pool_mode: str, citation_repair: str,
    promotion_gate: str, asset_card_max_items: int, asset_card_char_ratio: float,
    page_hint_mode: str = "hard", page_direct_max_units: int = 24,
    delivery_page_mode: str = "baseline", eval_contract_v2: bool = False,
    review_handoff: str = "off", review_self_consistency_gate: str = "off",
    eval_contract_v3: bool = False, ready_list_count_delivery: str = "off",
    protect_full_scan_inventory: str = "off",
    candidate_ledger: str = "on",
    retrieval_enumeration_boost: str = "on",
) -> list[str]:
    extra = [
        "--evidence-pool-mode", evidence_pool_mode,
        "--asset-card-max-items", str(asset_card_max_items),
        "--asset-card-char-ratio", str(asset_card_char_ratio),
        "--citation-repair", citation_repair,
        "--promotion-gate", promotion_gate,
        "--page-hint-mode", page_hint_mode,
        "--page-direct-max-units", str(page_direct_max_units),
        "--delivery-page-mode", delivery_page_mode,
        "--review-handoff", review_handoff,
        "--review-self-consistency-gate", review_self_consistency_gate,
        "--ready-list-count-delivery", ready_list_count_delivery,
        "--protect-full-scan-inventory", protect_full_scan_inventory,
        "--candidate-ledger", candidate_ledger,
        "--retrieval-enumeration-boost", retrieval_enumeration_boost,
    ]
    if eval_contract_v2:
        extra.append("--eval-contract-v2")
    if eval_contract_v3:
        extra.append("--eval-contract-v3")
    return [*base_args, *extra]


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _turn_usage(run_dir: Path) -> dict[str, Any]:
    used_tokens = 0
    used_calls = 0
    citation_raw_recorded = 0
    rejected_promotion_recorded = 0
    promoted_with_image_citation = 0
    turns_dir = run_dir / "turns"
    if turns_dir.is_dir():
        for f in turns_dir.glob("*.json"):
            try:
                r = json.loads(f.read_text(encoding="utf-8"))["result"]
            except (OSError, KeyError, ValueError):
                continue
            mu = r.get("model_usage") or {}
            used_tokens += mu.get("used_tokens", 0) or 0
            used_calls += mu.get("used_calls", 0) or 0
            if r.get("answer_candidate_raw") is not None:
                citation_raw_recorded += 1
            if r.get("rejected_promotion_candidate") is not None:
                rejected_promotion_recorded += 1
            pg = r.get("promotion_gate_trace") or {}
            if pg.get("promoted_by_vision") and pg.get("mode") == "strict_image_citation":
                promoted_with_image_citation += 1
    return {
        "used_tokens": used_tokens, "used_calls": used_calls,
        "answer_candidate_raw_count": citation_raw_recorded,
        "rejected_promotion_candidate_count": rejected_promotion_recorded,
        "strict_promoted_count": promoted_with_image_citation,
    }


def _official_metrics(summary: Mapping[str, Any]) -> dict[str, Any]:
    es = summary.get("evidence_sources") or {}
    return {
        "overall_acc": summary.get("overall_acc"),
        "overall_f1": summary.get("overall_f1"),
        "strict_full_rate": summary.get("overall_strict_full_score_rate"),
        "sin_acc": (summary.get("single_page") or {}).get("accuracy"),
        "mul_acc": (summary.get("cross_page") or {}).get("accuracy"),
        "una_acc": (summary.get("unanswerable") or {}).get("accuracy"),
        "table_acc": (es.get("Table") or {}).get("accuracy"),
        "chart_acc": (es.get("Chart") or {}).get("accuracy"),
    }


def _frozen_diff(run_dir_a: Path | None, run_dir_b: Path | None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if run_dir_a is None or run_dir_b is None:
        return {"available": False}
    fa_path = run_dir_a / "run-manifest.json"
    fb_path = run_dir_b / "run-manifest.json"
    if not fa_path.is_file() or not fb_path.is_file():
        return {"available": False}
    fa = _load_json(fa_path).get("frozen") or {}
    fb = _load_json(fb_path).get("frozen") or {}
    def norm(val: Any) -> Any:
        # 历史 manifest 若把基线模式存为旧字面量，统一按 baseline 口径比对，避免误报差异。
        return "baseline" if val == "legacy" else val

    for k in sorted((set(fa) | set(fb)) - REMOVED_FROZEN_KEYS):
        va = norm(fa.get(k, NEW_FROZEN_DEFAULTS.get(k, "<MISSING>")))
        vb = norm(fb.get(k, NEW_FROZEN_DEFAULTS.get(k, "<MISSING>")))
        if va != vb:
            out[k] = {"baseline": va, "new": vb}
    return {"available": True, "diff": out}


def _write_comparison(
    *, base_official_dir: Path | None, base_run_dir: Path | None,
    new_official_dir: Path, new_run_dir: Path, cmp_dir: Path,
    tag: str = "v6fix",
) -> None:
    new_sum_p = new_official_dir / "official_summary.json"
    if not new_sum_p.is_file():
        print("新臂官方评分尚未生成，跳过对比汇总。")
        return
    new_summary = _load_json(new_sum_p)
    new_rows = {
        r["task_id"]: r
        for l in (new_official_dir / "official_scores.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip() for r in [json.loads(l)]
    }
    base_summary = _load_json(base_official_dir / "official_summary.json") if (
        base_official_dir and (base_official_dir / "official_summary.json").is_file()
    ) else None
    base_rows = {
        r["task_id"]: r
        for l in (base_official_dir / "official_scores.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip() for r in [json.loads(l)]
    } if base_summary else {}

    frozen_diff = _frozen_diff(base_run_dir, new_run_dir)
    usage_new = _turn_usage(new_run_dir)
    usage_base = _turn_usage(base_run_dir) if base_run_dir else {}

    gains, drops = [], []
    if base_rows:
        for tid in sorted(set(base_rows) & set(new_rows)):
            b_s = base_rows[tid]["score"] or 0.0
            n_s = new_rows[tid]["score"] or 0.0
            if n_s - b_s > 1e-6:
                gains.append((tid.split(":")[-1], round(b_s, 4), round(n_s, 4), base_rows[tid].get("answer"), base_rows[tid].get("pred"), new_rows[tid].get("pred")))
            elif b_s - n_s > 1e-6:
                drops.append((tid.split(":")[-1], round(b_s, 4), round(n_s, 4), base_rows[tid].get("answer"), base_rows[tid].get("pred"), new_rows[tid].get("pred")))

    report = {
        "note": "官方规则 + deepseek-flash 抽取器口径（非官方默认 GPT-4o）；只对比分差，不读取金标进模型。",
        "baseline_official_dir": str(base_official_dir) if base_official_dir else None,
        "frozen_diff": frozen_diff,
        "metrics": {
            "baseline": _official_metrics(base_summary) if base_summary else None,
            "v6fix": _official_metrics(new_summary),
        },
        "paired_changes": {"gains_count": len(gains), "drops_count": len(drops), "gains": gains, "drops": drops},
        "model_usage": {"baseline": usage_base, "v6fix": usage_new},
    }
    cmp_dir.mkdir(parents=True, exist_ok=True)
    (cmp_dir / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    def pct(v):
        return f"{v * 100:.2f}%" if isinstance(v, (int, float)) else "-"

    lines = [
        f"# {tag} 验证对比（exp-116 开发集）",
        "",
        f"- 口径：官方规则 + `{new_summary.get('protocol_meta', {}).get('extractor_model')}` 抽取器（非官方 GPT-4o 口径）。",
        f"- frozen 差异审计（忽略新增键的 baseline 默认值）：`{json.dumps(frozen_diff, ensure_ascii=False)}`",
    ]
    if base_summary:
        lines += [
            "",
            "| 指标 | 基线 | 新臂 | 变化 |",
            "|---|---:|---:|---:|",
        ]
        mb, mn = report["metrics"]["baseline"], report["metrics"]["v6fix"]
        for k in mb:
            if k is None:
                continue
            bv, nv = mb[k], mn[k]
            delta = f"{(nv - bv) * 100:+.2f} pp" if isinstance(bv, (int, float)) and isinstance(nv, (int, float)) else "-"
            lines.append(f"| {k} | {pct(bv)} | {pct(nv)} | {delta} |")
        lines += [
            "",
            f"- 配对涨分 {len(gains)} 题、降分 {len(drops)} 题。",
            (
                "- 模型侧用量（不含抽取器）：基线 "
                f"{usage_base.get('used_tokens', 0):,} tokens / {usage_base.get('used_calls', 0)} calls → v6fix "
                f"{usage_new['used_tokens']:,} tokens / {usage_new['used_calls']:,} calls。"
            ),
            f"- 审计计数：v6fix `answer_candidate_raw` 落盘 {usage_new['answer_candidate_raw_count']} 次，`rejected_promotion_candidate` 拦截 {usage_new['rejected_promotion_candidate_count']} 次，strict 门控下合法图片引用上浮 {usage_new['strict_promoted_count']} 次。",
            "",
            "## 涨分题",
        ]
        for sid, bs, ns, gold, bp, np_ in gains:
            lines.append(f"- `{sid}`：{bs} → {ns}｜金标 `{gold}`｜基线答 `{bp}` → 新答 `{np_}`")
        lines.append("\n## 降分题")
        for sid, bs, ns, gold, bp, np_ in drops:
            lines.append(f"- `{sid}`：{bs} → {ns}｜金标 `{gold}`｜基线答 `{bp}` → 新答 `{np_}`")
    (cmp_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines), flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", default="v61-free-exp116-v1")
    ap.add_argument("--arm", choices=("v6fix", "base", "both"), default="v6fix",
                    help="默认只跑 v6fix 一臂复用现成 v4 基线；both 则用同代码新跑 base 与 v6fix 严格配对")
    ap.add_argument("--index", type=Path, default=Path("var/mmlong-exp-116-v4-hfix/unit-index"))
    ap.add_argument("--baseline-official-dir", type=Path,
                    default=Path("outputs/eval/mmlong-v4-full116-hfix-v1-official-flash"))
    ap.add_argument("--baseline-run-dir", type=Path,
                    default=Path("outputs/eval/mmlong-v4-full116-hfix-v1-run"))
    ap.add_argument("--evidence-pool-mode", choices=("baseline", "content_first"), default="content_first")
    ap.add_argument("--citation-repair", choices=("off", "id_sync"), default="id_sync")
    ap.add_argument("--promotion-gate", choices=("baseline", "strict_image_citation"), default="strict_image_citation")
    ap.add_argument("--asset-card-max-items", type=int, default=20)
    ap.add_argument("--asset-card-char-ratio", type=float, default=0.25)
    ap.add_argument("--page-hint-mode", choices=("hard", "soft_union"), default="soft_union")
    ap.add_argument("--page-direct-max-units", type=int, default=24)
    ap.add_argument("--delivery-page-mode", choices=("baseline", "candidate_pages"), default="candidate_pages")
    ap.add_argument("--eval-contract-v2", action=argparse.BooleanOptionalAction, default=True,
                    help="默认开启评测契约 v2；传 --no-eval-contract-v2 可单独关掉做消融")
    ap.add_argument("--eval-contract-v3", action=argparse.BooleanOptionalAction, default=True,
                    help="默认开启评测契约 v3；传 --no-eval-contract-v3 复现纯 v6.2 契约做消融")
    ap.add_argument("--ready-list-count-delivery", choices=("off", "on"), default="on",
                    help="默认开启零附图清单计数窄补图；传 --ready-list-count-delivery off 关闭做消融")
    ap.add_argument("--protect-full-scan-inventory", choices=("off", "on"), default="on",
                    help="默认保护 full_scan 全量资产清单不被卡片配额截断；传 --protect-full-scan-inventory off 关闭做消融")
    ap.add_argument("--retrieval-enumeration-boost", choices=("off", "on"), default="on",
                    help="默认开启 List/计数检索预算装满与父块补全；传 --retrieval-enumeration-boost off 关闭")
    ap.add_argument("--candidate-ledger", choices=("off", "on"), default="on",
                    help="默认开启 List/计数跨轮候选登记簿与交卷完备性核对；传 --candidate-ledger off 关闭做消融")
    ap.add_argument("--review-self-consistency-gate", choices=("off", "on"), default="on",
                    help="默认开启审稿自证冲突护栏（v6.3）；传 --review-self-consistency-gate off 复现纯 v6.2 对照/消融")
    ap.add_argument("--review-handoff", choices=("off", "on"), default="on",
                    help="默认开启审稿交接备注给回答器（0 额外模型调用）；传 --review-handoff off 关闭")
    ap.add_argument("--model", default="deepseek-flash")
    ap.add_argument("--base-url", default="https://api.deepseek.com/v1")
    ap.add_argument("--extractor-model", default="deepseek-flash")
    ap.add_argument("--skip-official", action="store_true", help="只跑 0 API 本地评分，不调用官方抽取器")
    ap.add_argument("--dry-run", action="store_true", help="0 API 预检并打印命令，不调用任何模型")
    args = ap.parse_args()

    tasks = Path("outputs/eval/mmlong-exp-116/tasks.jsonl")
    task_manifest = Path("outputs/eval/mmlong-exp-116/manifest.json")
    model_dir = Path("models/bge-m3")
    vision_page_root = Path("var/mmlong-exp-116-v2/parsed/documents")

    task_info = preflight(
        tasks=tasks, task_manifest=task_manifest, index_dir=args.index, model_dir=model_dir,
        vision_page_root=vision_page_root, dry_run=args.dry_run,
        with_official=not args.skip_official,
    )
    expected = int(task_info.get("task_count") or 116)
    python = Path(sys.executable)

    arms = ["base", "v6fix"] if args.arm == "both" else [args.arm]
    dirs: dict[str, tuple[Path, Path]] = {}
    for arm in arms:
        suffix = "v6fix" if args.tag.endswith("v6fix") and arm == "v6fix" else f"{args.tag}-{arm}"
        run_dir = Path(f"outputs/eval/{suffix}-run")
        score_dir = Path(f"outputs/eval/{suffix}-score")
        official_dir = Path(f"outputs/eval/{suffix}-official-flash")
        dirs[arm] = (run_dir, official_dir)

        completed = is_main_run_completed(run_dir, expected)
        use_resume = (run_dir / "runs.jsonl").is_file() and not completed
        run_args = build_run_args(
            tasks=tasks, task_manifest=task_manifest, index_dir=args.index, run_dir=run_dir,
            vision_page_root=vision_page_root, answer_view_filter_mode="conservative_append",
            answer_view_filter_max_extra=8, model=args.model, base_url=args.base_url, resume=use_resume,
        )
        if arm == "v6fix":
            run_args = build_v6fix_run_args(
                run_args, evidence_pool_mode=args.evidence_pool_mode,
                citation_repair=args.citation_repair, promotion_gate=args.promotion_gate,
                asset_card_max_items=args.asset_card_max_items,
                asset_card_char_ratio=args.asset_card_char_ratio,
                page_hint_mode=args.page_hint_mode,
                page_direct_max_units=args.page_direct_max_units,
                delivery_page_mode=args.delivery_page_mode,
                eval_contract_v2=args.eval_contract_v2,
                review_handoff=args.review_handoff,
                review_self_consistency_gate=args.review_self_consistency_gate,
                eval_contract_v3=args.eval_contract_v3,
                ready_list_count_delivery=args.ready_list_count_delivery,
                protect_full_scan_inventory=args.protect_full_scan_inventory,
                candidate_ledger=args.candidate_ledger,
                retrieval_enumeration_boost=args.retrieval_enumeration_boost,
            )

        if completed:
            print(f"[{arm}] 主跑已完成 {expected}/{expected}，跳过主跑模型调用：{run_dir}")
        else:
            _run_step(python, run_args, dry_run=args.dry_run, label=f"{arm} 主跑（付费 API，支持断点续跑）")
            if not args.dry_run and not is_main_run_completed(run_dir, expected):
                print(f"{arm} 未全部完成；请用同一命令加 --resume 或重跑本脚本自动续跑。")
                return 2

        if not args.dry_run and (score_dir / "scores.jsonl").is_file():
            print(f"[{arm}] 本地离线评分已存在，跳过：{score_dir}")
        else:
            _run_step(
                python,
                [
                    str(ROOT / "scripts" / "eval" / "score_run.py"),
                    "--tasks", str(tasks), "--task-manifest", str(task_manifest),
                    "--runs", str(run_dir / "runs.jsonl"), "--output-dir", str(score_dir), "--top-k", "10",
                ],
                dry_run=args.dry_run, label=f"{arm} 本地离线评分（0 API）",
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
                dry_run=args.dry_run, label=f"{arm} 官方规则评分（抽取器 {args.extractor_model}，带缓存）",
            )

    if not args.dry_run and not args.skip_official:
        base_off, base_run = (
            dirs["base"][1] if "base" in dirs else args.baseline_official_dir,
            dirs["base"][0] if "base" in dirs else args.baseline_run_dir,
        )
        if "base" not in dirs and not (base_off / "official_summary.json").is_file():
            base_off, base_run = None, None
        new_arm = "v6fix" if "v6fix" in dirs else "base"
        cmp_dir = Path(f"outputs/eval/{args.tag}-comparison")
        _write_comparison(
            base_official_dir=base_off, base_run_dir=base_run,
            new_official_dir=dirs[new_arm][1], new_run_dir=dirs[new_arm][0], cmp_dir=cmp_dir,
            tag=args.tag,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
