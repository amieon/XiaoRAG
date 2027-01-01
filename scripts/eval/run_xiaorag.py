#!/usr/bin/env python3
"""逐题运行 XiaoRAG 本地评测并生成 eval-run.v1；不连接 pgvector。

默认 retrieval_backend=local_bm25；显式选择 local_hybrid 时才加载索引自带的
embeddings.npy 与本地嵌入模型，做 dense＋BM25 RRF 融合。
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from evaluation.io import read_json, read_jsonl
from evaluation.runner import run_xiaorag_evaluation
from evaluation.tasks import validate_eval_tasks
from online import OpenAICompatibleChatClient


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--task-manifest", type=Path, required=True)
    parser.add_argument(
        "--index", type=Path, required=True,
        help="本地 hybrid-retrieval-index.v1；默认仅使用 BM25",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume", action="store_true", help="严格核对冻结配置后从任务前缀续跑")
    parser.add_argument(
        "--retrieval-backend", choices=("local_bm25", "local_hybrid"), default="local_bm25",
        help="local_hybrid 需要索引自带 embeddings.npy 与本地嵌入模型；默认保持 BM25 基线",
    )
    parser.add_argument("--rrf-k", type=int, default=60, help="仅 local_hybrid 生效")
    parser.add_argument("--dense-weight", type=float, default=1.0, help="仅 local_hybrid 生效")
    parser.add_argument("--bm25-weight", type=float, default=1.0, help="仅 local_hybrid 生效")
    parser.add_argument("--fusion-kernel", choices=("rrf", "exp_decay", "quantile_linear"), default="rrf",
                        help="仅 local_hybrid 生效；默认 rrf 保持原行为，exp_decay 为指数衰减排名核，quantile_linear 为分位数线性分数核")
    parser.add_argument("--exp-tau-bm25", type=float, default=5.0, help="exp_decay 下 BM25 衰减常数 tau_b")
    parser.add_argument("--exp-tau-dense", type=float, default=30.0, help="exp_decay 下 dense 衰减常数 tau_d")
    parser.add_argument("--quantile-lo", type=float, default=5.0, help="quantile_linear 下分位数下锚点百分位（默认 5.0）")
    parser.add_argument("--quantile-hi", type=float, default=95.0, help="quantile_linear 下分位数上锚点百分位（默认 95.0）")
    parser.add_argument("--context-view-content-page-cap", type=int, default=0,
                        help="非点名正文回答视图两轮页级多样性装填上限（0=关闭保持原行为，1=首轮每页先装最多1块正文）")
    parser.add_argument("--search-scope-boost", choices=("on", "off"), default="on",
                        help="off 时关闭内建 search_scope 范围分类交付，回退 ac04524（v68view-scope 70.51%）原生枚举分支；默认 on 保持现状")
    parser.add_argument("--visual-answer-crop-delivery", choices=("on", "off"), default="on",
                        help="on（默认）时把审稿 answer_evidence_ids 点名图表行漏发的局部 crop 追加交付给回答器（0 额外 LLM 调用）")
    parser.add_argument("--embedding-device", default="cpu", help="仅 local_hybrid 生效")
    parser.add_argument("--embedding-batch-size", type=int, default=16, help="仅 local_hybrid 生效")
    parser.add_argument("--base-url", default=os.environ.get("XIAORAG_LLM_BASE_URL"))
    parser.add_argument("--model", default=os.environ.get("XIAORAG_LLM_MODEL"))
    parser.add_argument("--api-key-env", default="XIAORAG_LLM_API_KEY")
    parser.add_argument("--allow-no-api-key", action="store_true")
    parser.add_argument("--without-response-format", action="store_true")
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--principal", action="append", required=True)
    parser.add_argument(
        "--accept-quality", action="append", choices=("pass", "review", "unknown"),
        default=[], help="默认只接受 pass；fail 永远不可接受",
    )
    parser.add_argument("--max-replan-rounds", type=int, choices=(0, 1, 2), default=2)
    parser.add_argument("--max-search-calls", type=int, default=24)
    parser.add_argument("--max-model-calls", type=int, default=12)
    parser.add_argument("--max-model-tokens", type=int, default=30000)
    parser.add_argument("--evidence-view-chars", type=int, default=20000)
    parser.add_argument("--max-groups", type=int, default=8)
    parser.add_argument("--max-top-k", type=int, default=20)
    parser.add_argument("--max-candidate-k", type=int, default=200)
    parser.add_argument("--max-context-budget-chars", type=int, default=20000)
    parser.add_argument("--max-refill-rounds", type=int, choices=(0, 1, 2), default=2)
    parser.add_argument("--planner-max-tokens", type=int, default=2400)
    parser.add_argument("--reviewer-max-tokens", type=int, default=2400)
    parser.add_argument("--answer-max-tokens", type=int, default=3200)
    parser.add_argument(
        "--vision-final-open", action="store_true",
        help="把 reviewer 点名的已授权图片裁块和整页图交给最终回答器；默认关闭",
    )
    parser.add_argument(
        "--vision-page-root", type=Path,
        help="解析批次 documents 根目录；按 document_id 安全解析整页图",
    )
    parser.add_argument("--vision-max-crops", type=int, default=4)
    parser.add_argument("--vision-max-pages", type=int, default=2)
    parser.add_argument(
        "--vision-cascade-mode", choices=("off", "b"), default="off",
        help="实验性单图 bbox 观察与级联 B；默认 off 完全保持原行为",
    )
    parser.add_argument("--vision-cascade-max-images", type=int, default=8)
    parser.add_argument("--vision-cascade-max-calls", type=int, default=10)
    parser.add_argument("--vision-cascade-max-tokens", type=int, default=1600)
    parser.add_argument(
        "--vision-cascade-unresolved", choices=("partial", "keep_original"), default="partial",
    )
    parser.add_argument(
        "--neighbor-expansion", choices=("off", "auto"), default="off",
        help="MAGE-Lite：固定预算内以相关邻页证据置换低分尾部；默认 off",
    )
    parser.add_argument(
        "--answer-context-page-delivery",
        choices=("off", "conservative_append"),
        default="off",
        help="独立整页交付：off 关闭（默认）；conservative_append 审稿非 ready 时只增不减补候选页整图",
    )
    parser.add_argument(
        "--answer-view-filter-mode", choices=("strict", "conservative_append"), default="strict",
        help="reviewer ready 点名证据的过滤方式：strict 只保留点名项（默认）；conservative_append 点名优先并补入少量未点名证据",
    )
    parser.add_argument("--answer-view-filter-max-extra", type=int, default=8)
    parser.add_argument(
        "--evidence-pool-mode", choices=("baseline", "content_first"), default="baseline",
        help=(
            "证据池分配模式：baseline 为历史顺序（资产清单优先）；content_first 让正文/表格行先占预算，"
            "非点名资产清单卡片按文本去重并限额放后、有图时不砍半文本视图；默认 baseline"
        ),
    )
    parser.add_argument("--asset-card-max-items", type=int, default=20)
    parser.add_argument("--asset-card-char-ratio", type=float, default=0.25)
    parser.add_argument(
        "--page-hint-mode", choices=("hard", "soft_union"), default="hard",
        help=(
            "hard：页码线索硬过滤候选集（默认旧行为）；soft_union：不缩小语义检索集合，另按目标物理页与前 4 页窗口"
            "直取非卡片正文单元注入（识别英文 second page 等序数），防页码位置词锁死跨页证据；默认 hard"
        ),
    )
    parser.add_argument("--page-direct-max-units", type=int, default=24)
    parser.add_argument(
        "--delivery-page-mode", choices=("baseline", "candidate_pages"), default="baseline",
        help=(
            "整页交付选页方式：baseline 仅在被截断的最终视图内选页（默认）；candidate_pages 面向全部候选上下文"
            "按封面直取/审稿 open/问题实体正文页选页并同步把锚点证据补入视图；默认 baseline"
        ),
    )
    parser.add_argument(
        "--eval-contract-v2", action="store_true",
        help=(
            "启用评测专用契约 v2（仅评测 concise_answers 下注入：百分点写纯数字禁 percentage points、短标签零后缀、"
            "多并列项强制数组、审稿补检拆短查询、按原文百分比口径作答）；默认关闭"
        ),
    )
    parser.add_argument(
        "--review-handoff", choices=("off", "on"), default="off",
        help=(
            "on 时把最后一轮审稿 reason 摘要作为审查备注传入回答器 payload 辅助条件与数值口径核对（0 额外模型调用）；默认 off"
        ),
    )
    parser.add_argument(
        "--review-self-consistency-gate", choices=("off", "on"), default="off",
        help=(
            "on 时拦截审稿自认把题面年份/人群/机构当笔误替换、年份不一致仍采信、或所问页码不存在"
            "却仍判 ready 的自相矛盾审稿，改判 impossible 走诚实拒答（0 额外调用）；默认 off"
        ),
    )
    parser.add_argument(
        "--eval-contract-v3", action="store_true",
        help="在评测契约基础上使用 v3 段替代 v2 段（明确人数换算、区分合计与分别计数、禁否定头、原文排版照抄）；默认关闭",
    )
    parser.add_argument(
        "--ready-list-count-delivery", choices=("off", "on"), default="off",
        help="on 时若清单/条目计数题审稿 ready 但未附任何图，窄触发只增不减补至多 2 页原图核对漏项；默认 off",
    )
    parser.add_argument(
        "--protect-full-scan-inventory", choices=("off", "on"), default="off",
        help="on 时保护 full_scan 全量资产清单不被 content_first 卡片配额/20 条上限截断；默认 off",
    )
    parser.add_argument(
        "--reviewer-disable-thinking", action="store_true",
        help="审稿调用显式关闭思考模式（减少审稿长思考链输出 token 开销）；默认关闭（保持端点默认思考设置）",
    )
    parser.add_argument(
        "--retrieval-enumeration-boost", choices=("off", "on"), default="off",
        help=(
            "on 时对 List/计数意图题启用检索按字符预算装满与父块补全（不再被 top_k=10 截断浪费预算，"
            "同父完整父块优先入上下文并保留进最终视图）；默认 off"
        ),
    )
    parser.add_argument(
        "--candidate-ledger", choices=("off", "on"), default="off",
        help=(
            "on 时启用 List/计数跨轮候选登记簿（审稿顺带输出笔记、合并去重与证据溯源、交卷完备性核对，"
            "最多触发 1 次自我核对调用；仅作用于题面列举/计数意图，不读金标格式）；默认 off"
        ),
    )
    parser.add_argument(
        "--enum-page-boost", choices=("off", "on"), default="off",
        help=(
            "v6.7：on 时对 List/计数意图题在最终回答视图阶段做种子 kNN 页序扩展与整页原子装填"
            "（审稿过程完全不变）；默认 off"
        ),
    )
    parser.add_argument(
        "--enum-page-view-chars", type=int, default=40000,
        help="--enum-page-boost on 时枚举意图题最终回答视图的字符预算（默认 40000）",
    )
    parser.add_argument(
        "--enum-page-max-pages", type=int, default=80,
        help="--enum-page-boost on 时最多准备的候选页数上限（默认 80）",
    )
    parser.add_argument(
        "--v68-scope-page-lock", choices=("off", "on"), default="off",
        help="v6.8：题面显式限定页码（on pages X...）时整页候选只装指定页，默认 off",
    )
    parser.add_argument(
        "--v68-footer-page-labels", choices=("off", "on"), default="off",
        help="v6.8：用版面页脚块真实页码修正 printed_page_numbers（替换线性偏移估算），默认 off",
    )
    parser.add_argument(
        "--v68-aligned-page-images", choices=("off", "on"), default="off",
        help="v6.8：关键整页（锁定页/图注优先页）原图与整页文本同步交付，视觉图注页优先装填，默认 off",
    )
    parser.add_argument(
        "--v68-ledger-discipline", choices=("off", "on"), default="off",
        help="v6.8：审稿候选登记纪律补充 + 回答器 unsure 候选原文线索卡，默认 off",
    )
    parser.add_argument(
        "--v68-image-max-pages", type=int, default=10,
        help="--v68-aligned-page-images on 时页原图同步交付的最大页数上限（默认 10）",
    )
    parser.add_argument(
        "--citation-repair", choices=("off", "id_sync"), default="off",
        help="id_sync：在严格校验前用纯代码对齐正文 [ev_...] 与 evidence_ids 数组，避免正确答案被占位句覆盖；默认 off",
    )
    parser.add_argument(
        "--promotion-gate", choices=("baseline", "strict_image_citation"), default="baseline",
        help=(
            "strict_image_citation：收紧 partial→answered 上浮（审稿 impossible/无进展不上浮、必须引用本次发出图片 ID），"
            "且审稿 impossible 时不追加候选页图；默认 baseline"
        ),
    )
    parser.add_argument(
        "--direct-plan", action="store_true",
        help="首计划使用确定性单组语义检索，不调用规划 LLM；用于检索／回答基线",
    )
    parser.add_argument(
        "--concise-answers", action="store_true",
        help="开启评测专用简洁结构化答案契约（默认关闭，日常自然语言对话不注入）；不读取 answer_spec 金标字段",
    )
    parser.add_argument(
        "--review-condition-gate", choices=("off", "on"), default="off",
        help=(
            "on 时启用审稿条件槽位核验与通用按需开图契约（condition_checks 原文 span 程序核验，"
            "ready 存在未核验 missing 条件时改判 impossible 并交回答器结合文本/原图复核；open_evidence_ids "
            "支持文本缺视觉细节时请求看原图；0 额外 LLM 调用）；默认 off 保持原行为"
        ),
    )
    return parser


def _config(args: argparse.Namespace) -> dict:
    cfg = {
        "base_url": args.base_url, "model": args.model,
        "response_format": not args.without_response_format,
        "disable_thinking": args.disable_thinking, "timeout": args.timeout,
        "principals": sorted(set(args.principal)),
        "accepted_quality_statuses": sorted(set(args.accept_quality or ["pass"])),
        "planner_max_tokens": args.planner_max_tokens,
        "reviewer_max_tokens": args.reviewer_max_tokens,
        "answer_max_tokens": args.answer_max_tokens,
        "concise_answers": args.concise_answers,
        "direct_plan": args.direct_plan,
        "vision_final_open": args.vision_final_open,
        "vision_page_root": str(args.vision_page_root) if args.vision_page_root else None,
        "vision_max_crops": args.vision_max_crops,
        "vision_max_pages": args.vision_max_pages,
        "vision_cascade_mode": args.vision_cascade_mode,
        "vision_cascade_max_images": args.vision_cascade_max_images,
        "vision_cascade_max_calls": args.vision_cascade_max_calls,
        "vision_cascade_max_tokens": args.vision_cascade_max_tokens,
        "vision_cascade_unresolved": args.vision_cascade_unresolved,
        "neighbor_expansion": args.neighbor_expansion,
        "answer_context_page_delivery": args.answer_context_page_delivery,
        "answer_view_filter_mode": args.answer_view_filter_mode,
        "answer_view_filter_max_extra": args.answer_view_filter_max_extra,
        "evidence_pool_mode": args.evidence_pool_mode,
        "asset_card_max_items": args.asset_card_max_items,
        "asset_card_char_ratio": args.asset_card_char_ratio,
        "citation_repair": args.citation_repair,
        "promotion_gate": args.promotion_gate,
        "page_hint_mode": args.page_hint_mode,
        "page_direct_max_units": args.page_direct_max_units,
        "delivery_page_mode": args.delivery_page_mode,
        "eval_contract_v2": bool(args.eval_contract_v2),
        "review_handoff": args.review_handoff,
        "review_self_consistency_gate": args.review_self_consistency_gate,
        "eval_contract_v3": bool(args.eval_contract_v3),
        "ready_list_count_delivery": args.ready_list_count_delivery,
        "protect_full_scan_inventory": args.protect_full_scan_inventory == "on",
        "candidate_ledger": args.candidate_ledger,
        "retrieval_enumeration_boost": args.retrieval_enumeration_boost == "on",
        "enum_page_boost": args.enum_page_boost == "on",
        "enum_page_view_chars": args.enum_page_view_chars,
        "enum_page_max_pages": args.enum_page_max_pages,
        "v68_scope_page_lock": args.v68_scope_page_lock == "on",
        "v68_footer_page_labels": args.v68_footer_page_labels == "on",
        "v68_aligned_page_images": args.v68_aligned_page_images == "on",
        "v68_ledger_discipline": args.v68_ledger_discipline == "on",
        "v68_image_max_pages": args.v68_image_max_pages,
        "reviewer_disable_thinking": bool(args.reviewer_disable_thinking),
        "retrieval_backend": args.retrieval_backend,
        "retrieval_rrf_k": args.rrf_k,
        "retrieval_dense_weight": args.dense_weight,
        "retrieval_bm25_weight": args.bm25_weight,
        "retrieval_fusion_kernel": args.fusion_kernel,
        "retrieval_exp_tau_bm25": args.exp_tau_bm25,
        "retrieval_exp_tau_dense": args.exp_tau_dense,
        "retrieval_quantile_lo": args.quantile_lo,
        "retrieval_quantile_hi": args.quantile_hi,
        "retrieval_device": args.embedding_device,
        "retrieval_embed_batch_size": args.embedding_batch_size,
        "guardrails": {
            "max_groups": args.max_groups, "max_top_k": args.max_top_k,
            "max_candidate_k": args.max_candidate_k,
            "max_context_budget_chars": args.max_context_budget_chars,
            "max_refill_rounds": args.max_refill_rounds,
        },
        "chat": {
            "max_replan_rounds": args.max_replan_rounds,
            "max_search_calls": args.max_search_calls,
            "max_model_calls": args.max_model_calls,
            "max_model_tokens": args.max_model_tokens,
            "evidence_view_chars": args.evidence_view_chars,
        },
    }
    # 默认 0 时不写入 config，保证默认运行产出的 frozen 与历史配置逐字节一致。
    if args.context_view_content_page_cap > 0:
        cfg["context_view_content_page_cap"] = int(args.context_view_content_page_cap)
    # 同理，两个新开关仅在显式关闭（非默认）时写入 frozen，保持历史默认配置逐字节一致。
    if args.search_scope_boost != "on":
        cfg["search_scope_boost"] = False
    if args.visual_answer_crop_delivery != "on":
        cfg["visual_answer_crop_delivery"] = False
    # 仅在显式开启时写入 config/frozen，保证默认 frozen 与历史配置逐字节一致。
    if args.review_condition_gate == "on":
        cfg["review_condition_gate"] = "on"
    return cfg


def validate_vision_cascade_args(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    if args.vision_cascade_mode != "off" and not args.vision_final_open:
        parser.error("--vision-cascade-mode_requires_--vision-final-open")
    for value, option, minimum in (
        (args.vision_cascade_max_images, "--vision-cascade-max-images", 0),
        (args.vision_cascade_max_calls, "--vision-cascade-max-calls", 1),
        (args.vision_cascade_max_tokens, "--vision-cascade-max-tokens", 128),
    ):
        if value < minimum:
            parser.error(f"{option}_must_be_at_least_{minimum}")


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if not args.base_url:
        parser.error("--base_url_or_XIAORAG_LLM_BASE_URL_required")
    if not args.model:
        parser.error("--model_or_XIAORAG_LLM_MODEL_required")
    if args.vision_page_root and not args.vision_final_open:
        parser.error("--vision-page-root_requires_--vision-final-open")
    if args.context_view_content_page_cap < 0:
        parser.error("--context-view-content-page-cap_must_be_nonnegative")
    validate_vision_cascade_args(args, parser)
    try:
        tasks = validate_eval_tasks(read_jsonl(args.tasks))
        task_manifest = read_json(args.task_manifest)
        client = OpenAICompatibleChatClient(
            base_url=args.base_url, model=args.model, api_key_env=args.api_key_env,
            timeout=args.timeout, require_api_key=not args.allow_no_api_key,
            disable_thinking=args.disable_thinking,
        )
        result = run_xiaorag_evaluation(
            tasks, task_manifest, index_dir=args.index, output_dir=args.output_dir,
            client=client, config=_config(args), resume=args.resume,
        )
        print(json.dumps({
            "status": result["status"], "task_count": result["task_count"],
            "completed_tasks": result["completed_tasks"], "error_count": result["error_count"],
            "retrieval_backend": result["frozen"]["retrieval_backend"],
            "runs": str(args.output_dir / "runs.jsonl"),
        }, ensure_ascii=False))
        return 0
    except (ValueError, RuntimeError, OSError, KeyError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
