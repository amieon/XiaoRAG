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
    parser.add_argument("--embedding-device", default="cpu", help="仅 local_hybrid 生效")
    parser.add_argument("--embedding-batch-size", type=int, default=16, help="仅 local_hybrid 生效")
    parser.add_argument("--reranker-model", help="本地 Cross-Encoder；默认不启用，禁止隐式下载")
    parser.add_argument("--reranker-device", default="cpu")
    parser.add_argument("--reranker-batch-size", type=int, default=8)
    parser.add_argument("--reranker-max-length", type=int, default=512)
    parser.add_argument("--rerank-k", type=int, default=50, help="RRF 后进入 CE 的候选数")
    parser.add_argument(
        "--boilerplate-demotion", action="store_true",
        help="在最终排序中稳定降权跨页重复脚注，不删除证据",
    )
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
        "--vision-cascade-mode", choices=("off", "a", "b", "d"), default="off",
        help="实验性单图 bbox 观察与级联；默认 off 完全保持原行为",
    )
    parser.add_argument("--vision-cascade-max-images", type=int, default=8)
    parser.add_argument("--vision-cascade-max-calls", type=int, default=10)
    parser.add_argument("--vision-cascade-max-verifier-calls", type=int, default=2)
    parser.add_argument("--vision-cascade-max-tokens", type=int, default=1600)
    parser.add_argument(
        "--vision-cascade-unresolved", choices=("partial", "keep_original"), default="partial",
    )
    parser.add_argument(
        "--neighbor-expansion", choices=("off", "auto"), default="off",
        help="MAGE-Lite：固定预算内以相关邻页证据置换低分尾部；默认 off",
    )
    parser.add_argument(
        "--evidence-synthesis", choices=("off", "auto"), default="off",
        help="SLIDERS-Lite：对数值/比较/列表证据做结构化调和与保守计算；默认 off",
    )
    parser.add_argument("--evidence-synthesis-max-tokens", type=int, default=1600)
    parser.add_argument(
        "--answer-context-page-delivery",
        choices=("off", "conservative", "conservative_append", "conservative_append_all"),
        default="off",
        help=(
            "独立整页交付：off 关闭；conservative 保守门槛选页替换合并；conservative_append 非 ready 只增不减补页；"
            "conservative_append_all 不分 ready/non-ready 均只增不减补页至上限；默认 off"
        ),
    )
    parser.add_argument(
        "--constraint-gate", choices=("off", "year_consistency"), default="off",
        help="代码级显式条件一致性门禁：year_consistency 在 ready 证据与问题显式年份零交集时转复核拒答/整页图复核；默认 off",
    )
    parser.add_argument(
        "--condition-fidelity-prompt", action="store_true",
        help="注入硬条件保真补充提示词（审稿不改年份/人群/专名、回答人数换算与整页图核对、单值不套数组等）；默认关闭",
    )
    parser.add_argument(
        "--answer-view-filter-mode", choices=("strict", "conservative_append"), default="strict",
        help="reviewer ready 点名证据的过滤方式：strict 只保留点名项（默认）；conservative_append 点名优先并补入少量未点名证据",
    )
    parser.add_argument("--answer-view-filter-max-extra", type=int, default=8)
    parser.add_argument(
        "--evidence-pool-mode", choices=("legacy", "content_first"), default="legacy",
        help=(
            "证据池分配模式：legacy 为历史顺序（资产清单优先）；content_first 让正文/表格行先占预算，"
            "非点名资产清单卡片按文本去重并限额放后、有图时不砍半文本视图；默认 legacy"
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
        "--delivery-page-mode", choices=("legacy", "candidate_pages"), default="legacy",
        help=(
            "整页交付选页方式：legacy 仅在被截断的最终视图内选页（默认）；candidate_pages 面向全部候选上下文"
            "按封面直取/审稿 open/问题实体正文页选页并同步把锚点证据补入视图；默认 legacy"
        ),
    )
    parser.add_argument(
        "--eval-contract-v2", action="store_true",
        help=(
            "启用评测专用契约 v2（仅评测 concise_answers 下注入：百分点写纯数字禁 percentage points、短标签零后缀、"
            "多并列项强制数组、审稿补检拆短查询；配合 condition_fidelity 时去除强制人数换算）；默认关闭"
        ),
    )
    parser.add_argument(
        "--review-handoff", choices=("off", "on"), default="off",
        help=(
            "on 时把最后一轮审稿 reason 摘要作为审查备注传入回答器 payload 辅助条件与数值口径核对（0 额外模型调用）；默认 off"
        ),
    )
    parser.add_argument(
        "--promotion-verify", choices=("off", "on"), default="off",
        help=(
            "on 时仅对即将发生 partial→answered 上浮的候选追加一次短视觉核验调用，拦截拿替代年份/指标硬答的上浮；默认 off"
        ),
    )
    parser.add_argument(
        "--citation-repair", choices=("off", "id_sync"), default="off",
        help="id_sync：在严格校验前用纯代码对齐正文 [ev_...] 与 evidence_ids 数组，避免正确答案被占位句覆盖；默认 off",
    )
    parser.add_argument(
        "--promotion-gate", choices=("legacy", "strict_image_citation"), default="legacy",
        help=(
            "strict_image_citation：收紧 partial→answered 上浮（审稿 impossible/无进展不上浮、必须引用本次发出图片 ID），"
            "且审稿 impossible 时不追加候选页图；默认 legacy"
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
    return parser


def _config(args: argparse.Namespace) -> dict:
    return {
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
        "vision_cascade_max_verifier_calls": args.vision_cascade_max_verifier_calls,
        "vision_cascade_max_tokens": args.vision_cascade_max_tokens,
        "vision_cascade_unresolved": args.vision_cascade_unresolved,
        "neighbor_expansion": args.neighbor_expansion,
        "evidence_synthesis": args.evidence_synthesis,
        "evidence_synthesis_max_tokens": args.evidence_synthesis_max_tokens,
        "answer_context_page_delivery": args.answer_context_page_delivery,
        "constraint_gate": args.constraint_gate,
        "condition_fidelity_prompt": bool(args.condition_fidelity_prompt),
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
        "promotion_verify": args.promotion_verify,
        "retrieval_backend": args.retrieval_backend,
        "retrieval_rrf_k": args.rrf_k,
        "retrieval_dense_weight": args.dense_weight,
        "retrieval_bm25_weight": args.bm25_weight,
        "retrieval_device": args.embedding_device,
        "retrieval_embed_batch_size": args.embedding_batch_size,
        "reranker_model": args.reranker_model,
        "reranker_device": args.reranker_device,
        "reranker_batch_size": args.reranker_batch_size,
        "reranker_max_length": args.reranker_max_length,
        "rerank_k": args.rerank_k,
        "boilerplate_demotion": args.boilerplate_demotion,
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


def validate_vision_cascade_args(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    if args.vision_cascade_mode != "off" and not args.vision_final_open:
        parser.error("--vision-cascade-mode_requires_--vision-final-open")
    if args.vision_cascade_mode in {"a", "d"} and not args.vision_page_root:
        parser.error("--vision-cascade-mode_a_or_d_requires_--vision-page-root")
    for value, option, minimum in (
        (args.vision_cascade_max_images, "--vision-cascade-max-images", 0),
        (args.vision_cascade_max_calls, "--vision-cascade-max-calls", 1),
        (args.vision_cascade_max_verifier_calls, "--vision-cascade-max-verifier-calls", 0),
        (args.vision_cascade_max_tokens, "--vision-cascade-max-tokens", 128),
        (args.evidence_synthesis_max_tokens, "--evidence-synthesis-max-tokens", 128),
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
