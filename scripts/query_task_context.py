#!/usr/bin/env python3
"""生成带权限、质量、证据组覆盖和有限补检的 task-context.v1。"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hybrid_retrieval.hybrid import PgvectorHybridSession
from hybrid_retrieval.reranking import CrossEncoderReranker
from online import EvidenceTaskService, build_query_plan, fingerprint_index


def _direct_plan(args: argparse.Namespace) -> dict:
    limit_names = (
        "top_k", "candidate_k", "rrf_k", "dense_weight", "bm25_weight",
        "max_refill_rounds", "context_budget_chars",
    )
    limits = {name: getattr(args, name) for name in limit_names if getattr(args, name) is not None}
    return build_query_plan(
        args.query, task_type="semantic", document_ids=args.document_id or [], limits=limits,
    )


def _load_plan(args: argparse.Namespace, parser: argparse.ArgumentParser) -> dict:
    if args.query is not None:
        return _direct_plan(args)
    direct_only = (
        "document_id", "top_k", "candidate_k", "rrf_k", "dense_weight", "bm25_weight",
        "max_refill_rounds", "context_budget_chars",
    )
    if any(getattr(args, name) is not None for name in direct_only):
        parser.error("query_limits_and_document_id_require_query_mode;put_them_in_plan_json")
    value = json.loads(args.plan.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError("query_plan_file_requires_json_object")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--query", help="单个语义问题；自动生成一个必要证据组 g1")
    source.add_argument("--plan", type=Path, help="完整 query-plan.v1 JSON；比较／多跳任务使用此入口")
    parser.add_argument("--index", type=Path, required=True, help="本地 hybrid-retrieval-index.v1 目录")
    parser.add_argument("--schema", required=True, help="已导入的 pgvector schema")
    parser.add_argument(
        "--evidence-source", choices=("knowledge_units", "facts", "routed"), default="knowledge_units",
        help="互斥实验证据源；必须与本地索引及 pgvector 清单类型一致",
    )
    parser.add_argument(
        "--principal", action="append", default=[],
        help="可信调用方身份，可重复；省略时默认拒绝并返回 forbidden",
    )
    parser.add_argument(
        "--accept-quality", action="append", choices=("pass", "review", "unknown"),
        help="可接受质量状态，可重复；默认仅 pass，fail 永不接受",
    )
    parser.add_argument("--document-id", action="append", help="--query 模式的可选文档范围，可重复")
    parser.add_argument("--top-k", type=int, help="--query 模式最终候选数，默认 10")
    parser.add_argument("--candidate-k", type=int, help="--query 模式每路初始候选数，默认 50")
    parser.add_argument("--rrf-k", type=int, help="--query 模式 RRF 平滑常数，默认 60")
    parser.add_argument("--dense-weight", type=float, help="--query 模式 dense RRF 权重，默认 1")
    parser.add_argument("--bm25-weight", type=float, help="--query 模式 BM25 RRF 权重，默认 1")
    parser.add_argument("--max-refill-rounds", type=int, choices=(0, 1, 2), help="最多两轮补检")
    parser.add_argument("--context-budget-chars", type=int, help="最终 TaskContext 正文字符预算")
    parser.add_argument("--output", type=Path, help="写入 JSON；省略时打印到标准输出")
    parser.add_argument(
        "--fail-on-insufficient", action="store_true",
        help="结果不是 sufficient 时仍先保存／打印完整 JSON，再以退出码 3 结束",
    )
    parser.add_argument("--rerank-model", help="可选本地或已缓存 Cross-Encoder")
    parser.add_argument("--rerank-k", type=int, default=30)
    parser.add_argument("--rerank-batch-size", type=int, default=8)
    parser.add_argument("--rerank-max-length", type=int, default=512)
    parser.add_argument("--allow-reranker-download", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--dsn-env", default="PGVECTOR_DSN", help="只指定环境变量名，不在命令行传 DSN")
    parser.add_argument(
        "--facts-index", type=Path,
        help="routed 模式下的事实索引目录；--index 始终是知识单元索引",
    )
    parser.add_argument("--facts-schema", help="routed 模式下事实索引的 pgvector schema")
    parser.add_argument(
        "--routing-mode", choices=("routed", "always_units", "always_facts", "random"),
        default="routed", help="routed 模式的路由策略；消融实验用",
    )
    parser.add_argument(
        "--no-fallback", action="store_true", help="routed 模式关闭跨源回退",
    )
    parser.add_argument("--routing-seed", type=int, default=0, help="random 路由的固定种子")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    dsn = os.environ.get(args.dsn_env, "")
    if not dsn:
        parser.error(f"{args.dsn_env}_required")
    try:
        plan = _load_plan(args, parser)
        if args.output and args.plan and args.output.resolve() == args.plan.resolve():
            raise ValueError("task_context_output_must_not_overwrite_query_plan")
        index_id = fingerprint_index(args.index)
        session = PgvectorHybridSession(
            args.index, dsn=dsn, schema=args.schema,
            device=args.device, batch_size=args.batch_size,
        )
        session_arg = session
        if args.evidence_source == "routed":
            if not args.facts_index or not args.facts_schema:
                parser.error("routed_requires_--facts-index_and_--facts-schema")
            facts_session = PgvectorHybridSession(
                args.facts_index, dsn=dsn, schema=args.facts_schema,
                device=args.device, batch_size=args.batch_size,
            )
            session_arg = {"knowledge_units": session, "facts": facts_session}
            index_id = f"{index_id}+{fingerprint_index(args.facts_index)}"
        reranker = None
        if args.rerank_model:
            reranker = CrossEncoderReranker(
                args.rerank_model, device=args.device,
                batch_size=args.rerank_batch_size, max_length=args.rerank_max_length,
                allow_download=args.allow_reranker_download,
            )
        service = EvidenceTaskService(
            session_arg, index_id=index_id, reranker=reranker, rerank_k=args.rerank_k,
            accepted_quality_statuses=args.accept_quality or ("pass",),
            evidence_source=args.evidence_source,
            routing={
                "mode": args.routing_mode, "allow_fallback": not args.no_fallback,
                "random_seed": args.routing_seed,
            },
        )
        result = service.build_task_context(plan, principals=args.principal)
        payload = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(payload, encoding="utf-8")
            print(f"TaskContext 已写入 {args.output}；status={result['status']}")
        else:
            print(payload, end="")
        if args.fail_on_insufficient and result["status"] != "sufficient":
            return 3
        return 0
    except (ValueError, RuntimeError, OSError, KeyError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
