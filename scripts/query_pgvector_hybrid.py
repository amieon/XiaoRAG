#!/usr/bin/env python3
"""交互式 dense＋BM25 RRF 混合检索，可选 Cross-Encoder 最终重排。"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hybrid_retrieval.hybrid import (
    DEFAULT_CANDIDATE_K,
    DEFAULT_RRF_K,
    PgvectorHybridSession,
)
from hybrid_retrieval.reranking import CrossEncoderReranker, rerank_rrf_hits


def _source_summary(hit: dict, source: str) -> str:
    rank = hit.get(f"{source}_rank")
    if rank is None:
        return f"{source}=未召回"
    score = float(hit[f"{source}_score"])
    contribution = float(hit[f"{source}_contribution"])
    return f"{source}: rank={rank}, raw_score={score:.6f}, rrf_contribution={contribution:.8f}"


def print_hit(hit: dict) -> None:
    if hit.get("rerank_score") is not None:
        print(
            f"\n[{hit['rank']}] rerank_score={float(hit['rerank_score']):.6f} "
            f"rrf_rank={hit['rrf_rank']}"
        )
    else:
        print(f"\n[{hit['rank']}]")
    print(f"rrf_score={float(hit['rrf_score']):.8f}")
    print(_source_summary(hit, "dense"))
    print(_source_summary(hit, "bm25"))
    print(f"document_id: {hit.get('document_id')}")
    print(f"unit_id: {hit['unit_id']}")
    print(f"parent_id: {hit.get('parent_id')}")
    title_path = hit.get("title_path") or []
    if title_path:
        print("标题路径: " + " > ".join(str(item) for item in title_path))
    pages = hit.get("page_numbers") or []
    if pages:
        print("页码: " + ", ".join(str(page) for page in pages))
    matched = hit.get("matched_tokens") or []
    if matched:
        print("BM25 命中词: " + ", ".join(str(token) for token in matched))
    print("正文:")
    print(hit.get("body_text") or hit.get("text") or "")
    print("来源: " + json.dumps(hit.get("source_refs") or [], ensure_ascii=False))


def interactive_search(
    session: PgvectorHybridSession, *, top_k: int, candidate_k: int,
    rrf_k: int, dense_weight: float, bm25_weight: float,
    reranker=None, rerank_k: int = 30,
) -> None:
    rerank_description = (
        f"RRF Top-{rerank_k} → {reranker.model_id} 重排 → Top-{top_k}"
        if reranker is not None else f"RRF → Top-{top_k}"
    )
    print(
        f"已加载混合检索：schema={session.schema}，向量模型={session.model_id}，"
        f"dense/BM25 各 Top-{candidate_k}，RRF k={rrf_k}，"
        f"权重={dense_weight}/{bm25_weight}，{rerank_description}。"
    )
    print("输入查询字符串并回车；输入 q、quit 或 exit 退出。")
    while True:
        try:
            query = input("\n混合查询> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n已退出。")
            break
        if query.lower() in {"q", "quit", "exit"}:
            print("已退出。")
            break
        if not query:
            continue
        hits = session.search(
            query, top_k=rerank_k if reranker is not None else top_k,
            candidate_k=candidate_k, rrf_k=rrf_k,
            dense_weight=dense_weight, bm25_weight=bm25_weight,
        )
        if reranker is not None:
            hits = rerank_rrf_hits(query, hits, reranker=reranker, top_k=top_k)
        if not hits:
            print("没有命中结果。")
            continue
        stage = "Cross-Encoder 重排后" if reranker is not None else "RRF 融合后"
        print(f"\n查询={query!r}，{stage}返回 {len(hits)} 条：")
        for hit in hits:
            print_hit(hit)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", required=True, type=Path, help="与 pgvector 同版本的本地 retrieval-index 目录")
    parser.add_argument("--schema", required=True, help="已导入的 pgvector schema")
    parser.add_argument("--top-k", type=int, default=10, help="最终融合结果数")
    parser.add_argument("--candidate-k", type=int, default=DEFAULT_CANDIDATE_K, help="每一路召回的候选数")
    parser.add_argument("--rrf-k", type=int, default=DEFAULT_RRF_K, help="RRF 平滑常数，默认 60")
    parser.add_argument("--dense-weight", type=float, default=1.0)
    parser.add_argument("--bm25-weight", type=float, default=1.0)
    parser.add_argument("--rerank-model", help="本地或已缓存 Cross-Encoder 模型；不提供则只做 RRF")
    parser.add_argument("--rerank-k", type=int, default=30, help="RRF 后送入重排器的候选数")
    parser.add_argument("--rerank-batch-size", type=int, default=8)
    parser.add_argument("--rerank-max-length", type=int, default=512, help="每个查询—正文对的最大 token 数")
    parser.add_argument(
        "--allow-reranker-download", action="store_true",
        help="显式允许下载重排模型；默认 local_files_only=True",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--dsn-env", default="PGVECTOR_DSN")
    args = parser.parse_args()
    dsn = os.environ.get(args.dsn_env, "")
    if not dsn:
        parser.error(f"{args.dsn_env}_required")
    if args.rerank_model and args.rerank_k < args.top_k:
        parser.error("rerank_k_must_be_at_least_top_k")
    try:
        reranker = None
        if args.rerank_model:
            reranker = CrossEncoderReranker(
                args.rerank_model, device=args.device,
                batch_size=args.rerank_batch_size,
                max_length=args.rerank_max_length,
                allow_download=args.allow_reranker_download,
            )
        session = PgvectorHybridSession(
            args.index, dsn=dsn, schema=args.schema,
            device=args.device, batch_size=args.batch_size,
        )
        interactive_search(
            session, top_k=args.top_k, candidate_k=args.candidate_k,
            rrf_k=args.rrf_k, dense_weight=args.dense_weight,
            bm25_weight=args.bm25_weight,
            reranker=reranker, rerank_k=args.rerank_k,
        )
    except (ValueError, RuntimeError, OSError, KeyError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
        return
    except Exception as exc:
        parser.error(f"pgvector hybrid query failed: {exc}")
        return


if __name__ == "__main__":
    main()
