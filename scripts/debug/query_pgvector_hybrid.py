#!/usr/bin/env python3
"""交互式 Top-K：dense、BM25、加权 RRF 或 RRF＋Cross-Encoder 重排。"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from hybrid_retrieval.hybrid import (
    DEFAULT_CANDIDATE_K,
    DEFAULT_RRF_K,
    LocalBm25Session,
    PgvectorDenseSession,
    PgvectorHybridSession,
)
from hybrid_retrieval.reranking import CrossEncoderReranker, rerank_rrf_hits

MODES = ("dense", "bm25", "rrf", "rrf-rerank")


def _source_summary(hit: dict, source: str) -> str:
    rank = hit.get(f"{source}_rank")
    if rank is None:
        return f"{source}=未召回"
    score = float(hit[f"{source}_score"])
    contribution = float(hit[f"{source}_contribution"])
    return f"{source}: rank={rank}, raw_score={score:.6f}, rrf_contribution={contribution:.8f}"


def print_hit(hit: dict) -> None:
    """按实际检索模式打印分数，不伪造另一路排名或 RRF 字段。"""
    if hit.get("rerank_score") is not None:
        print(
            f"\n[{hit['rank']}] rerank_score={float(hit['rerank_score']):.6f} "
            f"rrf_rank={hit['rrf_rank']}"
        )
    elif "rrf_score" in hit:
        print(f"\n[{hit['rank']}]")
    else:
        summary = f"score={float(hit['score']):.6f}"
        if hit.get("cosine_distance") is not None:
            summary += f" cosine_distance={float(hit['cosine_distance']):.6f}"
        print(f"\n[{hit['rank']}] {summary}")
    if "rrf_score" in hit:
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
    session: object, *, top_k: int, candidate_k: int,
    rrf_k: int, dense_weight: float, bm25_weight: float,
    reranker=None, rerank_k: int = 30, mode: str | None = None,
) -> None:
    # 兼容旧调用：不传 mode 时，由是否提供 reranker 决定 RRF 或 RRF＋重排。
    if mode is None:
        mode = "rrf-rerank" if reranker is not None else "rrf"
    if mode not in MODES:
        raise ValueError("query_mode_must_be_dense_bm25_rrf_or_rrf-rerank")
    if mode == "rrf-rerank" and reranker is None:
        raise ValueError("rrf_rerank_mode_requires_reranker")
    if mode != "rrf-rerank" and reranker is not None:
        raise ValueError("reranker_requires_rrf_rerank_mode")

    if mode in {"rrf", "rrf-rerank"}:
        rerank_description = (
            f"RRF Top-{rerank_k} → {reranker.model_id} 重排 → Top-{top_k}"
            if mode == "rrf-rerank" else f"RRF → Top-{top_k}"
        )
        print(
            f"已加载混合检索：schema={session.schema}，向量模型={session.model_id}，"
            f"dense/BM25 各 Top-{candidate_k}，RRF k={rrf_k}，"
            f"权重={dense_weight}/{bm25_weight}，{rerank_description}。"
        )
    elif mode == "dense":
        print(
            f"已加载 dense 检索：schema={session.schema}，"
            f"向量模型={session.model_id}，每次返回 Top-{top_k}。"
        )
    else:
        print(f"已加载 BM25 检索：units={session.unit_count}，每次最多返回 Top-{top_k}。")
    print("输入查询字符串并回车；输入 q、quit 或 exit 退出。")

    while True:
        try:
            query = input(f"\n{mode}查询> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n已退出。")
            break
        if query.lower() in {"q", "quit", "exit"}:
            print("已退出。")
            break
        if not query:
            continue

        if mode in {"rrf", "rrf-rerank"}:
            hits = session.search(
                query, top_k=rerank_k if mode == "rrf-rerank" else top_k,
                candidate_k=candidate_k, rrf_k=rrf_k,
                dense_weight=dense_weight, bm25_weight=bm25_weight,
            )
            if mode == "rrf-rerank":
                hits = rerank_rrf_hits(query, hits, reranker=reranker, top_k=top_k)
        else:
            hits = session.search(query, top_k=top_k)
        if not hits:
            print("没有命中结果。")
            continue
        stage = {
            "dense": "pgvector dense", "bm25": "本地 BM25",
            "rrf": "RRF 融合后", "rrf-rerank": "Cross-Encoder 重排后",
        }[mode]
        print(f"\n查询={query!r}，{stage}返回 {len(hits)} 条：")
        for hit in hits:
            print_hit(hit)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", choices=MODES,
        help="dense=仅向量；bm25=仅关键词；rrf=双路融合；rrf-rerank=融合后重排。"
             "省略时无重排模型为 rrf，有重排模型则兼容旧命令并自动使用 rrf-rerank",
    )
    parser.add_argument(
        "--index", type=Path,
        help="本地 retrieval-index 目录；bm25、rrf、rrf-rerank 模式必需",
    )
    parser.add_argument(
        "--schema", help="已导入的 pgvector schema；dense、rrf、rrf-rerank 模式必需",
    )
    parser.add_argument("--top-k", type=int, default=10, help="最终返回数量")
    parser.add_argument("--candidate-k", type=int, default=DEFAULT_CANDIDATE_K, help="RRF 每一路召回的候选数")
    parser.add_argument("--rrf-k", type=int, default=DEFAULT_RRF_K, help="RRF 平滑常数，默认 60")
    parser.add_argument("--dense-weight", type=float, default=1.0)
    parser.add_argument("--bm25-weight", type=float, default=1.0)
    parser.add_argument("--rerank-model", help="本地或已缓存 Cross-Encoder；rrf-rerank 模式必需")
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

    # 旧命令没有 --mode：提供 rerank-model 时仍自动进入 RRF＋重排。
    mode = args.mode or ("rrf-rerank" if args.rerank_model else "rrf")
    needs_dense = mode in {"dense", "rrf", "rrf-rerank"}
    needs_bm25 = mode in {"bm25", "rrf", "rrf-rerank"}
    if needs_bm25 and args.index is None:
        parser.error(f"--index_required_for_{mode}_mode")
    if needs_dense and not args.schema:
        parser.error(f"--schema_required_for_{mode}_mode")
    if args.top_k < 1:
        parser.error("top_k_must_be_positive")
    if mode == "rrf-rerank" and not args.rerank_model:
        parser.error("--rerank-model_required_for_rrf-rerank_mode")
    if mode != "rrf-rerank" and args.rerank_model:
        parser.error("--rerank-model_requires_rrf-rerank_mode")
    if mode == "rrf-rerank" and args.rerank_k < args.top_k:
        parser.error("rerank_k_must_be_at_least_top_k")

    dsn = os.environ.get(args.dsn_env, "") if needs_dense else ""
    if needs_dense and not dsn:
        parser.error(f"{args.dsn_env}_required")
    try:
        reranker = None
        if mode == "rrf-rerank":
            reranker = CrossEncoderReranker(
                args.rerank_model, device=args.device,
                batch_size=args.rerank_batch_size,
                max_length=args.rerank_max_length,
                allow_download=args.allow_reranker_download,
            )
        if mode == "bm25":
            session = LocalBm25Session(args.index)
        elif mode == "dense":
            session = PgvectorDenseSession(
                dsn=dsn, schema=args.schema,
                device=args.device, batch_size=args.batch_size,
            )
        else:
            session = PgvectorHybridSession(
                args.index, dsn=dsn, schema=args.schema,
                device=args.device, batch_size=args.batch_size,
            )
        interactive_search(
            session, top_k=args.top_k, candidate_k=args.candidate_k,
            rrf_k=args.rrf_k, dense_weight=args.dense_weight,
            bm25_weight=args.bm25_weight, reranker=reranker,
            rerank_k=args.rerank_k, mode=mode,
        )
    except (ValueError, RuntimeError, OSError, KeyError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
        return
    except Exception as exc:
        parser.error(f"interactive query failed: {exc}")
        return


if __name__ == "__main__":
    main()
