#!/usr/bin/env python3
"""交互式查询 pgvector：每次输入一个字符串，返回 dense 余弦 Top-K。"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hybrid_retrieval.embedding import SentenceTransformerEmbedder
from hybrid_retrieval.pgvector_store import (
    _connect,
    load_stored_manifest,
    query_dense_pgvector,
    validate_schema_name,
)


def print_hit(hit: dict) -> None:
    """打印人可读的命中结果；完整结构化字段仍由 query_dense_vector.py 提供。"""
    print(f"\n[{hit['rank']}] score={float(hit['score']):.6f} cosine_distance={float(hit['cosine_distance']):.6f}")
    print(f"document_id: {hit['document_id']}")
    print(f"unit_id: {hit['unit_id']}")
    print(f"parent_id: {hit['parent_id']}")
    title_path = hit.get("title_path") or []
    if title_path:
        print("标题路径: " + " > ".join(str(item) for item in title_path))
    pages = hit.get("page_numbers") or []
    if pages:
        print("页码: " + ", ".join(str(page) for page in pages))
    print("正文:")
    print(hit.get("body_text") or hit.get("text") or "")
    print("来源: " + json.dumps(hit.get("source_refs") or [], ensure_ascii=False))


def interactive_search(
    *, dsn: str, schema: str, top_k: int, device: str, batch_size: int,
) -> None:
    schema = validate_schema_name(schema)
    with _connect(dsn) as connection:
        model_id = load_stored_manifest(connection, schema)["embedding_model"]
    # 整个交互会话只加载一次本地模型，不让每次输入都重复初始化。
    embedder = SentenceTransformerEmbedder(
        model_id, device=device, batch_size=batch_size,
    )
    print(f"已连接 schema={schema}，本地模型={model_id}，每次返回 Top-{top_k}。")
    print("输入查询字符串并回车；输入 q、quit 或 exit 退出。")
    while True:
        try:
            query = input("\n查询> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n已退出。")
            break
        if query.lower() in {"q", "quit", "exit"}:
            print("已退出。")
            break
        if not query:
            continue
        hits = query_dense_pgvector(
            dsn, schema, query, embedder=embedder, top_k=top_k,
        )
        if not hits:
            print("没有命中结果。")
            continue
        print(f"\n查询={query!r}，返回 {len(hits)} 条：")
        for hit in hits:
            print_hit(hit)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--schema", required=True, help="store_dense_vector.py 已创建的 pgvector schema")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--dsn-env", default="PGVECTOR_DSN", help="保存 DSN 的环境变量名")
    args = parser.parse_args()
    dsn = os.environ.get(args.dsn_env, "")
    if not dsn:
        parser.error(f"{args.dsn_env}_required")
    if args.top_k < 1:
        parser.error("top_k_must_be_positive")
    try:
        interactive_search(
            dsn=dsn, schema=args.schema, top_k=args.top_k,
            device=args.device, batch_size=args.batch_size,
        )
    except (ValueError, RuntimeError, OSError, KeyError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
        return
    except Exception as exc:
        # 不打印 DSN，数据库驱动异常也只保留其错误消息。
        parser.error(f"pgvector query failed: {exc}")
        return


if __name__ == "__main__":
    main()
