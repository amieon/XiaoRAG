#!/usr/bin/env python3
"""发布单文档知识版本：只读自包含 input，只写 store，完整快照并复用向量。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hybrid_retrieval.embedding import SentenceTransformerEmbedder
from versioning import publish_version


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", required=True, type=Path,
        help="自包含单文档 retrieval export；提供原始路径、哈希、固定原件和检索单元，只读",
    )
    parser.add_argument("--store", required=True, type=Path, help="版本库目录；发布器唯一写入位置，向量池全局共享")
    parser.add_argument("--model", required=True, help="本地嵌入模型路径或已缓存的 sentence-transformers 模型 ID")
    parser.add_argument(
        "--allow-model-download", action="store_true",
        help="显式允许从模型站下载；默认 local_files_only=True，不联网",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if not args.input.is_dir():
        parser.error("input 导出目录不存在")
    try:
        embedder = SentenceTransformerEmbedder(
            args.model, device=args.device, batch_size=args.batch_size,
            allow_download=args.allow_model_download,
        )
        manifest = publish_version(args.input, args.store, embedder=embedder)
    except (ValueError, RuntimeError, OSError, json.JSONDecodeError, KeyError) as exc:
        parser.error(str(exc))
        return
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
