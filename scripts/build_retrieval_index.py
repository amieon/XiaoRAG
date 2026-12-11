#!/usr/bin/env python3
"""把导出层准备好的检索语料装配成本地稠密＋BM25 索引；不派生、不编码、不加载模型。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hybrid_retrieval.index import build_index


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--export", required=True, type=Path,
        help="导出层产出的检索语料目录；必须已带预计算向量与 bm25-index.json",
    )
    parser.add_argument("--output", required=True, type=Path, help="新的空索引目录")
    args = parser.parse_args()
    if not args.export.is_dir():
        parser.error("检索语料目录不存在")
    try:
        manifest = build_index(args.export, args.output)
    except (ValueError, RuntimeError, OSError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
        return
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
