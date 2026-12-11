#!/usr/bin/env python3
"""发布单文档知识版本：只读自包含 input，只写 store，完整快照并复用向量。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from versioning import publish_version


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", required=True, type=Path,
        help="自包含单文档 retrieval export；提供固定原件、检索单元和预计算向量，只读",
    )
    parser.add_argument("--store", required=True, type=Path, help="版本库目录；发布器唯一写入位置，向量池全局共享")
    args = parser.parse_args()
    if not args.input.is_dir():
        parser.error("input 导出目录不存在")
    try:
        manifest = publish_version(args.input, args.store)
    except (ValueError, RuntimeError, OSError, json.JSONDecodeError, KeyError) as exc:
        parser.error(str(exc))
        return
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
