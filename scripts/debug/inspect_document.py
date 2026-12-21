#!/usr/bin/env python3
"""离线产物查看器：像翻 PDF 一样逐页看红框，鼠标移到框上看该块在各层的产物。

只读。任何一层缺失都不报错，只在界面里标为不可用——这样才能单独验每一步。

示例：
  python scripts/debug/inspect_document.py --root var/build-exp01 --list
  python scripts/debug/inspect_document.py --root var/build-exp01 --document sql
  python scripts/debug/inspect_document.py --parsed var/parsed --headings var/headings.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from inspection import loader  # noqa: E402
from inspection.server import ViewerState, serve  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, help="自动探测各层产物的根目录")
    parser.add_argument("--parsed", type=Path, help="解析产物目录或 document.json")
    parser.add_argument("--headings", type=Path, help="标题预测 jsonl 或其目录")
    parser.add_argument("--chunks", type=Path, help="切块目录或 chunks.jsonl")
    parser.add_argument("--export", type=Path, help="检索单元导出目录")
    parser.add_argument("--index", type=Path, help="索引目录（含 manifest.json 与 embeddings.npy）")
    parser.add_argument("--extraction", type=Path, help="知识抽取目录（含 facts.jsonl）")
    parser.add_argument("--document", help="文档 ID 或路径子串；只有一个文档时可省略")
    parser.add_argument("--list", action="store_true", help="只列出探测到的文档与各层产物，不启动服务")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true", help="启动后用系统浏览器打开")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if not any([args.root, args.parsed, args.headings, args.chunks, args.export, args.index, args.extraction]):
        print("至少要给出 --root 或某一层的目录。", file=sys.stderr)
        return 2
    discovery = loader.discover(
        args.root, parsed=args.parsed, headings=args.headings, chunks=args.chunks,
        export=args.export, index=args.index, extraction=args.extraction,
    )
    state = ViewerState(discovery)
    if not state.documents:
        print("没有找到任何 document.json。", file=sys.stderr)
        print(json.dumps({
            "headings": [str(p) for p in discovery.headings],
            "chunks": [str(p) for p in discovery.chunks],
            "exports": [str(p) for p in discovery.exports],
            "indexes": [str(p) for p in discovery.indexes],
            "extractions": [str(p) for p in discovery.extractions],
        }, ensure_ascii=False, indent=2), file=sys.stderr)
        return 2
    if args.list:
        print(json.dumps({
            "documents": state.documents,
            "headings": [str(p) for p in discovery.headings],
            "chunks": [str(p) for p in discovery.chunks],
            "trees": [str(p) for p in discovery.trees],
            "exports": [str(p) for p in discovery.exports],
            "indexes": [str(p) for p in discovery.indexes],
            "extractions": [str(p) for p in discovery.extractions],
        }, ensure_ascii=False, indent=2))
        return 0
    if args.document:
        matches = [
            index for index, item in enumerate(state.documents)
            if args.document in str(item.get("document_id") or "") or args.document in item["path"]
        ]
        if not matches:
            print(f"没有匹配 --document {args.document!r} 的文档。", file=sys.stderr)
            return 2
        target = matches[0]
    elif len(state.documents) == 1:
        target = 0
    else:
        # 页面顶部有文档下拉框，可以切到任意一篇；多个文档时默认先打开第 1 篇。
        target = 0
        print(
            f"发现 {len(state.documents)} 个文档，先打开第 1 篇；可在页面顶部下拉框切换：",
            file=sys.stderr,
        )
        for index, item in enumerate(state.documents):
            print(f"  [{index}] {item['document_id']}  {item['path']}", file=sys.stderr)
    state.view(target)
    if args.open:
        import webbrowser
        webbrowser.open(f"http://{args.host}:{args.port}/")
    serve(state, args.host, args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
