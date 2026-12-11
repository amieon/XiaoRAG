r"""把单个文件、压缩包或整个文件夹解析为 DocumentIR。

Windows PowerShell 示例：
  .venv\Scripts\python.exe scripts\offline\run_parser.py --input var\incoming --output var\prepared --prepare-only
  .venv\Scripts\python.exe scripts\offline\run_parser.py --input var\incoming --output var\parsed --cpu-workers 4 --gpu-workers 0
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from doc_parser.orchestration import run_path
from doc_parser.pipeline import ParserConfig
from doc_parser.routing import GateConfig


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="文件、压缩包、图片或目录")
    parser.add_argument("--output", type=Path, required=True, help="新的空输出目录")
    parser.add_argument("--config", type=Path, help="解析 JSON 配置；默认读取内置审计参数")
    parser.add_argument("--risk-threshold", type=float, help="只覆盖 gate.risk_threshold")
    parser.add_argument("--dpi", type=int, default=150)
    parser.add_argument("--office-converter", help="LibreOffice/soffice 可执行文件")
    parser.add_argument("--max-pages-per-document", type=int)
    parser.add_argument("--cpu-workers", type=int, help="文档级纯 CPU 并发；0 为自动")
    parser.add_argument("--gpu-workers", type=int, help="视觉运行时数；0 为按空闲显存自动准入")
    parser.add_argument("--max-gpu-workers", type=int, help="自动模式的运行时上限")
    parser.add_argument("--gpu-free-margin-mb", type=int, help="每个新增运行时必须预留的 MiB 数")
    parser.add_argument(
        "--gpu-cache-cleanup", action="store_true",
        help="实验：每页后回收父进程及 OCR 子进程的空闲 Paddle 缓存；默认关闭",
    )
    parser.add_argument(
        "--gpu-cache-cleanup-scope", choices=("both", "parent", "worker"),
        help="缓存清理作用域：父进程、OCR 子进程或两者；默认 parent",
    )
    parser.add_argument(
        "--gpu-memory-trace", action="store_true",
        help="实验：用 nvidia-smi 记录每页前后物理显存；默认关闭",
    )
    parser.add_argument("--prepare-only", action="store_true", help="不加载模型，仅预处理并生成 IR 页骨架")
    args = parser.parse_args()

    config = ParserConfig.from_json(args.config) if args.config else ParserConfig()
    if args.risk_threshold is not None:
        config = replace(config, gate=GateConfig(**{
            **asdict(config.gate), "risk_threshold": args.risk_threshold,
        }))
    overrides = {
        name: value for name, value in {
            "cpu_workers": args.cpu_workers,
            "gpu_workers": args.gpu_workers,
            "max_gpu_workers": args.max_gpu_workers,
            "gpu_free_margin_mb": args.gpu_free_margin_mb,
            "gpu_cache_cleanup_scope": args.gpu_cache_cleanup_scope,
        }.items() if value is not None
    }
    if args.gpu_cache_cleanup:
        overrides["gpu_cache_cleanup"] = True
    if args.gpu_memory_trace:
        overrides["gpu_memory_trace"] = True
    if overrides:
        config = replace(config, **overrides)
    result = run_path(
        args.input,
        args.output,
        config=config,
        dpi=args.dpi,
        office_converter=args.office_converter,
        prepare_only=args.prepare_only,
        max_pages_per_document=args.max_pages_per_document,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    return {"success": 0, "partial": 2}.get(result.get("status"), 1)


if __name__ == "__main__":
    raise SystemExit(main())
