#!/usr/bin/env python3
"""一次运行解析→标题预测→批量切块→向量化导出；可选把全部单文档结果发布到版本库。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from versioning import publish_version


STAGES = ("parse", "headings", "chunks", "vector_export")


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def build_stage_commands(args: argparse.Namespace, output: Path) -> list[tuple[str, list[str]]]:
    """只构造参数数组，不经 shell，也不拼接批处理命令。"""
    python = sys.executable
    ocr_python = str(args.ocr_python.resolve()) if args.ocr_python else python
    parsed = output / "parsed"
    predictions = output / "headings.jsonl"
    chunks = output / "chunks"
    retrieval = output / "retrieval"

    parse = [
        ocr_python, str(ROOT / "scripts" / "offline" / "run_parser.py"),
        "--input", str(args.input), "--output", str(parsed),
        "--dpi", str(args.dpi),
    ]
    for flag, value in (
        ("--config", args.parser_config),
        ("--cpu-workers", args.cpu_workers),
        ("--gpu-workers", args.gpu_workers),
    ):
        if value is not None:
            parse.extend([flag, str(value)])
    for enabled, flag in (
        (args.gpu_cache_cleanup, "--gpu-cache-cleanup"),
        (args.gpu_memory_trace, "--gpu-memory-trace"),
    ):
        if enabled:
            parse.append(flag)
    if args.gpu_cache_cleanup_scope is not None:
        parse.extend(["--gpu-cache-cleanup-scope", args.gpu_cache_cleanup_scope])
    if args.prepare_only:
        parse.append("--prepare-only")

    headings = [
        python, str(ROOT / "scripts" / "offline" / "classify_headings.py"),
        "--input", str(parsed), "--output", str(predictions),
        "--mode", args.heading_mode, "--device", args.heading_device,
        "--batch-size", str(args.heading_batch_size),
        "--timeout", str(args.timeout), "--max-tokens", str(args.max_tokens),
    ]
    for flag, value in (
        ("--model", args.heading_model), ("--local-model", args.local_model),
        ("--base-url", args.base_url), ("--hierarchy-mode", args.hierarchy_mode),
    ):
        if value:
            headings.extend([flag, str(value)])
    if args.disable_thinking:
        headings.append("--disable-thinking")
    if args.without_response_format:
        headings.append("--without-response-format")

    chunk_command = [
        python, str(ROOT / "scripts" / "offline" / "build_chunks_batch.py"),
        "--input", str(parsed), "--output-root", str(chunks),
        "--structure-strategy", args.structure_strategy,
    ]
    if args.structure_strategy == "chapter_tree":
        chunk_command.extend(["--predictions", str(predictions), "--mode", "hybrid"])
    if args.chunk_config:
        chunk_command.extend(["--config", str(args.chunk_config)])

    export = [
        python, str(ROOT / "scripts" / "offline" / "export_retrieval_units.py"),
        "--input", str(chunks), "--security", str(args.security),
        "--producer", args.structure_strategy, "--output", str(retrieval),
        "--model", args.embedding_model, "--device", args.embedding_device,
        "--batch-size", str(args.batch_size),
    ]
    if args.allow_model_download:
        export.append("--allow-model-download")
    for directory in getattr(args, "reuse_vectors", ()) or ():
        export.extend(["--reuse-vectors", str(directory)])
    commands = [("parse", parse)]
    if args.structure_strategy == "chapter_tree":
        commands.append(("headings", headings))
    commands.extend([("chunks", chunk_command), ("vector_export", export)])
    return commands


def _run_stage(name: str, command: list[str]) -> None:
    print(f"\n===== [{name}] 开始 =====", flush=True)
    completed = subprocess.run(command, cwd=ROOT, check=False)
    if completed.returncode != 0:
        raise RuntimeError(f"pipeline_stage_failed:{name}:exit={completed.returncode}")
    print(f"===== [{name}] 完成 =====", flush=True)


def _single_document_exports(retrieval: Path) -> list[Path]:
    manifest = retrieval / "manifest.json"
    if manifest.is_file():
        return [retrieval]
    documents = retrieval / "documents"
    if not documents.is_dir():
        raise ValueError("pipeline_retrieval_export_missing")
    exports = []
    for manifest in sorted(documents.rglob("manifest.json")):
        directory = manifest.parent
        if (directory / "retrieval-units.jsonl").is_file() and (directory / "retrieval-parents.jsonl").is_file():
            exports.append(directory)
    if not exports:
        raise ValueError("pipeline_no_single_document_exports")
    return exports


def run_pipeline(args: argparse.Namespace) -> dict[str, Any]:
    input_path = args.input.resolve()
    security = args.security.resolve()
    output = args.output.resolve()
    if not input_path.exists():
        raise ValueError("pipeline_input_not_found")
    if not security.is_file():
        raise ValueError("pipeline_security_file_not_found")
    if args.ocr_python and not args.ocr_python.is_file():
        raise ValueError("pipeline_ocr_python_not_found")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError("pipeline_output_must_be_new_or_empty")
    if args.structure_strategy == "chapter_tree":
        if args.heading_mode == "transformer" and not args.heading_model:
            raise ValueError("pipeline_transformer_heading_model_required")
        if args.heading_mode != "zero-shot" and (args.local_model or args.hierarchy_mode):
            raise ValueError("pipeline_local_model_and_hierarchy_require_zero_shot")
    reuse_dirs = tuple(getattr(args, "reuse_vectors", ()) or ())
    for directory in reuse_dirs:
        if not directory.is_dir():
            raise ValueError(f"pipeline_reuse_vectors_dir_not_found:{directory}")
        if directory.resolve() == (output / "retrieval").resolve():
            raise ValueError("pipeline_reuse_vectors_must_not_be_output")
    if args.store:
        store = args.store.resolve()
        if store == output or output in store.parents or store in output.parents:
            raise ValueError("pipeline_store_must_be_outside_experiment_output")
    else:
        store = None

    output.mkdir(parents=True, exist_ok=True)
    commands = build_stage_commands(args, output)
    completed_stages = []
    for name, command in commands:
        _run_stage(name, command)
        completed_stages.append(name)

    exports = _single_document_exports(output / "retrieval")
    versions = []
    if store is not None:
        print("\n===== [publish] 开始：不加载模型 =====", flush=True)
        for export in exports:
            result = publish_version(export, store)
            versions.append(result)
            print(
                f"[publish] {result['source_path']}: {result['status']} "
                f"r{result['revision']:06d}", flush=True,
            )
        print("===== [publish] 完成 =====", flush=True)

    result = {
        "schema_version": "document-build-pipeline-result.v1",
        "status": "passed",
        "input": str(input_path),
        "output": str(output),
        "completed_stages": completed_stages,
        "parsed": str(output / "parsed"),
        "predictions": str(output / "headings.jsonl") if args.structure_strategy == "chapter_tree" else None,
        "structure_strategy": args.structure_strategy,
        "chunks": str(output / "chunks"),
        "retrieval": str(output / "retrieval"),
        "document_export_count": len(exports),
        "reuse_vectors": [str(directory) for directory in reuse_dirs],
        "version_store": str(store) if store else None,
        "python": sys.executable,
        "ocr_python": str(args.ocr_python.resolve()) if args.ocr_python else sys.executable,
        "versions": versions,
    }
    _write_json(output / "pipeline-result.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="原始文件或目录")
    parser.add_argument("--output", required=True, type=Path, help="新的空实验目录；四阶段产物都在其中")
    parser.add_argument("--security", required=True, type=Path, help="显式权限策略 JSON")
    parser.add_argument("--embedding-model", required=True, help="本地或已缓存的嵌入模型路径／ID")
    parser.add_argument("--heading-mode", choices=("native", "transformer", "zero-shot"), default="native")
    parser.add_argument("--heading-model", help="transformer 模型目录，或远程 zero-shot 模型名")
    parser.add_argument("--local-model", help="zero-shot 本地 HF 模型目录")
    parser.add_argument("--base-url", help="远程 zero-shot 的 OpenAI 兼容 /v1 地址")
    parser.add_argument("--hierarchy-mode", help="zero-shot streaming parent_id 等层级模式")
    parser.add_argument("--heading-device", default="auto")
    parser.add_argument("--embedding-device", default="cpu")
    parser.add_argument("--heading-batch-size", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument("--without-response-format", action="store_true")
    parser.add_argument(
        "--structure-strategy", choices=("chapter_tree", "native_fixed"), default="chapter_tree",
        help="统一主链的结构策略；native_fixed 不运行标题预测",
    )
    parser.add_argument("--allow-model-download", action="store_true", help="仅显式允许嵌入模型下载")
    parser.add_argument(
        "--reuse-vectors", action="append", default=[], type=Path, metavar="DIR",
        help="仅传给 vector_export：已有的导出目录或版本库根，命中内容寻址向量则复用而不重新编码",
    )
    parser.add_argument("--store", type=Path, help="可选：发布后两个版本即可用 diff_recent_versions.py 比较")
    parser.add_argument(
        "--ocr-python", type=Path,
        help="可选：独立 OCR 环境的 python.exe；仅 parse 使用，Qwen／嵌入仍用当前解释器",
    )
    parser.add_argument("--parser-config", type=Path)
    parser.add_argument("--chunk-config", type=Path)
    parser.add_argument("--dpi", type=int, default=150)
    parser.add_argument("--cpu-workers", type=int)
    parser.add_argument("--gpu-workers", type=int)
    parser.add_argument(
        "--gpu-cache-cleanup", action="store_true",
        help="仅传给 parse：每页后清理父进程与 OCR 子进程的空闲 Paddle 缓存",
    )
    parser.add_argument(
        "--gpu-cache-cleanup-scope", choices=("both", "parent", "worker"),
        help="仅传给 parse：限制缓存清理作用于父进程、OCR 子进程或两者；默认 parent",
    )
    parser.add_argument(
        "--gpu-memory-trace", action="store_true",
        help="仅传给 parse：记录每页前后物理显存，包括失败页 after 事件",
    )
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    try:
        result = run_pipeline(args)
    except (ValueError, RuntimeError, OSError, json.JSONDecodeError, KeyError) as exc:
        parser.error(str(exc))
        return
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
