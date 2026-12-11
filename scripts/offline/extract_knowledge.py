#!/usr/bin/env python3
"""从单文档或整个 chunks 批次生成通用事实、关系和 Evidence。

示例：
  python scripts/offline/extract_knowledge.py --input var/chunks/chunks.jsonl --output var/extraction-rules
  python scripts/offline/extract_knowledge.py --input var/chunks-batch --output var/extraction-batch --extractor rules
  python scripts/offline/extract_knowledge.py --input var/chunks/chunks.jsonl --output var/extraction-structure --structure-only
  python scripts/offline/extract_knowledge.py --input var/chunks/chunks.jsonl --output var/extraction-ds --extractor deepseek

API key 只在当前终端或权限 600 的本地 .env 中设置，不通过命令行参数传入。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from knowledge_extraction import ExtractionUnit, build_extractor, extract_document
from knowledge_extraction.models import SCHEMA_VERSION
from knowledge_extraction.pipeline import ContextOptions


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _input_rows(path: Path) -> list[dict]:
    if path.suffix.casefold() == ".jsonl":
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    else:
        value = _read_json(path)
        if isinstance(value, list):
            rows = value
        elif isinstance(value, dict) and isinstance(value.get("parents"), list) and isinstance(value.get("children"), list):
            rows = value["parents"] + value["children"]
        elif isinstance(value, dict) and isinstance(value.get("units"), list):
            rows = value["units"]
        elif isinstance(value, dict) and ("chunk_id" in value or "unit_id" in value):
            rows = [value]
        else:
            raise ValueError("input_requires_chunks_or_knowledge_units")
    if not rows or any(not isinstance(row, dict) for row in rows):
        raise ValueError("input_requires_nonempty_object_rows")
    return rows


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(
        json.dumps({"schema_version": SCHEMA_VERSION, **row}, ensure_ascii=False, allow_nan=False) + "\n"
        for row in rows
    ), encoding="utf-8", newline="\n")


def _passed_integrity(chunks_path: Path) -> bool:
    try:
        check = _read_json(chunks_path.with_name("self_check.json"))
        return check.get("integrity", {}).get("status") == "passed"
    except (OSError, UnicodeError, ValueError, TypeError, AttributeError, json.JSONDecodeError):
        return False


def _build_extractor(args):
    if args.structure_only:
        return None
    config = _read_json(args.config)
    if not isinstance(config, dict) or not isinstance(config.get("extractor"), dict):
        raise ValueError("knowledge_extraction_config_requires_extractor_object")
    settings = dict(config["extractor"])
    overrides = {
        "type": args.extractor, "base_url": args.base_url, "model": args.model,
        "model_path": args.model_path, "device": args.device,
    }
    settings.update({key: value for key, value in overrides.items() if value is not None})
    return build_extractor(settings)


def _context_options(args) -> ContextOptions:
    """命令行优先，其次配置文件；默认关闭，保持既有单单元行为。"""
    settings = {}
    try:
        config = _read_json(args.config)
        if isinstance(config, dict) and isinstance(config.get("context"), dict):
            settings = dict(config["context"])
    except (OSError, UnicodeError, ValueError, json.JSONDecodeError):
        settings = {}
    max_requests = args.max_context_requests
    if max_requests is None:
        max_requests = settings.get("max_requests", 0)
    max_context_units = args.max_context_units
    if max_context_units is None:
        max_context_units = settings.get("max_context_units", 2)
    mode = args.extraction_mode or settings.get("mode", "unit")
    max_total_requests = args.max_total_requests
    if max_total_requests is None:
        max_total_requests = settings.get("max_total_requests", 0)
    max_total_context_chars = args.max_total_context_chars
    if max_total_context_chars is None:
        max_total_context_chars = settings.get("max_total_context_chars", 0)
    return ContextOptions(
        max_requests=max_requests, max_context_units=max_context_units, mode=mode,
        max_total_requests=max_total_requests,
        max_total_context_chars=max_total_context_chars,
    )


def _extract_one(source: Path, output: Path, args, extractor) -> dict:
    """处理一份文档；批量调用方复用同一个 extractor，避免重复加载模型。"""
    units = [ExtractionUnit.from_dict(row) for row in _input_rows(source)]
    document_ir = _read_json(args.document_ir) if args.document_ir else None
    context_options = _context_options(args)
    result = extract_document(
        units, extractor, document_ir=document_ir,
        include_numbered_references=not args.no_numbered_references,
        context_options=context_options,
    )
    output.mkdir(parents=True, exist_ok=True)
    facts, relations, rejected = [], [], []
    evidence_by_id = {}
    unit_hashes = []
    source_hashes = {unit.unit_id: unit.source_content_hash for unit in units}
    for unit_result in result["units"]:
        facts.extend(unit_result["facts"])
        relations.extend(unit_result["relations"])
        for evidence in unit_result["evidence"]:
            evidence_by_id[evidence["evidence_id"]] = evidence
        for row in unit_result["rejected"]:
            rejected.append({"unit_id": unit_result["unit_id"], **row})
        unit_hashes.append({
            "unit_id": unit_result["unit_id"], "unit_content_hash": unit_result["unit_content_hash"],
            "source_content_hash": source_hashes[unit_result["unit_id"]],
        })
    if args.structure_only:
        unit_hashes = [
            {"unit_id": unit.unit_id, "unit_content_hash": unit.content_hash, "source_content_hash": unit.source_content_hash}
            for unit in units
        ]
    relations.extend(result["structural"]["relations"])
    for evidence in result["structural"]["evidence"]:
        evidence_by_id[evidence["evidence_id"]] = evidence
    _write_jsonl(output / "facts.jsonl", facts)
    _write_jsonl(output / "relations.jsonl", relations)
    _write_jsonl(output / "evidence.jsonl", list(evidence_by_id.values()))
    _write_json(output / "rejected.json", {"schema_version": SCHEMA_VERSION, "candidates": rejected})
    _write_json(output / "snapshot.json", result)
    _write_json(output / "diagnostics.json", {
        "schema_version": SCHEMA_VERSION, "structural": result["structural"]["diagnostics"],
    })
    _write_json(output / "context-requests.json", {
        "schema_version": SCHEMA_VERSION,
        "max_requests": context_options.max_requests,
        "max_context_units": context_options.max_context_units,
        "mode": context_options.mode,
        "queue": result.get("queue"),
        "units": [
            {
                "unit_id": unit_result["unit_id"],
                "context_unit_ids": unit_result["context_unit_ids"],
                "requests": unit_result["context_requests"],
            }
            for unit_result in result["units"]
        ],
    })
    manifest = {
        "schema_version": SCHEMA_VERSION, "document_id": result["document_id"],
        "source_content_hashes": result["source_content_hashes"], "extractor": result["extractor"],
        "structure_only": args.structure_only, "counts": result["counts"], "units": unit_hashes,
        "files": {
            "facts": "facts.jsonl", "relations": "relations.jsonl", "evidence": "evidence.jsonl",
            "rejected": "rejected.json", "diagnostics": "diagnostics.json",
            "context_requests": "context-requests.json", "snapshot": "snapshot.json",
        },
        "scope": "derived_records_only; original_knowledge_units_unchanged",
        "validation": "model_candidates_require_exact_unit_body_evidence; no_model_accuracy_claim",
    }
    _write_json(output / "manifest.json", manifest)
    return {
        "document_id": result["document_id"], "output": str(output),
        "counts": result["counts"], "rejected_candidate_count": len(rejected),
        "manifest": str(output / "manifest.json"),
    }


def _extract_batch(source: Path, output: Path, args, extractor) -> dict:
    """直接消费切块批次；跳过项全部显式列出，不需要 shell foreach。"""
    chunks_paths = sorted(
        path for path in source.rglob("chunks.jsonl")
        if path.is_file() and output != path.parent and output not in path.parents
    )
    if not chunks_paths:
        raise ValueError("batch_input_contains_no_chunks.jsonl")
    documents, skipped = [], []
    upstream_path = source / "batch-manifest.json"
    if upstream_path.is_file():
        upstream = _read_json(upstream_path)
        for row in upstream.get("documents", []):
            if isinstance(row, dict) and row.get("status") == "failed":
                skipped.append({
                    "document": row.get("document"), "reason": "upstream_chunk_failed",
                    "error_type": row.get("error_type"), "error": row.get("error"),
                })
    for chunks_path in chunks_paths:
        relative = chunks_path.parent.relative_to(source)
        name = relative.as_posix() if relative.parts else chunks_path.parent.name
        if not _passed_integrity(chunks_path):
            skipped.append({"document": name, "reason": "integrity_not_passed"})
            continue
        if not chunks_path.read_text(encoding="utf-8-sig").strip():
            skipped.append({"document": name, "reason": "empty_chunk_file"})
            continue
        document_output = output / "documents" / relative
        result = _extract_one(chunks_path, document_output, args, extractor)
        documents.append({"document": name, **result})
        print(
            f"[knowledge-extraction] {name}: "
            f"facts={result['counts']['fact_count']}, "
            f"relations={result['counts']['semantic_relation_count'] + result['counts']['structural_relation_count']}",
            flush=True,
        )
    if not documents:
        raise ValueError("no_passed_nonempty_chunk_documents")
    summary = {
        "schema_version": "knowledge-extraction-batch.v1", "status": "passed",
        "input_root": str(source), "document_count": len(documents),
        "skipped_count": len(skipped), "skipped_documents": skipped,
        "rejected_candidate_count": sum(row["rejected_candidate_count"] for row in documents),
        "documents": documents,
    }
    _write_json(output / "batch-manifest.json", summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, required=True,
        help="单文档 chunks.jsonl／等价 JSON，或递归包含 chunks.jsonl 的切块批次根目录",
    )
    parser.add_argument("--document-ir", type=Path, help="可选 document.json，用于导出其中已接受的显式关系；仅限单文档")
    parser.add_argument("--output", type=Path, required=True, help="不存在或为空的输出目录")
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "knowledge_extraction.json")
    parser.add_argument("--extractor", choices=("rules", "deepseek", "qwen_online", "qwen_local", "openai_compatible"))
    parser.add_argument("--base-url")
    parser.add_argument("--model")
    parser.add_argument("--model-path")
    parser.add_argument("--device")
    parser.add_argument("--structure-only", action="store_true", help="不调用语义提取器，只生成确定性结构关系")
    parser.add_argument("--no-numbered-references", action="store_true", help="关闭唯一编号题注引用解析")
    parser.add_argument("--fail-on-rejected", action="store_true", help="存在未通过 Evidence 校验的候选时返回退出码 2")
    parser.add_argument(
        "--max-context-requests", type=int,
        help="每个单元最多申请几次相邻上下文；0 关闭（默认读配置，仍缺省为 0）",
    )
    parser.add_argument(
        "--max-context-units", type=int, help="每次申请最多放行几个相邻单元（默认 2）",
    )
    parser.add_argument(
        "--extraction-mode", choices=("unit", "queue"),
        help="unit=逐单元提取（默认）；queue=按阅读顺序推进叶子单元，已提取只标记不删除",
    )
    parser.add_argument("--max-total-requests", type=int, help="queue 模式全局申请上限；0 不限")
    parser.add_argument(
        "--max-total-context-chars", type=int, help="queue 模式全局上下文字符预算；0 不限",
    )
    args = parser.parse_args()
    source, output = args.input.resolve(), args.output.resolve()
    if not source.exists():
        parser.error("--input 必须是存在的 JSON／JSONL 文件或切块批次目录")
    if args.document_ir is not None and not args.document_ir.is_file():
        parser.error("--document-ir 必须是存在的 document.json")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error("输出目录必须为空，避免混合两次提取产物")
    try:
        extractor = _build_extractor(args)
        if source.is_dir():
            if args.document_ir is not None:
                raise ValueError("batch_input_does_not_accept_single_document_ir")
            result = _extract_batch(source, output, args, extractor)
            summary = {
                "status": result["status"], "mode": "batch",
                "document_count": result["document_count"], "skipped_count": result["skipped_count"],
                "rejected_candidate_count": result["rejected_candidate_count"],
                "manifest": str(output / "batch-manifest.json"),
            }
            rejected_count = result["rejected_candidate_count"]
        elif source.is_file():
            result = _extract_one(source, output, args, extractor)
            summary = result
            rejected_count = result["rejected_candidate_count"]
        else:
            raise ValueError("input_requires_file_or_directory")
    except (ValueError, KeyError, TypeError, AttributeError, IndexError, OSError, UnicodeError, json.JSONDecodeError, RuntimeError) as exc:
        parser.error(str(exc))
        return 1
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.fail_on_rejected and rejected_count:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
