#!/usr/bin/env python3
"""从现有 chunks.jsonl 或 knowledge-units.jsonl 生成通用事实、关系和 Evidence。

示例：
  python scripts/extract_knowledge.py --input var/chunks/chunks.jsonl --output var/extraction-rules
  python scripts/extract_knowledge.py --input var/chunks/chunks.jsonl --output var/extraction-structure --structure-only
  python scripts/extract_knowledge.py --input var/chunks/chunks.jsonl --output var/extraction-ds --extractor deepseek

API key 只在当前终端或权限 600 的本地 .env 中设置，不通过命令行参数传入。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from knowledge_extraction import ExtractionUnit, build_extractor, extract_document
from knowledge_extraction.models import SCHEMA_VERSION


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _input_rows(path: Path) -> list[dict[str, Any]]:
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="chunks.jsonl、knowledge-units.jsonl 或等价 JSON")
    parser.add_argument("--document-ir", type=Path, help="可选 document.json，用于导出其中已接受的显式关系")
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
    args = parser.parse_args()
    source, output = args.input.resolve(), args.output.resolve()
    if not source.is_file():
        parser.error("--input 必须是存在的 JSON／JSONL 文件")
    if args.document_ir is not None and not args.document_ir.is_file():
        parser.error("--document-ir 必须是存在的 document.json")
    if output.exists() and any(output.iterdir()):
        parser.error("输出目录必须为空，避免混合两次提取产物")
    try:
        units = [ExtractionUnit.from_dict(row) for row in _input_rows(source)]
        document_ir = _read_json(args.document_ir) if args.document_ir else None
        extractor = None
        if not args.structure_only:
            config = _read_json(args.config)
            if not isinstance(config, dict) or not isinstance(config.get("extractor"), dict):
                raise ValueError("knowledge_extraction_config_requires_extractor_object")
            settings = dict(config["extractor"])
            overrides = {
                "type": args.extractor, "base_url": args.base_url, "model": args.model,
                "model_path": args.model_path, "device": args.device,
            }
            settings.update({key: value for key, value in overrides.items() if value is not None})
            extractor = build_extractor(settings)
        result = extract_document(
            units, extractor, document_ir=document_ir,
            include_numbered_references=not args.no_numbered_references,
        )
    except (ValueError, KeyError, TypeError, AttributeError, IndexError, json.JSONDecodeError, RuntimeError) as exc:
        parser.error(str(exc))
        return 1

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
    _write_json(output / "diagnostics.json", {
        "schema_version": SCHEMA_VERSION, "structural": result["structural"]["diagnostics"],
    })
    manifest = {
        "schema_version": SCHEMA_VERSION, "document_id": result["document_id"],
        "source_content_hashes": result["source_content_hashes"], "extractor": result["extractor"],
        "structure_only": args.structure_only, "counts": result["counts"], "units": unit_hashes,
        "files": {
            "facts": "facts.jsonl", "relations": "relations.jsonl", "evidence": "evidence.jsonl",
            "rejected": "rejected.json", "diagnostics": "diagnostics.json",
        },
        "scope": "derived_records_only; original_knowledge_units_unchanged",
        "validation": "model_candidates_require_exact_unit_body_evidence; no_model_accuracy_claim",
    }
    _write_json(output / "manifest.json", manifest)
    print(json.dumps({
        "document_id": result["document_id"], "output": str(output),
        "counts": result["counts"], "manifest": str(output / "manifest.json"),
    }, ensure_ascii=False, indent=2))
    if args.fail_on_rejected and rejected:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
