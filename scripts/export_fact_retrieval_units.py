#!/usr/bin/env python3
"""把知识抽取结果适配为 facts 对照实验所需的检索记录，不重新调用提取模型。

示例：
  python scripts/export_fact_retrieval_units.py --extraction var/extraction --units var/retrieval/retrieval-units.jsonl --output var/fact-retrieval
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hybrid_retrieval.facts import EVIDENCE_SOURCE, adapt_facts
from hybrid_retrieval.index import read_jsonl


EXPORT_SCHEMA = "fact-retrieval-export.v1"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows) -> None:
    path.write_text("".join(
        json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows
    ), encoding="utf-8", newline="\n")


def _extraction_directories(root: Path) -> list[Path]:
    if (root / "facts.jsonl").is_file():
        directories = [root]
    else:
        directories = sorted(
            (path.parent for path in root.rglob("facts.jsonl")),
            key=lambda path: path.relative_to(root).as_posix().casefold(),
        )
    if not directories:
        raise ValueError("extraction_contains_no_facts.jsonl")
    for directory in directories:
        for name in ("facts.jsonl", "evidence.jsonl", "manifest.json"):
            if not (directory / name).is_file():
                raise ValueError(f"incomplete_extraction_snapshot_missing:{directory.name}/{name}")
    return directories


def export_fact_units(
    extraction_root: str | Path, units_path: str | Path, parents_path: str | Path,
    output: str | Path,
) -> dict:
    extraction_root = Path(extraction_root).resolve()
    units_path = Path(units_path).resolve()
    parents_path = Path(parents_path).resolve()
    output = Path(output).resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError("fact_export_output_must_be_new_or_empty")
    if (
        output == extraction_root or extraction_root in output.parents
        or output in {units_path.parent, parents_path.parent}
    ):
        raise ValueError("fact_export_output_must_not_overwrite_or_nest_inside_input_snapshot")
    for path, name in ((units_path, "retrieval units"), (parents_path, "retrieval parents")):
        if not path.is_file():
            raise ValueError(f"{name}_file_required")
    source_units = read_jsonl(units_path)
    source_parents = read_jsonl(parents_path)
    facts, evidence = [], []
    extraction_files = []
    directories = _extraction_directories(extraction_root)
    for directory in directories:
        facts_path = directory / "facts.jsonl"
        evidence_path = directory / "evidence.jsonl"
        facts.extend(read_jsonl(facts_path))
        evidence.extend(read_jsonl(evidence_path))
        extraction_files.extend([
            {
                "path": path.relative_to(extraction_root).as_posix(),
                "sha256": _sha256(path),
            }
            for path in (facts_path, evidence_path, directory / "manifest.json")
        ])
    retrieval_facts = adapt_facts(facts, evidence, source_units, source_parents)
    if not retrieval_facts:
        raise ValueError("fact_export_requires_at_least_one_source_verified_fact")
    output.mkdir(parents=True, exist_ok=True)
    _write_jsonl(output / "retrieval-facts.jsonl", retrieval_facts)
    _write_jsonl(output / "retrieval-parents.jsonl", deepcopy(source_parents))
    manifest = {
        "schema_version": EXPORT_SCHEMA,
        "evidence_source": EVIDENCE_SOURCE,
        "fact_count": len(retrieval_facts),
        "fact_document_count": len({row["document_id"] for row in retrieval_facts}),
        "extraction_document_count": len(directories),
        "extraction_files": extraction_files,
        "source_units_sha256": _sha256(units_path),
        "source_parents_sha256": _sha256(parents_path),
        "source_binding": "exact_unit_body_range_and_content_hash",
        "text_policy": "deterministic_fact_rendering_not_original_body",
        "export_complete": True,
    }
    _write_json(output / "manifest.json", manifest)
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extraction", type=Path, required=True, help="单文档或批量知识抽取输出目录")
    parser.add_argument("--units", type=Path, required=True, help="生成这些事实时对应的知识单元 retrieval-units.jsonl")
    parser.add_argument("--parents", type=Path, help="默认同目录 retrieval-parents.jsonl")
    parser.add_argument("--output", type=Path, required=True, help="新的空导出目录")
    args = parser.parse_args()
    parents = args.parents or args.units.with_name("retrieval-parents.jsonl")
    try:
        result = export_fact_units(args.extraction, args.units, parents, args.output)
    except (ValueError, RuntimeError, OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
