"""把多个单文档检索单元导出合并为一份可建库语料，不改写记录。"""
from __future__ import annotations

import filecmp
import json
from pathlib import Path

import numpy as np
import shutil
from typing import Any, Sequence

from .adapter import PRODUCERS
from .assets import copy_materialized_assets
from .search_corpus import (
    ASSET_SEARCH_FILE,
    ASSET_SEARCH_SCHEMA,
    TABLE_ROWS_FILE,
    build_corpus_bm25,
    read_jsonl,
    write_json,
    write_search_corpus,
)
from document_identity import DOCUMENT_IDENTITY_SCHEME


MERGE_SCHEMA = "retrieval-merge.v1"


def _write_json(path: Path, value: Any) -> None:
    write_json(path, value)


def _required_string(record: dict, key: str, error: str) -> str:
    value = record.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(error)
    return value


def merge_retrieval_exports(
    inputs: Sequence[str | Path], output: str | Path,
) -> dict[str, Any]:
    """校验并合并导出目录；同一文档允许不同 producer，但不允许重复导入同一版本。"""
    if not inputs:
        raise ValueError("merge_requires_at_least_one_input")
    output = Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError("merge_output_not_empty_choose_new_directory")
    directories = [Path(item).resolve() for item in inputs]
    if len(set(directories)) != len(directories):
        raise ValueError("merge_duplicate_input_directory")

    units: list[dict[str, Any]] = []
    parents: list[dict[str, Any]] = []
    assets: list[dict[str, Any]] = []
    asset_search: list[dict[str, Any]] = []
    table_rows: list[dict[str, Any]] = []
    asset_inputs: list[tuple[list[dict[str, Any]], Path]] = []
    input_summaries = []
    document_producers = set()
    vector_sources = {}
    vectorization_states = []
    embedding_models = set()
    embedding_dimensions = set()
    for directory in directories:
        manifest_path = directory / "manifest.json"
        units_path = directory / "retrieval-units.jsonl"
        parents_path = directory / "retrieval-parents.jsonl"
        if not all(path.is_file() for path in (manifest_path, units_path, parents_path)):
            raise ValueError(f"merge_incomplete_export:{directory}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
        if manifest.get("schema_version") != "retrieval-preparation.v1":
            raise ValueError(f"merge_unsupported_input_manifest:{directory}")
        document_id = _required_string(manifest, "document_id", "merge_document_id_required")
        if manifest.get("identity_scheme") != DOCUMENT_IDENTITY_SCHEME:
            raise ValueError(f"merge_requires_source-path-sha256-v1:{directory}")
        producer = _required_string(manifest, "producer", "merge_producer_required")
        if producer not in PRODUCERS:
            raise ValueError("merge_unknown_producer")
        if (producer, document_id) in document_producers:
            raise ValueError(f"merge_duplicate_document_producer:{producer}:{document_id}")
        document_producers.add((producer, document_id))

        current_units = read_jsonl(units_path)
        current_parents = read_jsonl(parents_path)
        assets_path = directory / "retrieval-assets.jsonl"
        current_assets = read_jsonl(assets_path) if assets_path.is_file() else []
        asset_search_path = directory / ASSET_SEARCH_FILE
        current_asset_search = read_jsonl(asset_search_path) if asset_search_path.is_file() else []
        table_rows_path = directory / TABLE_ROWS_FILE
        current_table_rows = read_jsonl(table_rows_path) if table_rows_path.is_file() else []
        if not current_units and not current_assets:
            raise ValueError(f"merge_empty_units_and_assets:{directory}")
        if (current_units and not current_parents) or any(record.get("parent_id") is not None for record in current_units):
            if not current_parents:
                raise ValueError(f"merge_missing_parents:{directory}")
        if manifest.get("unit_count") != len(current_units) or manifest.get("parent_count") != len(current_parents):
            raise ValueError(f"merge_manifest_count_mismatch:{directory}")
        for record in current_units:
            if record.get("schema_version") != "retrieval-unit.v1":
                raise ValueError("merge_requires_retrieval-unit.v1")
            if record.get("document_id") != document_id or (record.get("provenance") or {}).get("producer") != producer:
                raise ValueError("merge_unit_document_or_producer_mismatch")
            _required_string(record, "unit_id", "merge_unit_id_required")
            _required_string(record, "parent_id", "merge_child_parent_id_required")
            _required_string(record, "embedding_text", "merge_embedding_text_required")
        for record in current_parents:
            if record.get("schema_version") != "retrieval-parent.v1":
                raise ValueError("merge_requires_retrieval-parent.v1")
            if record.get("document_id") != document_id or (record.get("provenance") or {}).get("producer") != producer:
                raise ValueError("merge_parent_document_or_producer_mismatch")
            _required_string(record, "parent_id", "merge_parent_id_required")
        if manifest.get("asset_unit_count", 0) != len(current_assets):
            raise ValueError(f"merge_manifest_asset_count_mismatch:{directory}")
        if manifest.get("asset_search_count", len(current_asset_search)) != len(current_asset_search):
            raise ValueError(f"merge_manifest_asset_search_count_mismatch:{directory}")
        if manifest.get("table_row_count", len(current_table_rows)) != len(current_table_rows):
            raise ValueError(f"merge_manifest_table_row_count_mismatch:{directory}")
        for record in current_asset_search:
            if record.get("schema_version") != ASSET_SEARCH_SCHEMA:
                raise ValueError("merge_requires_retrieval-asset-search.v1")
            if record.get("document_id") != document_id:
                raise ValueError("merge_asset_search_document_mismatch")
            _required_string(record, "unit_id", "merge_asset_search_unit_id_required")
            _required_string(record, "embedding_text", "merge_asset_search_embedding_text_required")
        for record in current_table_rows:
            if record.get("schema_version") != "retrieval-table-row.v1":
                raise ValueError("merge_requires_retrieval-table-row.v1")
            if record.get("document_id") != document_id:
                raise ValueError("merge_table_row_document_mismatch")
            _required_string(record, "unit_id", "merge_table_row_unit_id_required")
            _required_string(record, "embedding_text", "merge_table_row_embedding_text_required")
        for record in current_assets:
            if record.get("schema_version") != "retrieval-asset.v1":
                raise ValueError("merge_requires_retrieval-asset.v1")
            if record.get("document_id") != document_id or (record.get("provenance") or {}).get("producer") != producer:
                raise ValueError("merge_asset_document_or_producer_mismatch")
            _required_string(record, "asset_unit_id", "merge_asset_unit_id_required")
            if not record.get("asset_refs"):
                raise ValueError("merge_asset_refs_required")

        current_records = [*current_units, *current_asset_search, *current_table_rows]
        has_vectors = manifest.get("vectorization_performed") is True
        if has_vectors != (bool(current_records) and all(
            isinstance(record.get("vector_ref"), dict) for record in current_records
        )):
            raise ValueError("merge_vectorization_manifest_or_refs_mismatch")
        # 纯资产文档没有文本向量，属于合法的“无向量负载”，不与普通文本
        # 文档的未向量化状态混为一谈；后者仍通过 mixed-state 检查拒绝。
        if current_records:
            vectorization_states.append(has_vectors)
        if has_vectors:
            model = _required_string(manifest, "embedding_model", "merge_embedding_model_required")
            dimension = manifest.get("embedding_dimension")
            if type(dimension) is not int or dimension < 1:
                raise ValueError("merge_embedding_dimension_invalid")
            embedding_models.add(model)
            embedding_dimensions.add(dimension)
            for record in current_records:
                ref = record["vector_ref"]
                vector_id = _required_string(ref, "vector_id", "merge_vector_id_required")
                relative = _required_string(ref, "path", "merge_vector_path_required")
                candidate = Path(relative)
                if candidate.is_absolute() or ".." in candidate.parts:
                    raise ValueError("merge_vector_path_escapes_input")
                source = (directory / candidate).resolve()
                try:
                    source.relative_to(directory)
                except ValueError as exc:
                    raise ValueError("merge_vector_path_escapes_input") from exc
                if not source.is_file():
                    raise ValueError("merge_vector_file_missing")
                previous = vector_sources.get(vector_id)
                if previous is not None:
                    # vector_id 是 embedding_text 的内容寻址哈希；相同文本在不同批次独立编码时，
                    # GEMM 批次对齐会产生约 1e-7 的浮点尾差，按数值容差视为同一向量并保留首份。
                    prev_arr = np.load(previous[1])
                    cur_arr = np.load(source)
                    if not np.allclose(prev_arr, cur_arr, rtol=1e-5, atol=1e-5):
                        raise ValueError("merge_conflicting_vector_content")
                    continue
                vector_sources[vector_id] = (ref, source)
        units.extend(current_units)
        parents.extend(current_parents)
        assets.extend(current_assets)
        asset_search.extend(current_asset_search)
        table_rows.extend(current_table_rows)
        asset_inputs.append((current_assets, directory))
        input_summaries.append({
            "path": str(directory), "document_id": document_id, "producer": producer,
            "source_chunks_sha256": manifest.get("source_chunks_sha256"),
            "unit_count": len(current_units), "parent_count": len(current_parents),
            "asset_unit_count": len(current_assets),
            "asset_search_count": len(current_asset_search),
            "table_row_count": len(current_table_rows),
        })

    if any(vectorization_states) and not all(vectorization_states):
        raise ValueError("merge_mixed_vectorization_state")
    if len(embedding_models) > 1 or len(embedding_dimensions) > 1:
        raise ValueError("merge_mixed_embedding_model_or_dimension")

    # unit、parent 与派生检索记录共用命中装配命名空间，跨类型 ID 冲突也拒绝。
    seen: dict[str, str] = {}
    for kind, records, key in (
        ("unit", units, "unit_id"), ("parent", parents, "parent_id"),
        ("asset", assets, "asset_unit_id"),
        ("asset_search", asset_search, "unit_id"),
        ("table_row", table_rows, "unit_id"),
    ):
        for record in records:
            record_id = record[key]
            if record_id in seen:
                raise ValueError(f"merge_duplicate_global_id:{record_id}")
            seen[record_id] = kind
    parent_by_id = {record["parent_id"]: record for record in parents}
    child_counts = {record_id: 0 for record_id in parent_by_id}
    for unit in units:
        parent = parent_by_id.get(unit["parent_id"])
        if parent is None:
            raise ValueError(f"merge_dangling_parent_id:{unit['parent_id']}")
        if parent["document_id"] != unit["document_id"]:
            raise ValueError("merge_child_parent_document_mismatch")
        child_counts[parent["parent_id"]] += 1
    for asset in assets:
        parent_id = asset.get("parent_id")
        if parent_id is None:
            continue
        parent = parent_by_id.get(parent_id)
        if parent is None:
            raise ValueError(f"merge_dangling_asset_parent_id:{parent_id}")
        if parent["document_id"] != asset["document_id"]:
            raise ValueError("merge_asset_parent_document_mismatch")
    empty_parents = [record_id for record_id, count in child_counts.items() if count == 0]
    if empty_parents:
        raise ValueError(f"merge_parent_without_children:{empty_parents[0]}")

    producer_counts = {
        producer: sum(item["producer"] == producer for item in input_summaries)
        for producer in sorted(PRODUCERS) if any(item["producer"] == producer for item in input_summaries)
    }
    merged_records = [*units, *asset_search, *table_rows]
    bm25 = build_corpus_bm25(merged_records) if merged_records else None
    manifest = {
        "schema_version": MERGE_SCHEMA, "merge_complete": True,
        "input_count": len(input_summaries), "document_count": len({item["document_id"] for item in input_summaries}),
        "producer_document_count": len(input_summaries), "producer_counts": producer_counts,
        "unit_count": len(units), "parent_count": len(parents),
        "asset_unit_count": len(assets),
        "asset_search_count": len(asset_search),
        "table_row_count": len(table_rows),
        "search_record_count": len(merged_records),
        "bm25_performed": bm25 is not None,
        "records_rewritten": False, "embedding_field": "embedding_text",
        "vectorization_performed": bool(vectorization_states and vectorization_states[0]),
        "inputs": input_summaries,
    }
    if manifest["vectorization_performed"]:
        manifest.update({
            "embedding_model": next(iter(embedding_models)),
            "embedding_dimension": next(iter(embedding_dimensions)),
            "unique_vector_count": len(vector_sources),
        })
    # 所有输入与全局关系校验完成后才写出，避免留下看似可用的半成品。
    output.mkdir(parents=True, exist_ok=True)
    for ref, source in vector_sources.values():
        target = output / ref["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    asset_manifests = [
        copy_materialized_assets(current_assets, directory, output)
        for current_assets, directory in asset_inputs
    ]
    manifest["asset_file_count"] = sum(item["asset_file_count"] for item in asset_manifests)
    write_search_corpus(
        output, units=units, parents=parents, assets=assets,
        asset_search=asset_search, table_rows=table_rows, bm25=bm25,
    )
    _write_json(output / "manifest.json", manifest)
    return manifest
