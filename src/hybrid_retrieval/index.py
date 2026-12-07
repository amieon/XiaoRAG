"""统一文本与显式图题资产的本地稠密／BM25 索引构建与查询。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .bm25 import build_bm25, load_bm25, save_bm25, search_bm25
from .embedding import search_dense
from .assets import copy_materialized_assets
from .table_rows import table_row_records


MANIFEST_SCHEMA = "hybrid-retrieval-index.v1"


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, records: Sequence[dict[str, Any]]) -> None:
    path.write_text("".join(
        json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n" for record in records
    ), encoding="utf-8")


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    records = []
    with Path(path).open("r", encoding="utf-8-sig") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid_jsonl_line:{line_no}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"jsonl_record_requires_object:{line_no}")
            records.append(value)
    return records


def _asset_search_records(assets: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """图题是带来源的文本代理，不改写图片空 body_text，也不编码无题注图片。"""
    result = []
    for asset in assets:
        if asset.get("schema_version") != "retrieval-asset.v1":
            raise ValueError("index_requires_retrieval-asset.v1")
        asset_id = asset.get("asset_unit_id")
        if not isinstance(asset_id, str) or not asset_id:
            raise ValueError("index_asset_unit_id_required")
        if not isinstance(asset.get("asset_refs"), list) or not asset["asset_refs"]:
            raise ValueError("index_asset_refs_required")
        search_text = asset.get("search_text")
        if search_text is None:
            if asset.get("search_text_indexed") is True:
                raise ValueError("index_asset_search_text_missing")
            continue
        if not isinstance(search_text, str) or not search_text.strip():
            raise ValueError("index_asset_search_text_must_be_nonempty")
        sources = asset.get("search_text_sources")
        if asset.get("search_text_origin") != "explicit_caption" or not isinstance(sources, list) or not sources:
            raise ValueError("index_asset_search_text_requires_explicit_caption_provenance")
        if any(not isinstance(source, dict) or not source.get("caption_block_id") for source in sources):
            raise ValueError("index_asset_caption_source_invalid")
        context = asset.get("context_prefix", "")
        if not isinstance(context, str):
            raise ValueError("index_asset_context_prefix_requires_string")
        embedding_text = context + ("\n\n" if context else "") + search_text.strip()
        result.append({
            "schema_version": "retrieval-asset-search.v1",
            "unit_id": asset_id + ":caption",
            "asset_unit_id": asset_id,
            "source_unit_id": asset.get("unit_id"),
            "document_id": asset.get("document_id"),
            "parent_id": asset.get("parent_id"),
            "source_parent_id": asset.get("source_parent_id"),
            "embedding_text": embedding_text,
            "body_text": asset.get("body_text", ""),
            "search_text": search_text.strip(),
            "search_text_origin": "explicit_caption",
            "search_text_sources": sources,
            "title_path": asset.get("title_path", []),
            "clause_path": asset.get("clause_path", []),
            "source_refs": asset.get("source_refs", []),
            "page_numbers": asset.get("page_numbers", []),
            "security": asset.get("security"),
            "asset_refs": asset["asset_refs"],
            "content_kinds": asset.get("content_kinds", []),
            "quality_status": asset.get("quality_status", "unknown"),
            "quality": asset.get("quality"),
            "page_contexts": asset.get("page_contexts", []),
        })
    return result


def build_index(
    units: Sequence[dict[str, Any]], parents: Sequence[dict[str, Any]], embedder,
    output: str | Path, assets: Sequence[dict[str, Any]] | None = None, *,
    asset_root: str | Path | None = None,
) -> dict[str, Any]:
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError("index_output_not_empty_choose_new_directory")
    assets = list(assets or [])
    asset_search = _asset_search_records(assets)
    if not units and not asset_search:
        raise ValueError("retrieval_units_or_captioned_assets_required")
    unit_ids = [unit.get("unit_id") for unit in units]
    if any(not isinstance(value, str) or not value for value in unit_ids) or len(set(unit_ids)) != len(unit_ids):
        raise ValueError("retrieval_unit_ids_must_be_unique")
    schemas = {unit.get("schema_version") for unit in units}
    if not units or schemas == {"retrieval-unit.v1"}:
        evidence_source = "knowledge_units"
    elif schemas == {"retrieval-fact.v1"}:
        evidence_source = "facts"
        if assets:
            raise ValueError("fact_index_does_not_accept_asset_units")
    else:
        raise ValueError("index_requires_one_consistent_unit_schema")
    table_rows = table_row_records(units)
    if evidence_source == "facts" and table_rows:
        raise ValueError("fact_index_does_not_accept_table_rows")
    search_records = [*units, *asset_search, *table_rows]
    search_ids = [record["unit_id"] for record in search_records]
    if len(set(search_ids)) != len(search_ids):
        raise ValueError("index_search_record_ids_must_be_unique")
    texts = [record.get("embedding_text") for record in search_records]
    if any(not isinstance(text, str) or not text for text in texts):
        raise ValueError("embedding_text_required")
    vectors = embedder.encode(texts)
    if vectors.ndim != 2 or vectors.shape[0] != len(search_records):
        raise ValueError("embedding_count_mismatch")
    bm25 = build_bm25(search_records)
    model_id = getattr(embedder, "model_id", None)
    if not isinstance(model_id, str) or not model_id:
        raise ValueError("embedder_model_id_required")
    output.mkdir(parents=True, exist_ok=True)
    asset_manifest = {"asset_file_count": 0}
    if assets:
        if asset_root is None:
            raise ValueError("index_asset_root_required_for_materialized_files")
        asset_manifest = copy_materialized_assets(assets, asset_root, output)
    np.save(output / "embeddings.npy", vectors, allow_pickle=False)
    _write_json(output / "embedding-unit-ids.json", search_ids)
    _write_jsonl(output / "units.jsonl", units)
    _write_jsonl(output / "parents.jsonl", parents)
    _write_jsonl(output / "assets.jsonl", assets)
    _write_jsonl(output / "asset-search.jsonl", asset_search)
    _write_jsonl(output / "table-rows.jsonl", table_rows)
    save_bm25(output / "bm25-index.json", bm25)
    manifest = {
        "schema_version": MANIFEST_SCHEMA,
        "evidence_source": evidence_source,
        "embedding_model": model_id,
        "embedding_dimension": int(vectors.shape[1]),
        "vector_dtype": "float32",
        "vector_similarity": "cosine_normalized_embeddings",
        "unit_count": len(units), "parent_count": len(parents),
        "asset_unit_count": len(assets), "searchable_asset_count": len(asset_search),
        "asset_file_count": asset_manifest["asset_file_count"],
        "search_record_count": len(search_records),
        "asset_search_text_policy": "explicit_caption_only",
        "table_row_count": len(table_rows),
        "table_row_policy": "derived_from_table_structure_rows_only",
        "sparse_algorithm": "bm25", "tokenizer": bm25["tokenizer"],
        "index_complete": True,
    }
    _write_json(output / "manifest.json", manifest)
    return manifest


def load_manifest(index_dir: str | Path) -> dict[str, Any]:
    root = Path(index_dir)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8-sig"))
    if manifest.get("schema_version") != MANIFEST_SCHEMA or manifest.get("index_complete") is not True:
        raise ValueError("unsupported_or_incomplete_retrieval_index")
    if manifest.get("evidence_source", "knowledge_units") not in {"knowledge_units", "facts"}:
        raise ValueError("unsupported_index_evidence_source")
    # 派生记录必须与清单一致：文件缺失、行数不符或混入其他 schema 都失败关闭。
    table_row_count = manifest.get("table_row_count", 0)
    if type(table_row_count) is not int or table_row_count < 0:
        raise ValueError("invalid_index_table_row_count")
    table_rows_path = root / "table-rows.jsonl"
    if table_row_count and not table_rows_path.is_file():
        raise ValueError("index_table_rows_missing")
    if table_rows_path.is_file():
        rows = read_jsonl(table_rows_path)
        if len(rows) != table_row_count:
            raise ValueError("index_table_row_count_mismatch")
        if any(row.get("schema_version") != "retrieval-table-row.v1" for row in rows):
            raise ValueError("index_table_rows_schema_invalid")
    return manifest


def query_index(
    index_dir: str | Path, query: str, *, mode: str, top_k: int = 10, embedder=None,
) -> list[dict[str, Any]]:
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query_must_be_nonempty")
    index_dir = Path(index_dir)
    load_manifest(index_dir)
    units = read_jsonl(index_dir / "units.jsonl")
    asset_search_path = index_dir / "asset-search.jsonl"
    asset_search = read_jsonl(asset_search_path) if asset_search_path.is_file() else []
    table_rows_path = index_dir / "table-rows.jsonl"
    table_rows = read_jsonl(table_rows_path) if table_rows_path.is_file() else []
    by_id = {unit["unit_id"]: unit for unit in [*units, *asset_search, *table_rows]}
    if mode == "bm25":
        hits = search_bm25(load_bm25(index_dir / "bm25-index.json"), query, top_k=top_k)
    elif mode == "dense":
        if embedder is None:
            raise ValueError("dense_query_requires_embedder")
        embeddings = np.load(index_dir / "embeddings.npy", allow_pickle=False)
        unit_ids = json.loads((index_dir / "embedding-unit-ids.json").read_text(encoding="utf-8"))
        query_vector = embedder.encode([query.strip()])
        hits = search_dense(embeddings, unit_ids, query_vector, top_k=top_k)
    else:
        raise ValueError("query_mode_must_be_dense_or_bm25")
    result = []
    for hit in hits:
        unit = by_id.get(hit["unit_id"])
        if unit is None:
            raise ValueError("index_hit_references_missing_unit")
        is_asset = unit.get("schema_version") == "retrieval-asset-search.v1"
        is_fact = unit.get("schema_version") == "retrieval-fact.v1"
        is_table_row = unit.get("schema_version") == "retrieval-table-row.v1"
        result.append({
            "mode": mode, **hit, "document_id": unit["document_id"],
            "record_type": (
                "asset" if is_asset else ("table_row" if is_table_row else ("fact" if is_fact else "text"))
            ),
            "asset_unit_id": unit.get("asset_unit_id") if is_asset else None,
            "source_unit_id": unit.get("source_unit_id", unit["unit_id"]),
            "parent_id": unit["parent_id"], "text": unit["embedding_text"],
            "body_text": unit["body_text"], "title_path": unit["title_path"],
            "clause_path": unit["clause_path"], "source_refs": unit["source_refs"],
            "page_numbers": unit["page_numbers"], "security": unit["security"],
            "asset_refs": unit.get("asset_refs", []),
            "content_kinds": unit.get("content_kinds", []),
            "search_text": unit.get("search_text") if is_asset else None,
            "search_text_origin": unit.get("search_text_origin") if is_asset else None,
            "search_text_sources": unit.get("search_text_sources", []) if is_asset else [],
            "quality_status": unit.get("quality_status", "unknown"),
            "table_row": unit.get("table_row") if is_table_row else None,
            "derivation": unit.get("derivation") if (is_fact or is_table_row) else None,
        })
    return result
