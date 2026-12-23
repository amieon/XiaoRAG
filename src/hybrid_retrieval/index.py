"""统一文本与显式图题资产的本地稠密／BM25 索引装配与查询。

索引层只做装配：派生检索视图、预计算向量与 BM25 都由导出层（`search_corpus`）
一次性完成，这里不派生、不编码、不加载模型。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .bm25 import load_bm25, save_bm25, search_bm25
from .embedding import content_addressed_vector_ref, search_dense, text_content_hash
from .assets import copy_materialized_assets
from .search_corpus import (
    read_jsonl,
    read_search_corpus,
    search_records,
    verify_bm25_order,
)


MANIFEST_SCHEMA = "hybrid-retrieval-index.v1"


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, records: Sequence[dict[str, Any]]) -> None:
    path.write_text("".join(
        json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n" for record in records
    ), encoding="utf-8")


def _assemble_vectors(
    records: Sequence[dict[str, Any]], root: Path, model_id: str, dimension: int,
) -> np.ndarray:
    """按检索记录顺序从内容寻址向量文件装配稠密矩阵；同正文只读一次。"""
    cache: dict[Path, np.ndarray] = {}
    rows = []
    for record in records:
        content_hash = record.get("content_hash")
        if content_hash != text_content_hash(record["embedding_text"]):
            raise ValueError("index_record_content_hash_mismatch")
        expected = content_addressed_vector_ref(model_id, content_hash)
        ref = record.get("vector_ref")
        if not isinstance(ref, dict) or any(ref.get(key) != value for key, value in expected.items()):
            raise ValueError("index_record_vector_ref_mismatch")
        relative = Path(expected["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("index_vector_path_escapes_input")
        source = (root / relative).resolve()
        try:
            source.relative_to(root)
        except ValueError as exc:
            raise ValueError("index_vector_path_escapes_input") from exc
        if not source.is_file():
            raise ValueError("index_vector_file_missing")
        vector = cache.get(source)
        if vector is None:
            loaded = np.load(source, allow_pickle=False)
            if loaded.ndim != 1 or loaded.shape[0] != dimension:
                raise ValueError("index_vector_dimension_mismatch")
            vector = np.asarray(loaded, dtype=np.float32)
            if not np.isfinite(vector).all():
                raise ValueError("index_vector_contains_nonfinite_values")
            cache[source] = vector
        rows.append(vector)
    return np.asarray(rows, dtype=np.float32)


def build_index(
    export_dir: str | Path, output: str | Path, *,
    page_number_offsets: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """把导出层准备好的检索语料装配成本地索引。

    输入目录必须已由导出层完成派生检索视图、内容寻址向量与 BM25；
    本函数只校验、装配矩阵、复制受管资产并写清单。
    """
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError("index_output_not_empty_choose_new_directory")
    corpus = read_search_corpus(export_dir)
    root, manifest = corpus["root"], corpus["manifest"]
    units, parents = corpus["units"], corpus["parents"]
    assets, asset_search, table_rows = corpus["assets"], corpus["asset_search"], corpus["table_rows"]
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
    if evidence_source == "facts" and table_rows:
        raise ValueError("fact_index_does_not_accept_table_rows")
    records = search_records(units, asset_search, table_rows)
    search_ids = [record.get("unit_id") for record in records]
    if any(not isinstance(value, str) or not value for value in search_ids) or len(set(search_ids)) != len(search_ids):
        raise ValueError("index_search_record_ids_must_be_unique")
    if any(not isinstance(record.get("embedding_text"), str) or not record["embedding_text"] for record in records):
        raise ValueError("embedding_text_required")
    if manifest.get("vectorization_performed") is not True:
        raise ValueError("index_requires_precomputed_vectors_from_export")
    model_id = manifest.get("embedding_model")
    dimension = manifest.get("embedding_dimension")
    if not isinstance(model_id, str) or not model_id:
        raise ValueError("index_embedding_model_required")
    if type(dimension) is not int or dimension < 1:
        raise ValueError("index_embedding_dimension_invalid")
    vectors = _assemble_vectors(records, root, model_id, dimension)
    if vectors.shape[0] != len(records):
        raise ValueError("embedding_count_mismatch")
    bm25 = corpus["bm25"]
    if bm25 is None:
        raise ValueError("index_requires_precomputed_bm25_from_export")
    verify_bm25_order(bm25, records)
    # 印刷页码 ↔ 物理页的偏移（doc_parser.page_numbering 推导）：页码线索过滤要用它
    # 把题面的 "page 9" 换算成真正的物理页。只允许索引里存在的文档。
    offsets: dict[str, int] = {}
    if page_number_offsets is not None:
        if not isinstance(page_number_offsets, Mapping):
            raise ValueError("index_page_number_offsets_must_be_mapping")
        indexed_documents = {unit.get("document_id") for unit in [*units, *asset_search, *table_rows]}
        for document_id, offset in page_number_offsets.items():
            if not isinstance(document_id, str) or not document_id:
                raise ValueError("index_page_number_offsets_document_id_invalid")
            if document_id not in indexed_documents:
                raise ValueError("index_page_number_offsets_unknown_document")
            if type(offset) is not int:
                raise ValueError("index_page_number_offsets_offset_must_be_integer")
            offsets[document_id] = offset
    offsets = dict(sorted(offsets.items()))
    output.mkdir(parents=True, exist_ok=True)
    asset_manifest = {"asset_file_count": 0}
    if assets:
        asset_manifest = copy_materialized_assets(assets, root, output)
    np.save(output / "embeddings.npy", vectors, allow_pickle=False)
    _write_json(output / "embedding-unit-ids.json", search_ids)
    _write_jsonl(output / "units.jsonl", units)
    _write_jsonl(output / "parents.jsonl", parents)
    _write_jsonl(output / "assets.jsonl", assets)
    _write_jsonl(output / "asset-search.jsonl", asset_search)
    _write_jsonl(output / "table-rows.jsonl", table_rows)
    save_bm25(output / "bm25-index.json", bm25)
    index_manifest = {
        "schema_version": MANIFEST_SCHEMA,
        "evidence_source": evidence_source,
        "embedding_model": model_id,
        "embedding_dimension": int(vectors.shape[1]),
        "vector_dtype": "float32",
        "vector_similarity": "cosine_normalized_embeddings",
        "unit_count": len(units), "parent_count": len(parents),
        "asset_unit_count": len(assets), "searchable_asset_count": len(asset_search),
        "asset_file_count": asset_manifest["asset_file_count"],
        "search_record_count": len(records),
        "asset_search_text_policy": (
            "explicit_caption_and_asset_inventory"
            if any(record.get("search_text_origin") == "asset_inventory" for record in asset_search)
            else "explicit_caption_only"
        ),
        "table_row_count": len(table_rows),
        "table_row_policy": "derived_from_table_structure_rows_only",
        "sparse_algorithm": "bm25", "tokenizer": bm25["tokenizer"],
        "page_number_offsets": offsets,
        "index_complete": True,
    }
    _write_json(output / "manifest.json", index_manifest)
    return index_manifest


def load_manifest(index_dir: str | Path) -> dict[str, Any]:
    root = Path(index_dir)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8-sig"))
    if manifest.get("schema_version") != MANIFEST_SCHEMA or manifest.get("index_complete") is not True:
        raise ValueError("unsupported_or_incomplete_retrieval_index")
    if manifest.get("evidence_source", "knowledge_units") not in {"knowledge_units", "facts"}:
        raise ValueError("unsupported_index_evidence_source")
    offsets = manifest.get("page_number_offsets")
    if offsets is not None and (
        not isinstance(offsets, dict)
        or any(not isinstance(key, str) or not key or type(value) is not int
               for key, value in offsets.items())
    ):
        raise ValueError("invalid_index_page_number_offsets")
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
