"""检索语料：在导出层一次性完成"派生检索视图 + 预计算向量 + 构建 BM25"。

分工：
- 导出层（`scripts/offline/export_retrieval_units.py`、`scripts/offline/export_fact_retrieval_units.py`）
  调用本模块产出自包含语料目录。
- 索引层（`hybrid_retrieval.index.build_index`）只把语料装配成稠密矩阵与清单，
  不派生检索视图、不重新编码、不加载模型。
- 派生视图（表格行、图题代理）由检索单元确定性重算，但它们只落在语料目录里，
  不进入版本库快照；版本发布仍只消费 units／parents／assets 三件套。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from .assets import copy_materialized_assets
from .bm25 import build_bm25, load_bm25, save_bm25
from .embedding import attach_content_addressed_vectors, text_content_hash
from .table_rows import table_row_records
from .tokenizer import TOKENIZER_VERSION


ASSET_SEARCH_SCHEMA = "retrieval-asset-search.v1"
ASSET_INVENTORY_ORIGIN = "asset_inventory"
ASSET_INVENTORY_DERIVATION = "derived_asset_inventory_not_original_body"
CORPUS_SCHEMA = "search-corpus.v1"
UNITS_FILE = "retrieval-units.jsonl"
FACTS_FILE = "retrieval-facts.jsonl"
PARENTS_FILE = "retrieval-parents.jsonl"
ASSETS_FILE = "retrieval-assets.jsonl"
ASSET_SEARCH_FILE = "retrieval-asset-search.jsonl"
TABLE_ROWS_FILE = "retrieval-table-rows.jsonl"
BM25_FILE = "bm25-index.json"

SEARCH_RECORD_SCHEMAS = (
    "retrieval-unit.v1", "retrieval-fact.v1",
    ASSET_SEARCH_SCHEMA, "retrieval-table-row.v1",
)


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


def write_json(path: str | Path, value: Any) -> None:
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )


def write_jsonl(path: str | Path, records: Sequence[dict[str, Any]]) -> None:
    Path(path).write_text("".join(
        json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n" for record in records
    ), encoding="utf-8")


def _asset_block_ids(asset: Mapping[str, Any]) -> list[str]:
    ids: list[str] = []
    for ref in asset.get("asset_refs") or []:
        if isinstance(ref, dict) and isinstance(ref.get("block_id"), str) and ref["block_id"]:
            if ref["block_id"] not in ids:
                ids.append(ref["block_id"])
    return ids


def _asset_labels(asset: Mapping[str, Any]) -> list[str]:
    labels: list[str] = []
    for kind in asset.get("content_kinds") or []:
        if isinstance(kind, str) and kind and kind not in labels:
            labels.append(kind)
    for entry in asset.get("block_metadata") or []:
        if not isinstance(entry, dict):
            continue
        metadata = entry.get("metadata")
        raw = metadata.get("raw_label") if isinstance(metadata, dict) else None
        if isinstance(raw, str) and raw and raw not in labels:
            labels.append(raw)
    return labels


VISUAL_ASSET_KINDS = ("image", "chart", "table", "figure", "seal")
CAPTION_BLOCK_KINDS = frozenset({
    "caption", "figure_title", "table_title", "figure_caption", "table_caption",
    "image_title", "image_caption", "chart_title", "chart_caption",
})


def _entry_labels(entry: Mapping[str, Any]) -> set[str]:
    metadata = entry.get("metadata") if isinstance(entry.get("metadata"), dict) else {}
    values = (entry.get("kind"), entry.get("native_kind"), metadata.get("raw_label"))
    return {str(value).lower() for value in values if isinstance(value, str) and value}


def visual_asset_entries(asset: Mapping[str, Any]) -> list[dict[str, Any]]:
    """从资产块的 block_metadata／asset_refs 里挑出真正的视觉资产块。

    资产单元是按 child chunk 生成的，文本块也带页面截图，所以旧清单会把
    正文块一起算成资产。这里只保留 image/chart/table/figure/seal 块，
    并解析每个块自己的页码；一张图一个清单条目，不再按 chunk 合并计数。
    """
    refs: dict[str, dict[str, Any]] = {}
    for ref in asset.get("asset_refs") or []:
        if isinstance(ref, dict) and isinstance(ref.get("block_id"), str):
            refs.setdefault(ref["block_id"], ref)
    block_meta: dict[str, Mapping[str, Any]] = {}
    for entry in asset.get("block_metadata") or []:
        if isinstance(entry, dict) and isinstance(entry.get("block_id"), str):
            block_meta[entry["block_id"]] = entry
    page_by_block: dict[str, int] = {}
    for ref in asset.get("source_refs") or []:
        if (
            isinstance(ref, dict) and isinstance(ref.get("block_id"), str)
            and type(ref.get("page_number")) is int
        ):
            page_by_block.setdefault(ref["block_id"], ref["page_number"])
    fallback_pages = [p for p in asset.get("page_numbers") or [] if type(p) is int]
    entries: list[dict[str, Any]] = []
    for block_id, ref in refs.items():
        labels = _entry_labels(block_meta.get(block_id, {}))
        if isinstance(ref.get("kind"), str):
            labels.add(ref["kind"].lower())
        kind = next((label for label in VISUAL_ASSET_KINDS if label in labels), None)
        if kind is None:
            continue
        page = page_by_block.get(block_id)
        if page is None and len(set(fallback_pages)) == 1:
            page = fallback_pages[0]
        entries.append({"block_id": block_id, "kind": kind, "page_number": page})
    return entries


def _inventory_caption(asset: Mapping[str, Any], caption: str | None) -> str | None:
    if isinstance(caption, str) and caption.strip():
        return caption.strip()
    for item in asset.get("inline_captions") or []:
        if isinstance(item, dict) and isinstance(item.get("text"), str) and item["text"].strip():
            return item["text"].strip()
    # 章节标题路径/上下文前缀不是题注：不能拿 title_path 冒充"图题"写进清单。
    return None


def asset_inventory_text(
    asset: Mapping[str, Any], caption: str | None, *,
    page_number: int | None = None, asset_kind: str | None = None,
) -> str:
    """资产清单检索文本：只由页码、类型标签与显式题注拼出，不描述图片内容。

    计数类问题（"全文有多少张图/表/照片"）需要一份可检索的资产清单；
    清单本身是派生视图，不是原文，回答器不得把它当逐字引用。
    """
    if type(page_number) is int:
        page_text = f"page {page_number}"
    else:
        pages = [page for page in asset.get("page_numbers") or [] if type(page) is int]
        page_text = (
            "page " + ",".join(str(page) for page in sorted(set(pages)))
            if pages else "page unknown"
        )
    if isinstance(asset_kind, str) and asset_kind:
        type_text = asset_kind
    else:
        labels = [label for label in _asset_labels(asset) if label in VISUAL_ASSET_KINDS]
        type_text = " ".join(labels) if labels else "unknown"
    caption_text = caption.strip() if isinstance(caption, str) and caption.strip() else "none"
    return f"asset inventory: {page_text}; type {type_text}; caption: {caption_text}"


def asset_search_records(
    assets: Sequence[dict[str, Any]], *, include_inventory: bool = False,
) -> list[dict[str, Any]]:
    """图题与资产清单都是带来源的文本代理，不改写图片空 body_text。

    `include_inventory` 默认关闭：仓库既有约定是不给无题注图片编码任何文本。
    计数类问题需要"全文有多少图/表/照片"时由导出方显式开启清单记录；
    清单只含页码、类型标签与显式题注，不描述图片内容，并标记为派生视图。
    """
    result = []
    for asset in assets:
        if asset.get("schema_version") != "retrieval-asset.v1":
            raise ValueError("corpus_requires_retrieval-asset.v1")
        asset_id = asset.get("asset_unit_id")
        if not isinstance(asset_id, str) or not asset_id:
            raise ValueError("corpus_asset_unit_id_required")
        if not isinstance(asset.get("asset_refs"), list) or not asset["asset_refs"]:
            raise ValueError("corpus_asset_refs_required")
        context = asset.get("context_prefix", "")
        if not isinstance(context, str):
            raise ValueError("corpus_asset_context_prefix_requires_string")
        search_text = asset.get("search_text")
        if search_text is None:
            if asset.get("search_text_indexed") is True:
                raise ValueError("corpus_asset_search_text_missing")
        else:
            if not isinstance(search_text, str) or not search_text.strip():
                raise ValueError("corpus_asset_search_text_must_be_nonempty")
            sources = asset.get("search_text_sources")
            if asset.get("search_text_origin") != "explicit_caption" or not isinstance(sources, list) or not sources:
                raise ValueError("corpus_asset_search_text_requires_explicit_caption_provenance")
            if any(not isinstance(source, dict) or not source.get("caption_block_id") for source in sources):
                raise ValueError("corpus_asset_caption_source_invalid")
            embedding_text = context + ("\n\n" if context else "") + search_text.strip()
            result.append({
                "schema_version": ASSET_SEARCH_SCHEMA,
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
                # 与 units／表格行一样按 embedding_text 计算，供内容寻址向量绑定与索引装配复核。
                "content_hash": text_content_hash(embedding_text),
            })
        if not include_inventory:
            continue
        inventory_caption = _inventory_caption(
            asset, search_text if isinstance(search_text, str) else None,
        )
        visual_entries = visual_asset_entries(asset)
        for entry_index, entry in enumerate(visual_entries):
            block_id = entry["block_id"]
            page = entry["page_number"]
            kind = entry["kind"]
            inventory_text = asset_inventory_text(
                asset, inventory_caption, page_number=page, asset_kind=kind,
            )
            inventory_embedding = inventory_text
            unit_id = (
                asset_id + ":inventory" if len(visual_entries) == 1
                else f"{asset_id}:inventory:{block_id}"
            )
            result.append({
                "schema_version": ASSET_SEARCH_SCHEMA,
                "unit_id": unit_id,
                "asset_unit_id": asset_id,
                "source_unit_id": asset.get("unit_id"),
                "document_id": asset.get("document_id"),
                "parent_id": asset.get("parent_id"),
                "source_parent_id": asset.get("source_parent_id"),
                "embedding_text": inventory_embedding,
                "body_text": "",
                "search_text": inventory_text,
                "search_text_origin": ASSET_INVENTORY_ORIGIN,
                "search_text_sources": [
                    {"type": ASSET_INVENTORY_ORIGIN, "block_id": block_id}
                ],
                "derivation": ASSET_INVENTORY_DERIVATION,
                "inventory_block_id": block_id,
                "inventory_asset_kind": kind,
                "inventory_page_number": page,
                "title_path": asset.get("title_path", []),
                "clause_path": asset.get("clause_path", []),
                "source_refs": [
                    ref for ref in asset.get("source_refs", [])
                    if not isinstance(ref, dict) or ref.get("block_id") in (None, block_id)
                ] or asset.get("source_refs", []),
                "page_numbers": [page] if type(page) is int else asset.get("page_numbers", []),
                "security": asset.get("security"),
                "asset_refs": asset["asset_refs"],
                "content_kinds": [kind],
                "quality_status": asset.get("quality_status", "unknown"),
                "quality": asset.get("quality"),
                "page_contexts": asset.get("page_contexts", []),
                "content_hash": text_content_hash(inventory_embedding),
            })
    return result


def derive_search_views(
    units: Sequence[dict[str, Any]], assets: Sequence[dict[str, Any]] | None = None,
    *, include_inventory: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """由检索单元与资产记录派生图题代理与表格行记录；两者都是纯函数派生。"""
    return (
        asset_search_records(list(assets or []), include_inventory=include_inventory),
        table_row_records(units),
    )


def search_records(
    units: Sequence[dict[str, Any]],
    asset_search: Sequence[dict[str, Any]],
    table_rows: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """全部可检索记录；顺序即稠密矩阵与 BM25 的行顺序。"""
    return [*units, *asset_search, *table_rows]


def vectorize_records(
    records: Sequence[dict[str, Any]], embedder, output: str | Path,
    *, reuse_dirs: Sequence[str | Path] = (),
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """对全部检索记录做内容寻址向量化；同正文只编码一次。

    `reuse_dirs` 里的现成向量按内容寻址路径命中即复用，不再重新编码。
    """
    return attach_content_addressed_vectors(records, embedder, output, reuse_dirs=reuse_dirs)


def build_corpus_bm25(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    return build_bm25(records)


def split_search_records(
    records: Sequence[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """向量化后按 schema 拆回三类，保持原顺序。"""
    units: list[dict[str, Any]] = []
    asset_search: list[dict[str, Any]] = []
    table_rows: list[dict[str, Any]] = []
    for record in records:
        schema = record.get("schema_version")
        if schema in ("retrieval-unit.v1", "retrieval-fact.v1"):
            units.append(record)
        elif schema == ASSET_SEARCH_SCHEMA:
            asset_search.append(record)
        elif schema == "retrieval-table-row.v1":
            table_rows.append(record)
        else:
            raise ValueError(f"corpus_unsupported_search_record_schema:{schema}")
    return units, asset_search, table_rows


def write_search_corpus(
    output: str | Path, *,
    units: Sequence[dict[str, Any]],
    parents: Sequence[dict[str, Any]],
    assets: Sequence[dict[str, Any]],
    asset_search: Sequence[dict[str, Any]],
    table_rows: Sequence[dict[str, Any]],
    bm25: dict[str, Any] | None,
    units_file: str = UNITS_FILE,
) -> None:
    output = Path(output)
    write_jsonl(output / units_file, units)
    write_jsonl(output / PARENTS_FILE, parents)
    write_jsonl(output / ASSETS_FILE, assets)
    write_jsonl(output / ASSET_SEARCH_FILE, asset_search)
    write_jsonl(output / TABLE_ROWS_FILE, table_rows)
    if bm25 is not None:
        save_bm25(output / BM25_FILE, bm25)


def _read_optional(path: Path) -> list[dict[str, Any]]:
    return read_jsonl(path) if path.is_file() else []


def read_search_corpus(export_dir: str | Path) -> dict[str, Any]:
    """读取语料目录；不派生、不编码，供索引层装配。"""
    root = Path(export_dir).resolve()
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError("corpus_manifest_missing")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    if not isinstance(manifest, dict):
        raise ValueError("corpus_manifest_requires_object")
    units_path, facts_path = root / UNITS_FILE, root / FACTS_FILE
    if units_path.is_file() == facts_path.is_file():
        raise ValueError("corpus_requires_exactly_one_unit_file")
    units_file = UNITS_FILE if units_path.is_file() else FACTS_FILE
    units = read_jsonl(root / units_file)
    parents_path = root / PARENTS_FILE
    if not parents_path.is_file():
        raise ValueError("corpus_parents_missing")
    bm25_path = root / BM25_FILE
    bm25 = load_bm25(bm25_path) if bm25_path.is_file() else None
    if bm25 is not None and bm25.get("tokenizer") != TOKENIZER_VERSION:
        raise ValueError("corpus_bm25_tokenizer_mismatch")
    return {
        "root": root,
        "manifest": manifest,
        "units_file": units_file,
        "units": units,
        "parents": read_jsonl(parents_path),
        "assets": _read_optional(root / ASSETS_FILE),
        "asset_search": _read_optional(root / ASSET_SEARCH_FILE),
        "table_rows": _read_optional(root / TABLE_ROWS_FILE),
        "bm25": bm25,
    }


def verify_bm25_order(bm25: dict[str, Any], records: Sequence[dict[str, Any]]) -> None:
    """BM25 的行顺序必须与稠密矩阵一致，否则两路融合会错位。"""
    expected = [record.get("unit_id") for record in records]
    if bm25.get("unit_ids") != expected:
        raise ValueError("corpus_bm25_record_order_mismatch")


def prepare_search_corpus(
    units: Sequence[dict[str, Any]],
    parents: Sequence[dict[str, Any]],
    *,
    embedder,
    output: str | Path,
    assets: Sequence[dict[str, Any]] | None = None,
    asset_root: str | Path | None = None,
    units_file: str = UNITS_FILE,
    reuse_dirs: Sequence[str | Path] = (),
    include_asset_inventory: bool = False,
) -> dict[str, Any]:
    """把检索单元加工成可建索引的语料目录；导出脚本与测试共用同一入口。

    一次完成：派生图题代理与表格行记录、对全部检索记录做内容寻址向量化、
    构建 BM25，并写出自包含语料目录。索引层只装配这里的产物。
    """
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    assets = list(assets or [])
    if assets:
        if asset_root is None:
            raise ValueError("corpus_asset_root_required_for_materialized_files")
        copy_materialized_assets(assets, asset_root, output)
    asset_search, table_rows = derive_search_views(
        units, assets, include_inventory=include_asset_inventory,
    )
    records = search_records(units, asset_search, table_rows)
    vectorization: dict[str, Any] = {}
    vectorization_performed = embedder is not None and bool(records)
    if vectorization_performed:
        records, vectorization = vectorize_records(records, embedder, output, reuse_dirs=reuse_dirs)
        units, asset_search, table_rows = split_search_records(records)
    bm25 = build_corpus_bm25(records) if records else None
    write_search_corpus(
        output, units=units, parents=parents, assets=assets,
        asset_search=asset_search, table_rows=table_rows, bm25=bm25,
        units_file=units_file,
    )
    manifest = {
        "schema_version": CORPUS_SCHEMA,
        "unit_count": len(units), "parent_count": len(parents),
        "asset_unit_count": len(assets), "asset_search_count": len(asset_search),
        "asset_inventory_performed": bool(include_asset_inventory),
        "table_row_count": len(table_rows), "search_record_count": len(records),
        "bm25_performed": bm25 is not None,
        "embedding_field": "embedding_text",
        "vectorization_performed": vectorization_performed,
        **vectorization,
    }
    write_json(output / "manifest.json", manifest)
    return manifest
