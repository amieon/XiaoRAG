"""把离线各层产物装配成按块可查的只读视图。

设计前提：每一层都完全信任上一层，所以查看器必须能停在任意一层单独验。
因此本模块只做"有什么显示什么"：缺层不报错、缺字段不猜、拿不到就标 missing。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

TEXT_LIMIT = 4000
SCAN_LIMIT = 400

DOCUMENT_NAME = "document.json"
HEADINGS_NAMES = ("headings.jsonl",)
CHUNKS_NAMES = ("chunks.jsonl",)
TREE_NAMES = ("chapter-tree.json",)
UNIT_NAMES = ("retrieval-units.jsonl", "units.jsonl")
PARENT_NAMES = ("retrieval-parents.jsonl", "parents.jsonl")
ASSET_NAMES = ("retrieval-assets.jsonl", "assets.jsonl")
ASSET_SEARCH_NAMES = ("retrieval-asset-search.jsonl", "asset-search.jsonl")
TABLE_ROW_NAMES = ("retrieval-table-rows.jsonl", "table-rows.jsonl")
INDEX_IDS_NAME = "embedding-unit-ids.json"
INDEX_VECTOR_NAME = "embeddings.npy"
INDEX_BM25_NAME = "bm25-index.json"
FACTS_NAME = "facts.jsonl"
EVIDENCE_NAME = "evidence.jsonl"
RELATIONS_NAME = "relations.jsonl"

ASSET_BLOCK_TYPES = {
    "image", "figure", "chart", "header_image", "footer_image", "seal",
}


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8-sig") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            value = json.loads(line)
            if isinstance(value, dict):
                records.append(value)
    return records


def _clip(text: Any, limit: int = TEXT_LIMIT) -> dict[str, Any] | None:
    if not isinstance(text, str):
        return None
    return {
        "text": text[:limit],
        "length": len(text),
        "truncated": len(text) > limit,
    }


def _walk(root: Path, names: tuple[str, ...]) -> list[Path]:
    if not root.exists():
        return []
    if root.is_file():
        return [root] if root.name in names else []
    found: list[Path] = []
    for name in names:
        for path in root.rglob(name):
            found.append(path)
            if len(found) >= SCAN_LIMIT:
                return sorted(set(found))
    return sorted(set(found))


def _dirs_with(root: Path, names: tuple[str, ...]) -> list[Path]:
    return sorted({path.parent for path in _walk(root, names)})


@dataclass
class Discovery:
    documents: list[Path] = field(default_factory=list)
    headings: list[Path] = field(default_factory=list)
    chunks: list[Path] = field(default_factory=list)
    trees: list[Path] = field(default_factory=list)
    exports: list[Path] = field(default_factory=list)
    indexes: list[Path] = field(default_factory=list)
    extractions: list[Path] = field(default_factory=list)


def discover(
    root: str | Path | None = None,
    *,
    parsed: str | Path | None = None,
    headings: str | Path | None = None,
    chunks: str | Path | None = None,
    export: str | Path | None = None,
    index: str | Path | None = None,
    extraction: str | Path | None = None,
) -> Discovery:
    """探测各层产物位置；显式参数优先于 root 下的自动探测。"""
    base = Path(root) if root else None

    def resolve(explicit: str | Path | None, names: tuple[str, ...], roots: bool = False) -> list[Path]:
        if explicit:
            path = Path(explicit)
            if path.is_file():
                return [path]
            if roots:
                return [path] if path.is_dir() else []
            return _walk(path, names)
        if base is None:
            return []
        return _dirs_with(base, names) if roots else _walk(base, names)

    documents = resolve(parsed, (DOCUMENT_NAME,)) or (
        _walk(base, (DOCUMENT_NAME,)) if base else []
    )
    indexes = resolve(index, (INDEX_IDS_NAME, INDEX_VECTOR_NAME), roots=True)
    if not indexes and base is not None:
        indexes = [
            path.parent for path in _walk(base, (INDEX_IDS_NAME,))
        ]
    return Discovery(
        documents=documents,
        headings=resolve(headings, HEADINGS_NAMES),
        chunks=resolve(chunks, CHUNKS_NAMES),
        trees=resolve(chunks, TREE_NAMES) or (_walk(base, TREE_NAMES) if base else []),
        exports=[
            path for path in resolve(export, UNIT_NAMES, roots=True)
            if path not in set(indexes)
        ],
        indexes=indexes,
        extractions=resolve(extraction, (FACTS_NAME,), roots=True),
    )


def _load_all(paths: list[Path]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in paths:
        try:
            records.extend(read_jsonl(path))
        except (OSError, json.JSONDecodeError):
            continue
    return records


def _for_document(records: list[dict[str, Any]], document_id: str) -> list[dict[str, Any]]:
    return [
        item for item in records
        if item.get("document_id") in (None, document_id)
    ]


def _group(records: list[dict[str, Any]], key: str) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for item in records:
        value = item.get(key)
        if isinstance(value, str):
            grouped.setdefault(value, []).append(item)
    return grouped


def _tree_nodes(tree: Any) -> dict[str, list[dict[str, Any]]]:
    """按 heading_block_id（兼容旧 block_id）把章节树节点归到块上。"""
    nodes: dict[str, list[dict[str, Any]]] = {}
    if isinstance(tree, dict) and isinstance(tree.get("nodes"), list):
        for item in tree["nodes"]:
            if not isinstance(item, dict):
                continue
            block_id = item.get("heading_block_id") or item.get("block_id")
            if isinstance(block_id, str):
                nodes.setdefault(block_id, []).append(item)
        return nodes
    stack = [tree]
    while stack:
        item = stack.pop()
        if isinstance(item, dict):
            block_id = item.get("heading_block_id") or item.get("block_id")
            if isinstance(block_id, str) and "is_heading" not in item and any(
                key in item for key in ("level", "heading_level", "title", "title_path")
            ):
                nodes.setdefault(block_id, []).append(item)
            stack.extend(item.values())
        elif isinstance(item, list):
            stack.extend(item)
    return nodes


def _chapter_tree_view(payload: dict[str, Any], path: Path) -> dict[str, Any] | None:
    nodes = [
        item for item in payload.get("nodes") or []
        if isinstance(item, dict) and isinstance(item.get("section_id") or item.get("block_id"), str)
    ]
    if not nodes:
        return None
    return {
        "path": str(path),
        "schema_version": payload.get("schema_version"),
        "root_section_id": payload.get("root_section_id"),
        "section_order": payload.get("section_order"),
        "nodes": nodes,
        "stats": payload.get("stats") or {},
        "warnings": payload.get("warnings") or [],
        "config": payload.get("config") or {},
        "self_check": payload.get("self_check") or {},
    }


def _quality_status(record: dict[str, Any]) -> str | None:
    value = record.get("quality_status")
    if isinstance(value, str):
        return value
    quality = record.get("quality")
    if isinstance(quality, dict) and isinstance(quality.get("status"), str):
        return quality["status"]
    return None


def _block_ids_of(record: dict[str, Any]) -> list[str]:
    ids: list[str] = []
    for ref in record.get("source_refs") or []:
        if isinstance(ref, dict) and isinstance(ref.get("block_id"), str):
            ids.append(ref["block_id"])
    for value in record.get("source_block_ids") or []:
        if isinstance(value, str):
            ids.append(value)
    return list(dict.fromkeys(ids))


def _index_layer(index_dir: Path) -> dict[str, Any]:
    manifest_path = index_dir / "manifest.json"
    manifest: dict[str, Any] = {}
    if manifest_path.is_file():
        try:
            manifest = read_json(manifest_path)
        except (OSError, json.JSONDecodeError):
            manifest = {}
    row_of: dict[str, int] = {}
    ids_path = index_dir / INDEX_IDS_NAME
    if ids_path.is_file():
        try:
            ids = read_json(ids_path)
            if isinstance(ids, list):
                row_of = {value: position for position, value in enumerate(ids) if isinstance(value, str)}
        except (OSError, json.JSONDecodeError):
            row_of = {}
    vector_ref: dict[str, Any] = {}
    for name in UNIT_NAMES + ASSET_NAMES + ASSET_SEARCH_NAMES + TABLE_ROW_NAMES:
        path = index_dir / name
        if not path.is_file():
            continue
        try:
            for record in read_jsonl(path):
                for key in ("unit_id", "asset_unit_id"):
                    value = record.get(key)
                    if isinstance(value, str) and record.get("vector_ref") is not None:
                        vector_ref.setdefault(value, record["vector_ref"])
        except (OSError, json.JSONDecodeError):
            continue
    return {
        "dir": str(index_dir),
        "manifest": manifest,
        "row_of": row_of,
        "vector_ref": vector_ref,
        "vector_file": INDEX_VECTOR_NAME if (index_dir / INDEX_VECTOR_NAME).is_file() else None,
        "bm25_file": INDEX_BM25_NAME if (index_dir / INDEX_BM25_NAME).is_file() else None,
    }


def resolve_page_image(document_path: Path, image_ref: str, roots: list[Path]) -> Path | None:
    """image_ref 相对解析输出根目录；逐级向上找实际文件。"""
    if not isinstance(image_ref, str) or not image_ref:
        return None
    candidates: list[Path] = []
    for parent in [document_path.parent, *document_path.parents]:
        candidates.append(parent / image_ref)
    for root in roots:
        candidates.append(root / image_ref)
    for candidate in candidates:
        try:
            if candidate.is_file():
                return candidate
        except OSError:
            continue
    return None


def list_documents(discovery: Discovery) -> list[dict[str, Any]]:
    documents = []
    for path in discovery.documents:
        try:
            ir = read_json(path)
        except (OSError, json.JSONDecodeError):
            continue
        documents.append({
            "document_id": ir.get("document_id"),
            "path": str(path),
            "source_name": Path(ir.get("source_path") or "").name or None,
            "page_count": len(ir.get("pages") or []),
            "block_count": sum(len(page.get("blocks") or []) for page in ir.get("pages") or []),
        })
    return documents


def build_view(discovery: Discovery, document_path: str | Path) -> dict[str, Any]:
    document_path = Path(document_path)
    ir = read_json(document_path)
    document_id = ir.get("document_id")
    parsed_root = document_path.parent
    for parent in document_path.parents:
        if (parent / "manifest.json").is_file() or (parent / "pages").is_dir():
            parsed_root = parent
            break

    headings = _group(_for_document(_load_all(discovery.headings), document_id), "block_id")
    chunk_records = _for_document(_load_all(discovery.chunks), document_id)
    chunks_by_block = _group(chunk_records, "block_id")
    chunk_by_id = {item["chunk_id"]: item for item in chunk_records if isinstance(item.get("chunk_id"), str)}
    for item in chunk_records:
        for block_id in item.get("source_block_ids") or []:
            if isinstance(block_id, str):
                chunks_by_block.setdefault(block_id, []).append(item)

    tree_by_block: dict[str, list[dict[str, Any]]] = {}
    document_tree: dict[str, Any] | None = None
    tree_path: Path | None = None
    for path in discovery.trees:
        try:
            payload = read_json(path)
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(payload, dict):
            continue
        tree_document_id = payload.get("document_id")
        if isinstance(tree_document_id, str) and tree_document_id != document_id:
            continue
        tree_by_block.update(_tree_nodes(payload))
        if document_tree is None:
            document_tree = payload
            tree_path = path

    unit_records: list[dict[str, Any]] = []
    parent_records: list[dict[str, Any]] = []
    asset_records: list[dict[str, Any]] = []
    asset_search_records: list[dict[str, Any]] = []
    table_row_records: list[dict[str, Any]] = []
    for export_dir in discovery.exports:
        for names, sink in (
            (UNIT_NAMES, unit_records), (PARENT_NAMES, parent_records),
            (ASSET_NAMES, asset_records), (ASSET_SEARCH_NAMES, asset_search_records),
            (TABLE_ROW_NAMES, table_row_records),
        ):
            for name in names:
                path = export_dir / name
                if path.is_file():
                    sink.extend(_for_document(read_jsonl(path), document_id))
                    break

    units_by_chunk = _group(unit_records, "source_chunk_id")
    units_by_id = {item["unit_id"]: item for item in unit_records if isinstance(item.get("unit_id"), str)}
    parents_by_id = {
        item["parent_id"]: item for item in parent_records if isinstance(item.get("parent_id"), str)
    }
    assets_by_chunk = _group(asset_records, "source_chunk_id")
    asset_search_by_unit = _group(asset_search_records, "unit_id")
    table_rows_by_unit = _group(table_row_records, "source_unit_id")

    index_layer = _index_layer(discovery.indexes[0]) if discovery.indexes else None

    fact_records = _for_document(_load_all([p / FACTS_NAME for p in discovery.extractions if (p / FACTS_NAME).is_file()]), document_id)
    evidence_records = _for_document(_load_all([p / EVIDENCE_NAME for p in discovery.extractions if (p / EVIDENCE_NAME).is_file()]), document_id)
    relation_records = _for_document(_load_all([p / RELATIONS_NAME for p in discovery.extractions if (p / RELATIONS_NAME).is_file()]), document_id)
    evidence_by_id = {item["evidence_id"]: item for item in evidence_records if isinstance(item.get("evidence_id"), str)}
    facts_by_unit: dict[str, list[dict[str, Any]]] = {}
    for fact in fact_records:
        for unit_id in fact.get("source_unit_ids") or []:
            if isinstance(unit_id, str):
                facts_by_unit.setdefault(unit_id, []).append(fact)
    relations_by_unit: dict[str, list[dict[str, Any]]] = {}
    for relation in relation_records:
        for unit_id in relation.get("source_unit_ids") or []:
            if isinstance(unit_id, str):
                relations_by_unit.setdefault(unit_id, []).append(relation)

    ir_relations = ir.get("relations") or []
    relation_types = sorted({
        item.get("relation_type") for item in ir_relations if isinstance(item.get("relation_type"), str)
    } | {
        item.get("relation_type") for item in relation_records if isinstance(item.get("relation_type"), str)
    })

    def unit_view(unit: dict[str, Any]) -> dict[str, Any]:
        unit_id = unit.get("unit_id")
        entry = {
            "unit_id": unit_id,
            "schema_version": unit.get("schema_version"),
            "source_chunk_id": unit.get("source_chunk_id"),
            "parent_id": unit.get("parent_id"),
            "kind": unit.get("kind"),
            "title_path": unit.get("title_path"),
            "clause_path": unit.get("clause_path"),
            "page_numbers": unit.get("page_numbers"),
            "source_block_ids": _block_ids_of(unit),
            "embedding_text": _clip(unit.get("embedding_text")),
            "body_text": _clip(unit.get("body_text")),
            "context_prefix": _clip(unit.get("context_prefix"), 400),
            "content_hash": unit.get("content_hash"),
            "security": unit.get("security"),
            "quality_status": _quality_status(unit),
            "table_row_scope": unit.get("table_row_scope"),
            "provenance": unit.get("provenance"),
            "table_rows": [
                {
                    "unit_id": row.get("unit_id"),
                    "source_row_numbers": row.get("source_row_numbers"),
                    "derivation": row.get("derivation"),
                    "embedding_text": _clip(row.get("embedding_text") or row.get("text"), 800),
                    "body_text": _clip(row.get("body_text"), 200),
                }
                for row in table_rows_by_unit.get(unit_id, [])
            ],
            "asset_search": [
                {
                    "unit_id": item.get("unit_id"),
                    "search_text": _clip(item.get("search_text") or item.get("embedding_text"), 800),
                    "schema_version": item.get("schema_version"),
                }
                for item in asset_search_by_unit.get(unit_id, [])
            ],
        }
        if index_layer is not None:
            manifest = index_layer["manifest"]
            entry["index"] = {
                "row": index_layer["row_of"].get(unit_id),
                "vector_ref": index_layer["vector_ref"].get(unit_id),
                "vector_file": index_layer["vector_file"],
                "vector_dir": index_layer["dir"],
                "embedding_model": manifest.get("embedding_model"),
                "embedding_dimension": manifest.get("embedding_dimension"),
                "vector_dtype": manifest.get("vector_dtype"),
                "bm25_file": index_layer["bm25_file"],
                "bm25_tokenizer": manifest.get("tokenizer"),
            }
        return entry

    def asset_view(asset: dict[str, Any]) -> dict[str, Any]:
        return {
            "asset_unit_id": asset.get("asset_unit_id"),
            "unit_id": asset.get("unit_id"),
            "source_chunk_id": asset.get("source_chunk_id"),
            "asset_refs": asset.get("asset_refs"),
            "search_text": _clip(asset.get("search_text"), 800),
            "search_text_origin": asset.get("search_text_origin"),
            "search_text_sources": asset.get("search_text_sources"),
            "text_indexed": asset.get("text_indexed"),
            "search_text_indexed": asset.get("search_text_indexed"),
        }

    pages = []
    for page in ir.get("pages") or []:
        blocks = []
        for block in page.get("blocks") or []:
            block_id = block.get("block_id")
            block_chunks = chunks_by_block.get(block_id, [])
            chunk_ids = [item.get("chunk_id") for item in block_chunks if isinstance(item.get("chunk_id"), str)]
            block_units: list[dict[str, Any]] = []
            for chunk_id in chunk_ids:
                block_units.extend(units_by_chunk.get(chunk_id, []))
            unit_ids = [item.get("unit_id") for item in block_units if isinstance(item.get("unit_id"), str)]
            match_keys = list(dict.fromkeys([*chunk_ids, *unit_ids]))
            block_assets = [asset_view(item) for chunk_id in chunk_ids for item in assets_by_chunk.get(chunk_id, [])]

            facts: list[dict[str, Any]] = []
            seen_facts: set[str] = set()
            for key in match_keys:
                for fact in facts_by_unit.get(key, []):
                    fact_id = fact.get("fact_id")
                    if fact_id in seen_facts:
                        continue
                    seen_facts.add(fact_id)
                    facts.append({
                        "fact_id": fact_id,
                        "fact_type": fact.get("fact_type"),
                        "subject": fact.get("subject"),
                        "predicate": fact.get("predicate"),
                        "object": fact.get("object"),
                        "value_raw": fact.get("value_raw"),
                        "value_normalized": fact.get("value_normalized"),
                        "qualifiers": fact.get("qualifiers"),
                        "source_unit_ids": fact.get("source_unit_ids"),
                        "status": fact.get("status"),
                        "extractor_id": fact.get("extractor_id"),
                        "profile_id": fact.get("profile_id"),
                        "evidence": [
                            {
                                "evidence_id": evidence_by_id[eid].get("evidence_id"),
                                "unit_id": evidence_by_id[eid].get("unit_id"),
                                "quote": _clip(evidence_by_id[eid].get("quote"), 1200),
                                "body_start": evidence_by_id[eid].get("body_start"),
                                "body_end": evidence_by_id[eid].get("body_end"),
                                "verification": evidence_by_id[eid].get("verification"),
                                "mapping": evidence_by_id[eid].get("mapping"),
                            }
                            for eid in fact.get("evidence_ids") or []
                            if eid in evidence_by_id
                        ],
                    })

            relations: list[dict[str, Any]] = []
            seen_relations: set[str] = set()
            for key in match_keys:
                for relation in relations_by_unit.get(key, []):
                    relation_id = relation.get("relation_id")
                    if relation_id in seen_relations:
                        continue
                    seen_relations.add(relation_id)
                    relations.append(relation)

            block_type = block.get("block_type") or block.get("kind")
            is_asset = block_type in ASSET_BLOCK_TYPES
            captions = [
                source for asset in block_assets
                for source in (asset.get("search_text_sources") or [])
                if isinstance(source, dict)
            ]
            cross_modal = {
                "is_asset_block": is_asset,
                "captions": captions,
                "asset_refs": [
                    ref for chunk in block_chunks for ref in (chunk.get("asset_refs") or [])
                    if isinstance(ref, dict)
                ],
                "body_reference": {
                    "status": "missing",
                    "note": (
                        "代码中目前没有正文↔图片/表格的引用关系；"
                        "doc_chunking/relations.py 只产出 cross_page_table 与 paragraph_continuation。"
                    ),
                    "relation_types_present": relation_types,
                },
            }

            blocks.append({
                "block_id": block_id,
                "page_id": block.get("page_id"),
                "block_type": block_type,
                "bbox": block.get("bbox"),
                "polygon": block.get("polygon"),
                "text": _clip(block.get("text")),
                "reading_order": block.get("reading_order"),
                "confidence": block.get("confidence"),
                "parent_id": block.get("parent_id"),
                "source": block.get("source"),
                "metadata": block.get("metadata") or {},
                "heading": [
                    {
                        "label": item.get("label"),
                        "confidence": item.get("confidence"),
                        "level": item.get("level"),
                        "parent_id": item.get("parent_id"),
                        "heading_id": item.get("heading_id"),
                        "hierarchy_source": item.get("hierarchy_source"),
                        "source": item.get("source"),
                    }
                    for item in headings.get(block_id, [])
                ],
                "tree": tree_by_block.get(block_id, []),
                "chunks": [
                    {
                        "chunk_id": item.get("chunk_id"),
                        "level": item.get("level"),
                        "parent_id": item.get("parent_id"),
                        "child_ids": item.get("child_ids"),
                        "kind": item.get("kind"),
                        "strategy": item.get("strategy"),
                        "title_path": item.get("title_path"),
                        "clause_path": item.get("clause_path"),
                        "page_start": item.get("page_start"),
                        "page_end": item.get("page_end"),
                        "length": item.get("length"),
                        "quality_status": item.get("quality_status"),
                        "text": _clip(item.get("text")),
                        "body_text": _clip(item.get("body_text")),
                        "context_prefix": _clip(item.get("context_prefix"), 400),
                        "source_block_ids": item.get("source_block_ids"),
                        "split_reasons": (item.get("metadata") or {}).get("split_reasons"),
                        "asset_refs": item.get("asset_refs"),
                    }
                    for item in block_chunks
                ],
                "units": [unit_view(item) for item in block_units],
                "parents": [
                    {
                        "parent_id": parents_by_id[pid].get("parent_id"),
                        "source_parent_id": parents_by_id[pid].get("source_parent_id"),
                        "title_path": parents_by_id[pid].get("title_path"),
                        "child_ids": parents_by_id[pid].get("child_ids"),
                        "text": _clip(parents_by_id[pid].get("text")),
                    }
                    for pid in dict.fromkeys(
                        item.get("parent_id") for item in block_units if isinstance(item.get("parent_id"), str)
                    )
                    if pid in parents_by_id
                ],
                "assets": block_assets,
                "facts": facts,
                "relations": relations,
                "ir_relations": [
                    item for item in ir_relations
                    if item.get("source_id") == block_id or item.get("target_id") == block_id
                ],
                "cross_modal": cross_modal,
            })
        image_ref = page.get("image_ref")
        pages.append({
            "page_id": page.get("page_id"),
            "page_no": page.get("page_no"),
            "width": page.get("width"),
            "height": page.get("height"),
            "image_ref": image_ref,
            "image_available": resolve_page_image(document_path, image_ref, [parsed_root]) is not None,
            "metadata": page.get("metadata") or {},
            "blocks": blocks,
        })

    def layer(available: bool, paths: list[Path], **extra: Any) -> dict[str, Any]:
        return {"available": available, "paths": [str(path) for path in paths], **extra}

    return {
        "document_id": document_id,
        "document_path": str(document_path),
        "parsed_root": str(parsed_root),
        "source_path": ir.get("source_path"),
        "content_hash": ir.get("content_hash"),
        "schema_version": ir.get("schema_version"),
        "layers": {
            "parse": layer(True, [document_path], block_count=sum(len(page["blocks"]) for page in pages)),
            "headings": layer(bool(discovery.headings), discovery.headings, records=sum(len(v) for v in headings.values())),
            "chunks": layer(bool(discovery.chunks), discovery.chunks, records=len(chunk_records)),
            "tree": layer(bool(discovery.trees), discovery.trees, nodes=len(tree_by_block)),
            "export": layer(bool(discovery.exports), discovery.exports, units=len(unit_records), parents=len(parent_records), assets=len(asset_records), table_rows=len(table_row_records)),
            "index": layer(bool(discovery.indexes), discovery.indexes, rows=len(index_layer["row_of"]) if index_layer else 0),
            "extraction": layer(bool(discovery.extractions), discovery.extractions, facts=len(fact_records), evidence=len(evidence_records), relations=len(relation_records)),
        },
        "relation_types": relation_types,
        "chapter_tree": (
            _chapter_tree_view(document_tree, tree_path)
            if document_tree is not None and tree_path is not None else None
        ),
        "pages": pages,
    }
