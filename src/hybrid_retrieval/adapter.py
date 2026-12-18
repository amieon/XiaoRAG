"""structural-chunk.v1 → M2 统一检索单元；不改写文本，不推断权限。"""
from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
import hashlib
import re
from typing import Any, Iterable

from .table_rows import TABLE_SEARCH_NORMALIZATION, normalized_table_search_text


UNIT_SCHEMA = "retrieval-unit.v1"
PARENT_SCHEMA = "retrieval-parent.v1"
ASSET_SCHEMA = "retrieval-asset.v1"
PRODUCERS = {"native_fixed", "chapter_tree"}


def _text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def validate_security(value: Any) -> dict[str, Any]:
    """权限必须显式提供；空主体列表不自动等价于公开。"""
    if not isinstance(value, dict):
        raise ValueError("security_policy_requires_object")
    classification = value.get("classification")
    principals = value.get("allowed_principals")
    if not isinstance(classification, str) or not classification.strip():
        raise ValueError("security_classification_required")
    if not isinstance(principals, list) or any(
        not isinstance(item, str) or not item.strip() for item in principals
    ):
        raise ValueError("security_allowed_principals_requires_string_list")
    result = deepcopy(value)
    result["classification"] = classification.strip()
    result["allowed_principals"] = list(dict.fromkeys(item.strip() for item in principals))
    return result


def _required_string(record: dict[str, Any], key: str) -> str:
    value = record.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"chunk_{key}_required")
    return value


def _string_list(record: dict[str, Any], key: str) -> list[str]:
    value = record.get(key, [])
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise ValueError(f"chunk_{key}_requires_string_list")
    return deepcopy(value)


def _source_fields(record: dict[str, Any]) -> dict[str, Any]:
    refs = record.get("source_refs")
    native_refs = record.get("native_refs", [])
    if not isinstance(refs, list) or not isinstance(native_refs, list):
        raise ValueError("chunk_source_refs_require_lists")
    if not refs and not native_refs:
        raise ValueError("chunk_requires_locatable_source")
    pages = record.get("page_numbers", [])
    if not isinstance(pages, list) or any(type(page) is not int or page < 1 for page in pages):
        raise ValueError("chunk_page_numbers_require_positive_integers")
    return {
        "source_refs": deepcopy(refs), "native_refs": deepcopy(native_refs),
        "page_numbers": pages,
    }


def _table_row_scope(record: dict[str, Any]) -> dict[str, Any] | None:
    """行分组 chunk 只覆盖部分行；把范围带出来，避免按整表派生重复行记录。"""
    metadata = record.get("metadata") or {}
    if not isinstance(metadata, dict):
        return None
    context = metadata.get("context")
    if not isinstance(context, dict):
        return None
    rows = context.get("row_numbers")
    if not isinstance(rows, list) or any(type(item) is not int or item < 1 for item in rows):
        return None
    headers = context.get("header_rows")
    header_rows = (
        sorted({item for item in headers if type(item) is int and item > 0})
        if isinstance(headers, list) else []
    )
    return {
        "row_numbers": sorted(set(rows)),
        "header_rows": header_rows,
    }


def _content_fields(record: dict[str, Any]) -> dict[str, Any]:
    metadata = record.get("metadata") or {}
    if not isinstance(metadata, dict):
        raise ValueError("chunk_metadata_requires_object")
    kinds = record.get("content_kinds", metadata.get("block_kinds", []))
    assets = record.get("asset_refs", [])
    if not isinstance(kinds, list) or any(not isinstance(item, str) for item in kinds):
        raise ValueError("chunk_content_kinds_require_string_list")
    if not isinstance(assets, list) or any(not isinstance(item, dict) for item in assets):
        raise ValueError("chunk_asset_refs_require_object_list")
    quality_status = record.get("quality_status", "unknown")
    if quality_status not in {"pass", "review", "fail", "unknown"}:
        raise ValueError("chunk_quality_status_invalid")
    return {
        "content_kinds": list(dict.fromkeys(kinds)),
        "asset_refs": deepcopy(assets),
        "quality_status": quality_status,
        "quality": deepcopy(metadata.get("quality", {"status": quality_status})),
        "block_metadata": deepcopy(metadata.get("block_metadata", [])),
        "page_contexts": deepcopy(metadata.get("page_contexts", [])),
    }


def _provenance(record: dict[str, Any], producer: str) -> dict[str, Any]:
    return {
        "producer": producer,
        "strategy": record.get("strategy"),
        "format_channel": record.get("format_channel"),
        "source_schema_version": record.get("schema_version"),
    }


def _block_entries(child: dict[str, Any]) -> list[dict[str, Any]]:
    metadata = child.get("metadata") or {}
    entries = metadata.get("block_metadata", [])
    return [entry for entry in entries if isinstance(entry, dict)] if isinstance(entries, list) else []


def _entry_text(child: dict[str, Any], block_id: str) -> str:
    """只取被显式指针命名的题注块，不把同 child 的邻接正文当图题。"""
    metadata = child.get("metadata") or {}
    parts = metadata.get("body_parts", [])
    matches = [
        part.get("text") for part in parts if isinstance(part, dict)
        and part.get("logical_block_id") == block_id and isinstance(part.get("text"), str)
    ] if isinstance(parts, list) else []
    if len(matches) == 1:
        return matches[0].strip()
    if child.get("source_block_ids") == [block_id] and isinstance(child.get("body_text"), str):
        return child["body_text"].strip()
    return ""


CAPTION_KINDS = frozenset({
    "caption", "figure_title", "table_title", "figure_caption", "table_caption",
    "image_title", "image_caption", "chart_title", "chart_caption",
})
# 纯视觉 child 的损坏 OCR：重复符号、单个字符、无字母数字等。
# 只对 content_kinds 全为视觉块且带资产引用的 child 生效，避免误伤正文 OCR。
_VISUAL_NOISE_KINDS = frozenset({"image", "figure", "chart", "seal"})
_WORD_RE = re.compile(r"[^\W\d_]{2,}", re.UNICODE)


def _visual_noise_reason(child: dict[str, Any]) -> str | None:
    """返回纯视觉噪声 child 的原因；合法图内 OCR 返回 None。"""
    if not child.get("asset_refs"):
        return None
    metadata = child.get("metadata") if isinstance(child.get("metadata"), dict) else {}
    kinds = child.get("content_kinds") or metadata.get("block_kinds") or []
    kind_set = {str(kind).lower() for kind in kinds if isinstance(kind, str) and kind}
    if not kind_set or not kind_set <= _VISUAL_NOISE_KINDS:
        return None
    body = child.get("body_text")
    text = body if isinstance(body, str) else ""
    if not text.strip():
        # 无图内文字的纯照片（如机构外观照）是合法资产，不能当噪声删掉。
        return None
    compact = "".join(text.split())
    if len(compact) <= 2:
        return "visual_noise_trivial_text"
    alnum = sum(ch.isalnum() for ch in compact)
    if alnum == 0:
        return "visual_noise_no_alphanumeric"
    if len(compact) <= 120 and alnum / len(compact) < 0.2:
        return "visual_noise_low_alphanumeric"
    tokens = text.split()
    if len(compact) <= 300 and len(tokens) >= 3 and (
        sum(1 for token in tokens if len(token) == 1) / len(tokens) >= 0.6
    ):
        return "visual_noise_single_char_tokens"
    if _WORD_RE.search(text) is None:
        return "visual_noise_no_word"
    return None


def _inline_captions(child: dict[str, Any]) -> list[dict[str, str]]:
    """同一 child 内的显式题注块（figure_title/table_title 等）及文本。

    题注常与图/表被切进同一个 child；显式 caption_of 关系缺失时，
    资产单元仍应能拿到这段题注作为清单 caption。
    """
    metadata = child.get("metadata") if isinstance(child.get("metadata"), dict) else {}
    texts = {
        part.get("logical_block_id"): part.get("text")
        for part in metadata.get("body_parts") or []
        if isinstance(part, dict) and isinstance(part.get("logical_block_id"), str)
    }
    captions: list[dict[str, str]] = []
    for entry in metadata.get("block_metadata") or []:
        if not isinstance(entry, dict):
            continue
        block_meta = entry.get("metadata") if isinstance(entry.get("metadata"), dict) else {}
        labels = {
            str(value).lower()
            for value in (entry.get("kind"), entry.get("native_kind"), block_meta.get("raw_label"))
            if isinstance(value, str) and value
        }
        if not labels & CAPTION_KINDS:
            continue
        block_id = entry.get("block_id")
        text = texts.get(block_id)
        if isinstance(block_id, str) and isinstance(text, str) and text.strip():
            captions.append({"block_id": block_id, "text": text.strip()[:300]})
    return captions


def _explicit_caption_bindings(children: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """返回 asset child → 显式图题；任何歧义或缺失都不按位置补猜。"""
    by_block: dict[str, list[dict[str, Any]]] = defaultdict(list)
    captions: dict[str, list[tuple[dict[str, Any], str]]] = defaultdict(list)
    asset_child_ids = {
        child["chunk_id"] for child in children if _content_fields(child)["asset_refs"]
    }
    for child in children:
        for block_id in child.get("source_block_ids", []):
            if isinstance(block_id, str):
                by_block[block_id].append(child)
        for entry in _block_entries(child):
            block_id = entry.get("block_id")
            if entry.get("kind") != "caption" or not isinstance(block_id, str):
                continue
            text = _entry_text(child, block_id)
            if text:
                captions[block_id].append((child, text))

    bindings: dict[str, list[dict[str, Any]]] = defaultdict(list)
    binding_keys: set[tuple[str, str, str, str]] = set()

    def bind(asset_child: dict[str, Any], caption_block: str, target_block: str, pointer: str) -> None:
        matches = list(captions.get(caption_block, []))
        if len(matches) != 1:
            return
        caption_child, text = matches[0]
        key = (asset_child["chunk_id"], caption_block, target_block, pointer)
        if key in binding_keys:
            return
        binding_keys.add(key)
        bindings[asset_child["chunk_id"]].append({
            "type": pointer, "caption_block_id": caption_block,
            "caption_chunk_id": caption_child["chunk_id"], "target_block_id": target_block,
            "text": text,
        })

    for caption_block, caption_matches in captions.items():
        if len(caption_matches) != 1:
            continue
        caption_child, _ = caption_matches[0]
        for entry in _block_entries(caption_child):
            if entry.get("block_id") != caption_block:
                continue
            metadata = entry.get("metadata") or {}
            for field in ("caption_of", "target_id"):
                target = metadata.get(field)
                if not isinstance(target, str) or not target:
                    continue
                targets = [
                    child for child in by_block.get(target, [])
                    if child["chunk_id"] in asset_child_ids
                ]
                if target in asset_child_ids:
                    targets = [child for child in children if child["chunk_id"] == target]
                if len(targets) == 1:
                    bind(targets[0], caption_block, target, f"caption_metadata.{field}")

    for asset_child in children:
        if asset_child["chunk_id"] not in asset_child_ids:
            continue
        for entry in _block_entries(asset_child):
            target_block = entry.get("block_id")
            metadata = entry.get("metadata") or {}
            values = metadata.get("caption_ids", [])
            for caption_block in values if isinstance(values, list) else []:
                if isinstance(caption_block, str) and isinstance(target_block, str):
                    bind(asset_child, caption_block, target_block, "target_metadata.caption_ids")
    return bindings


def adapt_structural_chunks(
    chunks: Iterable[dict[str, Any]], *, security: dict[str, Any], producer: str,
) -> dict[str, Any]:
    """转换一份文档的 chunks；parent/child 原 ID 只作为来源 ID 保存。"""
    if producer not in PRODUCERS:
        raise ValueError("unknown_chunk_producer")
    policy = validate_security(security)
    records = list(chunks)
    if not records:
        raise ValueError("chunks_jsonl_is_empty")
    if any(not isinstance(item, dict) for item in records):
        raise ValueError("chunk_record_requires_object")
    for item in records:
        if item.get("schema_version") != "structural-chunk.v1":
            raise ValueError("adapter_requires_structural-chunk.v1")
    document_ids = {_required_string(item, "document_id") for item in records}
    if len(document_ids) != 1:
        raise ValueError("one_adapter_run_requires_one_document")
    document_id = document_ids.pop()
    for item in records:
        if item.get("format_channel") == "document" and item.get("strategy") != producer:
            raise ValueError("chunk_strategy_and_producer_mismatch")
    chunk_ids = [_required_string(item, "chunk_id") for item in records]
    if len(set(chunk_ids)) != len(chunk_ids):
        raise ValueError("duplicate_chunk_id")
    parents = {item["chunk_id"]: item for item in records if item.get("level") == "parent"}
    children = [item for item in records if item.get("level") == "child"]
    if not parents or not children or len(parents) + len(children) != len(records):
        raise ValueError("adapter_requires_parent_and_child_levels")
    for child in children:
        if _required_string(child, "parent_id") not in parents:
            raise ValueError("dangling_parent_id")
    actual_membership = {
        parent_id: [child["chunk_id"] for child in children if child["parent_id"] == parent_id]
        for parent_id in parents
    }
    for parent_id, parent in parents.items():
        declared = _string_list(parent, "child_ids")
        if declared != actual_membership[parent_id]:
            raise ValueError("parent_child_membership_mismatch")

    def namespaced(chunk_id: str) -> str:
        return f"{producer}:{document_id}:{chunk_id}"

    # 空 OCR／原生块可以为了来源覆盖而生成空 child，但空文本不是检索单元。
    # 先按原始 parent/child 完整校验成员关系，再构造可索引视图；不改写源 chunks。
    indexable_children = []
    excluded_empty_child_ids = []
    excluded_visual_noise_child_ids = []
    visual_noise_reasons: dict[str, str] = {}
    for child in children:
        text = child.get("text")
        if not isinstance(text, str):
            _required_string(child, "text")
        if not text.strip():
            excluded_empty_child_ids.append(child["chunk_id"])
            continue
        noise_reason = _visual_noise_reason(child)
        if noise_reason is not None:
            excluded_visual_noise_child_ids.append(child["chunk_id"])
            visual_noise_reasons[child["chunk_id"]] = noise_reason
            continue
        indexable_children.append(child)
    indexable_parent_ids = {child["parent_id"] for child in indexable_children}
    excluded_empty_parent_ids = [
        parent_id for parent_id in parents if parent_id not in indexable_parent_ids
    ]

    parent_units = []
    for parent_id, parent in parents.items():
        if parent_id not in indexable_parent_ids:
            continue
        text = _required_string(parent, "text")
        body = parent.get("body_text")
        if not isinstance(body, str):
            raise ValueError("parent_body_text_requires_string")
        parent_units.append({
            "schema_version": PARENT_SCHEMA,
            "parent_id": namespaced(parent["chunk_id"]),
            "source_parent_id": parent["chunk_id"],
            "document_id": document_id,
            "text": text,
            "body_text": body,
            "context_prefix": parent.get("context_prefix", ""),
            "title_path": _string_list(parent, "title_path"),
            "clause_path": _string_list(parent, "clause_path"),
            "kind": parent.get("kind"),
            # 邻接扩展需要显式子块顺序；不靠 unit_id 字典序猜阅读顺序。
            "child_ids": [namespaced(item) for item in _string_list(parent, "child_ids")],
            **_content_fields(parent),
            "length": deepcopy(parent.get("length")),
            **_source_fields(parent),
            "security": deepcopy(policy),
            "provenance": _provenance(parent, producer),
            "content_hash": _text_hash(text),
        })

    retrieval_units = []
    normalized_search_unit_count = 0
    for child in indexable_children:
        embedding_text = _required_string(child, "text")
        body = child.get("body_text")
        if not isinstance(body, str):
            raise ValueError("child_body_text_requires_string")
        metadata = child.get("metadata") or {}
        # 检索视图归一化：表格标记改写成"表头：值"，body_text 保持逐字原文不变。
        normalized_search_text = normalized_table_search_text(embedding_text)
        if normalized_search_text is not None:
            embedding_text = normalized_search_text
            normalized_search_unit_count += 1
        unit = {
            "schema_version": UNIT_SCHEMA,
            "unit_id": namespaced(child["chunk_id"]),
            "source_chunk_id": child["chunk_id"],
            "document_id": document_id,
            "parent_id": namespaced(child["parent_id"]),
            "embedding_text": embedding_text,
            "body_text": body,
            "context_prefix": child.get("context_prefix", ""),
            "title_path": _string_list(child, "title_path"),
            "clause_path": _string_list(child, "clause_path"),
            "kind": child.get("kind"),
            **_content_fields(child),
            "length": deepcopy(child.get("length")),
            "split_reasons": deepcopy(metadata.get("split_reasons", [])),
            "oversize_character_budget": bool(metadata.get("oversize_character_budget")),
            "table_row_scope": _table_row_scope(child),
            **_source_fields(child),
            "security": deepcopy(policy),
            "provenance": _provenance(child, producer),
            "content_hash": _text_hash(embedding_text),
        }
        if normalized_search_text is not None:
            unit["search_text_normalization"] = TABLE_SEARCH_NORMALIZATION
        retrieval_units.append(unit)
    asset_units = []
    caption_bindings = _explicit_caption_bindings(children)
    indexable_child_ids = {item["chunk_id"] for item in indexable_children}
    noise_child_ids = set(excluded_visual_noise_child_ids)
    for child in children:
        if child["chunk_id"] in noise_child_ids:
            continue
        content = _content_fields(child)
        if not content["asset_refs"]:
            continue
        captions = caption_bindings.get(child["chunk_id"], [])
        search_text = "\n".join(item["text"] for item in captions) or None
        asset_units.append({
            "schema_version": ASSET_SCHEMA,
            "asset_unit_id": namespaced(child["chunk_id"]) + ":assets",
            "unit_id": namespaced(child["chunk_id"]),
            "source_chunk_id": child["chunk_id"],
            "document_id": document_id,
            "parent_id": namespaced(child["parent_id"]) if child["parent_id"] in indexable_parent_ids else None,
            "source_parent_id": child["parent_id"],
            "title_path": _string_list(child, "title_path"),
            "clause_path": _string_list(child, "clause_path"),
            "kind": child.get("kind"),
            **content,
            "body_text": child.get("body_text", ""),
            "context_prefix": child.get("context_prefix", ""),
            "text_indexed": child["chunk_id"] in indexable_child_ids,
            "search_text": search_text,
            "search_text_indexed": search_text is not None,
            "search_text_origin": "explicit_caption" if captions else None,
            "search_text_sources": deepcopy(captions),
            "search_text_content_hash": _text_hash(search_text) if search_text is not None else None,
            "inline_captions": _inline_captions(child),
            **_source_fields(child),
            "security": deepcopy(policy),
            "provenance": _provenance(child, producer),
        })
    return {
        "document_id": document_id,
        "producer": producer,
        "retrieval_units": retrieval_units,
        "parents": parent_units,
        "asset_units": asset_units,
        "self_check": {
            "status": "passed", "input_chunk_count": len(records),
            "retrieval_unit_count": len(retrieval_units), "parent_count": len(parent_units),
            "excluded_empty_child_count": len(excluded_empty_child_ids),
            "excluded_empty_child_ids": excluded_empty_child_ids,
            "excluded_empty_parent_count": len(excluded_empty_parent_ids),
            "excluded_empty_parent_ids": excluded_empty_parent_ids,
            "excluded_visual_noise_child_count": len(excluded_visual_noise_child_ids),
            "excluded_visual_noise_child_ids": excluded_visual_noise_child_ids,
            "excluded_visual_noise_reasons": visual_noise_reasons,
            "asset_unit_count": len(asset_units),
            "nontext_asset_unit_count": sum(not item["text_indexed"] for item in asset_units),
            "caption_searchable_asset_unit_count": sum(item["search_text_indexed"] for item in asset_units),
            "search_view_normalized_unit_count": normalized_search_unit_count,
            "text_rewritten": False, "security_source": "explicit_policy",
        },
    }
