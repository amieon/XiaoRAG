"""章节树分组与两层父子块输出；普通文档不再整篇四选一。"""
from __future__ import annotations

from bisect import bisect_right
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re
import shutil
from typing import Any

from chapter_tree.tree import ChapterTreeConfig, build_chapter_tree
from chapter_tree.groups import (
    STRUCTURE_STRATEGIES,
    chapter_groups_document,
    format_groups_document,
)
from document_identity import DOCUMENT_IDENTITY_SCHEME, document_key_for_source

from .cdc import split_cdc
from .model import normalize_document, unique_refs
from .prepare import prepare_document
from .visual_context import attach_visual_context


CLAUSE_RE = re.compile(r"^第\s*([0-9一二三四五六七八九十百千万零〇两]+)\s*条(?:\s|$|[：:，,。])")
SOURCE_SNAPSHOT_SCHEMA = "document-source-snapshot.v1"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _snapshot_path(root: Path, relative: str) -> Path:
    if not isinstance(relative, str) or not relative:
        raise ValueError("source_snapshot_path_required")
    candidate = Path(relative)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise ValueError("source_snapshot_path_must_stay_inside_build_directory")
    root = root.resolve()
    resolved = (root / candidate).resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError("source_snapshot_path_must_stay_inside_build_directory") from exc
    if not resolved.is_file():
        raise ValueError("source_snapshot_file_missing")
    return resolved


def write_source_snapshot(ir: dict, source_manifest: dict | None, output: Path) -> dict | None:
    """把本次解析对应的原件固定进切块目录；无来源信息的合成 IR 仍可用于普通切块测试。"""
    source_path = ir.get("source_path")
    source_manifest = source_manifest or {}
    origin = ir.get("source") if isinstance(ir.get("source"), dict) else {}
    claims = [value for value in (
        ir.get("content_hash"), origin.get("sha256"), source_manifest.get("source_sha256"),
    ) if value is not None]
    if source_path is None:
        if claims:
            raise ValueError("source_snapshot_path_required")
        return None
    if not isinstance(source_path, str) or not source_path or not claims:
        raise ValueError("source_snapshot_path_and_hash_required")
    if any(not isinstance(value, str) or not re.fullmatch(r"[a-fA-F0-9]{64}", value) for value in claims):
        raise ValueError("invalid_source_sha256")
    if len({value.lower() for value in claims}) != 1:
        raise ValueError("original_source_hash_claim_mismatch")

    source = Path(source_path).resolve()
    if ir.get("identity_scheme") != DOCUMENT_IDENTITY_SCHEME:
        raise ValueError("source_snapshot_requires_source-path-sha256-v1")
    if ir.get("document_id") != document_key_for_source(source):
        raise ValueError("source_snapshot_document_identity_mismatch")
    if not source.is_file():
        raise ValueError("source_snapshot_original_file_missing")
    actual_hash = _sha256_file(source)
    if actual_hash != claims[0].lower():
        raise ValueError("source_snapshot_original_hash_mismatch")
    relative = f"source/original{source.suffix.lower() or '.bin'}"
    target = output / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    if _sha256_file(target) != actual_hash:
        raise ValueError("source_snapshot_copy_hash_mismatch")
    metadata = {
        "schema_version": SOURCE_SNAPSHOT_SCHEMA,
        "document_id": ir["document_id"],
        "identity_scheme": DOCUMENT_IDENTITY_SCHEME,
        "source_path": str(source),
        "source_sha256": actual_hash,
        "source_snapshot": {
            "path": relative, "sha256": actual_hash, "size_bytes": target.stat().st_size,
        },
    }
    (output / "source.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return metadata


def read_source_snapshot(directory: Path) -> tuple[dict, Path]:
    """读取并重新校验固定原件，不信任调用者提供的路径或哈希。"""
    path = directory / "source.json"
    if not path.is_file():
        raise ValueError("versionable_export_requires_source.json_and_fixed_original")
    metadata = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(metadata, dict) or metadata.get("schema_version") != SOURCE_SNAPSHOT_SCHEMA:
        raise ValueError("unsupported_source_snapshot_schema")
    source_path = metadata.get("source_path")
    source_hash = metadata.get("source_sha256")
    snapshot = metadata.get("source_snapshot")
    if not isinstance(source_path, str) or not source_path:
        raise ValueError("source_snapshot_source_path_required")
    if metadata.get("identity_scheme") != DOCUMENT_IDENTITY_SCHEME:
        raise ValueError("source_snapshot_requires_source-path-sha256-v1")
    if metadata.get("document_id") != document_key_for_source(source_path):
        raise ValueError("source_snapshot_document_identity_mismatch")
    if not isinstance(source_hash, str) or not re.fullmatch(r"[a-fA-F0-9]{64}", source_hash):
        raise ValueError("source_snapshot_invalid_sha256")
    if not isinstance(snapshot, dict):
        raise ValueError("source_snapshot_metadata_required")
    snapshot_hash = snapshot.get("sha256")
    if not isinstance(snapshot_hash, str) or snapshot_hash.lower() != source_hash.lower():
        raise ValueError("source_snapshot_hash_claim_mismatch")
    size = snapshot.get("size_bytes")
    if isinstance(size, bool) or not isinstance(size, int) or size < 0:
        raise ValueError("source_snapshot_invalid_size")
    original = _snapshot_path(directory, snapshot.get("path"))
    if original.stat().st_size != size or _sha256_file(original) != source_hash.lower():
        raise ValueError("source_snapshot_content_hash_mismatch")
    return metadata, original


def load_config(path=None):
    path = Path(path or Path(__file__).with_name("config.json"))
    config = json.loads(path.read_text(encoding="utf-8-sig"))
    validate_config(config)
    return config


def validate_config(config):
    if not isinstance(config, dict):
        raise ValueError("configuration_requires_object")
    for section in ("preprocess", "formats", "sizing"):
        if not isinstance(config.get(section), dict):
            raise ValueError("missing_configuration_section_" + section)
    sizing = config["sizing"]
    for name in ("min_chars", "target_chars", "max_chars", "window_chars"):
        if type(sizing.get(name)) is not int or sizing[name] <= 0:
            raise ValueError("invalid_" + name)
    if not sizing["min_chars"] <= sizing["target_chars"] <= sizing["max_chars"]:
        raise ValueError("cdc_requires_min_target_max_order")
    if type(sizing.get("boundary_snap_chars")) is not int or sizing["boundary_snap_chars"] < 0:
        raise ValueError("invalid_boundary_snap_chars")
    if sizing.get("algorithm") != "cdc-natural-text-v1":
        raise ValueError("unsupported_chunking_algorithm")
    if sizing.get("length_unit") != "unicode_codepoints" or sizing.get("overlap") != 0:
        raise ValueError("chapter_tree_requires_character_lengths_and_zero_overlap")
    if type(config.get("clause_boundaries", True)) is not bool:
        raise ValueError("invalid_clause_boundaries")


def _fragment(block, start, end, reason):
    item = deepcopy(block)
    item["text"] = block["text"][start:end]
    item["logical_text_span"] = {"block_id": block["block_id"], "start": start, "end": end}
    item["split_reason"] = reason
    if len(item.get("sources", [])) == 1:
        ref = item["sources"][0]
        if ref.get("block_id") == block["block_id"] or "char_start" in ref:
            offset = ref.get("char_start", 0)
            ref.update(char_start=offset + start, char_end=offset + end)
    return item


def _list_structures(block):
    metadata = block.get("metadata") or {}
    values = metadata.get("list_structures", [])
    return values if isinstance(values, list) else []


def _is_list_unit(block):
    metadata = block.get("metadata") or {}
    if metadata.get("chapter_tree", {}).get("is_section_heading") is True:
        return False  # Heading＋numPr 仍是章节标题，不降级成列表项。
    return block.get("kind") == "list_item" or bool(_list_structures(block))


def _is_explicit_list_continuation(block, previous_blocks):
    metadata = block.get("metadata") or {}
    if metadata.get("list_continuation") is True:
        return True
    parent = metadata.get("parent_id", metadata.get("list_parent_id"))
    return parent is not None and parent in {item["block_id"] for item in previous_blocks}


def _clause_label(block):
    first = next((line.strip() for line in block.get("text", "").splitlines() if line.strip()), "")
    match = CLAUSE_RE.match(first)
    return f"第{match.group(1)}条" if match else None


def _cdc_text_unit(unit):
    """章节标题可与正文一起打包；列表、公式及其他原子 IR 块不进入 CDC。"""
    return all(
        block["kind"] in ("paragraph", "text", "body", "heading", "section_heading", "document_title")
        and not _is_list_unit(block)
        and not (block.get("metadata") or {}).get("list_continuation")
        and not (block.get("metadata") or {}).get("math")
        for block in unit
    )


def _cdc_segment_parts(units, sizing, clause_path):
    """在连续正文上切分，再把全局区间映射回原始 IR 块，证据不丢字、不重叠。"""
    # Empty blocks are attached later as source-only provenance. Rendering them
    # here would create delimiter-only CDC text even when every block is empty.
    blocks = [block for unit in units for block in unit if block["text"]]
    if not blocks:
        return []
    layout, cursor = [], 0
    for block in blocks:
        end = cursor + len(block["text"])
        layout.append((block, cursor, end))
        cursor = end + 2  # children 渲染时仍使用 \n\n 连接原始块。
    text = "\n\n".join(block["text"] for block in blocks)
    block_starts = [item[1] for item in layout]
    parts = []
    for start, end, reason in split_cdc(text, sizing):
        fragments = []
        index = max(0, bisect_right(block_starts, start) - 1)
        while index < len(layout) and layout[index][1] < end:
            block, block_start, block_end = layout[index]
            left, right = max(start, block_start), min(end, block_end)
            if left < right:
                fragments.append(_fragment(block, left - block_start, right - block_start, reason))
            index += 1
        if not fragments:
            raise ValueError("cdc_range_has_no_source_text")
        parts.append({
            "blocks": fragments, "text": None,
            "split_reasons": sorted({block["split_reason"] for block in fragments}),
            "clause_path": clause_path,
        })
    return parts


def _child_parts(group, config):
    if group.get("text_override") is not None or group.get("atomic"):
        return [{"blocks": group["blocks"], "text": group.get("text_override"),
                 "split_reasons": ["atomic_structural_unit"], "clause_path": group.get("clause_path", [])}]
    units = []
    for block in group["blocks"]:
        if _is_list_unit(block):
            units.append([dict(block, split_reason="atomic_list_item")])
        elif units and _is_list_unit(units[-1][0]) and _is_explicit_list_continuation(block, units[-1]):
            units[-1].append(dict(block, split_reason="explicit_list_continuation"))
        elif _cdc_text_unit([block]):
            units.append([dict(block, split_reason="source_block")])
        else:
            units.append([dict(block, split_reason="atomic_ir_block")])

    # 先保留条款及原子单元边界；连续普通正文段内部不再按 target 贪心错位。
    segments, pending = [], []
    mode, current_clause = None, None
    clause_enabled = config.get("clause_boundaries", True)

    def flush_segment():
        nonlocal pending, mode, current_clause
        if pending:
            segments.append({
                "units": pending, "cdc": mode,
                "clause_path": [current_clause] if current_clause else [],
            })
        pending, mode, current_clause = [], None, None

    for unit in units:
        label = _clause_label(unit[0]) if clause_enabled else None
        if label and pending:
            only_headings = all(
                (block.get("metadata") or {}).get("chapter_tree", {}).get("is_section_heading") is True
                for pending_unit in pending for block in pending_unit
            )
            if not only_headings:
                flush_segment()
        unit_mode = _cdc_text_unit(unit)
        if pending and unit_mode != mode:
            flush_segment()
        if not pending:
            mode = unit_mode
        if label:
            current_clause = label
        pending.append(unit)
    flush_segment()

    parts, target = [], config["sizing"]["target_chars"]
    for segment in segments:
        if segment["cdc"]:
            parts.extend(_cdc_segment_parts(segment["units"], config["sizing"], segment["clause_path"]))
            continue
        pending, length = [], 0

        def flush_atomic_run():
            nonlocal pending, length
            if pending:
                parts.append({
                    "blocks": pending, "text": None,
                    "split_reasons": sorted({block["split_reason"] for block in pending}),
                    "clause_path": segment["clause_path"],
                })
                pending, length = [], 0

        for unit in segment["units"]:
            size = sum(len(block["text"]) for block in unit) + 2 * (len(unit) - 1)
            if pending and length + size + 2 > target:
                flush_atomic_run()
            pending.extend(unit)
            length += size + (2 if length else 0)
        flush_atomic_run()

    # CDC intentionally returns no spans for empty text. Keep those IR blocks as
    # source-only provenance instead of dropping them from child source coverage.
    source_blocks = list(group["blocks"])
    represented = {
        ref["block_id"]
        for part in parts
        for block in part["blocks"]
        for ref in block.get("sources", [])
    }
    empty_blocks = [
        block for block in source_blocks
        if not block["text"]
        and all(ref["block_id"] not in represented for ref in block.get("sources", []))
    ]
    if empty_blocks:
        if not parts:
            parts = [{"text": "", "blocks": [], "split_reasons": []}]
        parts[0]["source_only_blocks"] = empty_blocks
        parts[0]["split_reasons"].append("empty_source_block")
    return parts


def _quality_value(value):
    if isinstance(value, dict):
        value = value.get("status", value.get("quality_status"))
    if not isinstance(value, str):
        return None
    value = value.strip().casefold()
    value = {"passed": "pass", "ok": "pass", "failed": "fail", "error": "fail"}.get(value, value)
    return value if value in {"pass", "review", "fail", "unknown"} else "unknown"


def _combine_quality(statuses):
    values = list(statuses)
    if any(value == "fail" for value in values):
        return "fail"
    if any(value == "review" for value in values):
        return "review"
    if not values or any(value == "unknown" for value in values):
        return "unknown"
    return "pass"


def _block_quality(block):
    metadata = block.get("metadata") or {}
    values = [
        _quality_value(metadata.get("quality_status")),
        _quality_value(metadata.get("quality")),
    ]
    for ref in block.get("sources", []):
        page = ref.get("page_metadata") or {}
        values.extend((_quality_value(page.get("quality_status")), _quality_value(page.get("quality"))))
    return _combine_quality(value for value in values if value is not None)


def _asset_refs(blocks):
    result, seen = [], set()
    for block in blocks:
        metadata = block.get("metadata") or {}
        values = []
        if isinstance(metadata.get("asset_path"), str) and metadata["asset_path"]:
            values.append(("asset_path", metadata["asset_path"]))
        for path in metadata.get("asset_paths", []) if isinstance(metadata.get("asset_paths"), list) else []:
            if isinstance(path, str) and path:
                values.append(("asset_paths", path))
        if block.get("kind") in {"image", "chart", "figure"}:
            for path in metadata.get("refs", []) if isinstance(metadata.get("refs"), list) else []:
                if isinstance(path, str) and path:
                    values.append(("refs", path))
        for source, path in values:
            key = (block["block_id"], path)
            if key not in seen:
                result.append({
                    "block_id": block["block_id"], "kind": block.get("native_kind", block.get("kind")),
                    "path": path, "source_field": source,
                })
                seen.add(key)
    return result


def _page_contexts(refs):
    result, seen = [], set()
    for ref in refs:
        unit_id = ref.get("unit_id")
        if unit_id in seen:
            continue
        seen.add(unit_id)
        result.append({
            "unit_id": unit_id,
            "page_number": ref.get("page_number"),
            "image_ref": ref.get("page_image_ref"),
            "metadata": deepcopy(ref.get("page_metadata") or {}),
        })
    return result


def _chunk_record(
    document_id, chunk_id, level, parent_id, group, blocks, text, channel, config,
    reasons=(), clause_path=None, source_only_blocks=(),
):
    # Empty IR blocks contribute provenance but no rendered text or body slice.
    source_only_blocks = list(source_only_blocks)
    if source_only_blocks:
        selected = {block["block_id"] for block in [*blocks, *source_only_blocks]}
        ordered_blocks = [block for block in group["blocks"] if block["block_id"] in selected]
        refs = unique_refs(ordered_blocks)
    else:
        refs = unique_refs(blocks)
    title_path = group.get("title_path", [])
    selected_clauses = group.get("clause_path", []) if clause_path is None else clause_path
    prefix = " > ".join(dict.fromkeys([*title_path, *selected_clauses]))
    body = text if text is not None else "\n\n".join(block["text"] for block in blocks)
    full = prefix + "\n\n" + body if prefix else body
    pages = sorted({ref["page_number"] for ref in refs if ref.get("page_number") is not None})
    body_parts = []
    for block in blocks:
        span = block.get("logical_text_span") or {
            "block_id": block["block_id"], "start": 0, "end": len(block["text"]),
        }
        body_parts.append({
            "logical_block_id": span["block_id"], "start": span["start"], "end": span["end"],
            "text": block["text"], "source_refs": unique_refs([block]),
        })
    selected_blocks = [*blocks, *source_only_blocks]
    block_metadata = [
        {
            "block_id": block["block_id"],
            "kind": block.get("kind"),
            "native_kind": block.get("native_kind"),
            "quality_status": _block_quality(block),
            "metadata": deepcopy(block.get("metadata") or {}),
        }
        for block in selected_blocks
    ]
    block_quality = [
        {"block_id": block["block_id"], "status": _block_quality(block)}
        for block in selected_blocks
    ]
    quality_status = _combine_quality(item["status"] for item in block_quality)
    return {
        "schema_version": "structural-chunk.v1", "document_id": document_id,
        "chunk_id": chunk_id, "level": level, "parent_id": parent_id, "child_ids": [],
        "strategy": group.get("strategy"), "format_channel": channel,
        "kind": group.get("kind", "body"), "title_path": title_path, "clause_path": selected_clauses,
        "content_kinds": sorted({
            block.get("native_kind", block.get("kind")) for block in selected_blocks
            if isinstance(block.get("native_kind", block.get("kind")), str)
        }),
        "asset_refs": _asset_refs(selected_blocks),
        "quality_status": quality_status,
        "context_prefix": prefix, "text": full, "body_text": body,
        "length": {"characters": len(full), "body_characters": len(body),
                   "unit": "unicode_codepoints", "token_count": None},
        "source_refs": refs, "source_block_ids": list(dict.fromkeys(ref["block_id"] for ref in refs)),
        "native_refs": deepcopy(group.get("native_refs", [])),
        "page_numbers": pages, "page_start": min(pages) if pages else None,
        "page_end": max(pages) if pages else None,
        "unit_ids": list(dict.fromkeys(ref["unit_id"] for ref in refs)),
        "metadata": {
            "context": deepcopy(group.get("context", {})),
            "atomic_structural_unit": bool(group.get("atomic")),
            "block_kinds": sorted({block["kind"] for block in [*blocks, *source_only_blocks]}),
            "source_only_empty_block_ids": [block["block_id"] for block in source_only_blocks],
            "split_reasons": list(reasons),
            "oversize_character_budget": len(full) > config["sizing"]["max_chars"],
            "token_limit_verified": False,
            "chunking": deepcopy(config["sizing"]),
            "body_rendering": "format_override" if group.get("text_override") is not None else "ir_blocks",
            "body_parts": body_parts if group.get("text_override") is None else [],
            "block_metadata": block_metadata,
            "quality": {
                "status": quality_status,
                "block_statuses": block_quality,
                "unknown_block_count": sum(item["status"] == "unknown" for item in block_quality),
                "source": "explicit_block_and_page_quality; not_visual_gate_risk",
            },
            "page_contexts": _page_contexts(refs),
            "document_metadata_ref": "preprocessing.json#/excluded",
            "logical_text_spans": [block["logical_text_span"] for block in blocks if "logical_text_span" in block],
        },
    }


def chunk_document(
    ir, native=None, source_manifest=None, config=None, *, tree_config=None,
    predictions=None, require_predictions=False, structure_strategy="chapter_tree",
):
    config = deepcopy(config) if config is not None else load_config()
    validate_config(config)
    if structure_strategy not in STRUCTURE_STRATEGIES:
        raise ValueError("unknown_structure_strategy")
    if structure_strategy == "native_fixed" and (predictions or require_predictions):
        raise ValueError("native_fixed_does_not_consume_heading_predictions")
    native = {} if native is None else native
    source_manifest = {} if source_manifest is None else source_manifest
    if not isinstance(native, dict) or not isinstance(source_manifest, dict):
        raise ValueError("native_and_manifest_require_objects")
    if source_manifest.get("document_id", ir["document_id"]) != ir["document_id"]:
        raise ValueError("source_manifest_document_id_mismatch")
    origin = ir.get("source") if isinstance(ir.get("source"), dict) else {}
    hashes = [value for value in (
        ir.get("content_hash"), origin.get("sha256"), source_manifest.get("source_sha256"),
    ) if value is not None]
    if any(not isinstance(value, str) or not re.fullmatch(r"[a-fA-F0-9]{64}", value) for value in hashes):
        raise ValueError("invalid_source_sha256")
    if len({value.lower() for value in hashes}) > 1:
        raise ValueError("original_source_hash_claim_mismatch")

    prepared = prepare_document(ir, native, source_manifest, config)
    formatted = prepared["format_result"]
    tree = None
    prediction_input_count = prediction_excluded_count = 0
    if formatted is not None:
        channel, strategy = formatted["channel"], formatted["strategy"]
        chapter_groups = format_groups_document(
            ir["document_id"], formatted,
            input_blocks=normalize_document(ir), required_blocks=prepared["blocks"],
        )
        rules = [{"rule": "format_channel", "matched": True}]
    else:
        channel, strategy = "document", structure_strategy
        # Qwen 在完整 OCR 页上预测；章节树只消费前处理后的正文块。
        # 先按完整 IR 拒绝真正未知的 ID，再排除页眉／页脚／目录等块上的合法预测。
        source_block_ids = {block["block_id"] for block in normalize_document(ir)}
        current_predictions = []
        for item in predictions or []:
            prediction_document_id = item.get("document_id")
            if isinstance(prediction_document_id, str) and prediction_document_id != ir["document_id"]:
                continue
            block_id = item.get("block_id")
            if not isinstance(block_id, str) or not block_id:
                raise ValueError("heading_prediction_requires_block_id")
            current_predictions.append(item)
        unknown_predictions = sorted(
            {item["block_id"] for item in current_predictions} - source_block_ids
        )
        if unknown_predictions:
            raise ValueError(f"predictions_reference_unknown_blocks:{unknown_predictions[:3]}")
        prepared_block_ids = {block["block_id"] for block in prepared["blocks"]}
        scoped_predictions = [
            item for item in current_predictions if item["block_id"] in prepared_block_ids
        ]
        prediction_input_count = len(current_predictions)
        prediction_excluded_count = len(current_predictions) - len(scoped_predictions)
        if require_predictions and prepared_block_ids:
            predicted_block_ids = {item["block_id"] for item in scoped_predictions}
            missing_predictions = sorted(prepared_block_ids - predicted_block_ids)
            if missing_predictions:
                raise ValueError(
                    f"missing_heading_predictions: document_id={ir['document_id']!r}, "
                    f"missing_block_count={len(missing_predictions)}, "
                    f"missing_block_ids={missing_predictions[:3]}"
                )
        selected_tree_config = tree_config or ChapterTreeConfig(heading_mode="hybrid")
        if structure_strategy == "native_fixed":
            # 学长基线只消费可信 DOCX 原生标题；编号提升、上游标签与模型预测都不参与。
            selected_tree_config = ChapterTreeConfig(
                heading_mode="native", promote_numbered_headings=False,
            )
        tree = build_chapter_tree(
            prepared["blocks"], document_id=ir["document_id"],
            config=selected_tree_config, predictions=scoped_predictions,
        )
        chapter_groups = chapter_groups_document(
            tree, prepared["blocks"], strategy=structure_strategy,
        )
        rules = [{"rule": structure_strategy, "matched": True}]
    groups = chapter_groups["groups"]

    parents, children = [], []
    for index, group in enumerate(groups, 1):
        parent_id = f"{ir['document_id']}:p{index:05d}"
        parent = _chunk_record(
            ir["document_id"], parent_id, "parent", None, group,
            group["blocks"], group.get("text_override"), channel, config,
        )
        for child_index, part in enumerate(_child_parts(group, config), 1):
            child_id = f"{parent_id}:c{child_index:04d}"
            child = _chunk_record(
                ir["document_id"], child_id, "child", parent_id, group,
                part["blocks"], part["text"], channel, config,
                part["split_reasons"], part.get("clause_path"),
                source_only_blocks=part.get("source_only_blocks", ()),
            )
            parent["child_ids"].append(child_id)
            children.append(child)
        parents.append(parent)

    # 纯图/表块只有表头与数字时，检索词常在图题里；补同页紧邻上方的题注／标题，
    # 写入 context_prefix（随之进入 text、embedding_text 与 BM25）。
    visual_context_count = attach_visual_context(children)

    blocks = normalize_document(ir)
    expected = {ref["block_id"] for ref in unique_refs(prepared["blocks"])}
    represented = {ref["block_id"] for parent in parents for ref in parent["source_refs"]}
    missing = sorted(expected - represented)
    if missing:
        raise ValueError("unrepresented_body_blocks")
    forbidden = {
        ref["block_id"] for block in prepared["excluded"]
        if block["kind"] not in ("speaker_notes", "speaker_note", "slide_notes")
        for ref in block.get("sources", [])
    }
    if represented & forbidden:
        raise ValueError("excluded_furniture_in_body")
    checks = {
        "input_block_count": len(blocks), "body_block_count": len(prepared["blocks"]),
        "excluded_block_count": len(prepared["excluded"]),
        "prediction_input_count": prediction_input_count,
        "prediction_excluded_count": prediction_excluded_count,
        "source_body_block_count": len(expected),
        "represented_source_body_block_count": len(expected & represented),
        "missing_source_block_count": len(missing), "parent_count": len(parents),
        "child_count": len(children),
        "visual_context_child_count": visual_context_count,
        "proposed_cross_page_table_count": len(prepared["proposed_relations"]),
        "proposed_cross_page_paragraph_count": len(prepared["proposed_paragraph_relations"]),
        "cross_page_auto_accepted_count": sum(
            1 for item in prepared["cross_page_decisions"] if item["accepted"]
        ),
        "cross_page_pending_count": sum(
            1 for item in prepared["cross_page_decisions"] if not item["accepted"]
        ),
        "merged_relation_count": sum(item.get("status") == "merged" for item in prepared["merges"]),
        "rejected_relation_count": sum(item.get("status") == "rejected" for item in prepared["merges"]),
        "oversize_child_count": sum(child["metadata"]["oversize_character_budget"] for child in children),
        "physical_positioned_child_count": sum(bool(child["page_numbers"]) for child in children),
        "source_locatable_child_count": sum(bool(child["source_refs"] or child["native_refs"]) for child in children),
        "clause_boundary_child_count": sum(bool(child["clause_path"]) for child in children),
        "list_atomic_child_count": sum("atomic_list_item" in child["metadata"]["split_reasons"] for child in children),
        "token_limit_verified": False,
    }
    warnings = list(prepared["warnings"]) + (tree.get("warnings", []) if tree else [])
    decision = {
        "schema_version": "chunk-decision.v1", "document_id": ir["document_id"],
        "format_channel": channel, "strategy": strategy,
        "feature_basis": (
            "explicit_format_and_native_structure" if formatted
            else f"preprocessed_ir_{structure_strategy}"
        ),
        "structure_strategy": None if formatted else structure_strategy,
        "chapter_groups_schema": chapter_groups["schema_version"],
        "measured_features": tree["stats"] if tree else formatted.get("metrics", {}),
        "rules": rules, "profile_audit": None, "counts": checks, "warnings": warnings,
        "length_policy": {**config["sizing"], "tokenizer": None, "token_limit_verified": False},
        "scope": "chapter_groups_v1_with_cdc_list_clause_and_atomic_boundaries",
    }
    return {
        "document_id": ir["document_id"], "parents": parents, "children": children,
        "chapter_tree": tree,
        "chapter_groups": chapter_groups,
        "preprocessing": {
            "excluded": prepared["excluded"], "merges": prepared["merges"],
            "proposed_relations": prepared["proposed_relations"],
            "proposed_paragraph_relations": prepared["proposed_paragraph_relations"],
            "cross_page_policy": prepared["cross_page_policy"],
            "cross_page_decisions": prepared["cross_page_decisions"],
            "warnings": prepared["warnings"],
        },
        "decision": decision, "self_check": {"status": "passed", **checks},
    }
