"""单元级事实重抽：只重抽受影响的单元，其余沿用上一次快照。

受影响集合 = 请求的单元 ∪ 正文哈希已变的单元 ∪ 旧记录引用了受影响单元的单元。
最后一项保证跨单元事实不会留下指向已重抽单元的陈旧来源。
"""
from __future__ import annotations

from copy import deepcopy
from typing import Any, Iterable, Mapping, Sequence

from .base import AssertionExtractor
from .pipeline import ContextOptions, KnowledgeExtractionPipeline
from .structural import build_structural_relations
from .models import SCHEMA_VERSION
from .units import ExtractionUnit


def _previous_units(previous: Mapping[str, Any] | None) -> dict[str, Mapping[str, Any]]:
    if not isinstance(previous, Mapping):
        return {}
    return {
        row["unit_id"]: row for row in previous.get("units") or []
        if isinstance(row, Mapping) and isinstance(row.get("unit_id"), str)
    }


def reextract_units(
    *, previous: Mapping[str, Any] | None, units: Iterable[ExtractionUnit],
    affected_unit_ids: Iterable[str], extractor: AssertionExtractor | None,
    document_ir: Mapping[str, Any] | None = None,
    include_numbered_references: bool = True,
    context_options: ContextOptions | None = None,
) -> dict[str, Any]:
    """返回新的提取快照；不修改 previous 与 units。"""
    unit_list = list(units)
    document_ids = {unit.document_id for unit in unit_list}
    if len(document_ids) != 1:
        raise ValueError("reextract_requires_nonempty_single_document_units")
    by_id = {unit.unit_id: unit for unit in unit_list}
    requested = {item for item in affected_unit_ids if isinstance(item, str)}
    unknown = sorted(requested - set(by_id))
    if unknown:
        raise ValueError(f"reextract_unknown_unit_ids:{','.join(unknown)}")
    previous_by_id = _previous_units(previous)

    affected = set(requested)
    for unit_id, row in previous_by_id.items():
        unit = by_id.get(unit_id)
        if unit is None:
            continue
        if row.get("unit_content_hash") != unit.content_hash:
            affected.add(unit_id)
    # 旧记录引用了受影响单元的，也要重抽，避免留下陈旧的跨单元来源。
    for unit_id, row in previous_by_id.items():
        if unit_id in affected or unit_id not in by_id:
            continue
        referenced = {
            source for record in list(row.get("facts") or []) + list(row.get("relations") or [])
            if isinstance(record, Mapping)
            for source in record.get("source_unit_ids") or []
            if isinstance(source, str)
        }
        if referenced & affected:
            affected.add(unit_id)

    structural = build_structural_relations(
        unit_list, dict(document_ir) if isinstance(document_ir, Mapping) else None,
        include_numbered_references=include_numbered_references,
    )
    options = context_options or ContextOptions()
    pipeline = KnowledgeExtractionPipeline(extractor) if extractor is not None else None
    positions = {unit.unit_id: index for index, unit in enumerate(unit_list)}
    from .pipeline import _context_units, _extract_queue

    results = []
    for unit in unit_list:
        if unit.unit_id not in affected and unit.unit_id in previous_by_id:
            results.append(deepcopy(dict(previous_by_id[unit.unit_id])))
            continue
        if pipeline is None:
            results.append({
                "unit_id": unit.unit_id, "unit_content_hash": unit.content_hash,
                "facts": [], "relations": [], "evidence": [], "rejected": [],
                "context_requests": [], "context_unit_ids": [],
            })
            continue
        if options.mode == "queue":
            queue_results, _ = _extract_queue([unit], pipeline, options)
            results.append(queue_results[0].to_dict())
            continue
        if options.max_requests:
            index = positions[unit.unit_id]
            results.append(pipeline.extract_unit_with_context(
                unit,
                neighbors=lambda direction, unit=unit, index=index: _context_units(
                    unit_list, index, unit, direction, options,
                ),
                options=options,
            ).to_dict())
        else:
            results.append(pipeline.extract_unit(unit).to_dict())

    return {
        "schema_version": SCHEMA_VERSION,
        "document_id": next(iter(document_ids)),
        "source_content_hashes": sorted({
            unit.source_content_hash for unit in unit_list if unit.source_content_hash
        }),
        "extractor": extractor.descriptor() if extractor is not None else None,
        "units": results,
        "structural": structural.to_dict(),
        "counts": {
            "unit_count": len(unit_list),
            "semantic_unit_count": len(results),
            "fact_count": sum(len(row["facts"]) for row in results),
            "semantic_relation_count": sum(len(row["relations"]) for row in results),
            "structural_relation_count": len(structural.relations),
            "evidence_count": len({
                item["evidence_id"] for row in results for item in row["evidence"]
            } | {item.evidence_id for item in structural.evidence}),
            "rejected_candidate_count": sum(len(row["rejected"]) for row in results),
            "structural_diagnostic_count": len(structural.diagnostics),
            "context_request_count": sum(len(row["context_requests"]) for row in results),
            "context_unit_count": sum(len(row["context_unit_ids"]) for row in results),
        },
        "reextraction": {
            "requested_unit_ids": sorted(requested),
            "reextracted_unit_ids": sorted(
                unit.unit_id for unit in unit_list
                if unit.unit_id in affected or unit.unit_id not in previous_by_id
            ),
            "kept_unit_count": sum(
                1 for unit in unit_list
                if unit.unit_id not in affected and unit.unit_id in previous_by_id
            ),
        },
    }
