"""候选提取 → Evidence 硬校验 → Fact／Relation 发布。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

from .base import AssertionExtractor
from .evidence import EvidenceBinder, EvidenceBindingError
from .models import (
    SCHEMA_VERSION, Evidence, Fact, FactCandidate, Relation, RelationCandidate,
    stable_id,
)
from .structural import build_structural_relations
from .units import ExtractionUnit


@dataclass(slots=True)
class UnitExtractionResult:
    unit_id: str
    unit_content_hash: str
    facts: list[Fact] = field(default_factory=list)
    relations: list[Relation] = field(default_factory=list)
    evidence: list[Evidence] = field(default_factory=list)
    rejected: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "unit_id": self.unit_id, "unit_content_hash": self.unit_content_hash,
            "facts": [item.to_dict() for item in self.facts],
            "relations": [item.to_dict() for item in self.relations],
            "evidence": [item.to_dict() for item in self.evidence],
            "rejected": self.rejected,
        }


class KnowledgeExtractionPipeline:
    def __init__(self, extractor: AssertionExtractor, *, binder: EvidenceBinder | None = None) -> None:
        self.extractor = extractor
        self.binder = binder or EvidenceBinder()

    def _fact(
        self, unit: ExtractionUnit, candidate: FactCandidate, evidence: list[Evidence],
    ) -> Fact:
        evidence_ids = [item.evidence_id for item in evidence]
        extractor_id = self.extractor.descriptor()["extractor_id"]
        fact_id = stable_id("fact_", {
            "document_id": unit.document_id, "unit_id": unit.unit_id,
            "candidate": candidate.to_dict(), "evidence_ids": evidence_ids,
            "extractor_id": extractor_id, "profile_id": self.extractor.profile_id,
        })
        return Fact(
            fact_id=fact_id, document_id=unit.document_id, candidate=candidate,
            source_unit_ids=[unit.unit_id], evidence_ids=evidence_ids,
            extractor_id=extractor_id, profile_id=self.extractor.profile_id,
        )

    def _relation(
        self, unit: ExtractionUnit, candidate: RelationCandidate, evidence: list[Evidence],
    ) -> Relation:
        evidence_ids = [item.evidence_id for item in evidence]
        extractor_id = self.extractor.descriptor()["extractor_id"]
        relation_id = stable_id("rel_", {
            "document_id": unit.document_id, "unit_id": unit.unit_id,
            "candidate": candidate.to_dict(), "evidence_ids": evidence_ids,
            "origin": "model", "extractor_id": extractor_id, "profile_id": self.extractor.profile_id,
        })
        return Relation(
            relation_id=relation_id, document_id=unit.document_id,
            relation_type=candidate.relation_type, source_text=candidate.source_text,
            target_text=candidate.target_text, qualifiers=candidate.qualifiers,
            source_unit_ids=[unit.unit_id], evidence_ids=evidence_ids,
            origin="model", derivation="assertion_extractor",
            extractor_id=extractor_id, profile_id=self.extractor.profile_id,
        )

    def extract_unit(self, unit: ExtractionUnit) -> UnitExtractionResult:
        candidates = self.extractor.extract(unit)
        result = UnitExtractionResult(unit_id=unit.unit_id, unit_content_hash=unit.content_hash)
        evidence_by_id: dict[str, Evidence] = {}
        for candidate_type, rows in (("fact", candidates.facts), ("relation", candidates.relations)):
            for index, candidate in enumerate(rows):
                try:
                    bound = self.binder.bind_many(unit, candidate.evidence_quotes)
                    if candidate_type == "fact":
                        record = self._fact(unit, candidate, bound)
                        result.facts.append(record)
                    else:
                        record = self._relation(unit, candidate, bound)
                        result.relations.append(record)
                    for item in bound:
                        evidence_by_id[item.evidence_id] = item
                except (EvidenceBindingError, ValueError) as exc:
                    code = exc.code if isinstance(exc, EvidenceBindingError) else str(exc)
                    result.rejected.append({
                        "candidate_type": candidate_type, "candidate_index": index,
                        "candidate": candidate.to_dict(), "errors": [code],
                    })
        result.evidence = list(evidence_by_id.values())
        return result


def extract_document(
    units: Iterable[ExtractionUnit],
    extractor: AssertionExtractor | None,
    *,
    document_ir: dict[str, Any] | None = None,
    include_numbered_references: bool = True,
) -> dict[str, Any]:
    """生成一个文档的派生快照；不修改 units 或 DocumentIR。"""
    units = list(units)
    document_ids = {unit.document_id for unit in units}
    if len(document_ids) != 1:
        raise ValueError("knowledge_extraction_requires_nonempty_single_document_units")
    document_id = next(iter(document_ids))
    structural = build_structural_relations(
        units, document_ir, include_numbered_references=include_numbered_references,
    )
    pipeline = KnowledgeExtractionPipeline(extractor) if extractor is not None else None
    unit_results = [pipeline.extract_unit(unit) for unit in units] if pipeline is not None else []
    rejected_count = sum(len(item.rejected) for item in unit_results)
    return {
        "schema_version": SCHEMA_VERSION, "document_id": document_id,
        "source_content_hashes": sorted({item.source_content_hash for item in units if item.source_content_hash}),
        "extractor": extractor.descriptor() if extractor is not None else None,
        "units": [item.to_dict() for item in unit_results],
        "structural": structural.to_dict(),
        "counts": {
            "unit_count": len(units), "semantic_unit_count": len(unit_results),
            "fact_count": sum(len(item.facts) for item in unit_results),
            "semantic_relation_count": sum(len(item.relations) for item in unit_results),
            "structural_relation_count": len(structural.relations),
            "evidence_count": len({item.evidence_id for item in unit_results for item in item.evidence} | {item.evidence_id for item in structural.evidence}),
            "rejected_candidate_count": rejected_count,
            "structural_diagnostic_count": len(structural.diagnostics),
        },
    }
