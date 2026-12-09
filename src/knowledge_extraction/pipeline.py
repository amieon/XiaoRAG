"""候选提取 → Evidence 硬校验 → Fact／Relation 发布。

上下文按需申请：提取器认为单元被切断时可以申请相邻单元，程序侧做同文档、
非父子、质量与预算门禁后放行；带上下文重新提取后，Evidence 在"主单元 + 放行
的上下文单元"范围内逐字绑定，跨单元的事实记录多个 source_unit_ids。
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from typing import Any, Callable, Iterable

from .base import AssertionExtractor
from .evidence import EvidenceBinder, EvidenceBindingError
from .models import (
    SCHEMA_VERSION, Evidence, Fact, FactCandidate, Relation, RelationCandidate,
    stable_id,
)
from .structural import build_structural_relations
from .units import ExtractionUnit


_DEFAULT_QUALITY = ("pass", "review", "unknown")


EXTRACTION_MODES = {"unit", "queue"}


@dataclass(frozen=True)
class ContextOptions:
    """按需上下文的预算与门禁；max_requests=0 表示关闭（保持既有单单元行为）。

    mode="queue" 时按阅读顺序推进叶子单元：已提取的单元只标记不删除，仍可作为
    上下文被读取；向后申请只能读已提取单元，向前申请可以读尚未提取的单元。
    """

    max_requests: int = 0
    max_context_units: int = 2
    accepted_quality_statuses: tuple[str, ...] = _DEFAULT_QUALITY
    mode: str = "unit"
    max_total_requests: int = 0
    max_total_context_chars: int = 0

    def __post_init__(self) -> None:
        for name in ("max_requests", "max_context_units", "max_total_requests", "max_total_context_chars"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"context_options_{name}_must_be_nonnegative_integer")
        if self.mode not in EXTRACTION_MODES:
            raise ValueError("context_options_mode_must_be_unit_or_queue")
        if not isinstance(self.accepted_quality_statuses, tuple) or not self.accepted_quality_statuses:
            raise ValueError("context_options_accepted_quality_statuses_required")
        if any(item not in {"pass", "review", "fail", "unknown"} for item in self.accepted_quality_statuses):
            raise ValueError("context_options_accepted_quality_statuses_invalid")


@dataclass(slots=True)
class UnitExtractionResult:
    unit_id: str
    unit_content_hash: str
    facts: list[Fact] = field(default_factory=list)
    relations: list[Relation] = field(default_factory=list)
    evidence: list[Evidence] = field(default_factory=list)
    rejected: list[dict[str, Any]] = field(default_factory=list)
    context_requests: list[dict[str, Any]] = field(default_factory=list)
    context_unit_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "unit_id": self.unit_id, "unit_content_hash": self.unit_content_hash,
            "facts": [item.to_dict() for item in self.facts],
            "relations": [item.to_dict() for item in self.relations],
            "evidence": [item.to_dict() for item in self.evidence],
            "rejected": self.rejected,
            "context_requests": list(self.context_requests),
            "context_unit_ids": list(self.context_unit_ids),
        }


def _context_rejection(
    primary: ExtractionUnit, candidate: ExtractionUnit, options: ContextOptions,
) -> str | None:
    if candidate.document_id != primary.document_id:
        return "different_document"
    if (
        candidate.unit_id == primary.parent_id
        or candidate.unit_id in primary.child_ids
        or primary.unit_id == candidate.parent_id
        or primary.unit_id in candidate.child_ids
    ):
        # 父子单元共享正文，放进来只会让 quote 绑定歧义、证据重复。
        return "ancestor_or_descendant_unit"
    if not candidate.body_text.strip():
        return "empty_body_text"
    quality = candidate.metadata.get("quality_status", "unknown")
    if quality not in options.accepted_quality_statuses:
        return "quality_not_accepted"
    return None


def _context_units(
    units: list[ExtractionUnit], index: int, primary: ExtractionUnit,
    direction: str, options: ContextOptions,
) -> tuple[list[ExtractionUnit], list[dict[str, Any]]]:
    order: list[ExtractionUnit] = []
    if direction in {"prev", "both"}:
        order.extend(reversed(units[:index]))
    if direction in {"next", "both"}:
        order.extend(units[index + 1:])
    granted: list[ExtractionUnit] = []
    skipped: list[dict[str, Any]] = []
    for candidate in order:
        if len(granted) >= options.max_context_units:
            break
        reason = _context_rejection(primary, candidate, options)
        if reason is not None:
            skipped.append({"unit_id": candidate.unit_id, "reason": reason})
            continue
        granted.append(candidate)
    return granted, skipped


class KnowledgeExtractionPipeline:
    def __init__(self, extractor: AssertionExtractor, *, binder: EvidenceBinder | None = None) -> None:
        self.extractor = extractor
        self.binder = binder or EvidenceBinder()

    def _fact(
        self, unit: ExtractionUnit, candidate: FactCandidate, evidence: list[Evidence],
    ) -> Fact:
        evidence_ids = [item.evidence_id for item in evidence]
        extractor_id = self.extractor.descriptor()["extractor_id"]
        source_unit_ids = sorted({item.unit_id for item in evidence})
        payload = {
            "document_id": unit.document_id, "unit_id": unit.unit_id,
            "candidate": candidate.to_dict(), "evidence_ids": evidence_ids,
            "extractor_id": extractor_id, "profile_id": self.extractor.profile_id,
        }
        if len(source_unit_ids) > 1:
            # 单单元事实的 ID 与既有实现保持一致；跨单元才把来源集合纳入指纹。
            payload["source_unit_ids"] = source_unit_ids
        return Fact(
            fact_id=stable_id("fact_", payload), document_id=unit.document_id,
            candidate=candidate, source_unit_ids=source_unit_ids,
            evidence_ids=evidence_ids, extractor_id=extractor_id,
            profile_id=self.extractor.profile_id,
        )

    def _relation(
        self, unit: ExtractionUnit, candidate: RelationCandidate, evidence: list[Evidence],
    ) -> Relation:
        evidence_ids = [item.evidence_id for item in evidence]
        extractor_id = self.extractor.descriptor()["extractor_id"]
        source_unit_ids = sorted({item.unit_id for item in evidence})
        payload = {
            "document_id": unit.document_id, "unit_id": unit.unit_id,
            "candidate": candidate.to_dict(), "evidence_ids": evidence_ids,
            "origin": "model", "extractor_id": extractor_id,
            "profile_id": self.extractor.profile_id,
        }
        if len(source_unit_ids) > 1:
            payload["source_unit_ids"] = source_unit_ids
        return Relation(
            relation_id=stable_id("rel_", payload), document_id=unit.document_id,
            relation_type=candidate.relation_type, source_text=candidate.source_text,
            target_text=candidate.target_text, qualifiers=candidate.qualifiers,
            source_unit_ids=source_unit_ids, evidence_ids=evidence_ids,
            origin="model", derivation="assertion_extractor",
            extractor_id=extractor_id, profile_id=self.extractor.profile_id,
        )

    def _publish(
        self, unit: ExtractionUnit, candidates, result: UnitExtractionResult,
        scope: list[ExtractionUnit],
    ) -> UnitExtractionResult:
        evidence_by_id: dict[str, Evidence] = {}
        for candidate_type, rows in (("fact", candidates.facts), ("relation", candidates.relations)):
            for index, candidate in enumerate(rows):
                try:
                    if len(scope) > 1:
                        bound = self.binder.bind_across(scope, candidate.evidence_quotes)
                    else:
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

    def extract_unit(
        self, unit: ExtractionUnit, context_units: Iterable[ExtractionUnit] = (),
    ) -> UnitExtractionResult:
        """单次提取；给出 context_units 时在扩展范围内绑定 Evidence。"""
        scope = [unit, *list(context_units)]
        result = UnitExtractionResult(unit_id=unit.unit_id, unit_content_hash=unit.content_hash)
        result.context_unit_ids = [item.unit_id for item in scope[1:]]
        candidates = self.extractor.extract(unit)
        return self._publish(unit, candidates, result, scope)

    def extract_unit_with_context(
        self, unit: ExtractionUnit, *,
        neighbors: Callable[[str], tuple[list[ExtractionUnit], list[dict[str, Any]]]],
        options: ContextOptions,
    ) -> UnitExtractionResult:
        """提取器可申请相邻单元；每次申请都记录方向、理由、放行与跳过原因。"""
        result = UnitExtractionResult(unit_id=unit.unit_id, unit_content_hash=unit.content_hash)
        candidates = self.extractor.extract(unit)
        scope = [unit]
        while candidates.need_context is not None:
            request = candidates.need_context
            attempt = len(result.context_requests) + 1
            if attempt > options.max_requests:
                result.context_requests.append({
                    "attempt": attempt, "direction": request.direction,
                    "reason": request.reason, "granted_unit_ids": [], "skipped": [],
                    "denied": "context_request_budget_exhausted",
                })
                break
            granted, skipped = neighbors(request.direction)
            result.context_requests.append({
                "attempt": attempt, "direction": request.direction,
                "reason": request.reason,
                "granted_unit_ids": [item.unit_id for item in granted],
                "skipped": skipped,
                "denied": None if granted else "no_eligible_context_unit",
            })
            if not granted:
                break
            scope = [unit, *granted]
            candidates = self.extractor.extract_with_context(unit, granted)
        result.context_unit_ids = [item.unit_id for item in scope[1:]]
        return self._publish(unit, candidates, result, scope)


def _leaf_units(units: list[ExtractionUnit]) -> tuple[list[ExtractionUnit], list[str]]:
    """按阅读顺序返回叶子单元；作为别人 parent 的单元不再单独抽取，避免同文重复。"""
    parents = {unit.parent_id for unit in units if unit.parent_id}
    order = [unit for unit in units if unit.unit_id not in parents]
    skipped = [unit.unit_id for unit in units if unit.unit_id in parents]
    return order, skipped


def _extract_queue(
    units: list[ExtractionUnit], pipeline: "KnowledgeExtractionPipeline", options: ContextOptions,
) -> tuple[list[UnitExtractionResult], dict[str, Any]]:
    order, skipped_parents = _leaf_units(units)
    extracted: set[str] = set()
    results: list[UnitExtractionResult] = []
    traces: list[dict[str, Any]] = []
    used_requests = 0
    used_chars = 0

    for index, primary in enumerate(order):
        def provider(direction: str, index: int = index, primary: ExtractionUnit = primary):
            nonlocal used_requests, used_chars
            used_requests += 1
            if options.max_total_requests and used_requests > options.max_total_requests:
                return [], [{"unit_id": None, "reason": "queue_request_budget_exhausted"}]
            pool: list[tuple[ExtractionUnit, str]] = []
            if direction in {"prev", "both"}:
                pool.extend((item, "prev") for item in reversed(order[:index]))
            if direction in {"next", "both"}:
                pool.extend((item, "next") for item in order[index + 1:])
            granted: list[ExtractionUnit] = []
            skipped: list[dict[str, Any]] = []
            for candidate, segment in pool:
                if len(granted) >= options.max_context_units:
                    break
                reason = _context_rejection(primary, candidate, options)
                if reason is None and segment == "prev" and candidate.unit_id not in extracted:
                    reason = "not_yet_extracted"
                if reason is None:
                    cost = len(candidate.body_text)
                    if options.max_total_context_chars and used_chars + cost > options.max_total_context_chars:
                        reason = "queue_context_budget_exhausted"
                    else:
                        used_chars += cost
                if reason is not None:
                    skipped.append({"unit_id": candidate.unit_id, "reason": reason})
                    continue
                granted.append(candidate)
            return granted, skipped

        remaining = options.max_requests
        if options.max_total_requests:
            remaining = min(remaining, max(0, options.max_total_requests - (used_requests - 1)))
        per_unit = ContextOptions(
            max_requests=remaining, max_context_units=options.max_context_units,
            accepted_quality_statuses=options.accepted_quality_statuses, mode="unit",
        )
        result = pipeline.extract_unit_with_context(
            primary, neighbors=provider, options=per_unit,
        )
        results.append(result)
        extracted.add(primary.unit_id)
        traces.append({
            "order_index": index, "unit_id": primary.unit_id,
            "context_unit_ids": list(result.context_unit_ids),
            "extracted": True,
        })

    return results, {
        "mode": "queue",
        "order": [unit.unit_id for unit in order],
        "skipped_parent_unit_ids": skipped_parents,
        "traces": traces,
        "used_requests": used_requests,
        "used_context_chars": used_chars,
    }


def _evidence_identity(evidence: Evidence) -> tuple:
    """与单元无关的证据身份：quote + 源块区间。parent 与 child 共享同一段原文时一致。"""
    return (
        evidence.quote,
        tuple(sorted(
            (str(ref.get("block_id")), ref.get("char_start"), ref.get("char_end"))
            for ref in evidence.source_refs
        )),
    )


def _deduplicate_results(results: list[UnitExtractionResult]) -> list[dict[str, Any]]:
    """同一候选 + 同一证据身份只保留一次。

    parent 的正文是 children 的拼接，同时抽取两者会把同一句话绑到两个单元；
    证据 ID 含 unit_id，因此按 ID 去重无效，必须按 quote + 源块区间判断。
    """
    seen: dict[str, str] = {}
    duplicates: list[dict[str, Any]] = []
    for result in results:
        by_id = {item.evidence_id: item for item in result.evidence}
        kept: list[Fact] = []
        for fact in result.facts:
            identities = [
                _evidence_identity(by_id[evidence_id])
                for evidence_id in fact.evidence_ids if evidence_id in by_id
            ]
            if len(identities) != len(fact.evidence_ids):
                kept.append(fact)
                continue
            key = json.dumps(
                {"candidate": fact.candidate.to_dict(), "evidence": sorted(identities)},
                ensure_ascii=False, sort_keys=True,
            )
            if key in seen:
                duplicates.append({
                    "unit_id": result.unit_id, "fact_id": fact.fact_id,
                    "kept_fact_id": seen[key],
                })
                continue
            seen[key] = fact.fact_id
            kept.append(fact)
        result.facts = kept
    return duplicates


def extract_document(
    units: Iterable[ExtractionUnit],
    extractor: AssertionExtractor | None,
    *,
    document_ir: dict[str, Any] | None = None,
    include_numbered_references: bool = True,
    context_options: ContextOptions | None = None,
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
    options = context_options or ContextOptions()
    positions = {unit.unit_id: index for index, unit in enumerate(units)}
    unit_results = []
    queue_info: dict[str, Any] = {"mode": "unit"}
    if pipeline is not None and options.mode == "queue":
        unit_results, queue_info = _extract_queue(units, pipeline, options)
    elif pipeline is not None:
        for unit in units:
            if options.max_requests:
                index = positions[unit.unit_id]
                unit_results.append(pipeline.extract_unit_with_context(
                    unit,
                    neighbors=lambda direction, unit=unit, index=index: _context_units(
                        units, index, unit, direction, options,
                    ),
                    options=options,
                ))
            else:
                unit_results.append(pipeline.extract_unit(unit))
    duplicates = _deduplicate_results(unit_results) if unit_results else []
    if queue_info.get("mode") == "queue":
        queue_info["duplicates"] = duplicates
    rejected_count = sum(len(item.rejected) for item in unit_results)
    return {
        "schema_version": SCHEMA_VERSION, "document_id": document_id,
        "source_content_hashes": sorted({item.source_content_hash for item in units if item.source_content_hash}),
        "extractor": extractor.descriptor() if extractor is not None else None,
        "units": [item.to_dict() for item in unit_results],
        "queue": queue_info,
        "duplicates": duplicates,
        "structural": structural.to_dict(),
        "counts": {
            "unit_count": len(units), "semantic_unit_count": len(unit_results),
            "fact_count": sum(len(item.facts) for item in unit_results),
            "semantic_relation_count": sum(len(item.relations) for item in unit_results),
            "structural_relation_count": len(structural.relations),
            "evidence_count": len({item.evidence_id for item in unit_results for item in item.evidence} | {item.evidence_id for item in structural.evidence}),
            "rejected_candidate_count": rejected_count,
            "structural_diagnostic_count": len(structural.diagnostics),
            "context_request_count": sum(len(item.context_requests) for item in unit_results),
            "context_unit_count": sum(len(item.context_unit_ids) for item in unit_results),
        },
    }
