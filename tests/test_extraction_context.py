from __future__ import annotations

from copy import deepcopy
import hashlib
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hybrid_retrieval.facts import adapt_facts
from knowledge_extraction.base import AssertionExtractor
from knowledge_extraction.evidence import EvidenceBinder, EvidenceBindingError
from knowledge_extraction.models import (
    ContextRequest,
    ExtractionCandidates,
    FactCandidate,
    stable_id,
)
from knowledge_extraction.pipeline import (
    ContextOptions,
    KnowledgeExtractionPipeline,
    extract_document,
)
from knowledge_extraction.units import ExtractionUnit


SECURITY = {"classification": "internal", "allowed_principals": ["group:dev"]}


def unit(unit_id, text, *, parent_id=None, child_ids=(), quality="pass", document_id="doc1"):
    return ExtractionUnit(
        unit_id=unit_id, document_id=document_id, body_text=text,
        parent_id=parent_id, child_ids=list(child_ids),
        metadata={"quality_status": quality},
    )


class ScriptedExtractor(AssertionExtractor):
    """按脚本返回候选；记录被调用的次数与是否带上下文。"""

    extractor_id = "scripted"
    implementation = "test"

    def __init__(self, responses):
        super().__init__()
        self.responses = list(responses)
        self.calls = []

    def extract(self, item):
        self.calls.append(("plain", item.unit_id))
        return self.responses.pop(0) if self.responses else ExtractionCandidates()

    def extract_with_context(self, item, context_units):
        self.calls.append(("context", item.unit_id, [u.unit_id for u in context_units]))
        return self.responses.pop(0) if self.responses else ExtractionCandidates()


def fact_candidate(quote, *, subject="系统", predicate="当前版本", value="2"):
    return FactCandidate(
        fact_type="attribute", subject=subject, predicate=predicate,
        value_raw=value, evidence_quotes=[quote],
    )


def test_context_options_validation():
    assert ContextOptions().max_requests == 0
    with pytest.raises(ValueError, match="max_requests_must_be_nonnegative_integer"):
        ContextOptions(max_requests=-1)
    with pytest.raises(ValueError, match="max_context_units_must_be_nonnegative_integer"):
        ContextOptions(max_context_units=-1)
    with pytest.raises(ValueError, match="accepted_quality_statuses_invalid"):
        ContextOptions(accepted_quality_statuses=("great",))


def test_candidates_accept_optional_context_request_and_reject_unknown_fields():
    parsed = ExtractionCandidates.from_dict({
        "facts": [], "relations": [],
        "need_context": {"direction": "next", "reason": "条件在下一单元"},
    })
    assert parsed.need_context.direction == "next"
    assert ExtractionCandidates.from_dict({"facts": [], "relations": []}).need_context is None
    with pytest.raises(ValueError, match="unknown_fields"):
        ExtractionCandidates.from_dict({"facts": [], "relations": [], "extra": 1})
    with pytest.raises(ValueError, match="direction_must_be_next_prev_or_both"):
        ExtractionCandidates.from_dict({
            "facts": [], "relations": [], "need_context": {"direction": "up", "reason": "x"},
        })


def test_bind_across_resolves_each_quote_to_exactly_one_unit():
    binder = EvidenceBinder()
    primary = unit("u1", "审批时限为 5 个工作日。")
    context = unit("u2", "该期限含法定节假日。")
    bound = binder.bind_across([primary, context], ["审批时限为 5 个工作日。", "该期限含法定节假日。"])
    assert {item.unit_id for item in bound} == {"u1", "u2"}


def test_bind_across_rejects_ambiguous_and_missing_quotes():
    binder = EvidenceBinder()
    primary = unit("u1", "重复出现的句子。")
    context = unit("u2", "重复出现的句子。")
    with pytest.raises(EvidenceBindingError, match="ambiguous_evidence_quote_across_units"):
        binder.bind_across([primary, context], ["重复出现的句子。"])
    with pytest.raises(EvidenceBindingError, match="evidence_quote_not_in_any_unit"):
        binder.bind_across([primary], ["不存在的句子。"])


def test_context_request_grants_neighbor_and_binds_cross_unit_fact():
    primary = unit("u1", "采购金额上限为")
    neighbor = unit("u2", "人民币 50 万元。")
    extractor = ScriptedExtractor([
        ExtractionCandidates(need_context=ContextRequest("next", "数值被切断")),
        ExtractionCandidates(facts=[fact_candidate("人民币 50 万元。", predicate="采购金额上限", value="50 万元")]),
    ])
    pipeline = KnowledgeExtractionPipeline(extractor)
    result = pipeline.extract_unit_with_context(
        primary,
        neighbors=lambda direction: ([neighbor], []),
        options=ContextOptions(max_requests=1),
    )
    assert extractor.calls[0][0] == "plain" and extractor.calls[1][0] == "context"
    assert result.context_unit_ids == ["u2"]
    assert len(result.context_requests) == 1
    assert result.context_requests[0]["granted_unit_ids"] == ["u2"]
    assert len(result.facts) == 1
    fact = result.facts[0]
    # source_unit_ids 由实际绑定的 Evidence 推导：quote 只在上下文单元里，就只声明它。
    assert fact.source_unit_ids == ["u2"]
    # quote 来自上下文单元，Evidence 必须绑到那个单元。
    assert {item.unit_id for item in result.evidence} == {"u2"}


def test_context_gate_skips_parent_child_other_document_and_bad_quality():
    primary = unit("u1", "正文", parent_id="p1", child_ids=["c1"])
    parent = unit("p1", "父正文")
    child = unit("c1", "子正文")
    other_doc = unit("u9", "别的文档", document_id="doc2")
    failed = unit("u8", "质量不过关", quality="fail")
    empty = unit("u7", "   ")
    granted, skipped = [], []
    from knowledge_extraction.pipeline import _context_units
    units = [parent, primary, child, other_doc, failed, empty]
    granted, skipped = _context_units(units, 1, primary, "both", ContextOptions(max_requests=1, max_context_units=5))
    assert granted == []
    reasons = {item["unit_id"]: item["reason"] for item in skipped}
    assert reasons["p1"] == "ancestor_or_descendant_unit"
    assert reasons["c1"] == "ancestor_or_descendant_unit"
    assert reasons["u9"] == "different_document"
    assert reasons["u8"] == "quality_not_accepted"
    assert reasons["u7"] == "empty_body_text"


def test_context_budget_denies_second_request_and_records_it():
    primary = unit("u1", "正文")
    neighbor = unit("u2", "下文")
    extractor = ScriptedExtractor([
        ExtractionCandidates(need_context=ContextRequest("next", "第一次申请")),
        ExtractionCandidates(need_context=ContextRequest("next", "第二次申请")),
    ])
    result = KnowledgeExtractionPipeline(extractor).extract_unit_with_context(
        primary, neighbors=lambda direction: ([neighbor], []),
        options=ContextOptions(max_requests=1),
    )
    assert len(result.context_requests) == 2
    assert result.context_requests[1]["denied"] == "context_request_budget_exhausted"
    assert result.context_requests[1]["granted_unit_ids"] == []


def test_no_eligible_context_unit_stops_without_second_call():
    primary = unit("u1", "正文")
    extractor = ScriptedExtractor([
        ExtractionCandidates(need_context=ContextRequest("next", "没有可用邻居")),
    ])
    result = KnowledgeExtractionPipeline(extractor).extract_unit_with_context(
        primary, neighbors=lambda direction: ([], [{"unit_id": "u2", "reason": "quality_not_accepted"}]),
        options=ContextOptions(max_requests=2),
    )
    assert result.context_requests[0]["denied"] == "no_eligible_context_unit"
    assert len(extractor.calls) == 1


def test_disabled_context_keeps_single_unit_behavior_and_stable_fact_id():
    target = unit("u1", "系统当前版本为 2。")
    extractor = ScriptedExtractor([
        ExtractionCandidates(facts=[fact_candidate("系统当前版本为 2。")]),
    ])
    result = extract_document([target], extractor)
    fact = result["units"][0]["facts"][0]
    expected = stable_id("fact_", {
        "document_id": "doc1", "unit_id": "u1",
        "candidate": fact_candidate("系统当前版本为 2。").to_dict(),
        "evidence_ids": [result["units"][0]["evidence"][0]["evidence_id"]],
        "extractor_id": "scripted", "profile_id": "open-generic-v1",
    })
    assert fact["fact_id"] == expected
    assert result["counts"]["context_request_count"] == 0


def test_extract_document_counts_context_usage():
    units = [unit("u1", "采购金额上限为"), unit("u2", "人民币 50 万元。")]
    extractor = ScriptedExtractor([
        ExtractionCandidates(need_context=ContextRequest("next", "被切断")),
        ExtractionCandidates(facts=[fact_candidate("人民币 50 万元。", predicate="上限", value="50 万元")]),
        ExtractionCandidates(),
    ])
    result = extract_document(units, extractor, context_options=ContextOptions(max_requests=1))
    assert result["counts"]["context_request_count"] >= 1
    assert result["counts"]["context_unit_count"] >= 1


def _source_record(unit_id, body, *, quality="pass", security=None):
    return {
        "schema_version": "retrieval-unit.v1", "unit_id": unit_id, "source_chunk_id": unit_id,
        "document_id": "doc1", "parent_id": "parent:doc1", "body_text": body,
        "context_prefix": "第一章", "title_path": ["第一章"], "clause_path": [],
        "source_refs": [{"block_id": f"b:{unit_id}", "page_number": 1}], "native_refs": [],
        "page_numbers": [1], "security": deepcopy(security or SECURITY),
        "quality_status": quality, "quality": {"status": quality},
        "content_kinds": ["text"], "asset_refs": [], "provenance": {"producer": "chapter_tree"},
    }


def _evidence_row(evidence_id, unit_id, body, quote):
    start = body.index(quote)
    return {
        "schema_version": "knowledge-extraction.v1", "evidence_id": evidence_id,
        "document_id": "doc1", "unit_id": unit_id,
        "unit_content_hash": hashlib.sha256(body.encode("utf-8")).hexdigest(),
        "quote": quote, "body_start": start, "body_end": start + len(quote),
        "source_refs": [{"block_id": f"b:{unit_id}", "page_number": 1}],
    }


def test_adapt_facts_supports_multiple_source_units():
    body_a, body_b = "采购金额上限为", "人民币 50 万元。"
    units = [_source_record("u1", body_a), _source_record("u2", body_b)]
    evidence = [
        _evidence_row("ev_a", "u1", body_a, body_a),
        _evidence_row("ev_b", "u2", body_b, body_b),
    ]
    fact = {
        "schema_version": "knowledge-extraction.v1", "fact_id": "fact1", "document_id": "doc1",
        "fact_type": "attribute", "subject": "采购", "predicate": "金额上限",
        "object_text": None, "value_raw": "50 万元", "value_normalized": None, "value_unit": "元",
        "qualifiers": [], "source_unit_ids": ["u1", "u2"],
        "evidence_ids": ["ev_a", "ev_b"], "extractor_id": "test", "profile_id": "p1",
        "status": "source_verified",
    }
    rows = adapt_facts([fact], evidence, units, [])
    assert len(rows) == 1
    row = rows[0]
    assert row["source_unit_ids"] == ["u1", "u2"]
    assert set(row["source_unit_content_hashes"]) == {"u1", "u2"}
    assert row["source_unit_id"] == "u1"
    assert row["source_evidence_ids"] == ["ev_a", "ev_b"]


def test_adapt_facts_rejects_security_mismatch_and_undeclared_evidence_unit():
    body_a, body_b = "采购金额上限为", "人民币 50 万元。"
    units = [
        _source_record("u1", body_a),
        _source_record("u2", body_b, security={"classification": "secret", "allowed_principals": ["group:other"]}),
    ]
    evidence = [_evidence_row("ev_a", "u1", body_a, body_a), _evidence_row("ev_b", "u2", body_b, body_b)]
    base_fact = {
        "schema_version": "knowledge-extraction.v1", "fact_id": "fact1", "document_id": "doc1",
        "fact_type": "attribute", "subject": "采购", "predicate": "金额上限",
        "object_text": None, "value_raw": "50 万元", "value_normalized": None, "value_unit": None,
        "qualifiers": [], "source_unit_ids": ["u1", "u2"], "evidence_ids": ["ev_a", "ev_b"],
        "extractor_id": "test", "profile_id": "p1", "status": "source_verified",
    }
    with pytest.raises(ValueError, match="fact_sources_security_mismatch"):
        adapt_facts([base_fact], evidence, units, [])

    undeclared = dict(base_fact, source_unit_ids=["u1"])
    with pytest.raises(ValueError, match="fact_evidence_unit_not_declared_as_source"):
        adapt_facts([undeclared], evidence, units, [])
