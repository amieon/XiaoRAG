from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from online import (
    EVIDENCE_SOURCES,
    ROUTING_MODES,
    EvidenceTaskService,
    build_query_plan,
)
from online.planner import retrieval_call_upper_bound


SECURITY = {"classification": "internal", "allowed_principals": ["group:dev"]}


class FakeSession:
    def __init__(self, units, *, manifest=None, responder=None):
        self.units_by_id = {unit["unit_id"]: unit for unit in units}
        self.local_manifest = manifest or {}
        self.responder = responder
        self.calls = []

    def search(self, query, **options):
        self.calls.append((query, deepcopy(options)))
        allowed = set(options["allowed_unit_ids"])
        ids = sorted(allowed) if self.responder is None else [
            item for item in self.responder(query, options) if item in allowed
        ]
        return [
            {"unit_id": uid, "mode": "fake", "rank": rank, "score": 1.0 / rank}
            for rank, uid in enumerate(ids, 1)
        ]


def unit(uid, text, *, document_id="doc1", principal="group:dev", quality="pass"):
    return {
        "schema_version": "retrieval-unit.v1", "unit_id": uid, "document_id": document_id,
        "parent_id": f"parent:{document_id}", "embedding_text": text, "body_text": text,
        "context_prefix": "", "title_path": ["第一章"], "clause_path": [],
        "source_refs": [{"block_id": f"block:{uid}", "page_number": 1}],
        "page_numbers": [1], "security": {"classification": "internal", "allowed_principals": [principal]},
        "quality_status": quality, "asset_refs": [],
    }


def fact(fid, source_unit_id, subject, predicate, value, *, document_id="doc1", principal="group:dev"):
    text = f"事实类型：attribute\n主体：{subject}\n谓词：{predicate}\n值：{value}"
    return {
        "schema_version": "retrieval-fact.v1", "unit_id": fid, "fact_id": fid,
        "document_id": document_id, "parent_id": f"parent:{document_id}",
        "source_unit_id": source_unit_id, "embedding_text": text, "body_text": text,
        "context_prefix": "", "title_path": ["第一章"], "clause_path": [],
        "source_refs": [{"block_id": f"block:{source_unit_id}", "page_number": 1}],
        "page_numbers": [1],
        "security": {"classification": "internal", "allowed_principals": [principal]},
        "quality_status": "pass", "asset_refs": [],
        "derivation": "derived_fact_text_not_original_body",
        "source_evidence_ids": ["ev_src"],
        "source_evidence": [{"evidence_id": "ev_src", "quote": "原文片段"}],
        "fact_type": "attribute", "subject": subject, "predicate": predicate,
        "value_raw": str(value), "value_normalized": None, "object_text": None,
        "value_unit": None, "qualifiers": [], "extractor_id": "test", "profile_id": "p1",
    }


def service(units_session, facts_session, **options):
    return EvidenceTaskService(
        {"knowledge_units": units_session, "facts": facts_session},
        index_id="sha256:test", evidence_source="routed", **options,
    )


def plan(task_type, groups, **limits):
    return build_query_plan(
        "问题", task_type=task_type, evidence_groups=groups,
        limits={"top_k": 5, "candidate_k": 5, "max_refill_rounds": 0, **limits},
    )


def test_routed_is_a_valid_evidence_source_and_modes_are_declared():
    assert EVIDENCE_SOURCES == {"knowledge_units", "facts", "routed"}
    assert ROUTING_MODES == {"routed", "always_units", "always_facts", "random"}


def test_simple_fact_routes_to_facts_and_records_the_decision():
    units = FakeSession([unit("u1", "原文段落")])
    facts = FakeSession([fact("f1", "u1", "系统", "当前版本", "2")], manifest={"evidence_source": "facts"})
    result = service(units, facts).build_task_context(
        plan("simple_fact", [{"group_id": "g1", "query": "当前版本"}]), principals=["group:dev"],
    )
    routing = result["evidence_groups"][0]["routing"]
    assert routing["source"] == "facts"
    assert routing["reason"] == "task_type_route:simple_fact"
    assert routing["fallback"] == "knowledge_units"
    assert routing["sources_used"] == ["facts"]
    assert result["evidence"][0]["record_type"] == "fact"
    assert result["evidence_sources"] == ["facts"]
    assert result["routing"]["mode"] == "routed"
    assert units.calls == []


def test_semantic_question_routes_to_knowledge_units_without_fallback():
    units = FakeSession([unit("u1", "原文段落")])
    facts = FakeSession([fact("f1", "u1", "系统", "当前版本", "2")], manifest={"evidence_source": "facts"})
    result = service(units, facts).build_task_context(
        plan("semantic", [{"group_id": "g1", "query": "如何更新"}]), principals=["group:dev"],
    )
    routing = result["evidence_groups"][0]["routing"]
    assert routing["source"] == "knowledge_units"
    assert routing["fallback"] is None
    assert facts.calls == []


def test_table_group_never_uses_facts_even_in_always_facts_mode():
    units = FakeSession([unit("u1", "表格正文")])
    facts = FakeSession([fact("f1", "u1", "系统", "当前版本", "2")], manifest={"evidence_source": "facts"})
    result = service(units, facts, routing={"mode": "always_facts"}).build_task_context(
        plan("table", [{"group_id": "g1", "query": "表格"}]), principals=["group:dev"],
    )
    routing = result["evidence_groups"][0]["routing"]
    assert routing["source"] == "knowledge_units"
    assert "hard_constraint_table_requires_knowledge_units" in routing["reason"]
    assert facts.calls == []


def test_plan_validation_rejects_facts_for_table_and_mixed_comparison_sources():
    with pytest.raises(ValueError, match="table_group_requires_knowledge_units"):
        plan("table", [{"group_id": "g1", "query": "表", "evidence_source": "facts"}])
    with pytest.raises(ValueError, match="comparison_groups_require_single_evidence_source"):
        plan("comparison", [
            {"group_id": "a", "query": "A", "evidence_source": "facts"},
            {"group_id": "b", "query": "B", "evidence_source": "knowledge_units"},
        ])


def test_multi_hop_group_inherits_the_dependency_source():
    units = FakeSession([unit("u1", "原文段落")])
    facts = FakeSession([fact("f1", "u1", "系统", "当前版本", "2")], manifest={"evidence_source": "facts"})
    result = service(units, facts).build_task_context(
        plan("multi_hop", [
            {"group_id": "g1", "query": "前置", "evidence_source": "facts"},
            {"group_id": "g2", "query": "后续", "depends_on": ["g1"]},
        ]),
        principals=["group:dev"],
    )
    routing = {row["group_id"]: row["routing"] for row in result["evidence_groups"]}
    assert routing["g1"]["source"] == "facts"
    assert routing["g2"]["source"] == "facts"
    assert routing["g2"]["reason"] == "inherited_from_dependency"


def test_fallback_switches_source_when_facts_cannot_cover_the_group():
    units = FakeSession([unit("u1", "原文段落")])
    # 事实索引存在但该问题没有对应事实：这是 routed 回退最常见的情形。
    facts = FakeSession(
        [fact("f1", "u9", "其他对象", "其他属性", "x")],
        manifest={"evidence_source": "facts"}, responder=lambda query, options: [],
    )
    result = service(units, facts).build_task_context(
        plan("simple_fact", [{"group_id": "g1", "query": "当前版本"}]), principals=["group:dev"],
    )
    routing = result["evidence_groups"][0]["routing"]
    assert routing["fallback_used"] is True
    assert routing["fallback_reason"] == "primary_source_not_covered"
    assert routing["sources_used"] == ["facts", "knowledge_units"]
    assert result["status"] == "sufficient"
    assert result["evidence_sources"] == ["knowledge_units"]


def test_permission_gap_does_not_trigger_fallback():
    units = FakeSession([unit("u1", "原文", principal="group:other")])
    facts = FakeSession(
        [fact("f1", "u1", "系统", "当前版本", "2", principal="group:other")],
        manifest={"evidence_source": "facts"},
    )
    result = service(units, facts).build_task_context(
        plan("simple_fact", [{"group_id": "g1", "query": "当前版本"}]), principals=["group:dev"],
    )
    routing = result["evidence_groups"][0]["routing"]
    assert routing["fallback_used"] is False
    assert result["gaps"][0]["reason"] == "no_permission_and_quality_eligible_candidates"
    assert units.calls == [] and facts.calls == []


def test_cross_source_views_of_the_same_source_unit_count_once():
    units = FakeSession([unit("u1", "原文段落")])
    facts = FakeSession([fact("f1", "u1", "系统", "当前版本", "2")], manifest={"evidence_source": "facts"})
    result = service(units, facts).build_task_context(
        plan("simple_fact", [{"group_id": "g1", "query": "当前版本", "min_evidence_count": 2}]),
        principals=["group:dev"],
    )
    # fact 与其源单元是同一段原文的两种视图，不能算两条独立证据。
    assert result["evidence_groups"][0]["accepted_evidence_count"] == 2
    assert result["evidence_groups"][0]["retrieval_covered"] is False
    fact_row = next(row for row in result["evidence"] if row["record_type"] == "fact")
    unit_row = next(row for row in result["evidence"] if row["record_type"] != "fact")
    assert fact_row["same_source_unit_as"] == [unit_row["evidence_id"]]
    assert unit_row["same_source_unit_as"] == [fact_row["evidence_id"]]


def test_routing_modes_are_deterministic_and_configurable():
    units = FakeSession([unit("u1", "原文段落")])
    facts = FakeSession([fact("f1", "u1", "系统", "当前版本", "2")], manifest={"evidence_source": "facts"})
    query = plan("simple_fact", [{"group_id": "g1", "query": "当前版本"}])

    always_units = service(units, facts, routing={"mode": "always_units"}).build_task_context(
        query, principals=["group:dev"],
    )
    assert always_units["evidence_groups"][0]["routing"]["source"] == "knowledge_units"
    assert always_units["evidence_groups"][0]["routing"]["fallback"] is None

    first = service(units, facts, routing={"mode": "random", "random_seed": 7}).build_task_context(
        query, principals=["group:dev"],
    )
    second = service(units, facts, routing={"mode": "random", "random_seed": 7}).build_task_context(
        query, principals=["group:dev"],
    )
    assert first["evidence_groups"][0]["routing"]["source"] == second["evidence_groups"][0]["routing"]["source"]

    no_fallback = service(units, facts, routing={"allow_fallback": False}).build_task_context(
        query, principals=["group:dev"],
    )
    assert no_fallback["evidence_groups"][0]["routing"]["fallback"] is None


def test_routed_requires_a_session_mapping_and_valid_configuration():
    units = FakeSession([unit("u1", "原文")])
    with pytest.raises(ValueError, match="routed_requires_session_mapping"):
        EvidenceTaskService(units, index_id="i", evidence_source="routed")
    with pytest.raises(ValueError, match="routing_mode_must_be"):
        EvidenceTaskService(
            {"knowledge_units": units}, index_id="i", evidence_source="routed",
            routing={"mode": "sometimes"},
        )
    with pytest.raises(ValueError, match="routing_allow_fallback_must_be_boolean"):
        EvidenceTaskService(
            {"knowledge_units": units}, index_id="i", evidence_source="routed",
            routing={"allow_fallback": "yes"},
        )
    with pytest.raises(ValueError, match="evidence_source_does_not_match_index_manifest"):
        EvidenceTaskService(
            {"facts": FakeSession([fact("f1", "u1", "系统", "版本", "2")], manifest={"evidence_source": "knowledge_units"})},
            index_id="i", evidence_source="routed",
        )


def test_retrieval_call_upper_bound_doubles_groups_that_may_fall_back():
    simple = plan("simple_fact", [{"group_id": "g1", "query": "字段"}])
    semantic = plan("semantic", [{"group_id": "g1", "query": "语义"}])
    assert retrieval_call_upper_bound(simple) == 2
    assert retrieval_call_upper_bound(semantic) == 1
    explicit = plan("simple_fact", [{"group_id": "g1", "query": "字段", "evidence_source": "knowledge_units"}])
    assert retrieval_call_upper_bound(explicit) == 1
