from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from online import (
    CONFLICT_SCHEMA,
    EvidenceTaskService,
    build_query_plan,
    detect_conflicts,
    evidence_prompt_view,
)


def text_row(evidence_id, text, *, document_id="doc1", page=1, quality="pass"):
    return {
        "evidence_id": evidence_id,
        "document_id": document_id,
        "unit_id": f"unit:{evidence_id}",
        "parent_id": "parent:1",
        "record_type": "text",
        "evidence_origin": "original_document_text",
        "body_text": text,
        "context_prefix": "",
        "page_numbers": [page],
        "source_refs": [{"block_id": f"block:{evidence_id}", "page_number": page}],
        "quality_status": quality,
    }


def fact_row(evidence_id, subject, predicate, value, *, document_id="doc1", page=1):
    return {
        "evidence_id": evidence_id,
        "document_id": document_id,
        "unit_id": f"fact:{evidence_id}",
        "record_type": "fact",
        "evidence_origin": "derived_fact_text",
        "body_text": f"事实类型：attribute\n主体：{subject}\n谓词：{predicate}\n值：{value}",
        "subject": subject,
        "predicate": predicate,
        "value_raw": str(value),
        "page_numbers": [page],
        "source_refs": [{"block_id": f"block:{evidence_id}", "page_number": page}],
        "quality_status": "pass",
    }


def test_fact_conflicts_are_deterministic_and_keep_every_value():
    rows = [
        fact_row("ev_a", "系统", "当前版本", "2", document_id="doc1", page=3),
        fact_row("ev_b", "系统", "当前版本", "3", document_id="doc2", page=7),
        fact_row("ev_c", "系统", "支持平台", "Linux"),
    ]
    result = detect_conflicts(rows, evidence_source="facts")
    assert result["conflict_detection"] == "structured_fact_fields_and_explicit_key_value_lines"
    assert result["conflict_policy"] == "retain_all_values_no_silent_selection"
    assert len(result["conflicts"]) == 1
    conflict = result["conflicts"][0]
    assert conflict["schema_version"] == CONFLICT_SCHEMA
    assert conflict["type"] == "fact_value_conflict"
    assert conflict["confidence"] == "deterministic"
    assert conflict["subject"] == "系统" and conflict["predicate"] == "当前版本"
    assert conflict["distinct_value_count"] == 2
    assert conflict["resolution"] == "not_resolved_retain_all_values"
    assert conflict["evidence_ids"] == ["ev_a", "ev_b"]
    assert [value["normalized"] for value in conflict["values"]] == ["2", "3"]
    assert conflict["values"][0]["document_ids"] == ["doc1"]
    assert conflict["values"][1]["page_numbers"] == [7]


def test_equivalent_values_after_normalization_are_not_conflicts():
    rows = [
        fact_row("ev_a", "系统", "当前版本", "2"),
        fact_row("ev_b", "系统", "当前版本", "２ "),
        fact_row("ev_c", "系统", "当前版本", "2。"),
    ]
    assert detect_conflicts(rows, evidence_source="facts")["conflicts"] == []


def test_explicit_key_value_conflicts_need_two_independent_evidence_rows():
    rows = [
        text_row("ev_a", "第一条\n当前版本：2\n负责人：张三"),
        text_row("ev_b", "第二条\n当前版本：3\n负责人：李四"),
    ]
    result = detect_conflicts(rows, evidence_source="knowledge_units")
    assert result["conflict_detection"] == "explicit_key_value_lines_only"
    subjects = {conflict["subject"] for conflict in result["conflicts"]}
    assert subjects == {"当前版本", "负责人"}
    assert all(conflict["confidence"] == "candidate" for conflict in result["conflicts"])
    assert all(
        conflict["review"] == "requires_version_or_effective_time_check"
        for conflict in result["conflicts"]
    )


def test_same_row_repeated_keys_are_treated_as_enumeration_not_conflict():
    rows = [text_row("ev_a", "编号：1\n编号：2\n编号：3")]
    assert detect_conflicts(rows, evidence_source="knowledge_units")["conflicts"] == []


def test_derived_fact_rows_are_not_scanned_as_key_value_text():
    rows = [
        fact_row("ev_a", "系统", "当前版本", "2"),
        fact_row("ev_b", "系统", "当前版本", "3"),
    ]
    result = detect_conflicts(rows, evidence_source="facts")
    assert [conflict["type"] for conflict in result["conflicts"]] == ["fact_value_conflict"]


def test_input_rows_are_not_mutated_by_detection():
    rows = [text_row("ev_a", "当前版本：2"), text_row("ev_b", "当前版本：3")]
    before = deepcopy(rows)
    detect_conflicts(rows, evidence_source="knowledge_units")
    assert rows == before


class FakeSession:
    def __init__(self, units):
        self.units_by_id = {unit["unit_id"]: unit for unit in units}
        self.calls = []

    def search(self, query, **options):
        self.calls.append((query, deepcopy(options)))
        allowed = set(options["allowed_unit_ids"])
        return [
            {"unit_id": uid, "mode": "fake", "rank": rank, "score": 1.0 / rank}
            for rank, uid in enumerate(sorted(allowed), 1)
        ]


def unit(uid, text, *, document_id="doc1", page=1):
    return {
        "schema_version": "retrieval-unit.v1",
        "unit_id": uid,
        "document_id": document_id,
        "parent_id": f"parent:{document_id}",
        "embedding_text": text,
        "body_text": text,
        "context_prefix": "",
        "title_path": ["第一章"],
        "clause_path": [],
        "source_refs": [{"block_id": f"block:{uid}", "page_number": page}],
        "page_numbers": [page],
        "security": {"classification": "internal", "allowed_principals": ["group:dev"]},
        "quality_status": "pass",
        "asset_refs": [],
    }


def test_task_context_reports_conflicts_and_switches_answer_policy():
    units = [
        unit("u1", "第一条\n当前版本：2", page=1),
        unit("u2", "第二条\n当前版本：3", document_id="doc2", page=5),
    ]
    service = EvidenceTaskService(FakeSession(units), index_id="sha256:test")
    result = service.build_task_context(build_query_plan("当前版本是多少"), principals=["group:dev"])

    assert result["status"] == "sufficient"
    assert len(result["conflicts"]) == 1
    conflict = result["conflicts"][0]
    assert conflict["subject"] == "当前版本"
    assert conflict["document_ids"] == ["doc1", "doc2"]
    assert result["conflict_policy"] == "retain_all_values_no_silent_selection"
    assert result["answer_policy"] == "answer_with_conflict_notice_do_not_silently_choose"
    # 冲突不减少证据，也不改变覆盖判定。
    assert len(result["evidence"]) == 2
    assert result["coverage"]["context_covered_group_count"] == 1


def test_task_context_without_conflicts_keeps_previous_answer_policy():
    service = EvidenceTaskService(FakeSession([unit("u1", "系统支持增量更新。")]), index_id="sha256:test")
    result = service.build_task_context(build_query_plan("如何更新"), principals=["group:dev"])
    assert result["conflicts"] == []
    assert result["answer_policy"] == "answer_from_task_context_evidence_only"


def test_prompt_view_drops_conflicts_whose_evidence_was_cut_by_budget():
    context = {
        "evidence_source": "knowledge_units",
        "evidence": [
            text_row("ev_a", "当前版本：2"),
            text_row("ev_b", "当前版本：3"),
        ],
        "conflicts": detect_conflicts(
            [text_row("ev_a", "当前版本：2"), text_row("ev_b", "当前版本：3")],
            evidence_source="knowledge_units",
        )["conflicts"],
    }
    # 预算只够保留一条紧凑模型证据（按真实 JSON 字符成本计）：冲突无法被完整引用，必须从提示中移除。
    import json
    from online.context_views import model_evidence_row

    probe = evidence_prompt_view([context], max_chars=10000)
    one_cost = len(json.dumps(model_evidence_row(probe["evidence"][0]), ensure_ascii=False)) + 2
    view = evidence_prompt_view([context], max_chars=one_cost)
    assert [row["evidence_id"] for row in view["evidence"]] == ["ev_a"]
    assert view["conflicts"] == []
    assert view["omitted_evidence_ids"] == ["ev_b"]
