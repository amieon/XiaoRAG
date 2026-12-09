from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from online import EvidenceTaskService, build_query_plan
from online.planner import retrieval_call_upper_bound


SECURITY = {"classification": "internal", "allowed_principals": ["group:dev"]}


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


def unit(uid, text, title_path, *, document_id="doc1"):
    return {
        "schema_version": "retrieval-unit.v1", "unit_id": uid, "document_id": document_id,
        "parent_id": f"parent:{document_id}", "embedding_text": text, "body_text": text,
        "context_prefix": " > ".join(title_path), "title_path": list(title_path),
        "clause_path": [], "source_refs": [{"block_id": f"block:{uid}", "page_number": 1}],
        "page_numbers": [1], "security": deepcopy(SECURITY),
        "quality_status": "pass", "asset_refs": [],
    }


def service(units, **options):
    return EvidenceTaskService(
        FakeSession(units), index_id="sha256:test", evidence_source="knowledge_units", **options,
    )


def plan(groups, **kwargs):
    return build_query_plan(
        "问题", task_type="semantic", evidence_groups=groups,
        limits={"top_k": 5, "candidate_k": 5, "max_refill_rounds": 0}, **kwargs,
    )


def test_title_paths_are_validated_and_normalized():
    parsed = build_query_plan("问题", title_paths=[["  第一章  ", "1.2 范围"]])
    assert parsed["title_paths"] == [["第一章", "1.2 范围"]]
    with pytest.raises(ValueError, match="requires_nonempty_segment"):
        build_query_plan("问题", title_paths=[["  "]])
    with pytest.raises(ValueError, match="requires_nonempty_path"):
        build_query_plan("问题", title_paths=[[]])
    with pytest.raises(ValueError, match="requires_at_most_8_paths"):
        build_query_plan("问题", title_paths=[[f"第{index}章"] for index in range(9)])


def test_group_scope_must_stay_inside_plan_scope():
    with pytest.raises(ValueError, match="evidence_group_title_scope_escapes_query_plan"):
        build_query_plan(
            "问题", title_paths=[["第一章"]],
            evidence_groups=[{"group_id": "g1", "query": "q", "title_paths": [["第二章"]]}],
        )
    inside = build_query_plan(
        "问题", title_paths=[["第一章"]],
        evidence_groups=[{"group_id": "g1", "query": "q", "title_paths": [["第一章", "1.2 范围"]]}],
    )
    assert inside["evidence_groups"][0]["title_paths"] == [["第一章", "1.2 范围"]]


def test_scope_limits_candidates_to_the_chapter_and_its_subsections():
    units = [
        unit("u1", "第一章正文", ["第一章"]),
        unit("u2", "子节正文", ["第一章", "1.2 范围"]),
        unit("u3", "第二章正文", ["第二章"]),
    ]
    result = service(units).build_task_context(
        plan([{"group_id": "g1", "query": "q"}], title_paths=[["第一章"]]),
        principals=["group:dev"],
    )
    assert {row["unit_id"] for row in result["evidence"]} == {"u1", "u2"}
    scope = result["evidence_groups"][0]["routing"]["chapter_scope"]
    assert scope["title_paths"] == [["第一章"]]
    assert scope["fallback_used"] is False
    assert result["evidence_groups"][0]["search_attempts"][0]["scoped"] is True


def test_group_scope_overrides_plan_scope():
    units = [
        unit("u1", "第一章正文", ["第一章"]),
        unit("u2", "子节正文", ["第一章", "1.2 范围"]),
    ]
    result = service(units).build_task_context(
        plan(
            [{"group_id": "g1", "query": "q", "title_paths": [["第一章", "1.2 范围"]]}],
            title_paths=[["第一章"]],
        ),
        principals=["group:dev"],
    )
    assert {row["unit_id"] for row in result["evidence"]} == {"u2"}


def test_scope_falls_back_to_global_when_nothing_matches():
    units = [unit("u1", "第二章正文", ["第二章"])]
    result = service(units).build_task_context(
        plan([{"group_id": "g1", "query": "q"}], title_paths=[["第一章"]]),
        principals=["group:dev"],
    )
    scope = result["evidence_groups"][0]["routing"]["chapter_scope"]
    assert scope["fallback_used"] is True
    assert scope["fallback_reason"] == "chapter_scope_not_covered"
    assert result["status"] == "sufficient"
    assert {row["unit_id"] for row in result["evidence"]} == {"u1"}
    assert any(
        attempt["scoped"] is False
        for attempt in result["evidence_groups"][0]["search_attempts"]
    )


def test_scope_fallback_can_be_disabled_and_reports_the_gap_reason():
    units = [unit("u1", "第二章正文", ["第二章"])]
    result = service(units, routing={"chapter_scope_fallback": False}).build_task_context(
        plan([{"group_id": "g1", "query": "q"}], title_paths=[["第一章"]]),
        principals=["group:dev"],
    )
    assert result["evidence"] == []
    assert result["gaps"][0]["reason"] == "chapter_scope_excluded_all_candidates"


def test_chapter_scope_can_be_disabled_entirely():
    units = [unit("u1", "第二章正文", ["第二章"])]
    result = service(units, routing={"chapter_scope": False}).build_task_context(
        plan([{"group_id": "g1", "query": "q"}], title_paths=[["第一章"]]),
        principals=["group:dev"],
    )
    assert result["status"] == "sufficient"
    assert result["evidence_groups"][0]["routing"]["chapter_scope"]["title_paths"] == []


def test_units_without_title_path_are_excluded_by_scope_but_reachable_by_fallback():
    units = [{
        "schema_version": "retrieval-unit.v1", "unit_id": "u1", "document_id": "doc1",
        "parent_id": "parent:doc1", "embedding_text": "正文", "body_text": "正文",
        "context_prefix": "", "title_path": [], "clause_path": [],
        "source_refs": [{"block_id": "b1", "page_number": 1}], "page_numbers": [1],
        "security": deepcopy(SECURITY), "quality_status": "pass", "asset_refs": [],
    }]
    result = service(units).build_task_context(
        plan([{"group_id": "g1", "query": "q"}], title_paths=[["第一章"]]),
        principals=["group:dev"],
    )
    assert result["evidence_groups"][0]["routing"]["chapter_scope"]["fallback_used"] is True


def test_retrieval_call_upper_bound_accounts_for_scope_and_source_fallback():
    scoped = plan([{"group_id": "g1", "query": "q"}], title_paths=[["第一章"]])
    plain = plan([{"group_id": "g1", "query": "q"}])
    assert retrieval_call_upper_bound(plain, allow_source_fallback=False, allow_scope_fallback=False) == 1
    assert retrieval_call_upper_bound(plain, allow_source_fallback=False) == 1
    assert retrieval_call_upper_bound(scoped, allow_source_fallback=False) == 2
    assert retrieval_call_upper_bound(scoped, allow_source_fallback=False, allow_scope_fallback=False) == 1
