from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from online import EvidenceTaskService, build_query_plan


SECURITY = {"classification": "internal", "allowed_principals": ["group:dev"]}
OTHER = {"classification": "internal", "allowed_principals": ["group:other"]}


class FakeSession:
    def __init__(self, units, parents=()):
        self.units_by_id = {unit["unit_id"]: unit for unit in units}
        self.parents_by_id = {row["parent_id"]: row for row in parents}
        self.calls = []

    def search(self, query, **options):
        self.calls.append((query, deepcopy(options)))
        allowed = set(options["allowed_unit_ids"])
        top_k = options.get("top_k") or len(allowed)
        return [
            {"unit_id": uid, "mode": "fake", "rank": rank, "score": 1.0 / rank}
            for rank, uid in enumerate(sorted(allowed)[:top_k], 1)
        ]


def child(uid, text, *, parent_id="p1", title_path=("第一章",), security=None,
          quality="pass", split_reasons=("cdc",)):
    return {
        "schema_version": "retrieval-unit.v1", "unit_id": uid, "document_id": "doc1",
        "parent_id": parent_id, "embedding_text": text, "body_text": text,
        "context_prefix": "第一章", "title_path": list(title_path), "clause_path": [],
        "source_refs": [{"block_id": f"block:{uid}", "page_number": 1}],
        "page_numbers": [1], "security": deepcopy(security or SECURITY),
        "quality_status": quality, "asset_refs": [], "split_reasons": list(split_reasons),
    }


def parent(pid, text, child_ids):
    return {
        "schema_version": "retrieval-parent.v1", "parent_id": pid, "document_id": "doc1",
        "body_text": text, "context_prefix": "第一章", "title_path": ["第一章"],
        "clause_path": [], "source_refs": [{"block_id": "block:p", "page_number": 1}],
        "page_numbers": [1], "security": deepcopy(SECURITY), "quality_status": "pass",
        "child_ids": list(child_ids),
    }


def plan(groups, title_paths=None, **limits):
    return build_query_plan(
        "问题", task_type="semantic", evidence_groups=groups, title_paths=title_paths,
        limits={"top_k": 5, "candidate_k": 5, "max_refill_rounds": 0, **limits},
    )


def service(units, parents=(), **options):
    return EvidenceTaskService(
        FakeSession(units, parents), index_id="sha256:test",
        evidence_source="knowledge_units", **options,
    )


def test_invalid_expansion_configuration_is_rejected():
    units = [child("c1", "正文")]
    with pytest.raises(ValueError, match="parent_expansion_must_be_off_fallback_or_always"):
        service(units, routing={"parent_expansion": "sometimes"})
    with pytest.raises(ValueError, match="parent_expansion_neighbors_must_be_nonnegative_integer"):
        service(units, routing={"parent_expansion_neighbors": -1})


def test_covered_group_gets_no_expansion_in_fallback_mode():
    units = [child("c1", "第一段"), child("c2", "第二段")]
    parents = [parent("p1", "第一段\n第二段", ["c1", "c2"])]
    result = service(units, parents).build_task_context(
        plan([{"group_id": "g1", "query": "q"}]), principals=["group:dev"],
    )
    assert result["expansion"]["added_count"] == 0
    assert result["evidence_groups"][0]["expanded_evidence_ids"] == []
    assert result["status"] == "sufficient"


def test_uncovered_group_expands_to_siblings_then_parent_without_counting_coverage():
    units = [child("c1", "条件："), child("c2", "结论：金额 50 万元")]
    parents = [parent("p1", "条件：\n结论：金额 50 万元", ["c1", "c2"])]
    result = service(units, parents).build_task_context(
        plan([{"group_id": "g1", "query": "q", "min_evidence_count": 3}], top_k=1),
        principals=["group:dev"],
    )
    expanded = [row for row in result["evidence"] if row["derivation"] == "expanded_parent_context"]
    assert {row["expansion_kind"] for row in expanded} == {"sibling", "parent"}
    assert all(row["expanded_from"] for row in expanded)
    # 扩展材料不计入覆盖：仍然只算一条独立证据，必选组未覆盖即 insufficient。
    assert result["evidence_groups"][0]["retrieval_covered"] is False
    assert result["status"] == "insufficient"


def test_always_mode_expands_even_when_covered():
    units = [child("c1", "第一段"), child("c2", "第二段")]
    parents = [parent("p1", "第一段\n第二段", ["c1", "c2"])]
    result = service(units, parents, routing={"parent_expansion": "always"}).build_task_context(
        plan([{"group_id": "g1", "query": "q"}]), principals=["group:dev"],
    )
    assert result["expansion"]["added_count"] >= 1
    assert result["status"] == "sufficient"


def test_off_mode_never_expands():
    units = [child("c1", "第一段"), child("c2", "第二段")]
    parents = [parent("p1", "全文", ["c1", "c2"])]
    result = service(units, parents, routing={"parent_expansion": "off"}).build_task_context(
        plan([{"group_id": "g1", "query": "q", "min_evidence_count": 2}]),
        principals=["group:dev"],
    )
    assert result["expansion"]["added_count"] == 0


def test_expansion_respects_permission_quality_and_chapter_scope():
    units = [
        child("c1", "命中段"),
        child("c2", "无权限段", security=OTHER),
        child("c3", "低质量段", quality="review"),
        child("c4", "别的章节", title_path=("第二章",)),
    ]
    parents = [parent("p1", "全文", ["c1", "c2", "c3", "c4"])]
    result = service(units, parents, routing={"parent_expansion": "always"}).build_task_context(
        plan([{"group_id": "g1", "query": "q"}], title_paths=[["第一章"]]),
        principals=["group:dev"],
    )
    expanded_units = {
        row["unit_id"] for row in result["evidence"]
        if row["derivation"] == "expanded_parent_context"
    }
    assert expanded_units == {"p1"}


def test_atomic_units_are_not_expanded():
    units = [
        child("c1", "第一条 内容", split_reasons=("atomic_list_item",)),
        child("c2", "第二条 内容", split_reasons=("atomic_list_item",)),
    ]
    parents = [parent("p1", "第一条 内容\n第二条 内容", ["c1", "c2"])]
    result = service(units, parents, routing={"parent_expansion": "always"}).build_task_context(
        plan([{"group_id": "g1", "query": "q"}]), principals=["group:dev"],
    )
    assert result["expansion"]["added_count"] == 0


def test_expansion_never_exceeds_the_context_budget():
    units = [child("c1", "命中段")]
    parents = [parent("p1", "全" * 5000, ["c1"])]
    result = service(units, parents, routing={"parent_expansion": "always"}).build_task_context(
        plan([{"group_id": "g1", "query": "q"}], context_budget_chars=200),
        principals=["group:dev"],
    )
    assert result["expansion"]["added_count"] == 0
    assert result["context_budget"]["used_chars"] <= 200


def test_parent_is_added_once_even_when_two_children_are_retained():
    units = [child("c1", "第一段"), child("c2", "第二段")]
    parents = [parent("p1", "第一段\n第二段", ["c1", "c2"])]
    result = service(units, parents, routing={"parent_expansion": "always"}).build_task_context(
        plan([{"group_id": "g1", "query": "q"}]), principals=["group:dev"],
    )
    parents_added = [
        row for row in result["evidence"]
        if row["derivation"] == "expanded_parent_context" and row["expansion_kind"] == "parent"
    ]
    assert len(parents_added) == 1


def test_sibling_order_follows_parent_child_ids_not_unit_id_order():
    units = [child("c1", "第一段"), child("c2", "第二段"), child("c3", "第三段")]
    # 阅读顺序是 c3 → c1 → c2，与 unit_id 字典序不同。
    parents = [parent("p1", "第三段\n第一段\n第二段", ["c3", "c1", "c2"])]
    result = service(units, parents, routing={"parent_expansion": "always"}).build_task_context(
        plan([{"group_id": "g1", "query": "q"}], top_k=1),
        principals=["group:dev"],
    )
    sibling_ids = [
        row["unit_id"] for row in result["evidence"]
        if row["derivation"] == "expanded_parent_context" and row["expansion_kind"] == "sibling"
    ]
    # top_k=1 命中 c1；按 child_ids 它排第二，前后邻居是 c3 与 c2；
    # 若按 unit_id 字典序排，只会拿到 c2。
    assert set(sibling_ids) == {"c2", "c3"}


def test_prompt_view_exposes_expansion_provenance():
    from online import evidence_prompt_view

    units = [child("c1", "第一段"), child("c2", "第二段")]
    parents = [parent("p1", "第一段\n第二段", ["c1", "c2"])]
    result = service(units, parents, routing={"parent_expansion": "always"}).build_task_context(
        plan([{"group_id": "g1", "query": "q"}]), principals=["group:dev"],
    )
    view = evidence_prompt_view([result], max_chars=4000)
    expanded = [row for row in view["evidence"] if row["derivation"] == "expanded_parent_context"]
    assert expanded and expanded[0]["expansion_kind"] in {"sibling", "parent"}
    assert expanded[0]["expanded_from"]
