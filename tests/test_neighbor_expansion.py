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


def unit(uid: str, text: str, page: int, *, title=("Report", "Sales"), security=None):
    return {
        "schema_version": "retrieval-unit.v1", "unit_id": uid, "document_id": "doc1",
        "parent_id": f"p-{uid}", "body_text": text, "context_prefix": " / ".join(title),
        "title_path": list(title), "clause_path": [], "page_numbers": [page],
        "source_refs": [{"block_id": f"b-{uid}", "page_number": page}],
        "asset_refs": [], "content_kinds": ["text"], "quality_status": "pass",
        "security": deepcopy(security or SECURITY), "split_reasons": ["cdc"],
    }


class Session:
    def __init__(self, units, order):
        self.units_by_id = {row["unit_id"]: row for row in units}
        self.parents_by_id = {}
        self.order = list(order)
        self.calls = []

    def search(self, query, **options):
        self.calls.append((query, options))
        allowed = set(options["allowed_unit_ids"])
        limit = options.get("top_k") or len(allowed)
        ids = [uid for uid in self.order if uid in allowed][:limit]
        return [
            {"unit_id": uid, "mode": "fake", "rank": index, "score": 1 / index}
            for index, uid in enumerate(ids, 1)
        ]


def plan(*, top_k=2, context_chars=1000):
    return build_query_plan(
        "Alpha revenue table values", task_type="semantic",
        evidence_groups=[{
            "group_id": "g1", "query": "Alpha revenue table values",
            "required": True, "min_evidence_count": 1,
        }],
        limits={
            "top_k": top_k, "candidate_k": max(top_k, 2),
            "max_refill_rounds": 0, "context_budget_chars": context_chars,
        },
    )


def service(units, order, *, mode="auto"):
    session = Session(units, order)
    value = EvidenceTaskService(
        session, index_id="neighbor-test", routing={
            "neighbor_expansion": mode, "parent_expansion": "off",
            "page_hint_filter": False,
        },
    )
    return value, session


def test_neighbor_replaces_tail_without_increasing_item_count_or_coverage():
    units = [
        unit("u1", "Alpha revenue table values", 10),
        unit("u2", "Revenue appendix miscellaneous notes", 10),
        unit("u3", "Alpha revenue table continued values", 11),
    ]
    svc, session = service(units, ["u1", "u2", "u3"])
    result = svc.build_task_context(
        plan(), principals=["group:dev"],
        question="Alpha revenue table values on page 10",
    )
    rows = result["evidence"]
    assert len(rows) == 2
    assert {row["unit_id"] for row in rows} == {"u1", "u3"}
    added = [row for row in rows if row["derivation"] == "page_neighbor_expansion"]
    assert len(added) == 1 and added[0]["expanded_from"]
    assert result["neighbor_expansion"]["added_count"] == 1
    assert result["neighbor_expansion"]["replaced_count"] == 1
    assert len(result["neighbor_expansion"]["replaced_evidence_ids"]) == 1
    assert set(result["neighbor_expansion"]["replaced_evidence_ids"]).isdisjoint(
        {row["evidence_id"] for row in rows}
    )
    assert result["context_budget"]["used_chars"] <= 1000
    assert len(session.calls) == 1
    # 邻页补齐不能把原本 insufficient 的组变成覆盖充分。
    assert result["evidence_groups"][0]["expanded_evidence_ids"] == []


def test_off_mode_is_exactly_original_behavior():
    units = [
        unit("u1", "Alpha revenue table values", 10),
        unit("u2", "Revenue appendix miscellaneous notes", 10),
        unit("u3", "Alpha revenue table continued values", 11),
    ]
    svc, _ = service(units, ["u1", "u2", "u3"], mode="off")
    result = svc.build_task_context(
        plan(), principals=["group:dev"], question="Alpha revenue table values",
    )
    assert {row["unit_id"] for row in result["evidence"]} == {"u1", "u2"}
    assert result["neighbor_expansion"]["added_count"] == 0


def test_irrelevant_unauthorized_and_out_of_section_neighbors_do_not_enter():
    units = [
        unit("u1", "Alpha revenue table values", 10),
        unit("u2", "Revenue appendix miscellaneous notes", 10),
        unit("u3", "Weather forecast beaches", 11),
        unit("u4", "Alpha revenue table continued", 11, security=OTHER),
        unit("u5", "Alpha revenue table continued", 11, title=("Report", "Weather")),
    ]
    svc, _ = service(units, ["u1", "u2"])
    result = svc.build_task_context(
        plan(), principals=["group:dev"], question="Alpha revenue table values",
    )
    assert {row["unit_id"] for row in result["evidence"]} == {"u1", "u2"}
    assert result["neighbor_expansion"]["rejected_not_relevant"] >= 1
    assert result["neighbor_expansion"]["rejected_not_allowed"] >= 1


def test_context_character_budget_is_still_respected():
    units = [
        unit("u1", "Alpha revenue table values " + "a" * 100, 10),
        unit("u2", "Revenue appendix notes " + "b" * 100, 10),
        unit("u3", "Alpha revenue table continued values", 11),
    ]
    svc, _ = service(units, ["u1", "u2"])
    result = svc.build_task_context(
        plan(context_chars=260), principals=["group:dev"],
        question="Alpha revenue table values",
    )
    assert result["context_budget"]["used_chars"] <= 260
    assert result["neighbor_expansion"]["added_count"] <= 1


def test_same_page_structural_neighbor_can_be_added_under_existing_page():
    units = [
        unit("u1", "Alpha revenue table values", 10),
        unit("u2", "Alpha revenue table values", 10),
        unit("u3", "Alpha revenue table values", 10),
    ]
    # u2 与 u1 文本不同不足以区别 evidence_id，换成同页另一段相关正文。
    units[1]["body_text"] = "Alpha revenue appendix table values"
    units[1]["context_prefix"] = "Report / Sales"
    svc, _ = service(units, ["u1", "u2"])
    result = svc.build_task_context(
        plan(context_chars=5000), principals=["group:dev"],
        question="Alpha revenue table values",
    )
    assert result["neighbor_expansion"]["added_count"] >= 1
    assert len({(row["document_id"], row["page_numbers"][0]) for row in result["evidence"]}) == 1
    assert result["context_budget"]["used_chars"] <= 5000


def test_invalid_neighbor_configuration_rejected():
    with pytest.raises(ValueError, match="neighbor_expansion"):
        service([unit("u1", "text", 1)], ["u1"], mode="always")
