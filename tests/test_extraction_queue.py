from __future__ import annotations

from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from knowledge_extraction.base import AssertionExtractor
from knowledge_extraction.models import ContextRequest, ExtractionCandidates, FactCandidate
from knowledge_extraction.pipeline import ContextOptions, extract_document
from knowledge_extraction.units import ExtractionUnit


def unit(unit_id, text, *, parent_id=None, child_ids=(), document_id="doc1"):
    return ExtractionUnit(
        unit_id=unit_id, document_id=document_id, body_text=text,
        parent_id=parent_id, child_ids=list(child_ids),
        metadata={"quality_status": "pass"},
    )


class ScriptedExtractor(AssertionExtractor):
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


def fact(quote, *, predicate="金额上限", value="50 万元"):
    return FactCandidate(
        fact_type="attribute", subject="采购", predicate=predicate,
        value_raw=value, evidence_quotes=[quote],
    )


def test_invalid_mode_is_rejected():
    with pytest.raises(ValueError, match="mode_must_be_unit_or_queue"):
        ContextOptions(mode="stream")


def test_default_mode_stays_unit_and_extracts_every_unit():
    parent = unit("p1", "父正文", child_ids=["c1"])
    child = unit("c1", "子正文", parent_id="p1")
    result = extract_document([parent, child], ScriptedExtractor([]))
    assert result["queue"] == {"mode": "unit"}
    assert [item["unit_id"] for item in result["units"]] == ["p1", "c1"]


def test_queue_advances_leaves_in_reading_order_and_skips_parents():
    parent = unit("p1", "父正文", child_ids=["c1", "c2"])
    first = unit("c1", "第一段", parent_id="p1")
    second = unit("c2", "第二段", parent_id="p1")
    result = extract_document(
        [parent, first, second], ScriptedExtractor([]),
        context_options=ContextOptions(mode="queue", max_requests=1),
    )
    queue = result["queue"]
    assert queue["order"] == ["c1", "c2"]
    assert queue["skipped_parent_unit_ids"] == ["p1"]
    assert [item["unit_id"] for item in result["units"]] == ["c1", "c2"]
    assert [item["unit_id"] for item in queue["traces"]] == ["c1", "c2"]


def test_queue_next_context_reads_units_that_are_not_extracted_yet():
    first = unit("u1", "采购金额上限为")
    second = unit("u2", "人民币 50 万元。")
    extractor = ScriptedExtractor([
        ExtractionCandidates(need_context=ContextRequest("next", "数值被切断")),
        ExtractionCandidates(facts=[fact("人民币 50 万元。")]),
        ExtractionCandidates(),
    ])
    result = extract_document(
        [first, second], extractor,
        context_options=ContextOptions(mode="queue", max_requests=1),
    )
    assert extractor.calls[1] == ("context", "u1", ["u2"])
    assert result["units"][0]["context_unit_ids"] == ["u2"]
    # 读上下文不等于提取：u2 仍然排在自己那一轮被提取。
    assert [item["unit_id"] for item in result["units"]] == ["u1", "u2"]


def test_queue_backward_context_only_reads_already_extracted_units():
    first = unit("u1", "采购金额上限为")
    second = unit("u2", "人民币 50 万元。")
    extractor = ScriptedExtractor([
        ExtractionCandidates(),
        ExtractionCandidates(need_context=ContextRequest("prev", "需要前文条件")),
        ExtractionCandidates(facts=[fact("人民币 50 万元。")]),
    ])
    result = extract_document(
        [first, second], extractor,
        context_options=ContextOptions(mode="queue", max_requests=1),
    )
    assert extractor.calls[2] == ("context", "u2", ["u1"])
    assert result["units"][1]["context_unit_ids"] == ["u1"]


def test_queue_global_request_budget_denies_further_requests():
    units = [unit(f"u{index}", f"第{index}段") for index in range(1, 4)]
    extractor = ScriptedExtractor([
        ExtractionCandidates(need_context=ContextRequest("next", "申请一")),
        ExtractionCandidates(),
        ExtractionCandidates(need_context=ContextRequest("next", "申请二")),
        ExtractionCandidates(),
        ExtractionCandidates(need_context=ContextRequest("next", "申请三")),
        ExtractionCandidates(),
    ])
    result = extract_document(
        units, extractor,
        context_options=ContextOptions(mode="queue", max_requests=1, max_total_requests=1),
    )
    denied = [
        request for item in result["units"] for request in item["context_requests"]
        if request.get("skipped") and any(
            row.get("reason") == "queue_request_budget_exhausted" for row in request["skipped"]
        )
    ]
    assert denied
    assert result["queue"]["used_requests"] >= 1


def test_queue_global_context_char_budget_denies_expensive_units():
    first = unit("u1", "短")
    second = unit("u2", "长" * 500)
    extractor = ScriptedExtractor([
        ExtractionCandidates(need_context=ContextRequest("next", "需要下文")),
        ExtractionCandidates(),
        ExtractionCandidates(),
    ])
    result = extract_document(
        [first, second], extractor,
        context_options=ContextOptions(
            mode="queue", max_requests=1, max_total_context_chars=100,
        ),
    )
    request = result["units"][0]["context_requests"][0]
    assert request["granted_unit_ids"] == []
    assert any(row["reason"] == "queue_context_budget_exhausted" for row in request["skipped"])


def test_queue_deduplicates_facts_discovered_through_context_and_again_directly():
    first = unit("u1", "采购金额上限为")
    second = unit("u2", "人民币 50 万元。")
    extractor = ScriptedExtractor([
        ExtractionCandidates(need_context=ContextRequest("next", "数值被切断")),
        ExtractionCandidates(facts=[fact("人民币 50 万元。")]),
        ExtractionCandidates(facts=[fact("人民币 50 万元。")]),
    ])
    result = extract_document(
        [first, second], extractor,
        context_options=ContextOptions(mode="queue", max_requests=1),
    )
    facts = [item for unit_result in result["units"] for item in unit_result["facts"]]
    assert len(facts) == 1
    assert len(result["queue"]["duplicates"]) == 1
    assert result["queue"]["duplicates"][0]["unit_id"] == "u2"
