from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from knowledge_extraction.base import AssertionExtractor
from knowledge_extraction.models import ExtractionCandidates, FactCandidate
from knowledge_extraction.pipeline import extract_document
from knowledge_extraction.units import ExtractionUnit


class ScriptedExtractor(AssertionExtractor):
    extractor_id = "scripted"
    implementation = "test"

    def __init__(self, responses):
        super().__init__()
        self.responses = list(responses)

    def extract(self, unit):
        return self.responses.pop(0) if self.responses else ExtractionCandidates()


def fact(quote):
    return FactCandidate(
        fact_type="attribute", subject="采购", predicate="金额上限",
        value_raw="50 万元", evidence_quotes=[quote],
    )


def unit(unit_id, text, *, parent_id=None, child_ids=()):
    return ExtractionUnit(
        unit_id=unit_id, document_id="doc1", body_text=text,
        parent_id=parent_id, child_ids=list(child_ids),
        source_refs=[{"block_id": "b1", "char_start": 0, "char_end": len(text)}],
    )


def test_parent_and_child_extraction_of_the_same_sentence_is_deduplicated():
    body = "采购金额上限为人民币 50 万元。"
    parent = unit("p1", body, child_ids=["c1"])
    child = unit("c1", body, parent_id="p1")
    extractor = ScriptedExtractor([
        ExtractionCandidates(facts=[fact(body)]),
        ExtractionCandidates(facts=[fact(body)]),
    ])
    result = extract_document([parent, child], extractor)
    facts = [item for unit_result in result["units"] for item in unit_result["facts"]]
    assert len(facts) == 1
    assert len(result["duplicates"]) == 1
    assert result["duplicates"][0]["unit_id"] == "c1"


def test_different_sentences_in_parent_and_child_are_not_deduplicated():
    parent = unit("p1", "采购金额上限为人民币 50 万元。", child_ids=["c1"])
    child = unit("c1", "报销时限为 5 个工作日。", parent_id="p1")
    extractor = ScriptedExtractor([
        ExtractionCandidates(facts=[fact("采购金额上限为人民币 50 万元。")]),
        ExtractionCandidates(facts=[fact("报销时限为 5 个工作日。", )]),
    ])
    result = extract_document([parent, child], extractor)
    facts = [item for unit_result in result["units"] for item in unit_result["facts"]]
    assert len(facts) == 2
    assert result["duplicates"] == []
