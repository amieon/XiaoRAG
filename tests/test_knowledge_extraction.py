from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from knowledge_extraction import (
    AssertionExtractor, EvidenceBinder, EvidenceBindingError, ExtractionCandidates,
    ExtractionUnit, FactCandidate, KnowledgeExtractionPipeline, Qualifier,
    RelationCandidate, RuleBasedAssertionExtractor, build_structural_relations,
    extract_document,
)


def unit(ident="u1", body="系统X默认启用功能Y。", **kwargs):
    values = {
        "unit_id": ident, "document_id": "doc", "body_text": body,
        "source_refs": [{"block_id": "b1", "unit_id": "p1"}],
    }
    values.update(kwargs)
    return ExtractionUnit(**values)


class StaticExtractor(AssertionExtractor):
    extractor_id = "static-test"
    extractor_version = "test.v1"
    implementation = "test"

    def __init__(self, candidates):
        super().__init__()
        self.candidates = candidates
        self.calls = 0

    def extract(self, current):
        self.calls += 1
        return deepcopy(self.candidates)


class EvidenceTests(unittest.TestCase):
    def test_exact_quote_binds_body_and_block_offsets(self):
        current = unit(
            body="甲乙。\n\n详见图2。",
            metadata={"body_parts": [
                {"text": "甲乙。", "source_refs": [{"block_id": "b1", "unit_id": "p1", "char_start": 5}]},
                {"text": "详见图2。", "source_refs": [{"block_id": "b2", "unit_id": "p2", "char_start": 8}]},
            ]},
        )
        evidence = EvidenceBinder().bind(current, "详见图2。")
        self.assertEqual((evidence.body_start, evidence.body_end), (5, 10))
        self.assertEqual(evidence.mapping, "body_parts_exact")
        self.assertEqual(evidence.source_refs[0]["block_id"], "b2")
        self.assertEqual((evidence.source_refs[0]["char_start"], evidence.source_refs[0]["char_end"]), (8, 13))

    def test_cross_block_quote_maps_every_covered_source_part(self):
        current = unit(
            body="甲\n\n乙",
            metadata={"body_parts": [
                {"text": "甲", "source_refs": [{"block_id": "a", "char_start": 2}]},
                {"text": "乙", "source_refs": [{"block_id": "b", "char_start": 4}]},
            ]},
        )
        evidence = EvidenceBinder().bind(current, "甲\n\n乙")
        self.assertEqual([(r["block_id"], r["char_start"], r["char_end"]) for r in evidence.source_refs], [("a", 2, 3), ("b", 4, 5)])

    def test_prefix_hallucinated_and_ambiguous_quotes_fail_closed(self):
        current = unit(body="重复。重复。", context_prefix="只存在于标题")
        binder = EvidenceBinder()
        for quote, code in (("只存在于标题", "evidence_quote_not_in_unit_body"), ("重复。", "ambiguous_evidence_quote"), ("不存在", "evidence_quote_not_in_unit_body")):
            with self.subTest(quote=quote), self.assertRaises(EvidenceBindingError) as caught:
                binder.bind(current, quote)
            self.assertEqual(caught.exception.code, code)

    def test_program_range_can_disambiguate_but_must_match_quote(self):
        current = unit(body="重复。重复。")
        evidence = EvidenceBinder().bind(current, "重复。", body_range=(3, 6))
        self.assertEqual(evidence.body_start, 3)
        with self.assertRaises(EvidenceBindingError):
            EvidenceBinder().bind(current, "其他", body_range=(3, 6))

    def test_inconsistent_body_parts_are_rejected(self):
        current = unit(body="实际正文", metadata={"body_parts": [{"text": "别的", "source_refs": []}]})
        with self.assertRaises(EvidenceBindingError) as caught:
            EvidenceBinder().bind(current, "实际")
        self.assertEqual(caught.exception.code, "body_parts_do_not_match_body_text")


class PipelineTests(unittest.TestCase):
    def test_model_candidates_are_published_only_with_verified_evidence(self):
        candidates = ExtractionCandidates(
            facts=[FactCandidate(
                fact_type="state", subject="系统X", predicate="默认启用功能", object_text="功能Y",
                qualifiers=[Qualifier(type="default", text="默认")], evidence_quotes=["系统X默认启用功能Y。"],
            )],
            relations=[RelationCandidate(
                relation_type="启用", source_text="系统X", target_text="功能Y", evidence_quotes=["系统X默认启用功能Y。"],
            )],
        )
        extractor = StaticExtractor(candidates)
        result = KnowledgeExtractionPipeline(extractor).extract_unit(unit())
        self.assertEqual(len(result.facts), 1)
        self.assertEqual(len(result.relations), 1)
        self.assertEqual(len(result.evidence), 1)
        self.assertEqual(result.facts[0].status, "source_verified")
        self.assertEqual(result.facts[0].source_unit_ids, ["u1"])
        self.assertEqual(result.relations[0].evidence_ids, result.facts[0].evidence_ids)
        self.assertFalse(result.rejected)
        self.assertNotIn("api_key", json.dumps(extractor.descriptor()))

    def test_missing_or_partially_false_evidence_rejects_whole_candidate(self):
        good = FactCandidate(fact_type="attribute", subject="系统X", predicate="功能", object_text="功能Y", evidence_quotes=["系统X默认启用功能Y。"])
        missing = FactCandidate(fact_type="attribute", subject="系统X", predicate="功能", object_text="功能Y", evidence_quotes=[])
        mixed = FactCandidate(fact_type="attribute", subject="系统X", predicate="功能", object_text="功能Y", evidence_quotes=["系统X默认启用功能Y。", "编造。"])
        result = KnowledgeExtractionPipeline(StaticExtractor(ExtractionCandidates(facts=[good, missing, mixed]))).extract_unit(unit())
        self.assertEqual(len(result.facts), 1)
        self.assertEqual(len(result.rejected), 2)
        self.assertEqual(result.rejected[0]["errors"], ["model_candidate_requires_evidence_quote"])
        self.assertEqual(result.rejected[1]["errors"], ["evidence_quote_not_in_unit_body"])

    def test_zero_facts_is_valid_and_ids_are_deterministic(self):
        empty = KnowledgeExtractionPipeline(StaticExtractor(ExtractionCandidates())).extract_unit(unit())
        self.assertEqual((empty.facts, empty.relations, empty.rejected), ([], [], []))
        candidates = ExtractionCandidates(facts=[FactCandidate(
            fact_type="attribute", subject="系统X", predicate="功能", object_text="功能Y", evidence_quotes=["系统X默认启用功能Y。"],
        )])
        first = KnowledgeExtractionPipeline(StaticExtractor(candidates)).extract_unit(unit())
        second = KnowledgeExtractionPipeline(StaticExtractor(candidates)).extract_unit(unit())
        self.assertEqual(first.facts[0].fact_id, second.facts[0].fact_id)
        self.assertEqual(first.evidence[0].evidence_id, second.evidence[0].evidence_id)

    def test_rule_extractor_is_generic_and_preserves_original_unit(self):
        current = unit(body="名称：示例\n普通叙述。")
        before = deepcopy(current.body_text)
        result = KnowledgeExtractionPipeline(RuleBasedAssertionExtractor()).extract_unit(current)
        self.assertEqual(len(result.facts), 1)
        self.assertEqual(result.facts[0].candidate.subject, "名称")
        self.assertEqual(result.evidence[0].quote, "名称：示例")
        self.assertEqual(current.body_text, before)

    def test_document_snapshot_combines_semantic_and_structural_layers(self):
        parent = unit("p", "父块", child_ids=["c"])
        child = unit("c", "名称：值", parent_id="p")
        result = extract_document([parent, child], RuleBasedAssertionExtractor())
        self.assertEqual(result["counts"]["fact_count"], 1)
        self.assertEqual(result["counts"]["structural_relation_count"], 1)
        self.assertEqual(result["counts"]["evidence_count"], 1)


class StructuralTests(unittest.TestCase):
    def test_contains_and_adjacent_use_explicit_parent_and_order(self):
        parent = unit("p", "parent", child_ids=["c2", "c1"])
        c1, c2 = unit("c1", "one", parent_id="p"), unit("c2", "two", parent_id="p")
        result = build_structural_relations([parent, c1, c2])
        triples = {(r.relation_type, r.source_id, r.target_id) for r in result.relations}
        self.assertIn(("contains", "p", "c1"), triples)
        self.assertIn(("contains", "p", "c2"), triples)
        self.assertIn(("adjacent", "c2", "c1"), triples)
        self.assertTrue(all(r.origin == "deterministic" and not r.evidence_ids for r in result.relations))

    def test_mismatched_or_missing_parent_pointer_is_not_published(self):
        parent = unit("p", "parent", child_ids=["other"])
        child = unit("c", "child", parent_id="p")
        orphan = unit("o", "orphan", parent_id="missing")
        result = build_structural_relations([parent, child, orphan])
        self.assertEqual(result.relations, [])
        self.assertEqual({row["type"] for row in result.diagnostics}, {"parent_child_pointer_mismatch", "missing_parent"})

    def test_ir_continuation_requires_explicit_acceptance_and_known_endpoints(self):
        current = unit("u", "text", source_refs=[{"block_id": "a"}])
        ir = {
            "document_id": "doc",
            "pages": [{"page_id": "p", "blocks": [{"block_id": "a"}, {"block_id": "b"}]}],
            "relations": [
                {"relation_id": "r1", "relation_type": "paragraph_continuation", "source_id": "a", "target_id": "b"},
                {"relation_id": "r2", "relation_type": "paragraph_continuation", "source_id": "a", "target_id": "b", "metadata": {"decision": "accepted"}},
                {"relation_id": "r3", "relation_type": "references", "source_id": "a", "target_id": "missing"},
            ],
        }
        result = build_structural_relations([current], ir, include_numbered_references=False)
        self.assertEqual([(r.relation_type, r.origin) for r in result.relations], [("paragraph_continuation", "upstream_explicit")])
        self.assertEqual({row["type"] for row in result.diagnostics}, {"unaccepted_ir_relation_skipped", "unknown_ir_relation_endpoint"})

    def test_unique_numbered_reference_has_exact_evidence(self):
        body = unit("body", "详见图2，再见图2。")
        caption = unit("cap", "图2 处理流程", kind="caption")
        result = build_structural_relations([body, caption])
        self.assertEqual(len(result.relations), 1)
        relation = result.relations[0]
        self.assertEqual((relation.relation_type, relation.source_id, relation.target_id), ("references", "body", "cap"))
        self.assertEqual(len(relation.evidence_ids), 2)
        self.assertEqual([(e.body_start, e.quote) for e in result.evidence], [(2, "图2"), (7, "图2")])

    def test_duplicate_caption_labels_and_nearest_objects_are_not_guessed(self):
        body = unit("body", "详见图1。")
        captions = [unit("c1", "图1 第一幅", kind="caption"), unit("c2", "图1 第二幅", kind="caption")]
        image = unit("image", "", kind="image")
        result = build_structural_relations([body, *captions, image])
        self.assertEqual(result.relations, [])
        self.assertEqual(result.diagnostics[0]["type"], "ambiguous_caption_label")

    def test_caption_attachment_requires_explicit_target(self):
        caption = unit("cap", "图1 流程", kind="caption", metadata={"caption_of": "img"})
        image = unit("img", "", kind="image")
        result = build_structural_relations([caption, image])
        self.assertEqual([(r.relation_type, r.source_id, r.target_id) for r in result.relations], [("caption_of", "cap", "img")])


if __name__ == "__main__":
    unittest.main()
