from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from online.chat import AdaptiveChatEngine
from online import PlanGuardrails, build_query_plan, validate_evidence_review
import online.evidence_synthesis as synthesis_module


def plan_for(question):
    return build_query_plan(
        question, task_type="semantic",
        evidence_groups=[{"group_id": "g1", "query": question}],
        limits={"top_k": 2, "candidate_k": 2, "max_refill_rounds": 0},
    )


class FakeService:
    evidence_source = "knowledge_units"
    index_id = "fake"
    routing_allow_fallback = False
    routing_chapter_scope_fallback = False

    def build_task_context(self, plan, *, principals):
        return {
            "status": "sufficient", "task_id": "t1", "evidence_source": "knowledge_units",
            "query_plan": plan, "coverage": {}, "conflicts": [], "gaps": [],
            "evidence_groups": [{"group_id": "g1", "group_ids": []}],
            "evidence": [
                {"evidence_id": "ev_a", "unit_id": "u1", "body_text": "Alpha 45 USD", "page_numbers": [1]},
                {"evidence_id": "ev_b", "unit_id": "u2", "body_text": "Beta 30 USD", "page_numbers": [2]},
            ],
        }


class Planner:
    client = None

    def plan(self, question, history, *, budget):
        return plan_for(question)


class Reviewer:
    def review(self, question, contexts, evidence_view, previous_reviews, *, budget):
        return validate_evidence_review({
            "schema_version": "evidence-review.v1", "status": "ready",
            "reason": "sufficient", "clarification": "", "query": "",
            "task_type": "semantic", "document_ids": [], "new_evidence_groups": [],
            "answer_evidence_ids": ["ev_a", "ev_b"], "open_evidence_ids": [], "limits": {},
        })


class Answerer:
    response_format = True
    max_tokens = 3200
    client = None

    def __init__(self):
        self.seen = []
        self.seen_images = []

    def answer(self, question, evidence_view, *, answer_mode, gaps, budget, images=()):
        self.seen.append(evidence_view)
        self.seen_images.append(list(images))
        return {
            "schema_version": "chat-answer.v1", "status": answer_mode,
            "answer": "15 USD [ev_a] [ev_b]", "evidence_ids": ["ev_a", "ev_b"],
        }


def test_synthesis_applies_to_final_answer_and_fallback_keeps_original(monkeypatch):
    question = "What is the difference between Alpha and Beta?"

    def applied(**kwargs):
        return ({"calculation_results": [{"value": "15", "unit": "USD"}]}, {
            "mode": "auto", "status": "applied", "reason": None,
        })

    monkeypatch.setattr(synthesis_module, "run_evidence_synthesis", applied)
    answerer = Answerer()
    engine = AdaptiveChatEngine(
        service=FakeService(), principals={"group:dev"}, planner=Planner(),
        reviewer=Reviewer(), answerer=answerer, guardrails=PlanGuardrails(),
        evidence_synthesis_mode="auto",
    )
    result = engine.run_turn(question, {})
    assert result["status"] == "answered" and result["evidence_synthesis"]["status"] == "applied"
    assert "evidence_synthesis" in answerer.seen[0]

    def fallback(**kwargs):
        return None, {"mode": "auto", "status": "fallback", "reason": "test_fallback"}

    monkeypatch.setattr(synthesis_module, "run_evidence_synthesis", fallback)
    answerer2 = Answerer()
    engine2 = AdaptiveChatEngine(
        service=FakeService(), principals={"group:dev"}, planner=Planner(),
        reviewer=Reviewer(), answerer=answerer2, guardrails=PlanGuardrails(),
        evidence_synthesis_mode="auto",
    )
    result2 = engine2.run_turn(question, {})
    assert result2["status"] == "answered"
    assert result2["evidence_synthesis"]["status"] == "fallback"
    assert "evidence_synthesis" not in answerer2.seen[0]


def test_scoped_visual_check_sends_target_page_to_answerer_and_blocks_ocr_fallback(monkeypatch):
    import online.vision as vision_module

    question = "What is the total percentage of LinkedIn education categories?"
    text_prompt = {"calculation_results": [{"value": "32", "unit": "%"}]}

    def text_stage(**_kwargs):
        return text_prompt, {
            "mode": "auto", "stage": "text", "status": "applied", "reason": None,
            "scope": {"platforms": ["LinkedIn"]},
            "calculation": {"value": "32"}, "grounded_row_count": 2,
            "visual_check_request": {
                "needed": True, "reason": "indirect_platform_calculation_requires_visual_check",
                "evidence_ids": ["ev_a"], "discard_text_if_unresolved": True,
            },
        }

    def fake_images(_contexts, _ids, **kwargs):
        if kwargs.get("max_crops") == 0:
            return [{"audit": {"evidence_id": "ev_a", "sha256": "scope-page", "page_number": 20}}], {
                "image_count": 1, "page_count": 1,
            }
        return [], {"image_count": 0}

    monkeypatch.setattr(synthesis_module, "run_evidence_synthesis", text_stage)
    monkeypatch.setattr(vision_module, "build_final_open_images", fake_images)
    answerer = Answerer()
    engine = AdaptiveChatEngine(
        service=FakeService(), principals={"group:dev"}, planner=Planner(),
        reviewer=Reviewer(), answerer=answerer, guardrails=PlanGuardrails(),
        evidence_synthesis_mode="auto", vision_asset_root="managed-assets",
    )
    result = engine.run_turn(question, {})
    assert result["status"] == "answered"
    assert result["evidence_synthesis"]["stage"] == "scope_image_answer"
    assert result["evidence_synthesis"]["answerer_image_evidence_ids"] == ["ev_a"]
    passed_prompt = answerer.seen[0]["evidence_synthesis"]
    assert passed_prompt["source_mode"] == "verified_page_images"
    assert passed_prompt["calculation_results"] == [] and passed_prompt != text_prompt
    assert len(answerer.seen_images[0]) == 1
    assert answerer.seen_images[0][0]["audit"]["page_number"] == 20

    # 已判定 OCR 计算不可信，但整页无法取得时：不传旧计算，强制 partial 阻断 OCR 自算。
    class PartialAnswerer(Answerer):
        def answer(self, question, evidence_view, *, answer_mode, gaps, budget, images=()):
            self.seen.append(evidence_view)
            self.seen_images.append(list(images))
            return {
                "schema_version": "chat-answer.v1", "status": answer_mode,
                "answer": "证据不足 [ev_a]", "evidence_ids": ["ev_a"],
            }

    answerer2 = PartialAnswerer()
    engine2 = AdaptiveChatEngine(
        service=FakeService(), principals={"group:dev"}, planner=Planner(),
        reviewer=Reviewer(), answerer=answerer2, guardrails=PlanGuardrails(),
        evidence_synthesis_mode="auto", vision_asset_root=None,
    )
    result2 = engine2.run_turn(question, {})
    assert result2["evidence_synthesis"]["status"] == "fallback"
    assert result2["evidence_synthesis"]["block_unverified_text_answer"] is True
    assert "evidence_synthesis" not in answerer2.seen[0]
    assert result2["status"] == "partial"
