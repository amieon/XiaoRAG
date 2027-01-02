"""锁死现有补图门禁边界：strict_image_citation 下 impossible 不补候选页图（实验回退后回归保护）。

背景：曾尝试放开审稿原生 impossible 的候选页补图，经 17 题线上切片实测（总文档 12.22 节）
确认无任何由补图带来的真实提分（涨分全部源于官方抽取器对原 raw 的随机抽取差异），
反而导致稳 UNA 题因补图后思考预算耗尽触发关思考重试而掉分，故已回退。本测试锁死回退后的契约。
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from online import build_query_plan
from online.chat import AdaptiveChatEngine
from online.planner import EVIDENCE_REVIEW_SCHEMA, PlanGuardrails


class _Service:
    index_id = "sha256:stub"
    routing_allow_fallback = True
    routing_chapter_scope_fallback = True

    def build_task_context(self, plan, principals, **kwargs):
        row = {
            "evidence_id": "ev_p1",
            "unit_id": "u1",
            "document_id": "doc1",
            "record_type": "text",
            "evidence_origin": "original_document_text",
            "body_text": "正文内容。",
            "context_prefix": "ctx",
            "page_numbers": [1],
            "title_path": ["Sec"],
            "source_refs": [{"block_id": "b1", "page_number": 1}],
            "retrieval": {"mode": "hybrid", "matched_tokens": []},
        }
        return {
            "status": "sufficient", "evidence_source": "knowledge_units",
            "evidence": [row],
            "evidence_groups": [{"group_id": "g1", "required": True, "answer_evidence_ids": [], "search_attempts": []}],
            "gaps": [], "conflicts": [],
        }


class _Planner:
    def plan(self, question, history, *, budget):
        return build_query_plan(
            question, task_type="semantic", document_ids=["doc1"],
            limits={"top_k": 5, "candidate_k": 10, "context_budget_chars": 12000},
        )


class _Reviewer:
    def __init__(self, review):
        self._review = dict(review)

    def review(self, *args, **kwargs):
        return dict(self._review)


class _Answerer:
    def answer(self, question, evidence_view, **kwargs):
        return {
            "schema_version": "chat-answer.v1",
            "status": "partial",
            "answer": "Not answerable",
            "evidence_ids": [],
        }


def _review(status: str, reason: str = "审稿意见") -> dict:
    return {
        "schema_version": EVIDENCE_REVIEW_SCHEMA,
        "status": status, "reason": reason,
        "answer_evidence_ids": ["ev_p1"] if status == "ready" else [],
        "open_evidence_ids": [], "new_evidence_groups": [],
        "document_ids": [], "limits": {},
    }


def _make_engine(review, *, promotion_gate="strict_image_citation"):
    return AdaptiveChatEngine(
        service=_Service(), principals={"group:dev"},
        planner=_Planner(), reviewer=_Reviewer(review),
        answerer=_Answerer(), guardrails=PlanGuardrails(),
        max_replan_rounds=1,
        vision_asset_root="nonexistent_assets_for_unit_test",
        answer_context_page_delivery="conservative_append",
        delivery_page_mode="candidate_pages",
        promotion_gate=promotion_gate,
        review_self_consistency_gate="on",
    )


def test_native_impossible_skips_candidate_delivery_under_strict_promotion_gate():
    eng = _make_engine(_review("impossible", "当前文本没有目标数值"), promotion_gate="strict_image_citation")
    res = eng.run_turn("How many people?", {})
    assert res["stop_reason"] == "reviewer_impossible"
    assert res["answer_context_page_delivery"]["status"] == "no_op"
    assert res["answer_context_page_delivery"]["reason"] == "promotion_gate_impossible_no_delivery"


def test_self_guard_overridden_impossible_also_skips_delivery():
    conflicted_ready = _review("ready", "题面 2022 为笔误，按 2013 口径作答，共 1038 人。")
    eng = _make_engine(conflicted_ready, promotion_gate="strict_image_citation")
    res = eng.run_turn("How many people in 2022?", {})
    assert res["stop_reason"] == "reviewer_impossible"
    assert res["answer_context_page_delivery"]["reason"] == "promotion_gate_impossible_no_delivery"
