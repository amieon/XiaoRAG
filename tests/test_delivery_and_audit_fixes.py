"""Final Open 图防误删、笔记本去重括号保护、模型 token/耗时审计明细测试（0 API）。"""
from __future__ import annotations

from copy import deepcopy
import json

from PIL import Image
import pytest

from online.answering import validate_chat_answer
from online.chat import AdaptiveChatEngine
from online.context_views import evidence_prompt_view
from online.ledger import LedgerStore
from online.model_client import ModelCallBudget, OpenAICompatibleChatClient
from online.planner import PlanGuardrails
from online import build_query_plan


class _Planner:
    def plan(self, question, history, *, budget):
        return build_query_plan(
            question, task_type="semantic", document_ids=["doc1"],
            limits={"top_k": 5, "candidate_k": 10, "context_budget_chars": 12000},
        )


class _ReviewerNeedMoreOpen:
    def review(self, question, contexts, evidence_view, previous_reviews, *, budget):
        return {
            "schema_version": "evidence-review.v1", "status": "need_more",
            "reason": "need page 1 image to check highlight color", "clarification": "",
            "query": "page 1 highlight table", "task_type": "semantic", "document_ids": [],
            "new_evidence_groups": [], "limits": {}, "answer_evidence_ids": [],
            "open_evidence_ids": ["ev_fo_card"],
        }


class _CtxService:
    index_id = "sha256:img-test"

    def __init__(self, rows, extra_rows=()):
        self._rows = rows
        self._extra_rows = list(extra_rows)
        self._last_accepted_evidence = {
            r["evidence_id"]: deepcopy(r) for r in [*rows, *self._extra_rows]
        }

    def build_task_context(self, plan, principals, open_evidence=()):
        all_ids = [r["evidence_id"] for r in [*self._rows, *self._extra_rows]]
        return {
            "task_id": "t1", "status": "ok", "query_plan": plan,
            "evidence": deepcopy(self._rows),
            "evidence_groups": [{
                "group_id": "g1", "required": True,
                "evidence_ids": all_ids,
                "context_evidence_ids": [r["evidence_id"] for r in self._rows],
            }],
            "gaps": [], "coverage": {}, "context_budget": {},
        }


class _RecordingAnswerer:
    max_tokens = 1000
    last_raw_candidate = None

    def __init__(self):
        self.received = []

    def answer(self, question, evidence_view, *, answer_mode, gaps, budget, images=()):
        view = deepcopy(evidence_view)
        self.received.append((view, list(images), answer_mode))
        return validate_chat_answer({
            "schema_version": "chat-answer.v1", "status": "answered",
            "answer": "2 [ev_fo_card]", "evidence_ids": ["ev_fo_card"],
        }, allowed_evidence_ids={r["evidence_id"] for r in view["evidence"]})


def test_final_open_images_survive_candidate_pages_rebuild(tmp_path, monkeypatch):
    # 真实页面 PNG：doc1 的第 1 页与第 2/3 页
    pages_root = tmp_path / "pages_root"
    doc_dir = pages_root / "doc1"
    (doc_dir / "pages").mkdir(parents=True)
    (doc_dir / "manifest.json").write_text(json.dumps({"document_id": "doc1"}), encoding="utf-8")
    for pg in (1, 2, 3):
        Image.new("RGB", (90, 90), (120, 30 * pg, 50)).save(doc_dir / "pages" / f"{pg:04d}.png")

    # 卡片正文比单行正文长：content_first 先装填 prio_content 再装 prio_cards，
    # 等长正文行使贪心装填后的剩余额度严格小于单条正文成本（从而小于卡片成本），数学上必然挤掉卡片。
    card = {
        "evidence_id": "ev_fo_card", "document_id": "doc1", "unit_id": "u_card1",
        "record_type": "asset", "evidence_origin": "derived_asset_inventory_text",
        "body_text": "asset inventory: page 1; type table; " + "c" * 600,
        "page_numbers": [1],
        "source_refs": [{"block_id": "b1", "page_number": 1, "page_image_ref": "pages/0001.png"}],
        "title_path": ["Overview"], "quality_status": "pass",
    }
    text_rows = [
        {
            "evidence_id": f"ev_t{i:03d}", "document_id": "doc1", "unit_id": f"u_t{i:03d}",
            "record_type": "text", "evidence_origin": "original_document_text",
            "body_text": "alpha page two anchor body " + "x" * 260, "page_numbers": [2],
            "source_refs": [], "title_path": [], "quality_status": "pass",
        }
        for i in range(45)
    ]
    rows = [card, *text_rows]
    # 预算外溢锚点：不在初始 contexts["evidence"] 中，只经 _contexts_with_budget_extras 进入 delivery_contexts，
    # 确保 any(e not in view_ids_now) 为真、candidate_pages 视图重建分支必然执行。
    anchor_p4 = {
        "evidence_id": "ev_t999", "document_id": "doc1", "unit_id": "u_t999",
        "record_type": "text", "evidence_origin": "original_document_text",
        "body_text": "alpha page four anchor body" + "z" * 260, "page_numbers": [4],
        "source_refs": [], "title_path": [], "quality_status": "pass",
    }
    assert len(anchor_p4["body_text"]) == len(text_rows[0]["body_text"])

    svc = _CtxService(rows, extra_rows=[anchor_p4])
    engine = AdaptiveChatEngine(
        service=svc, principals={"group:dev"},
        planner=_Planner(), reviewer=_ReviewerNeedMoreOpen(), answerer=_RecordingAnswerer(),
        guardrails=PlanGuardrails(), max_replan_rounds=0,
        vision_asset_root=str(tmp_path / "unused_assets"),
        vision_page_root=str(pages_root), vision_max_pages=2,
        answer_context_page_delivery="conservative_append",
        delivery_page_mode="candidate_pages",
        evidence_pool_mode="content_first", protect_full_scan_inventory=True,
        promotion_gate="strict_image_citation",
    )
    base_ctx = svc.build_task_context({}, ())
    merged_rows = [*rows, anchor_p4]
    review_obj = _ReviewerNeedMoreOpen().review("", [], {}, [], budget=None)
    from online.context_views import build_reviewer_answer_view
    _, _, engine_view_chars, _, _ = build_reviewer_answer_view(
        [base_ctx], view_chars=engine.evidence_view_chars, latest_review=review_obj,
        final_open_ids=["ev_fo_card"], has_vision_assets=True,
        filter_mode=engine.answer_view_filter_mode, max_extra_items=engine.answer_view_filter_max_extra,
        **engine._pool_kwargs(),
    )
    prio_ids = ["ev_fo_card", *[r["evidence_id"] for r in text_rows], "ev_t999"]
    raw_squeezed = evidence_prompt_view(
        [{**base_ctx, "evidence": merged_rows}], max_chars=engine_view_chars,
        priority_ids=prio_ids, **engine._pool_kwargs(),
    )
    assert "ev_fo_card" not in {r["evidence_id"] for r in raw_squeezed["evidence"]}
    assert "ev_t999" not in {
        r["evidence_id"]
        for r in evidence_prompt_view(
            [base_ctx], max_chars=20000,
            pool_mode="content_first", protect_full_scan_inventory=True,
        )["evidence"]
    }

    # monkeypatch 仅拦截补图策略函数（模拟 apd 在 exhausted 时附锚点正文行），
    # 图片加载 build_final_open_images、视图重建与过滤逻辑全部走真实实现。
    attached_ids = [r["evidence_id"] for r in text_rows] + ["ev_t999"]

    def fake_apply_delivery(*, current_images, **kw):
        trace = {
            "status": "applied", "schema_version": "answer-context-page-delivery.v1",
            "attached_delivery_evidence_ids": list(attached_ids),
            "attached_delivery_pages": [2, 4],
            "current_image_count": len(current_images), "image_set_changed": False,
        }
        prompt = {
            "attached_delivery_evidence_ids": list(attached_ids),
            "attached_delivery_pages": [2, 4],
        }
        return list(current_images), trace, prompt

    import online.answer_context_delivery as acd
    monkeypatch.setattr(acd, "apply_answer_context_delivery", fake_apply_delivery)

    ans = _RecordingAnswerer()
    engine.answerer = ans
    res = engine.run_turn("How many lines are highlighted in yellow on page 1?", {})

    # Final Open 真加载了第 1 页图片
    assert (res.get("vision_final_open") or {}).get("image_count", 0) >= 1
    view, images, answer_mode = ans.received[0]
    view_ids = {r["evidence_id"] for r in view["evidence"]}
    sent_pages = {im["audit"]["page_number"] for im in images}
    assert 1 in sent_pages, f"page 1 image was dropped! sent_pages={sent_pages}"
    assert "ev_fo_card" in view_ids
    assert "ev_fo_card" in set(res["answer_view_evidence_ids"])
    # 引用了本次发出的图片 ID 后，strict_image_citation 允许 partial→answered 上浮
    assert res["status"] == "answered"
    assert res["promotion_gate_trace"]["promoted_by_vision"] is True


def test_ledger_dedup_keeps_parenthetical_variants_distinct():
    store = LedgerStore(question="List model variants", intent="list")
    store.update_from_review({
        "items": [
            {"value": "Variant A (2020)", "status": "include", "page": 2},
            {"value": "Variant A (2021)", "status": "include", "page": 3},
            {"value": "variant a (2020)", "status": "include", "page": 2},  # 大小写重复应合并
        ],
    }, contexts=[], round_idx=0)
    assert len(store.items_snapshot()) == 2


def test_model_budget_detail_snapshot_and_run_turn_audit():
    captured_usage = {
        "prompt_tokens": 1000, "completion_tokens": 300, "total_tokens": 1300,
        "prompt_cache_hit_tokens": 700, "prompt_cache_miss_tokens": 300,
        "completion_tokens_details": {"reasoning_tokens": 200},
    }

    def transport(payload):
        return {
            "choices": [{"message": {"role": "assistant", "content": "{}"}}],
            "usage": dict(captured_usage),
        }

    client = OpenAICompatibleChatClient(
        base_url="http://model.invalid/v1", model="fake", transport=transport, require_api_key=False,
    )
    budget = ModelCallBudget(max_calls=5, max_tokens=100000)
    for _ in range(2):
        client.complete([{"role": "user", "content": "hi"}], budget=budget, max_tokens=512)

    snap = budget.snapshot()
    assert set(snap.keys()) == {"used_calls", "max_calls", "used_tokens", "max_tokens", "reserved_tokens"}
    det = budget.detail_snapshot()
    assert det["calls_recorded"] == 2
    assert det["prompt_tokens"] == 2000
    assert det["completion_tokens"] == 600
    assert det["cache_hit_tokens"] == 1400
    assert det["cache_miss_tokens"] == 600
    assert det["reasoning_tokens"] == 400
    assert det["total_tokens_reported"] == 2600
    assert det["latency_p50_seconds"] >= 0.0 and det["latency_p95_seconds"] >= 0.0

    # AdaptiveChatEngine.run_turn 落盘 model_usage_detail 且不改变 model_usage 原结构
    rows = [{
        "evidence_id": "ev_1", "document_id": "doc1", "unit_id": "u1",
        "record_type": "text", "body_text": "body text", "page_numbers": [1],
        "source_refs": [], "title_path": [], "quality_status": "pass",
    }]

    class _ReadyRev:
        def review(self, question, contexts, evidence_view, previous_reviews, *, budget):
            return {
                "schema_version": "evidence-review.v1", "status": "ready", "reason": "ok",
                "clarification": "", "query": "", "task_type": "generic", "document_ids": [],
                "new_evidence_groups": [], "limits": {}, "answer_evidence_ids": ["ev_1"],
                "open_evidence_ids": [],
            }

    class _Ans:
        max_tokens = 100

        def answer(self, question, evidence_view, *, answer_mode, gaps, budget, images=()):
            return {"schema_version": "chat-answer.v1", "status": "answered", "answer": "ok [ev_1]", "evidence_ids": ["ev_1"]}

    eng = AdaptiveChatEngine(
        service=_CtxService(rows), principals={"group:dev"}, planner=_Planner(),
        reviewer=_ReadyRev(), answerer=_Ans(), guardrails=PlanGuardrails(), max_replan_rounds=0,
    )
    out = eng.run_turn("What is it?", {}, budget=ModelCallBudget(max_calls=5, max_tokens=10000))
    assert "model_usage_detail" in out and out["model_usage_detail"]["calls_recorded"] == 0
    assert set(out["model_usage"].keys()) == {"used_calls", "max_calls", "used_tokens", "max_tokens", "reserved_tokens"}
