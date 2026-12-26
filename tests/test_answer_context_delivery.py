from __future__ import annotations

import json
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from online.answer_context_delivery import (
    apply_answer_context_delivery, candidate_evidence_ids, delivery_gate,
    merge_append_only_pages, merge_delivery_images, missing_page_candidates,
)
from online.answering import EvidenceAnswerer
from online.chat import AdaptiveChatEngine
from online.model_client import ModelCallBudget, OpenAICompatibleChatClient
from online import PlanGuardrails, build_query_plan, validate_evidence_review
import online.vision as vision_module


def image(sha, *, page=20, kind="page", eid="ev_a"):
    return {
        "mime_type": "image/png", "data_base64": "aGVsbG8=",
        "audit": {"evidence_id": eid, "page_number": page, "source_type": kind, "sha256": sha, "block_id": None},
    }


def test_gate_triggers_on_nonready_review_without_keyword_gate():
    # 自然语言问数值/矩形位置时题面不带 table/chart 字样，非 ready 也必须能补页图
    rev_need = [{"status": "need_more"}]
    g1 = delivery_gate("What is the revenue?", rev_need, mode="conservative")
    assert g1["trigger"] and g1["visual_or_table_question"] is False
    g2 = delivery_gate("What words are inside the first rectangle on page 2?", rev_need, mode="conservative")
    assert g2["trigger"] and g2["visual_or_table_question"] is False
    g3 = delivery_gate("What is in the chart?", rev_need, mode="conservative")
    assert g3["trigger"] and g3["visual_or_table_question"] is True
    assert not delivery_gate("What is in the chart?", [{"status": "ready"}], mode="conservative")["trigger"]
    assert not delivery_gate("What is in the chart?", rev_need, mode="off")["trigger"]

    reviews = [
        {"answer_evidence_ids": ["ev_b", "ev_a"]},
        {"answer_evidence_ids": ["ev_a", "ev_hidden"]},
    ]
    ids = candidate_evidence_ids(reviews, fallback_ids=["ev_a"], visible_ids={"ev_a", "ev_b"})
    assert ids == ["ev_b", "ev_a"]  # 只去重排序，ev_hidden 不在允许引用视图，被剔除


def test_apply_delivery_appends_pages_for_non_keyword_question_conservative_append(monkeypatch):
    def fake_build(_contexts, ids, **_kwargs):
        img = image("new_p30", page=30, eid=ids[0])
        img["audit"]["document_id"] = "d1"
        return [img], {"image_count": 1, "page_count": 1}

    monkeypatch.setattr(vision_module, "build_final_open_images", fake_build)
    # 真实上下文与可见视图带 source_refs.page_image_ref，供 missing_page_candidates 定位
    contexts = [{"evidence": [
        {"evidence_id": "ev_a", "document_id": "d1",
         "source_refs": [{"page_number": 30, "page_image_ref": "p30.png"}]},
    ]}]
    evidence_view = {"evidence": [{"evidence_id": "ev_a"}]}
    reviews = [{"status": "need_more", "answer_evidence_ids": ["ev_a"]}]
    merged, trace, prompt = apply_answer_context_delivery(
        mode="conservative_append", question="What is the LinkedIn income percentage?",
        contexts=contexts, evidence_view=evidence_view, reviews=reviews, current_images=[],
        service=object(), asset_root="managed", page_root=None, max_crops=4, max_pages=2,
    )
    assert trace["status"] == "applied" and trace["gate"]["trigger"] is True
    assert len(merged) == 1 and merged[0]["audit"]["page_number"] == 30
    assert prompt is not None


def test_merge_prioritizes_delivery_pages_and_keeps_caps():
    current = [image("old", page=1), image("crop", kind="crop", page=2)]
    delivery = [image("p20"), image("p21", page=21), image("p22", page=22), image("p20")]
    merged, info = merge_delivery_images(delivery, current, max_crops=4, max_pages=2)
    assert [x["audit"]["sha256"] for x in merged] == ["p20", "p21", "crop"]
    assert info["merged_page_image_count"] == 2 and info["merged_image_count"] == 3


def test_apply_delivery_filters_candidates_to_visible_view(monkeypatch):
    seen = {}

    def fake_build(_contexts, ids, **_kwargs):
        seen["ids"] = list(ids)
        return [image("p20")], {"image_count": 1, "page_count": 1, "images": [image("p20")["audit"]], "rejected": []}

    monkeypatch.setattr(vision_module, "build_final_open_images", fake_build)
    reviews = [{"status": "need_more", "answer_evidence_ids": ["ev_hidden", "ev_a"]}]
    evidence_view = {"evidence": [{"evidence_id": "ev_a"}]}
    merged, trace, prompt = apply_answer_context_delivery(
        mode="conservative", question="What is in the chart?", contexts=[{"evidence": []}],
        evidence_view=evidence_view, reviews=reviews, current_images=[], service=object(),
        asset_root="managed", page_root=None, max_crops=4, max_pages=2,
    )
    assert seen["ids"] == ["ev_a"] and len(merged) == 1
    assert trace["status"] == "applied" and trace["image_set_changed"] is True
    assert prompt["attached_delivery_evidence_ids"] == ["ev_a"]


def test_apply_delivery_is_strict_noop_when_image_set_unchanged(monkeypatch):
    current = [image("p20", page=20, eid="ev_a")]

    def fake_build(_contexts, ids, **_kwargs):
        return [image("p20", page=20, eid=ids[0])], {
            "image_count": 1, "page_count": 1, "images": [], "rejected": [],
        }

    monkeypatch.setattr(vision_module, "build_final_open_images", fake_build)
    reviews = [{"status": "need_more", "answer_evidence_ids": ["ev_a"]}]
    evidence_view = {"evidence": [{"evidence_id": "ev_a"}]}
    merged, trace, prompt = apply_answer_context_delivery(
        mode="conservative", question="What is in the chart?", contexts=[{"evidence": []}],
        evidence_view=evidence_view, reviews=reviews, current_images=current,
        service=object(), asset_root="managed", page_root=None, max_crops=4, max_pages=2,
    )
    assert merged == current and prompt is None
    assert trace["status"] == "no_op" and trace["reason"] == "image_set_unchanged"
    assert trace["image_set_changed"] is False


def test_answerer_receives_delivery_prompt_without_loosening_citations():
    payloads = []

    def transport(payload):
        payloads.append(payload)
        return {
            "choices": [{"message": {"content": json.dumps({
                "schema_version": "chat-answer.v1", "status": "answered",
                "answer": "62% [ev_a]", "evidence_ids": ["ev_a"],
            })}, "finish_reason": "stop"}], "usage": {"total_tokens": 50},
        }

    client = OpenAICompatibleChatClient(
        base_url="http://offline.invalid", model="fake", require_api_key=False, transport=transport,
    )
    answerer = EvidenceAnswerer(client)
    result = answerer.answer(
        "Question?", {
            "evidence": [{"evidence_id": "ev_a", "text": "50 and 12"}],
            "answer_context_page_delivery": {"attached_delivery_evidence_ids": ["ev_a"]},
        },
        answer_mode="answered", gaps=[], budget=ModelCallBudget(), images=[image("p20")],
    )
    assert result["answer"] == "62% [ev_a]"
    assert "answer_context_page_delivery" in json.dumps(payloads[0]["messages"], ensure_ascii=False)


class Service:
    evidence_source = "knowledge_units"
    index_id = "fake"
    routing_allow_fallback = False
    routing_chapter_scope_fallback = False

    def build_task_context(self, plan, *, principals):
        return {
            "status": "sufficient", "task_id": "t", "evidence_source": "knowledge_units",
            "query_plan": plan, "coverage": {}, "conflicts": [], "gaps": [],
            "evidence_groups": [{"group_id": "g1", "group_ids": []}],
            "evidence": [
                {"evidence_id": "ev_a", "unit_id": "u1", "body_text": "chart text", "page_numbers": [20]},
                {"evidence_id": "ev_b", "unit_id": "u2", "body_text": "other", "page_numbers": [21]},
            ],
        }


class Planner:
    client = None

    def plan(self, question, history, *, budget):
        return build_query_plan(
            question, task_type="semantic",
            evidence_groups=[{"group_id": "g1", "query": question}],
            limits={"top_k": 2, "candidate_k": 2, "max_refill_rounds": 0},
        )


class NonReadyReviewer:
    def review(self, question, contexts, evidence_view, previous_reviews, *, budget):
        return validate_evidence_review({
            "schema_version": "evidence-review.v1", "status": "need_more",
            "reason": "image content needed", "clarification": "", "query": "",
            "task_type": "semantic", "document_ids": [], "new_evidence_groups": [],
            "answer_evidence_ids": ["ev_a"], "open_evidence_ids": [], "limits": {},
        })


class Answerer:
    response_format = True
    max_tokens = 3200
    client = None

    def __init__(self):
        self.seen = []

    def answer(self, question, evidence_view, *, answer_mode, gaps, budget, images=()):
        self.seen.append((evidence_view, list(images)))
        status = "answered" if images else answer_mode
        return {
            "schema_version": "chat-answer.v1", "status": status,
            "answer": f"62% [ev_a]", "evidence_ids": ["ev_a"],
        }


def test_engine_integration_is_opt_in_and_promotes_partial_when_pages_attached(monkeypatch):
    def fake_build(_contexts, _ids, **kwargs):
        if kwargs.get("max_crops") == 0:
            return [image("page20")], {"image_count": 1, "page_count": 1, "images": [], "rejected": []}
        return [], {"image_count": 0, "page_count": 0, "images": [], "rejected": []}

    monkeypatch.setattr(vision_module, "build_final_open_images", fake_build)
    answerer = Answerer()
    engine = AdaptiveChatEngine(
        service=Service(), principals={"group:dev"}, planner=Planner(), reviewer=NonReadyReviewer(),
        answerer=answerer, guardrails=PlanGuardrails(), max_replan_rounds=0,
        vision_asset_root="managed-assets", answer_context_page_delivery="conservative",
    )
    result = engine.run_turn("What is in the chart?", {})
    assert result["status"] == "answered" and result["answer_promoted_from_partial"] is True
    assert result["answer_context_page_delivery"]["status"] == "applied"
    assert answerer.seen[0][1] and "answer_context_page_delivery" in answerer.seen[0][0]

    off_answerer = Answerer()
    off_engine = AdaptiveChatEngine(
        service=Service(), principals={"group:dev"}, planner=Planner(), reviewer=NonReadyReviewer(),
        answerer=off_answerer, guardrails=PlanGuardrails(), max_replan_rounds=0,
        vision_asset_root="managed-assets",
    )
    off = off_engine.run_turn("What is in the chart?", {})
    assert off["status"] == "partial" and "answer_context_page_delivery" not in off
    assert "answer_context_page_delivery" not in off_answerer.seen[0][0]


def test_retry_keeps_images_and_delivery_prompt_consistent_with_pruned_view(monkeypatch):
    class TwoEvidenceService(Service):
        def build_task_context(self, plan, *, principals):
            ctx = super().build_task_context(plan, principals=principals)
            ctx["evidence"] = [
                {**ctx["evidence"][0], "body_text": "a" * 9000},
                {**ctx["evidence"][1], "body_text": "b" * 9000},
            ]
            return ctx

    class OpenReviewer(NonReadyReviewer):
        def review(self, question, contexts, evidence_view, previous_reviews, *, budget):
            review = super().review(
                question, contexts, evidence_view, previous_reviews, budget=budget,
            )
            review["open_evidence_ids"] = ["ev_b"]
            return review

    def fake_build(_contexts, ids, **kwargs):
        eid = list(ids)[0] if ids else "ev_unknown"
        audit_img = image(f"img-{eid}", page=20 if eid == "ev_a" else 21, eid=eid)
        return [audit_img], {"image_count": 1, "page_count": 1, "images": [], "rejected": []}

    class FlakyAnswerer(Answerer):
        def answer(self, question, evidence_view, **kwargs):
            self.seen.append((evidence_view, list(kwargs.get("images") or [])))
            if len(self.seen) == 1:
                raise ValueError("chat_model_response_content_empty")
            return {
                "schema_version": "chat-answer.v1", "status": "partial",
                "answer": "部分 [ev_b]", "evidence_ids": ["ev_b"],
            }

    monkeypatch.setattr(vision_module, "build_final_open_images", fake_build)
    answerer = FlakyAnswerer()
    engine = AdaptiveChatEngine(
        service=TwoEvidenceService(), principals={"group:dev"}, planner=Planner(),
        reviewer=OpenReviewer(), answerer=answerer, guardrails=PlanGuardrails(),
        max_replan_rounds=0, evidence_view_chars=20000,
        vision_asset_root="managed-assets", answer_context_page_delivery="conservative",
    )
    result = engine.run_turn("What is in the chart?", {})
    assert result.get("answer_retry_count") == 1 and len(answerer.seen) == 2
    view, imgs = answerer.seen[1]
    visible_ids = {row["evidence_id"] for row in view["evidence"]}
    assert imgs and all(i["audit"]["evidence_id"] in visible_ids for i in imgs)
    if "answer_context_page_delivery" in view:
        attached = view["answer_context_page_delivery"]["attached_delivery_evidence_ids"]
        assert set(attached) <= visible_ids


def test_compare_delivery_off_on_handles_fast_path_and_optional_judges():
    ns = runpy.run_path("scripts/eval/compare_delivery_off_on.py")
    build = ns["build_comparison"]
    tasks = [{"task_id": "d:1", "question": "q1"}, {"task_id": "d:2", "question": "q2"}, {"task_id": "d:3", "question": "q3"}]
    selection = [{"task_id": t["task_id"], "group": "A" if i < 2 else "B", "stratum": "s"} for i, t in enumerate(tasks)]
    off_scores = {t["task_id"]: {"run_status": "answered", "answer": {"correct": c}} for t, c in zip(tasks, [False, True, True])}
    on_scores = {t["task_id"]: {"run_status": "answered", "answer": {"correct": c}} for t, c in zip(tasks, [True, True, False])}
    off_runs = {t["task_id"]: {"prediction": "a"} for t in tasks}
    on_runs = {"d:1": {"prediction": "b"}, "d:2": {"prediction": "a"}, "d:3": {"prediction": "c"}}
    off_turns = {t["task_id"]: {"status": "answered", "stop_reason": "ready", "model_usage": {"used_tokens": 100, "used_calls": 2}} for t in tasks}
    on_turns = {
        "d:1": {"status": "answered", "stop_reason": "replan_budget_exhausted", "model_usage": {"used_tokens": 120, "used_calls": 3},
                "answer_context_page_delivery": {"status": "applied", "gate": {"trigger": True}, "image_set_changed": True, "attached_delivery_pages": [5]}},
        "d:2": {"status": "answered", "stop_reason": "vision_cascade_answered", "model_usage": {"used_tokens": 40, "used_calls": 2},
                "vision_cascade": {"answer_source": "b_independent_sum"}},
        "d:3": {"status": "partial", "stop_reason": "replan_budget_exhausted", "model_usage": {"used_tokens": 90, "used_calls": 2},
                "answer_context_page_delivery": {"status": "no_op", "reason": "image_set_unchanged", "gate": {"trigger": True}, "image_set_changed": False}},
    }
    res = build(
        tasks=tasks, selection_rows=selection, off_scores=off_scores, on_scores=on_scores,
        off_runs=off_runs, on_runs=on_runs, off_turns=off_turns, on_turns=on_turns,
        off_judges=None, on_judges=None,
    )
    ov = res["summary"]["overall"]
    assert ov["det_wins"] == 1 and ov["det_regressions"] == 1 and ov["off_det_correct"] == 2 and ov["on_det_correct"] == 2
    assert ov["off_semantic_correct"] is None
    assert ov["delivery_status_counts"] == {"applied": 1, "exited_before_delivery_module": 1, "no_op": 1}
    assert ov["on_image_set_changed_count"] == 1
    assert ov["off_tokens"] == 300 and ov["on_tokens"] == 250

    res_j = build(
        tasks=tasks, selection_rows=selection, off_scores=off_scores, on_scores=on_scores,
        off_runs=off_runs, on_runs=on_runs, off_turns=off_turns, on_turns=on_turns,
        off_judges={"d:3": {"correct": True}}, on_judges={"d:3": {"correct": True}},
    )
    assert res_j["summary"]["overall"]["semantic_regressions"] == 0
    assert res_j["summary"]["overall"]["on_semantic_correct"] == 3


def test_conservative_append_gate_and_missing_target_priority():
    gate = delivery_gate("What is in the chart?", [{"status": "need_more"}], mode="conservative_append")
    assert gate["trigger"] is True and gate["mode"] == "conservative_append"
    assert delivery_gate("What is revenue?", [{"status": "need_more"}], mode="conservative_append")["trigger"]
    assert not delivery_gate("What is in the chart?", [{"status": "ready"}], mode="conservative_append")["trigger"]

    contexts = [{"evidence": [
        {"evidence_id": "ev_open", "source_refs": [{"page_number": 17, "page_image_ref": "p17.png"}]},
        {"evidence_id": "ev_ans", "source_refs": [{"page_number": 18, "page_image_ref": "p18.png"}]},
        {"evidence_id": "ev_other", "source_refs": [{"page_number": 19, "page_image_ref": "p19.png"}]},
        {"evidence_id": "ev_hidden", "source_refs": [{"page_number": 20, "page_image_ref": "p20.png"}]},
    ]}]
    ev = {"evidence": [{"evidence_id": "ev_open"}, {"evidence_id": "ev_ans"}, {"evidence_id": "ev_other"}]}
    revs = [{"status": "need_more", "answer_evidence_ids": ["ev_ans", "ev_hidden"], "open_evidence_ids": ["ev_open"]}]
    cur = [image("p17", page=17, kind="page"), image("c17", page=17, kind="crop")]
    target_keys, page_ids = missing_page_candidates(contexts, ev, revs, cur)
    # 键是（文档, 页码）；这些夹具行没有 document_id，所以是 (None, 页码)。
    assert target_keys == [(None, 18), (None, 19)]  # 17 已整页附上，20 不可见，被排除
    assert page_ids[(None, 18)] == ["ev_ans"] and page_ids[(None, 19)] == ["ev_other"]


def test_merge_append_only_pages_never_drops_current_images():
    cur = [image("c1", page=1, kind="crop"), image("p1", page=1), image("p2", page=2)]
    delivery = [image("p3", page=3), image("p4", page=4), image("p5", page=5)]
    capped2, info2 = merge_append_only_pages(delivery, cur, page_cap=2)
    assert capped2 == cur and info2["added_image_count"] == 0
    capped4, info4 = merge_append_only_pages(delivery, cur, page_cap=4)
    assert [i["audit"]["sha256"] for i in capped4] == ["c1", "p1", "p2", "p3", "p4"]
    assert info4["merged_page_image_count"] == 4 and info4["added_image_count"] == 2


def test_apply_conservative_append_only_appends_missing_pages(monkeypatch):
    fake_rows = {
        "ev_ans": (18, "p18"), "ev_other": (19, "p19"), "ev_open": (17, "p17"),
    }

    def fake_build(_contexts, ids, **_kwargs):
        imgs = []
        for eid in ids:
            page, sha = fake_rows.get(eid, (None, None))
            if page is not None:
                imgs.append(image(sha, page=page, eid=eid))
        return imgs, {"image_count": len(imgs)}

    monkeypatch.setattr(vision_module, "build_final_open_images", fake_build)
    contexts = [{"evidence": [
        {"evidence_id": eid, "source_refs": [{"page_number": p, "page_image_ref": f"{p}.png"}]}
        for eid, (p, _sha) in fake_rows.items()
    ]}]
    ev = {"evidence": [{"evidence_id": eid} for eid in fake_rows]}
    cur = [image("c17", page=17, kind="crop", eid="ev_open"), image("p17", page=17, kind="page", eid="ev_open")]
    revs = [{"status": "need_more", "answer_evidence_ids": ["ev_ans"], "open_evidence_ids": ["ev_open"]}]

    merged, trace, prompt = apply_answer_context_delivery(
        mode="conservative_append", question="What is in the chart?", contexts=contexts,
        evidence_view=ev, reviews=revs, current_images=cur, service=object(),
        asset_root="managed", page_root=None, max_crops=4, max_pages=2,
    )
    assert trace["status"] == "applied" and trace["image_set_changed"] is True
    assert trace["attached_delivery_pages"] == [18, 19]
    assert [i["audit"]["sha256"] for i in merged] == ["c17", "p17", "p18", "p19"]
    assert prompt["mode"] == "conservative_append"

    # 当目标页图无法构建时回退原图原输入
    def empty_build(*_args, **_kwargs):
        return [], {"image_count": 0}
    monkeypatch.setattr(vision_module, "build_final_open_images", empty_build)
    m2, t2, p2 = apply_answer_context_delivery(
        mode="conservative_append", question="What is in the chart?", contexts=contexts,
        evidence_view=ev, reviews=revs, current_images=cur, service=object(),
        asset_root="managed", page_root=None, max_crops=4, max_pages=2,
    )
    assert m2 == cur and p2 is None and t2["status"] == "fallback"
    assert t2["reason"] == "no_new_delivery_pages_built"


def test_cli_config_flag_is_explicit_and_default_off():
    ns = runpy.run_path("scripts/eval/run_xiaorag.py")
    required = [
        "--tasks", "t.jsonl", "--task-manifest", "m.json", "--index", "idx",
        "--output-dir", "out", "--principal", "group:dev",
    ]
    default_config = ns["_config"](ns["build_parser"]().parse_args(required))
    assert default_config["answer_context_page_delivery"] == "off"
    custom = ns["_config"](ns["build_parser"]().parse_args(required + ["--answer-context-page-delivery", "conservative"]))
    assert custom["answer_context_page_delivery"] == "conservative"
    append_cfg = ns["_config"](ns["build_parser"]().parse_args(required + ["--answer-context-page-delivery", "conservative_append"]))
    assert append_cfg["answer_context_page_delivery"] == "conservative_append"
    AdaptiveChatEngine(
        service=Service(), principals={"group:dev"}, planner=Planner(), reviewer=NonReadyReviewer(),
        answerer=Answerer(), guardrails=PlanGuardrails(), max_replan_rounds=0,
        answer_context_page_delivery="conservative_append",
    )
