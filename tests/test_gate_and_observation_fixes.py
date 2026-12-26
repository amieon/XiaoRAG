"""2026-12-26 三路代码审查必修项的回归测试。

每条必修至少一条断言：这些路径在修复前都没有测试覆盖（966 项全绿也漏掉了它们）。
夹具尽量复用各模块已有测试里的构造器，不重复造轮子。
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import online.vision as vision_module
from evaluation.official_mmlong import load_official_scorer, score_official_extractions
from evaluation.runner import LocalBm25TaskSession
from online import build_query_plan
from online.answer_context_delivery import (
    apply_answer_context_delivery,
    missing_page_candidates,
    visual_or_table_question,
)
from online.answering import EvidenceAnswerer
from online.model_client import ModelCallBudget, OpenAICompatibleChatClient
from online.visual_cascade import _resolve_target_page
from online.visual_count import has_multi_page_scope, visual_count_intent
from online.visual_observations import (
    VisualCandidate,
    VisualCandidatePool,
    VisualObservation,
    VisualScope,
    build_visual_candidate_pool,
    can_sum_independent_assets,
    evaluate_independent_sum_gate,
)


# ---------------------------------------------------------------- 必修 1
def test_final_hits_override_keeps_earlier_searches():
    """服务层覆盖只该覆盖「本次检索」，不能把多轮检索的 retrieved 清成最后一轮。"""
    session = LocalBm25TaskSession.__new__(LocalBm25TaskSession)
    session.observations = []
    first = [{"document_id": "doc_a", "unit_id": "u1", "rank": 1, "page_numbers": [3]}]
    second = [{"document_id": "doc_b", "unit_id": "u2", "rank": 1, "page_numbers": [7]}]
    with patch("evaluation.runner.LocalBm25Session.search", side_effect=[first, second]):
        hits1 = LocalBm25TaskSession.search(session, "q1", top_k=5, candidate_k=5)
        session.observe_final_hits(hits1)
        hits2 = LocalBm25TaskSession.search(session, "q2", top_k=5, candidate_k=5)
        session.observe_final_hits(hits2)
        # 同一轮重复覆盖不应产生重复观测
        session.observe_final_hits(hits2)
    assert [(row["document_id"], row["page_number"]) for row in session.observations] == [
        ("doc_a", 3), ("doc_b", 7),
    ]


def test_reset_observations_clears_the_mark():
    session = LocalBm25TaskSession.__new__(LocalBm25TaskSession)
    session.observations = []
    hits = [{"document_id": "doc_a", "unit_id": "u1", "rank": 1, "page_numbers": [3]}]
    with patch("evaluation.runner.LocalBm25Session.search", return_value=hits):
        LocalBm25TaskSession.search(session, "q", top_k=5, candidate_k=5)
    session.reset_observations()
    session.observe_final_hits(hits)
    assert len(session.observations) == 1


# ---------------------------------------------------------------- 必修 2
def _ok_response(content="ok"):
    return {
        "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
        "usage": {"total_tokens": 8},
    }


def test_unknown_endpoint_never_gets_vendor_thinking_fields():
    payloads = []

    def transport(payload):
        payloads.append(payload)
        return _ok_response()

    client = OpenAICompatibleChatClient(
        base_url="https://api.openai.com/v1", model="gpt-4o",
        transport=transport, disable_thinking=True,
    )
    assert client.resolved_thinking_style == "none"
    client.complete(
        [{"role": "user", "content": "hi"}],
        budget=ModelCallBudget(max_calls=2, max_tokens=10000), max_tokens=512,
    )
    assert not {"thinking", "enable_thinking", "chat_template_kwargs"} & set(payloads[0])

    forced = OpenAICompatibleChatClient(
        base_url="https://api.openai.com/v1", model="gpt-4o",
        transport=transport, disable_thinking=True, disable_thinking_style="qwen",
    )
    forced.complete(
        [{"role": "user", "content": "hi"}],
        budget=ModelCallBudget(max_calls=2, max_tokens=10000), max_tokens=512,
    )
    assert payloads[1]["enable_thinking"] is False
    assert payloads[1]["chat_template_kwargs"] == {"enable_thinking": False}

    with pytest.raises(ValueError, match="disable_thinking_style_invalid"):
        OpenAICompatibleChatClient(
            base_url="https://api.deepseek.com/v1", model="deepseek-flash",
            transport=transport, disable_thinking_style="bogus",
        )


# ---------------------------------------------------------------- 必修 4
@pytest.mark.parametrize("question", [
    "How many people are in the images on pages 3 to 5?",
    "How many people are in the images on pages 3 through 5?",
    "第3页和第5页一共有多少人？",
    "第3页到第5页的图片里一共有多少个物体？",
])
def test_page_range_questions_never_reach_single_page_sum(question):
    assert has_multi_page_scope(question) is True
    intent = visual_count_intent(question)
    assert intent["supported"] is False
    assert intent["reason"] == "multi_page_scope_exceeds_single_page_sum"
    assert _resolve_target_page(question, [], set()) == (None, "question_multi_page_scope")


def test_single_page_question_is_still_supported():
    question = "How many people are in the image on page 3?"
    assert has_multi_page_scope(question) is False
    assert visual_count_intent(question)["supported"] is True
    assert _resolve_target_page(question, [], set()) == (3, "question_explicit_page")


# ---------------------------------------------------------------- 必修 3
def _crop(key, evidence_id, document_id, rect):
    return VisualCandidate(
        key=key, kind="crop",
        scope=VisualScope(
            evidence_id=evidence_id, page_number=5, block_id=key,
            source_type="crop", page_rect=rect, document_id=document_id,
        ),
        coordinate_basis="test",
    )


def _pool(candidates):
    return VisualCandidatePool(
        crop_candidates=tuple(candidates), page_candidates=(), not_applicable=(),
        invalid_crops=(), selected_crop_keys=tuple(item.key for item in candidates),
        max_images=8,
    )


def _observed(candidate):
    return VisualObservation(scope=candidate.scope, status="observed", objects=())


def test_cross_document_same_page_is_never_summed():
    left = _crop("doc1:5:b1", "ev_doc1", "doc1", (0, 0, 40, 40))
    right = _crop("doc2:5:b1", "ev_doc2", "doc2", (50, 0, 90, 40))
    pool = _pool([left, right])
    observations = {left.key: _observed(left), right.key: _observed(right)}
    gate = evaluate_independent_sum_gate(pool, observations)
    assert gate["can_sum"] is False
    assert "target_document_scope_not_single" in gate["reasons"]
    assert gate["target_document_count"] == 2
    assert can_sum_independent_assets(pool, observations) is False


def test_single_document_same_page_still_sums():
    left = _crop("doc1:5:b1", "ev_a", "doc1", (0, 0, 40, 40))
    right = _crop("doc1:5:b2", "ev_b", "doc1", (50, 0, 90, 40))
    pool = _pool([left, right])
    observations = {left.key: _observed(left), right.key: _observed(right)}
    gate = evaluate_independent_sum_gate(pool, observations)
    assert gate["can_sum"] is True and gate["reasons"] == []


# ---------------------------------------------------------------- 必修 5
def test_unknown_page_block_is_not_silently_dropped_when_target_page_given(tmp_path):
    asset_root = tmp_path / "assets_root"
    (asset_root / "pages").mkdir(parents=True)
    content = b"fake-png-bytes-not-blank-12345"
    digest = hashlib.sha256(content).hexdigest()
    managed = asset_root / "assets" / digest[:2] / f"{digest}.png"
    managed.parent.mkdir(parents=True)
    managed.write_bytes(content)
    (asset_root / "pages" / "0001.png").write_bytes(content)

    file_meta = {
        "schema_version": "asset-file.v1", "path": f"assets/{digest[:2]}/{digest}.png",
        "sha256": digest, "size_bytes": len(content), "mime_type": "image/png",
    }
    b1_ref = {
        "block_id": "b1", "page_number": 1, "bbox": [0, 0, 100, 100],
        "page_image_ref": "pages/0001.png",
    }
    unit = {
        "unit_id": "u1", "document_id": "doc1", "page_numbers": [1, 2],
        "source_refs": [b1_ref],
        # b2 没有任何 source_ref，页码未知
        "asset_refs": [{"block_id": "b1", "file": file_meta}, {"block_id": "b2"}],
        "block_metadata": [
            {"block_id": "b1", "kind": "image"}, {"block_id": "b2", "kind": "image"},
        ],
    }
    row = {
        "evidence_id": "ev_u1", "document_id": "doc1", "unit_id": "u1",
        "page_numbers": [1, 2], "source_refs": [b1_ref],
    }
    service = SimpleNamespace(
        sessions={"knowledge_units": SimpleNamespace(units_by_id={"u1": unit})},
    )
    pool = build_visual_candidate_pool(
        [{"evidence": [row]}], allowed_evidence_ids={"ev_u1"}, service=service,
        asset_root=asset_root, page_root=None, target_page_number=1, max_images=8,
    )
    assert [item["block_id"] for item in pool.invalid_crops] == ["b2"]
    assert pool.invalid_crops[0]["document_id"] == "doc1"
    assert pool.scope_complete is False
    candidate = pool.crop_candidates[0]
    gate = evaluate_independent_sum_gate(pool, {candidate.key: _observed(candidate)})
    assert gate["can_sum"] is False
    assert "candidate_coverage_incomplete" in gate["reasons"]


# ---------------------------------------------------------------- 必修 7
def _page_image(sha, *, page, document_id, evidence_id, kind="page"):
    return {
        "mime_type": "image/png", "data_base64": "aGVsbG8=",
        "audit": {
            "evidence_id": evidence_id, "page_number": page, "source_type": kind,
            "sha256": sha, "block_id": None, "document_id": document_id,
        },
    }


def test_delivery_keys_pages_by_document_not_by_page_number(monkeypatch):
    contexts = [{"evidence": [
        {"evidence_id": "ev_doc1", "document_id": "doc1",
         "source_refs": [{"page_number": 5, "page_image_ref": "d1p5.png"}]},
        {"evidence_id": "ev_doc2", "document_id": "doc2",
         "source_refs": [{"page_number": 5, "page_image_ref": "d2p5.png"}]},
    ]}]
    evidence_view = {"evidence": [{"evidence_id": "ev_doc1"}, {"evidence_id": "ev_doc2"}]}
    reviews = [{"status": "need_more", "answer_evidence_ids": ["ev_doc2"]}]
    current = [_page_image("d1p5", page=5, document_id="doc1", evidence_id="ev_doc1")]

    def fake_build(_contexts, ids, **_kwargs):
        return [_page_image("d2p5", page=5, document_id="doc2", evidence_id=list(ids)[0])], {
            "image_count": 1,
        }

    monkeypatch.setattr(vision_module, "build_final_open_images", fake_build)

    target_keys, page_ids = missing_page_candidates(contexts, evidence_view, reviews, current)
    # doc1 的第 5 页已附上，但 doc2 的第 5 页仍然缺；只按整数页码做键会把它误判成已附上。
    assert target_keys == [("doc2", 5)]
    assert page_ids[("doc2", 5)] == ["ev_doc2"]

    merged, trace, _prompt = apply_answer_context_delivery(
        mode="conservative_append", question="What is in the chart?", contexts=contexts,
        evidence_view=evidence_view, reviews=reviews, current_images=current,
        service=object(), asset_root="managed", page_root=None, max_crops=4, max_pages=2,
    )
    assert trace["status"] == "applied"
    assert [image["audit"]["sha256"] for image in merged] == ["d1p5", "d2p5"]
    assert trace["attached_delivery_page_keys"] == [
        {"document_id": "doc2", "page_number": 5},
    ]


# ---------------------------------------------------------------- 必修 8
def test_retry_gate_uses_images_actually_sent(monkeypatch):
    """重试视图减半把图片裁掉后，门控不能再用旧 vision_images 判定「有图支撑」。"""
    from test_online_chat import (
        FakeSession, StubPlanner, make_engine, make_plan, review, text_unit,
    )

    def fake_build(_contexts, ids, **_kwargs):
        eid = list(ids)[0] if ids else "ev_x"
        return [{
            "mime_type": "image/png", "data_base64": "aGVsbG8=",
            "audit": {
                "evidence_id": eid, "page_number": 5, "source_type": "crop",
                "block_id": "b1", "sha256": "sha-" + eid,
            },
        }], {"image_count": 1, "page_count": 0, "images": [], "rejected": []}

    monkeypatch.setattr(vision_module, "build_final_open_images", fake_build)

    class OpenReviewer:
        def review(self, question, contexts, evidence_view, previous_reviews, *, budget):
            rows = evidence_view["evidence"]
            long_id = max(rows, key=lambda row: len(row.get("text") or ""))["evidence_id"]
            return review(
                "need_more", query="inspect image", open_ids=[long_id],
                groups=[{"group_id": "g1", "query": "inspect image", "required": True}],
            )

    class FlakyAnswerer:
        max_tokens = 3200

        def __init__(self):
            self.calls = []

        def answer(self, question, evidence_view, *, answer_mode, gaps, budget, images=()):
            visible = [row["evidence_id"] for row in evidence_view["evidence"]]
            self.calls.append({
                "answer_mode": answer_mode,
                "visible": visible,
                "images": [item["audit"]["evidence_id"] for item in images],
            })
            if len(self.calls) == 1:
                raise ValueError("chat_model_response_content_empty:finish_reason='stop'")
            return {
                "schema_version": "chat-answer.v1", "status": "answered",
                "answer": f"answer [{visible[0]}]", "evidence_ids": [visible[0]],
            }

    answerer = FlakyAnswerer()
    engine = make_engine(
        FakeSession([text_unit("u1", "short evidence text"), text_unit("u2", "x" * 6000)]),
        StubPlanner(make_plan()), OpenReviewer(), answerer,
        max_replan_rounds=0, evidence_view_chars=16000,
        vision_asset_root="managed-assets",
    )
    result = engine.run_turn("图里是什么", {})
    assert len(answerer.calls) == 2
    assert answerer.calls[0]["images"] and answerer.calls[1]["images"] == []
    assert result.get("answer_promoted_from_partial") is not True
    assert result["status"] == "partial"
    assert result.get("error") == "chat_answer_status_does_not_match_runtime_mode"


# ---------------------------------------------------------------- 必修 9
def test_no_image_partial_round_prompt_matches_the_gate(monkeypatch):
    import online.answering as answering_module

    captured = {}

    def fake_complete_json(
        client, *, system_prompt, payload, validator, budget, max_tokens,
        response_format=True, images=(), use_reserved=False, disable_thinking=None,
    ):
        captured["system"] = system_prompt
        captured["images"] = list(images)
        return {
            "schema_version": "chat-answer.v1", "status": "partial",
            "answer": "缺证据 [ev_a]", "evidence_ids": ["ev_a"],
        }

    monkeypatch.setattr(answering_module, "complete_json", fake_complete_json)
    answerer = EvidenceAnswerer(object(), max_tokens=512)
    view = {"evidence": [{"evidence_id": "ev_a", "text": "x", "record_type": "fact"}]}

    answerer.answer("q", view, answer_mode="partial", gaps=[], budget=object())
    assert "status 必须保持 partial" in captured["system"]
    assert captured["images"] == []

    answerer.answer(
        "q", view, answer_mode="partial", gaps=[], budget=object(),
        images=[{"audit": {"evidence_id": "ev_a"}}],
    )
    assert "status 必须保持 partial" not in captured["system"]

    answerer.answer("q", view, answer_mode="answered", gaps=[], budget=object())
    assert "status 必须保持 partial" not in captured["system"]


# ---------------------------------------------------------------- 必修 6
def test_neighbor_replacement_never_breaks_a_covered_required_group():
    from test_neighbor_expansion import service, unit

    units = [
        unit("u1", "Alpha revenue table values", 10),
        unit("u2", "Revenue appendix miscellaneous notes", 10),
        unit("u3", "Alpha revenue table continued values", 11),
    ]
    svc, _session = service(units, ["u1", "u2", "u3"])
    plan = build_query_plan(
        "Alpha revenue table values", task_type="semantic",
        evidence_groups=[{
            "group_id": "g1", "query": "Alpha revenue table values",
            "required": True, "min_evidence_count": 2,
        }],
        limits={
            "top_k": 2, "candidate_k": 2, "max_refill_rounds": 0,
            "context_budget_chars": 1000,
        },
    )
    result = svc.build_task_context(
        plan, principals=["group:dev"],
        question="Alpha revenue table values on page 10",
    )
    assert result["status"] == "sufficient"
    assert not [
        row for row in result["evidence"]
        if row["derivation"] == "page_neighbor_expansion"
    ]
    trace = result["neighbor_expansion"]
    assert trace["added_count"] == 0
    assert trace["skipped_coverage_guard"] >= 1


# ---------------------------------------------------------------- 建议修
def test_official_scorer_keeps_score_error(tmp_path):
    module = tmp_path / "eval_score.py"
    module.write_text(
        "def eval_score(gt, pred, answer_format):\n"
        "    if answer_format == 'Int':\n"
        "        return int(pred)\n"
        "    return 1.0\n",
        encoding="utf-8",
    )
    scorer = load_official_scorer(module)
    assert scorer("41", "4,257", "Int") == 0.0
    assert scorer.last_error and "ValueError" in scorer.last_error
    assert scorer("41", "41", "Int") == 41.0
    assert scorer.last_error is None

    rows, _summary = score_official_extractions(
        [{"task_id": "t1"}],
        [{
            "task_id": "t1", "status": "extracted", "pred": "4,257",
            "pred_format": "Integer",
            "extracted_res": "Extracted answer: 4,257\nAnswer format: Integer",
            "prediction": "4,257",
        }],
        {"t1": {
            "answer": "4257", "answer_format": "Int", "evidence_pages": "[1]",
            "evidence_sources": "['Table']", "document_type": "Financial report",
        }},
        scorer, allow_partial=True,
    )
    assert rows[0]["score"] == 0.0
    assert rows[0]["score_error"] and "ValueError" in rows[0]["score_error"]


def test_missing_baseline_row_is_not_counted_as_a_win():
    ns = runpy.run_path("scripts/eval/compare_full_runs.py")
    tasks = [{"task_id": "d:1", "question": "q1"}, {"task_id": "d:2", "question": "q2"}]
    res = ns["build_full_comparison"](
        tasks=tasks,
        baseline_scores={"d:1": {"run_status": "answered", "answer": {"correct": False}}},
        new_scores={
            "d:1": {"run_status": "answered", "answer": {"correct": True}},
            "d:2": {"run_status": "answered", "answer": {"correct": True}},
        },
        baseline_judges={}, new_judges={}, baseline_runs={}, new_runs={},
        baseline_turns={}, new_turns={},
    )
    summary = res["summary"]
    assert summary["baseline_missing_score_rows"] == 1
    assert summary["compared_tasks"] == 1
    assert summary["merged_wins"] == 1
    assert summary["merged_net_gain"] == 1


def test_table_substring_words_are_not_table_questions():
    assert visual_or_table_question(
        "Which portable device has the longest battery life?",
    ) is False
    assert visual_or_table_question("What is the total in the table?") is True


def test_max_pages_zero_disables_page_delivery(monkeypatch):
    contexts = [{"evidence": [
        {"evidence_id": "ev_a", "document_id": "doc1",
         "source_refs": [{"page_number": 18, "page_image_ref": "p18.png"}]},
    ]}]
    evidence_view = {"evidence": [{"evidence_id": "ev_a"}]}
    reviews = [{"status": "need_more", "answer_evidence_ids": ["ev_a"]}]

    def fake_build(*_args, **_kwargs):
        raise AssertionError("max_pages=0 时不该再构建交付整页图")

    monkeypatch.setattr(vision_module, "build_final_open_images", fake_build)
    merged, trace, prompt = apply_answer_context_delivery(
        mode="conservative_append", question="What is in the chart?", contexts=contexts,
        evidence_view=evidence_view, reviews=reviews, current_images=[],
        service=object(), asset_root="managed", page_root=None, max_crops=4, max_pages=0,
    )
    assert merged == [] and prompt is None
    assert trace["status"] == "no_op"
    assert trace["reason"] == "vision_max_pages_disabled"


def test_delivery_images_cannot_bypass_block_unverified_text_answer(monkeypatch):
    from test_online_chat import (
        FakeSession, StubAnswerer, StubPlanner, StubReviewer, make_engine, make_plan,
        review, text_unit,
    )
    import online.evidence_synthesis as synthesis_module

    def fake_build(_contexts, ids, **_kwargs):
        return [], {"image_count": 0, "page_count": 0, "images": [], "rejected": []}

    monkeypatch.setattr(vision_module, "build_final_open_images", fake_build)
    monkeypatch.setattr(
        synthesis_module, "evidence_synthesis_intent",
        lambda question, view: {
            "trigger": True, "reason": "test_trigger", "operation": "difference",
        },
    )

    engine = make_engine(
        FakeSession([text_unit("u1", "正文")]),
        StubPlanner(make_plan()),
        StubReviewer(review(
            "need_more", query="inspect image",
            groups=[{"group_id": "g1", "query": "inspect image", "required": True}],
        )),
        StubAnswerer(),
        max_replan_rounds=0, evidence_synthesis_mode="auto",
        answer_context_page_delivery="conservative_append",
        vision_asset_root="managed-assets",
    )
    monkeypatch.setattr(
        engine, "_run_synthesis_with_visual_check",
        lambda **kwargs: (
            None,
            {"mode": "auto", "status": "fallback",
             "block_unverified_text_answer": True},
            [],
        ),
    )
    result = engine.run_turn("图里是什么", {})
    trace = result.get("answer_context_page_delivery") or {}
    assert trace.get("status") == "not_applicable"
    assert trace.get("reason") == "blocked_unverified_text_answer"
    assert result.get("answer_promoted_from_partial") is not True


def test_proxy_endpoint_deepseek_model_still_receives_official_thinking_field():
    sent = []

    def transport(payload):
        sent.append(payload)
        return model_response({"ok": True})

    from online.model_client import OpenAICompatibleChatClient, ModelCallBudget
    from test_online_chat import model_response
    client = OpenAICompatibleChatClient(
        base_url="https://relay-proxy.example.com/v1", model="deepseek-flash",
        require_api_key=False, disable_thinking=False, transport=transport,
    )
    # 单次调用请求关思考（与外层重试/抽取器路径一致）
    from online.model_client import complete_json
    complete_json(
        client, system_prompt="s", payload={"q": "x"},
        validator=lambda v: v, budget=ModelCallBudget(max_calls=2, max_tokens=1000),
        max_tokens=256, disable_thinking=True,
    )
    assert sent[-1].get("thinking") == {"type": "disabled"}
    assert "enable_thinking" not in sent[-1]
