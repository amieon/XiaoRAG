from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

import pytest
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from online import (
    AdaptiveChatEngine,
    ConversationSession,
    EvidenceAnswerer,
    EvidenceReviewer,
    EvidenceTaskService,
    ModelBudgetExceeded,
    ModelCallBudget,
    OpenAICompatibleChatClient,
    PlanGuardrails,
    QueryPlanner,
    build_query_plan,
    complete_json,
    evidence_prompt_view,
    parse_json_content,
    plan_from_review,
    principal_scope_hash,
    retrieval_call_upper_bound,
    validate_chat_answer,
    validate_evidence_review,
)


def text_unit(uid: str, text: str, *, document_id: str = "doc1", principal: str = "group:dev") -> dict:
    return {
        "schema_version": "retrieval-unit.v1",
        "unit_id": uid,
        "document_id": document_id,
        "parent_id": f"parent:{document_id}",
        "embedding_text": text,
        "body_text": text,
        "context_prefix": "",
        "title_path": ["第一章"],
        "clause_path": [],
        "source_refs": [{"block_id": f"block:{uid}", "page_number": 1}],
        "page_numbers": [1],
        "security": {"classification": "internal", "allowed_principals": [principal]},
        "quality_status": "pass",
        "content_hash": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "asset_refs": [],
    }


class FakeSession:
    def __init__(self, units, responder=None):
        self.units_by_id = {unit["unit_id"]: unit for unit in units}
        self.responder = responder
        self.calls = []

    def search(self, query, **options):
        self.calls.append((query, deepcopy(options)))
        allowed = set(options["allowed_unit_ids"])
        ids = sorted(allowed) if self.responder is None else self.responder(query, options)
        return [
            {"unit_id": uid, "mode": "fake", "rank": rank, "score": 1.0 / rank}
            for rank, uid in enumerate((uid for uid in ids if uid in allowed), 1)
        ]


def make_plan(query="初始查询", *, docs=(), groups=None, refill=0, refill_queries=()) -> dict:
    return build_query_plan(
        query,
        task_type="generic",
        document_ids=docs,
        evidence_groups=groups or [{
            "group_id": "g1", "query": query, "required": True,
            "refill_queries": list(refill_queries),
        }],
        limits={
            "top_k": 10, "candidate_k": 10, "max_refill_rounds": refill,
            "context_budget_chars": 12000,
        },
    )


def model_response(value, *, tokens=10) -> dict:
    content = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return {
        "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
        "usage": {"total_tokens": tokens},
    }


class QueueTransport:
    def __init__(self, *items):
        self.items = list(items)
        self.payloads = []

    def __call__(self, payload):
        self.payloads.append(deepcopy(payload))
        if not self.items:
            raise AssertionError("unexpected_model_call")
        item = self.items.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def fake_client(transport) -> OpenAICompatibleChatClient:
    return OpenAICompatibleChatClient(
        base_url="http://model.invalid/v1", model="fake", transport=transport,
        require_api_key=False,
    )


def review(status="ready", *, query="", groups=None, clarification="", reason="复核完成",
           answer_ids=(), open_ids=()) -> dict:
    return validate_evidence_review({
        "schema_version": "evidence-review.v1", "status": status, "reason": reason,
        "clarification": clarification, "query": query, "task_type": "generic",
        "document_ids": [], "new_evidence_groups": groups or [], "limits": {},
        "answer_evidence_ids": list(answer_ids), "open_evidence_ids": list(open_ids),
    })


class StubPlanner:
    def __init__(self, *plans):
        self.plans = list(plans)
        self.calls = []
        self.client = None

    def plan(self, question, history, *, budget):
        self.calls.append((question, deepcopy(history)))
        item = self.plans.pop(0)
        if isinstance(item, Exception):
            raise item
        return deepcopy(item)


class StubReviewer:
    def __init__(self, *reviews):
        self.reviews = list(reviews)
        self.calls = []

    def review(self, question, contexts, evidence_view, previous_reviews, *, budget):
        self.calls.append((question, len(contexts), len(evidence_view["evidence"])))
        item = self.reviews.pop(0)
        if isinstance(item, Exception):
            raise item
        return deepcopy(item)


class StubAnswerer:
    def __init__(self, result=None):
        self.result = result
        self.calls = []

    def answer(self, question, evidence_view, *, answer_mode, gaps, budget, images=()):
        evidence_id = evidence_view["evidence"][0]["evidence_id"]
        self.calls.append((question, answer_mode, deepcopy(evidence_view), list(images)))
        if isinstance(self.result, Exception):
            raise self.result
        if self.result is not None:
            return deepcopy(self.result)
        return {
            "schema_version": "chat-answer.v1", "status": answer_mode,
            "answer": f"依据文档回答 [{evidence_id}]", "evidence_ids": [evidence_id],
        }


def make_engine(session, planner, reviewer, answerer=None, **options):
    service = EvidenceTaskService(session, index_id="sha256:test")
    return AdaptiveChatEngine(
        service=service, principals={"group:dev"}, planner=planner, reviewer=reviewer,
        answerer=answerer or StubAnswerer(), guardrails=PlanGuardrails(), **options,
    )


def test_chat_turn_records_answer_view_ids_beyond_cited_ids():
    # 检索到 2 条证据，StubAnswerer 只引用第 1 条；answer_view_evidence_ids 必须保留全部 2 条视图证据。
    u1 = text_unit("u1", "正文第一段", document_id="doc1")
    u2 = dict(text_unit("u2", "补充第二段", document_id="doc1"), page_numbers=[5],
              source_refs=[{"block_id": "block:u2", "page_number": 5}])
    engine = make_engine(
        FakeSession([u1, u2]), StubPlanner(make_plan("问题")), StubReviewer(review("ready")),
        StubAnswerer(),
    )
    result = engine.run_turn("问题", {}, budget=ModelCallBudget())
    assert result["status"] == "answered"
    assert len(result["evidence_ids"]) == 1
    assert set(result["answer_view_evidence_ids"]) == {row["evidence_id"] for row in result["task_contexts"][-1]["evidence"]}
    assert len(result["answer_view_evidence_ids"]) >= 2


def test_planner_accepts_generic_and_runtime_document_scope_without_model_privileges():
    raw = make_plan("开放任务", docs=["doc1"])
    raw["task_type"] = "generic"
    transport = QueueTransport(model_response(raw))
    planner = QueryPlanner(
        fake_client(transport), guardrails=PlanGuardrails(allowed_document_ids=("doc1", "doc2")),
    )
    result = planner.plan("指代问题", {"summary": "历史不是证据"}, budget=ModelCallBudget())
    assert result["task_type"] == "generic"
    assert result["document_ids"] == ["doc1"]
    request_text = transport.payloads[0]["messages"][-1]["content"]
    assert "principals" not in request_text and "PGVECTOR_DSN" not in request_text
    system_prompt = transport.payloads[0]["messages"][0]["content"]
    assert '"schema_version": "query-plan.v1"' in system_prompt
    assert '"evidence_groups": [' in system_prompt
    assert '"limits": {' in system_prompt
    assert "limits.context_budget_chars ≤ 12000" in system_prompt
    assert "limits.top_k ≤ 20" in system_prompt

    inherited = make_plan("继承运行时范围")
    inherited["document_ids"] = []
    constrained = PlanGuardrails(allowed_document_ids=("doc1", "doc2")).constrain(inherited)
    assert constrained["document_ids"] == ["doc1", "doc2"]


@pytest.mark.parametrize("mutate, error", [
    (lambda p: p.update({"principals": ["admin"]}), "unknown_fields"),
    (lambda p: p.update({"document_ids": ["doc2"]}), "scope_escapes"),
    (lambda p: p["limits"].update({"top_k": 21, "candidate_k": 30}), "retrieval_budget"),
    (lambda p: p["limits"].update({"candidate_k": 201}), "retrieval_budget"),
    (lambda p: p["limits"].update({"context_budget_chars": 12001}), "context_budget"),
    (lambda p: p["limits"].update({"max_refill_rounds": 2}), "refill_budget"),
])
def test_plan_guardrails_reject_model_scope_and_budget_escalation(mutate, error):
    value = make_plan("问题", docs=["doc1"])
    mutate(value)
    guardrails = PlanGuardrails(allowed_document_ids=("doc1",), max_refill_rounds=1)
    with pytest.raises(ValueError, match=error):
        guardrails.constrain(value)


def test_guardrail_rejects_too_many_groups_and_invalid_runtime_configuration():
    value = make_plan("问题", groups=[{"group_id": f"g{i}", "query": f"q{i}"} for i in range(3)])
    with pytest.raises(ValueError, match="group_budget"):
        PlanGuardrails(max_groups=2).constrain(value)
    with pytest.raises(ValueError, match="max_candidate_k"):
        PlanGuardrails(max_top_k=20, max_candidate_k=10)
    with pytest.raises(ValueError, match="allowed_document_ids"):
        PlanGuardrails(allowed_document_ids=("doc1", "doc1"))


def test_complete_json_repairs_once_then_fails_closed_and_requires_complete_fence():
    transport = QueueTransport(model_response("not json"), model_response({"value": 1}))
    client = fake_client(transport)
    result = complete_json(
        client, system_prompt="test", payload={},
        validator=lambda value: {"value": value["value"]}, budget=ModelCallBudget(), max_tokens=128,
    )
    assert result == {"value": 1}
    assert len(transport.payloads) == 2
    assert "validation_error" in transport.payloads[1]["messages"][-1]["content"]

    failing = QueueTransport(model_response("bad"), model_response("still bad"))
    with pytest.raises(ValueError, match="contract_validation_failed"):
        complete_json(
            fake_client(failing), system_prompt="test", payload={},
            validator=lambda value: {"value": value["value"]}, budget=ModelCallBudget(), max_tokens=128,
        )
    assert len(failing.payloads) == 2
    assert parse_json_content("```json\n{\"value\": 1}\n```") == {"value": 1}
    with pytest.raises(ValueError, match="fence_must_be_complete"):
        parse_json_content("```json\n{\"value\": 1}")


def test_model_call_and_reported_token_budgets_stop_before_or_after_call():
    budget = ModelCallBudget(max_calls=1, max_tokens=1000)
    client = fake_client(QueueTransport(model_response({"ok": True})))
    messages = [{"role": "user", "content": "短问题"}]
    client.complete(messages, budget=budget, max_tokens=128)
    with pytest.raises(ModelBudgetExceeded, match="call_budget"):
        client.complete(messages, budget=budget, max_tokens=128)

    reported = ModelCallBudget(max_calls=1, max_tokens=200)
    over_reporting = fake_client(QueueTransport(model_response({"ok": True}, tokens=201)))
    with pytest.raises(ModelBudgetExceeded, match="after_call"):
        over_reporting.complete(messages, budget=reported, max_tokens=128)
    assert reported.tokens == 201

    preflight = ModelCallBudget(max_calls=1, max_tokens=128)
    with pytest.raises(ModelBudgetExceeded, match="before_call"):
        client.complete(messages, budget=preflight, max_tokens=128)
    assert preflight.calls == 0


def test_answer_token_reservation_is_exclusive_and_released():
    budget = ModelCallBudget(max_calls=2, max_tokens=1000)
    messages = [{"role": "user", "content": "短问题"}]
    budget.reserve_tokens(400)
    with pytest.raises(ModelBudgetExceeded, match="before_call"):
        budget.begin(messages, 700)
    assert budget.calls == 0
    assert budget.begin(messages, 700, use_reserved=True) > 0
    assert budget.calls == 1
    budget.release_tokens(400)
    assert budget.reserved_tokens == 0
    assert budget.snapshot()["reserved_tokens"] == 0


def test_ready_answer_uses_only_retained_evidence_and_actual_search_count():
    session = FakeSession([text_unit("u1", "系统支持增量更新。")])
    answerer = StubAnswerer()
    engine = make_engine(session, StubPlanner(make_plan()), StubReviewer(review()), answerer)
    result = engine.run_turn("如何更新？", {"recent_turns": []})
    evidence_id = result["task_contexts"][0]["evidence"][0]["evidence_id"]
    assert result["status"] == "answered" and result["stop_reason"] == "ready"
    assert result["evidence_ids"] == [evidence_id]
    assert f"[{evidence_id}]" in result["answer"]
    assert result["search_call_count"] == 1
    assert answerer.calls[0][1] == "answered"
    serialized = json.dumps(answerer.calls[0][2], ensure_ascii=False)
    assert "allowed_principals" not in serialized and "security" not in serialized


def test_ready_with_empty_evidence_is_rejected_without_calling_answerer():
    session = FakeSession([text_unit("u1", "正文")], lambda q, o: [])
    answerer = StubAnswerer()
    engine = make_engine(session, StubPlanner(make_plan()), StubReviewer(review()), answerer)
    result = engine.run_turn("无证据问题", {})
    assert result["status"] == "insufficient"
    assert result["stop_reason"] == "ready_rejected_without_evidence"
    assert result["evidence_ids"] == [] and answerer.calls == []


def test_need_more_builds_new_plan_and_continues_with_new_evidence():
    units = [text_unit("u1", "第一条证据"), text_unit("u2", "第二条证据", document_id="doc2")]
    session = FakeSession(units, lambda q, o: ["u1"] if q == "第一步" else ["u2"])
    need_more = review(
        "need_more", query="第二步",
        groups=[{"group_id": "new", "query": "第二步", "required": True}],
        reason="还缺第二份文档",
    )
    engine = make_engine(
        session, StubPlanner(make_plan("第一步")), StubReviewer(need_more, review()),
    )
    result = engine.run_turn("两步问题", {})
    assert result["status"] == "answered" and result["stop_reason"] == "ready"
    assert len(result["plans"]) == 2 and len(result["reviews"]) == 2
    assert result["plans"][1]["query"] == "第二步"
    assert {row["unit_id"] for context in result["task_contexts"] for row in context["evidence"]} == {"u1", "u2"}
    assert result["search_call_count"] == 2


def test_outer_replan_is_limited_to_two_and_final_answer_is_partial():
    units = [text_unit(f"u{i}", f"证据{i}") for i in range(4)]

    def responder(query, options):
        return {"第一步": ["u0"], "第二步": ["u1"], "第三步": ["u2"]}[query]

    reviews = [
        review("need_more", query="第二步", groups=[{"group_id": "n2", "query": "第二步"}]),
        review("need_more", query="第三步", groups=[{"group_id": "n3", "query": "第三步"}]),
        review("need_more", query="第四步", groups=[{"group_id": "n4", "query": "第四步"}]),
    ]
    answerer = StubAnswerer()
    engine = make_engine(
        FakeSession(units, responder), StubPlanner(make_plan("第一步")),
        StubReviewer(*reviews), answerer, max_replan_rounds=2,
    )
    result = engine.run_turn("持续补证", {})
    assert result["stop_reason"] == "replan_budget_exhausted"
    assert result["status"] == "partial" and len(result["plans"]) == 3
    assert len(result["reviews"]) == 3 and answerer.calls[0][1] == "partial"


def test_repeated_replan_queries_stop_before_another_retrieval():
    session = FakeSession([text_unit("u1", "证据")])
    repeated = review(
        "need_more", query="重复改写", groups=[{"group_id": "renamed", "query": "初始查询"}],
    )
    engine = make_engine(session, StubPlanner(make_plan()), StubReviewer(repeated))
    result = engine.run_turn("问题", {})
    assert result["stop_reason"] == "repeated_plan_or_queries"
    assert result["status"] == "partial"
    assert len(result["plans"]) == 1 and len(session.calls) == 1


def test_need_more_without_new_evidence_stops_instead_of_query_oscillation():
    session = FakeSession([text_unit("u1", "正文")], lambda q, o: [])
    need_more = review(
        "need_more", query="另一个查询", groups=[{"group_id": "n2", "query": "另一个查询"}],
    )
    engine = make_engine(session, StubPlanner(make_plan()), StubReviewer(need_more))
    result = engine.run_turn("无结果", {})
    assert result["stop_reason"] == "no_new_evidence_progress"
    assert result["status"] == "insufficient"
    assert len(result["plans"]) == 1 and len(session.calls) == 1


def test_clarify_and_impossible_are_terminal_and_do_not_fake_an_answer():
    clarify = review("clarify", clarification="请说明要比较哪个版本？")
    engine = make_engine(
        FakeSession([text_unit("u1", "正文")]), StubPlanner(make_plan()), StubReviewer(clarify),
    )
    clarified = engine.run_turn("它怎么样？", {})
    assert clarified["status"] == "clarify" and clarified["answer"] == "请说明要比较哪个版本？"
    assert clarified["stop_reason"] == "clarification_required"

    empty = FakeSession([text_unit("u1", "正文")], lambda q, o: [])
    impossible = make_engine(empty, StubPlanner(make_plan()), StubReviewer(review("impossible")))
    result = impossible.run_turn("不存在的事实", {})
    assert result["status"] == "insufficient" and result["stop_reason"] == "reviewer_impossible"
    assert result["evidence_ids"] == []


def test_search_budget_preflight_uses_worst_case_but_audit_counts_actual_calls():
    groups = [
        {"group_id": "a", "query": "A", "refill_queries": ["A2"]},
        {"group_id": "b", "query": "B", "refill_queries": ["B2"]},
    ]
    value = make_plan("两组", groups=groups, refill=2)
    assert retrieval_call_upper_bound(value) == 6
    session = FakeSession([text_unit("u1", "A"), text_unit("u2", "B")])
    engine = make_engine(
        session, StubPlanner(value), StubReviewer(review()), max_search_calls=5,
    )
    result = engine.run_turn("预算问题", {})
    assert result["stop_reason"] == "search_call_budget_exhausted"
    assert result["search_call_count"] == 0 and session.calls == []

    covered = make_plan("一次即覆盖", refill=2, refill_queries=["不会执行"])
    session = FakeSession([text_unit("u1", "正文")])
    engine = make_engine(session, StubPlanner(covered), StubReviewer(review()), max_search_calls=3)
    result = engine.run_turn("动态次数", {})
    assert result["status"] == "answered" and result["search_call_count"] == 1
    assert len(session.calls) == 1


def test_forbidden_service_result_never_reaches_reviewer_or_answerer():
    class ForbiddenService:
        index_id = "sha256:test"

        def build_task_context(self, plan, *, principals):
            return {
                "status": "forbidden", "evidence": [], "evidence_groups": [], "gaps": [],
                "task_id": "task_forbidden", "query_plan": plan,
            }

    answerer = StubAnswerer()
    engine = AdaptiveChatEngine(
        service=ForbiddenService(), principals={"group:none"}, planner=StubPlanner(make_plan()),
        reviewer=StubReviewer(review()), answerer=answerer, guardrails=PlanGuardrails(),
    )
    result = engine.run_turn("问题", {})
    assert result["status"] == "forbidden" and result["stop_reason"] == "forbidden"
    assert answerer.calls == []


def test_answer_contract_rejects_unknown_unlisted_duplicate_and_missing_citations():
    valid = {
        "schema_version": "chat-answer.v1", "status": "answered",
        "answer": "结论 [ev_a]", "evidence_ids": ["ev_a"],
    }
    assert validate_chat_answer(valid, allowed_evidence_ids={"ev_a"})["status"] == "answered"
    cases = [
        ({**valid, "evidence_ids": ["ev_other"], "answer": "结论 [ev_other]"}, "outside_current"),
        ({**valid, "answer": "没有引用"}, "must_match"),
        ({**valid, "answer": "结论 [ev_a] [ev_b]"}, "must_match"),
        ({**valid, "evidence_ids": ["ev_a", "ev_a"]}, "unique"),
        ({**valid, "status": "ready"}, "unsupported_chat_answer_status"),
    ]
    for value, error in cases:
        with pytest.raises(ValueError, match=error):
            validate_chat_answer(value, allowed_evidence_ids={"ev_a", "ev_b"})


def test_evidence_prompt_view_compacts_verbose_source_metadata_without_mutating_context():
    refs = [{
        "block_id": f"b{index}", "page_number": 1, "char_start": 0, "char_end": 2,
        "page_metadata": {"large": "x" * 10000},
        "source": {"text": "不应重复发送的原始块正文"},
        "page_image_ref": {"path": "page.png"},
    } for index in range(6)]
    context = {
        "evidence_source": "knowledge_units",
        "evidence": [{
            "evidence_id": "ev_a", "body_text": "正文", "context_prefix": "",
            "source_refs": refs,
        }],
    }
    view = evidence_prompt_view([context], max_chars=100)
    row = view["evidence"][0]
    assert len(row["source_refs"]) == 4
    assert row["source_ref_omitted_count"] == 2
    assert row["source_refs"][0] == {
        "block_id": "b0", "page_number": 1, "char_start": 0, "char_end": 2,
    }
    serialized = json.dumps(row, ensure_ascii=False)
    assert "page_metadata" not in serialized and "page_image_ref" not in serialized
    assert "不应重复发送" not in serialized and "x" * 100 not in serialized
    assert len(context["evidence"][0]["source_refs"]) == 6
    assert context["evidence"][0]["source_refs"][0]["page_metadata"]["large"] == "x" * 10000


def test_evidence_prompt_view_prioritizes_final_open_without_bypassing_only_ids():
    context = {
        "evidence_source": "knowledge_units",
        "evidence": [
            {"evidence_id": "ev_long", "body_text": "长" * 80, "context_prefix": ""},
            {"evidence_id": "ev_open", "body_text": "图片资产", "context_prefix": ""},
        ],
    }
    # 预算按紧凑模型 JSON 真实字符数计费（含字段名与括号），60 字符够放 1 条短证据、放不下长证据。
    view = evidence_prompt_view([context], max_chars=65, priority_ids=["ev_open"])
    assert [row["evidence_id"] for row in view["evidence"]] == ["ev_open"]
    assert view["omitted_evidence_ids"] == ["ev_long"]

    restricted = evidence_prompt_view(
        [context], max_chars=200, only_ids=["ev_long"], priority_ids=["ev_open"],
    )
    assert [row["evidence_id"] for row in restricted["evidence"]] == ["ev_long"]


def test_answerer_correction_and_runtime_answer_mode_gate():
    invalid_answer = model_response({
        "schema_version": "chat-answer.v1", "status": "answered",
        "answer": "伪造 [ev_fake]", "evidence_ids": ["ev_fake"],
    })
    transport = QueueTransport(invalid_answer, deepcopy(invalid_answer))
    answerer = EvidenceAnswerer(fake_client(transport))
    evidence = {"evidence": [{"evidence_id": "ev_real", "text": "正文"}], "omitted_evidence_ids": []}
    with pytest.raises(ValueError, match="outside_current"):
        answerer.answer(
            "问题", evidence, answer_mode="answered", gaps=[], budget=ModelCallBudget(),
        )

    wrong_mode = {
        "schema_version": "chat-answer.v1", "status": "answered",
        "answer": "确定回答 [ev_a]", "evidence_ids": ["ev_a"],
    }
    engine = make_engine(
        FakeSession([text_unit("u1", "正文")]), StubPlanner(make_plan()),
        StubReviewer(review("impossible")), StubAnswerer(wrong_mode),
    )
    result = engine.run_turn("问题", {})
    assert result["status"] == "partial" and result.get("error") is None
    assert result["answer"] == "确定回答 [ev_a]"
    assert result["evidence_ids"] == ["ev_a"]


def test_answerer_final_open_prompt_allows_resolved_partial_answer():
    transport = QueueTransport(model_response({
        "schema_version": "chat-answer.v1", "status": "answered",
        "answer": "0 [ev_a]", "evidence_ids": ["ev_a"],
    }))
    answerer = EvidenceAnswerer(fake_client(transport))
    images = [{
        "mime_type": "image/png", "data_base64": "aGVsbG8=",
        "audit": {"evidence_id": "ev_a", "source_type": "page", "page_number": 1},
    }]
    result = answerer.answer(
        "图中有几只猫", {"evidence": [{"evidence_id": "ev_a", "text": "图片资产"}]},
        answer_mode="partial", gaps=[{"reason": "reviewer 未看到图片"}],
        budget=ModelCallBudget(), images=images,
    )
    assert result["status"] == "answered"
    system_prompt = transport.payloads[0]["messages"][0]["content"]
    assert "Final Open 图片是 reviewer 尚未评估的新证据" in system_prompt
    assert "status 应改为 answered" in system_prompt
    assert "仍有实质缺口时才保持 partial" in system_prompt
    assert "按每张独立照片分别计数" in system_prompt
    assert "整页图只用于发现独立裁块未覆盖的对象和核对完整性" in system_prompt
    assert "只能计数一次" in system_prompt


def test_answerer_conflict_prompt_is_limited_to_answer_changing_conflicts():
    transport = QueueTransport(model_response({
        "schema_version": "chat-answer.v1", "status": "answered",
        "answer": "45% [ev_a]", "evidence_ids": ["ev_a"],
    }))
    answerer = EvidenceAnswerer(fake_client(transport))
    result = answerer.answer(
        "图表中的百分比是多少", {"evidence": [{"evidence_id": "ev_a", "text": "45%"}]},
        answer_mode="answered", gaps=[], budget=ModelCallBudget(),
    )
    assert result["answer"] == "45% [ev_a]"
    system_prompt = transport.payloads[0]["messages"][0]["content"]
    assert "会改变本题答案" in system_prompt
    assert "与问题无关的冲突" in system_prompt
    assert "不影响所问取值的其他时间、预测或口径信息" in system_prompt
    assert "多图计数与去重规则" not in system_prompt
    assert "输入 conflicts 非空时，必须在 answer 中说明" not in system_prompt
    assert "status 必须与输入 answer_mode 完全一致" not in system_prompt


def test_answerer_optional_output_instruction_is_scoped_to_prompt():
    response = model_response({
        "schema_version": "chat-answer.v1", "status": "answered",
        "answer": "短答案 [ev_a]", "evidence_ids": ["ev_a"],
    })
    transport = QueueTransport(response)
    answerer = EvidenceAnswerer(
        fake_client(transport), output_instruction="只输出最短充分答案。",
    )
    result = answerer.answer(
        "问题", {"evidence": [{"evidence_id": "ev_a", "text": "正文"}]},
        answer_mode="answered", gaps=[], budget=ModelCallBudget(),
    )
    assert result["answer"] == "短答案 [ev_a]"
    system_prompt = transport.payloads[0]["messages"][0]["content"]
    assert "只输出最短充分答案" in system_prompt


def test_planner_and_reviewer_model_errors_become_controlled_turn_results():
    planned = make_engine(
        FakeSession([text_unit("u1", "正文")]), StubPlanner(ValueError("bad plan")),
        StubReviewer(review()),
    )
    result = planned.run_turn("问题", {})
    assert result["status"] == "error" and result["stop_reason"] == "planner_error"

    reviewing = make_engine(
        FakeSession([text_unit("u1", "正文")]), StubPlanner(make_plan()),
        StubReviewer(RuntimeError("review failed")),
    )
    result = reviewing.run_turn("问题", {})
    assert result["status"] == "partial" and result["stop_reason"] == "reviewer_error"
    assert "review failed" in result["error"]


def saved_result(answer="回答"):
    return {
        "answer": answer, "status": "answered", "stop_reason": "ready",
        "plans": [make_plan("独立问题")], "task_contexts": [], "evidence_ids": ["ev_a"],
    }


def test_conversation_history_is_bounded_to_recent_turns_and_characters(tmp_path):
    session = ConversationSession.create(
        tmp_path, index_id="sha256:test", principals={"group:dev"},
        session_id="bounded", recent_turns=2, history_chars=500, summary_chars=100,
    )
    session.append_turn("第一轮", saved_result("第一答"))
    session.append_turn("第二轮", saved_result("第二答"))
    session.append_turn("第三轮" + "长" * 600, saved_result("第三答"))
    history = session.history_view()
    assert len(history["recent_turns"]) <= 2
    assert history["history_chars"] <= 500
    assert history["summary_is_not_evidence"] is True
    assert history["omitted_unsummarized_turn_count"] >= 1


def test_rolling_summary_persists_and_recovers_without_deleting_turns(tmp_path):
    transport = QueueTransport(model_response({
        "schema_version": "conversation-summary.v1", "summary": "用户正在询问独立问题。",
    }))
    client = fake_client(transport)
    session = ConversationSession.create(
        tmp_path, index_id="sha256:test", principals={"group:dev"}, session_id="summary",
        recent_turns=2,
    )
    for index in range(3):
        session.append_turn(f"问题{index}", saved_result(f"回答{index}"))
    assert session.maybe_summarize(client, budget=ModelCallBudget()) is True
    assert session.summarized_turn_count == 1 and len(session.turns) == 3
    assert session.history_view()["summary"] == "用户正在询问独立问题。"
    payload = transport.payloads[0]
    assert "older_turns" in payload["messages"][-1]["content"]

    restored = ConversationSession.load(
        tmp_path, "summary", index_id="sha256:test", principals={"group:dev"}, recent_turns=2,
    )
    assert restored.summary == session.summary and restored.summarized_turn_count == 1
    assert len(restored.turns) == 3
    assert [turn["user"] for turn in restored.history_view()["recent_turns"]] == ["问题1", "问题2"]


def test_summary_failure_preserves_original_history_and_can_retry(tmp_path):
    session = ConversationSession.create(
        tmp_path, index_id="sha256:test", principals={"group:dev"}, session_id="retry",
        recent_turns=1,
    )
    session.append_turn("旧问题", saved_result("旧回答"))
    session.append_turn("新问题", saved_result("新回答"))
    failing = QueueTransport(model_response("bad"), model_response("still bad"))
    with pytest.raises(ValueError, match="contract_validation_failed"):
        session.maybe_summarize(fake_client(failing), budget=ModelCallBudget())
    assert len(session.turns) == 2 and session.summary == ""
    assert session.summarized_turn_count == 0

    succeeding = QueueTransport(model_response({
        "schema_version": "conversation-summary.v1", "summary": "保留旧问题用于指代。",
    }))
    assert session.maybe_summarize(fake_client(succeeding), budget=ModelCallBudget()) is True
    assert len(session.turns) == 2 and session.summarized_turn_count == 1


def test_session_load_rejects_empty_missing_header_index_and_principal_scope_changes(tmp_path):
    for name, content in [("empty", ""), ("blank", " \n")]:
        (tmp_path / f"{name}.jsonl").write_text(content, encoding="utf-8")
        with pytest.raises(ValueError, match="header_missing"):
            ConversationSession.load(
                tmp_path, name, index_id="sha256:test", principals={"group:dev"},
            )

    ConversationSession.create(
        tmp_path, index_id="sha256:test", principals={"group:dev"}, session_id="scope",
    )
    with pytest.raises(ValueError, match="scope_or_schema_mismatch"):
        ConversationSession.load(
            tmp_path, "scope", index_id="sha256:other", principals={"group:dev"},
        )
    with pytest.raises(ValueError, match="scope_or_schema_mismatch"):
        ConversationSession.load(
            tmp_path, "scope", index_id="sha256:test", principals={"group:other"},
        )


def test_session_file_contains_no_configured_api_key_dsn_or_raw_principal_list(tmp_path, monkeypatch):
    monkeypatch.setenv("XIAORAG_LLM_API_KEY", "api-secret-value")
    monkeypatch.setenv("PGVECTOR_DSN", "postgresql://dsn-secret")
    session = ConversationSession.create(
        tmp_path, index_id="sha256:test", principals={"group:dev"}, session_id="secrets",
    )
    session.append_turn("问题", saved_result())
    raw = (tmp_path / "secrets.jsonl").read_text(encoding="utf-8")
    assert "api-secret-value" not in raw and "postgresql://dsn-secret" not in raw
    assert "group:dev" not in raw
    assert principal_scope_hash({"group:dev"}) in raw


def test_chat_engine_rechecks_session_index_and_principal_scope(tmp_path):
    engine = make_engine(
        FakeSession([text_unit("u1", "正文")]), StubPlanner(make_plan()), StubReviewer(review()),
    )
    wrong_index = ConversationSession.create(
        tmp_path, index_id="sha256:other", principals={"group:dev"}, session_id="wrong-index",
    )
    with pytest.raises(ValueError, match="index_does_not_match"):
        engine.run_session_turn(wrong_index, "问题")
    wrong_scope = ConversationSession.create(
        tmp_path, index_id="sha256:test", principals={"group:other"}, session_id="wrong-scope",
    )
    with pytest.raises(ValueError, match="principal_scope_does_not_match"):
        engine.run_session_turn(wrong_scope, "问题")


def test_replan_cannot_depend_on_previous_plan_group_and_review_rejects_unknown_fields():
    value = review(
        "need_more", query="新计划",
        groups=[{"group_id": "new", "query": "新查询", "depends_on": ["old"]}],
    )
    with pytest.raises(ValueError, match="dependency_unknown"):
        plan_from_review(value, "原问题")
    with pytest.raises(ValueError, match="unknown_fields"):
        validate_evidence_review({
            "schema_version": "evidence-review.v1", "status": "ready", "reason": "完成",
            "principals": ["admin"],
        })


class IntegrationTransport:
    def __init__(self):
        self.payloads = []

    def __call__(self, payload):
        self.payloads.append(deepcopy(payload))
        system = payload["messages"][0]["content"]
        user = json.loads(payload["messages"][-1]["content"])
        if "文档证据规划器" in system:
            return model_response(make_plan("集成查询"))
        if "证据复核器" in system:
            return model_response({
                "schema_version": "evidence-review.v1", "status": "ready", "reason": "正文足够",
            })
        if "基于文档证据的回答器" in system:
            evidence_id = user["evidence"]["evidence"][0]["evidence_id"]
            return model_response({
                "schema_version": "chat-answer.v1", "status": user["answer_mode"],
                "answer": f"集成回答 [{evidence_id}]", "evidence_ids": [evidence_id],
            })
        raise AssertionError(system)


def integrated_engine(transport, **options):
    client = fake_client(transport)
    guardrails = PlanGuardrails()
    return make_engine(
        FakeSession([text_unit("u1", "真实保留正文")]), QueryPlanner(client, guardrails=guardrails),
        EvidenceReviewer(client), EvidenceAnswerer(client), **options,
    )


def test_reviewer_requires_complete_comparison_and_replan_uses_runtime_budget():
    guardrails = PlanGuardrails(
        max_top_k=20, max_candidate_k=50, max_context_budget_chars=20000,
    )
    transport = QueueTransport(model_response({
        "schema_version": "evidence-review.v1",
        "status": "need_more",
        "reason": "只看到 18-29 一个子群体的增幅，缺少完整对比表",
        "clarification": "",
        "query": "完整对比表",
        "task_type": "generic",
        "document_ids": [],
        "new_evidence_groups": [{
            "group_id": "g1", "query": "完整对比表", "required": True,
            "document_ids": [], "depends_on": [],
            "min_evidence_count": 1, "min_document_count": 1, "refill_queries": [],
        }],
        "limits": {
            "top_k": 10, "candidate_k": 50, "rrf_k": 60,
            "dense_weight": 1.0, "bm25_weight": 1.0,
            "max_refill_rounds": 2, "context_budget_chars": 12000,
        },
    }))
    reviewer = EvidenceReviewer(fake_client(transport), guardrails=guardrails)
    result = reviewer.review(
        "哪个子群体增幅最大？", [], {"evidence": [], "conflicts": []}, [],
        budget=ModelCallBudget(max_calls=3, max_tokens=30000),
    )
    prompt = transport.payloads[0]["messages"][0]["content"]
    assert "比较完整性" in prompt
    assert "不得以“已见证据中的最大值”判 ready" in prompt
    assert "top_k=20" in prompt and "context_budget_chars=20000" in prompt
    assert result["status"] == "need_more"
    assert result["limits"]["top_k"] == 20
    assert result["limits"]["context_budget_chars"] == 20000
    assert result["limits"]["candidate_k"] == 50


def test_real_planner_reviewer_answerer_classes_run_as_one_controlled_turn():
    transport = IntegrationTransport()
    result = integrated_engine(transport).run_turn("集成问题", {"summary": "", "recent_turns": []})
    assert result["status"] == "answered" and result["stop_reason"] == "ready"
    assert result["model_usage"]["used_calls"] == 3
    assert len(transport.payloads) == 3
    reviewer_prompt = transport.payloads[1]["messages"][0]["content"]
    assert '"schema_version": "evidence-review.v1"' in reviewer_prompt
    assert '"new_evidence_groups": []' in reviewer_prompt
    assert "不得用 decision 替代 status" in reviewer_prompt
    answer_prompt = transport.payloads[-1]["messages"][0]["content"]
    assert '"schema_version": "chat-answer.v1"' in answer_prompt
    assert '"evidence_ids": ["ev_example"]' in answer_prompt
    answer_request = json.dumps(transport.payloads[-1], ensure_ascii=False)
    assert "allowed_principals" not in answer_request and "dsn" not in answer_request.casefold()


def test_shared_model_call_budget_stops_answer_after_planning_and_review():
    transport = IntegrationTransport()
    result = integrated_engine(transport, max_model_calls=2).run_turn("集成问题", {})
    assert result["status"] == "partial" and result["stop_reason"] == "ready"
    assert "model_call_budget_exceeded" in result["error"]
    assert result["model_usage"]["used_calls"] == 2
    assert result["evidence_ids"] == []


def test_only_answerer_uses_reserved_token_budget():
    class RecordingBudget(ModelCallBudget):
        def __init__(self):
            super().__init__(max_calls=3, max_tokens=30000)
            self.reservation_flags = []

        def begin(self, messages, max_output_tokens, *, use_reserved=False):
            self.reservation_flags.append(use_reserved)
            return super().begin(messages, max_output_tokens, use_reserved=use_reserved)

    budget = RecordingBudget()
    result = integrated_engine(IntegrationTransport()).run_turn("集成问题", {}, budget=budget)
    assert result["status"] == "answered"
    assert budget.reservation_flags == [False, False, True]
    assert budget.reserved_tokens == 0


def test_run_session_turn_saves_compact_history_and_defers_failed_summary(tmp_path):
    planner = StubPlanner(make_plan("第一"), make_plan("第二"))
    failing_summary = QueueTransport(model_response("bad"), model_response("still bad"))
    planner.client = fake_client(failing_summary)
    engine = make_engine(
        FakeSession([text_unit("u1", "正文")]), planner,
        StubReviewer(review(), review()),
    )
    session = ConversationSession.create(
        tmp_path, index_id="sha256:test", principals={"group:dev"},
        session_id="engine-session", recent_turns=1,
    )
    first = engine.run_session_turn(session, "第一问")
    second = engine.run_session_turn(session, "第二问")
    assert first["summary_status"] == "not_needed"
    assert second["summary_status"] == "deferred"
    assert second["status"] == "answered" and len(session.turns) == 2
    event = json.loads(session.path.read_text(encoding="utf-8").splitlines()[1])
    assert set(event) == {
        "schema_version", "turn_id", "created_at", "user_text", "assistant_text", "status",
        "stop_reason", "standalone_query", "task_ids", "evidence_ids", "plans",
    }
    assert "task_contexts" not in event and "body_text" not in event


def test_chat_cli_loops_after_turn_failure_new_session_and_trace_without_secrets(
    monkeypatch, capsys, tmp_path,
):
    namespace = runpy.run_path(str(ROOT / "scripts" / "online" / "chat_document.py"))
    retrieval = FakeSession([text_unit("u1", "正文")])
    engines = []

    class FakeEngine:
        def __init__(self, **options):
            self.options = options
            self.calls = []
            engines.append(self)

        def run_session_turn(self, session, question):
            self.calls.append((session.session_id, question))
            if question == "失败":
                raise RuntimeError("temporary failure")
            return {
                "answer": "测试回答", "status": "answered", "stop_reason": "ready",
                "session_id": session.session_id, "search_call_count": 1,
                "model_usage": {"used_calls": 3}, "evidence_ids": ["ev_a"],
                "summary_status": "not_needed", "task_contexts": [{"task_id": "task_a"}],
            }

    monkeypatch.setenv("PGVECTOR_DSN", "postgresql://secret-dsn")
    monkeypatch.setenv("XIAORAG_LLM_API_KEY", "secret-api-key")
    answers = iter(["第一问", "失败", "/new", "第二问", "q"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))
    monkeypatch.setattr(sys, "argv", [
        "chat_document.py", "--index", str(tmp_path / "index"), "--schema", "retrieval",
        "--base-url", "http://model.invalid/v1", "--model", "fake",
        "--principal", "group:dev", "--session-dir", str(tmp_path / "sessions"), "--trace",
    ])
    with patch.dict(namespace["main"].__globals__, {
        "fingerprint_index": lambda path: "sha256:test",
        "PgvectorHybridSession": lambda path, **options: retrieval,
        "AdaptiveChatEngine": FakeEngine,
    }):
        assert namespace["main"]() == 0
    output = capsys.readouterr().out
    assert "本轮失败：temporary failure" in output
    assert output.count("trace> ") == 2 and "测试回答" in output
    assert "postgresql://secret-dsn" not in output and "secret-api-key" not in output
    assert len(engines) == 1
    assert [question for _, question in engines[0].calls] == ["第一问", "失败", "第二问"]
    assert engines[0].calls[0][0] == engines[0].calls[1][0]
    assert engines[0].calls[2][0] != engines[0].calls[0][0]
    files = list((tmp_path / "sessions").glob("*.jsonl"))
    assert len(files) == 2
    assert all("secret-dsn" not in path.read_text(encoding="utf-8") for path in files)


def test_chat_cli_restores_existing_session_without_creating_another(
    monkeypatch, capsys, tmp_path,
):
    namespace = runpy.run_path(str(ROOT / "scripts" / "online" / "chat_document.py"))
    retrieval = FakeSession([text_unit("u1", "正文")])
    ConversationSession.create(
        tmp_path / "sessions", index_id="sha256:test", principals={"group:dev"},
        session_id="resume-me",
    )

    class FakeEngine:
        def __init__(self, **options):
            pass

        def run_session_turn(self, session, question):
            return {"answer": "ok", "session_id": session.session_id, "task_contexts": []}

    monkeypatch.setenv("PGVECTOR_DSN", "secret")
    monkeypatch.setattr(sys, "argv", [
        "chat_document.py", "--index", str(tmp_path / "index"), "--schema", "retrieval",
        "--base-url", "http://model.invalid/v1", "--model", "fake",
        "--principal", "group:dev", "--session-dir", str(tmp_path / "sessions"),
        "--session-id", "resume-me",
    ])
    monkeypatch.setattr("builtins.input", lambda prompt="": "q")
    with patch.dict(namespace["main"].__globals__, {
        "fingerprint_index": lambda path: "sha256:test",
        "PgvectorHybridSession": lambda path, **options: retrieval,
        "AdaptiveChatEngine": FakeEngine,
    }):
        assert namespace["main"]() == 0
    assert "会话 resume-me" in capsys.readouterr().out
    assert list((tmp_path / "sessions").glob("*.jsonl")) == [tmp_path / "sessions" / "resume-me.jsonl"]


def test_reviewer_empty_or_length_response_retries_with_smaller_view():
    units = [text_unit(f"u{i}", f"证据{i}" + "正文" * 300) for i in range(4)]
    session = FakeSession(units)
    reviewer = StubReviewer(
        ValueError("chat_model_response_content_empty:finish_reason='length'"),
        review(),
    )
    answerer = StubAnswerer()
    engine = make_engine(
        session, StubPlanner(make_plan()), reviewer, answerer,
        evidence_view_chars=12000,
    )
    result = engine.run_turn("问题", {})
    assert result["status"] == "answered" and result["stop_reason"] == "ready"
    assert result["reviewer_retry_count"] == 1
    assert len(reviewer.calls) == 2
    assert reviewer.calls[1][2] < reviewer.calls[0][2] or reviewer.calls[0][2] == len(units)
    assert answerer.calls[0][1] == "answered"


def test_answerer_empty_or_length_response_retries_with_smaller_view():
    units = [text_unit(f"u{i}", f"证据{i}" + "正文" * 300) for i in range(4)]
    session = FakeSession(units)

    class FlakyAnswerer:
        def __init__(self):
            self.calls = []

        def answer(self, question, evidence_view, *, answer_mode, gaps, budget, images=()):
            self.calls.append((question, answer_mode, deepcopy(evidence_view)))
            if len(self.calls) == 1:
                raise ValueError("chat_model_response_content_empty:finish_reason='length'")
            evidence_id = evidence_view["evidence"][0]["evidence_id"]
            return {
                "schema_version": "chat-answer.v1", "status": answer_mode,
                "answer": f"依据文档回答 [{evidence_id}]", "evidence_ids": [evidence_id],
            }

    answerer = FlakyAnswerer()
    engine = make_engine(
        session, StubPlanner(make_plan()), StubReviewer(review()), answerer,
        evidence_view_chars=12000,
    )
    result = engine.run_turn("问题", {})
    assert result["status"] == "answered" and result["stop_reason"] == "ready"
    assert result["answer_retry_count"] == 1
    assert "error" not in result
    assert len(answerer.calls) == 2
    assert answerer.calls[0][1] == answerer.calls[1][1] == "answered"

def test_evidence_review_accepts_answer_and_open_evidence_ids():
    base = {
        "schema_version": "evidence-review.v1", "status": "ready", "reason": "ok",
        "clarification": "", "query": "", "task_type": "generic",
        "document_ids": [], "new_evidence_groups": [], "limits": {},
    }
    parsed = validate_evidence_review({
        **base, "answer_evidence_ids": ["ev_a"], "open_evidence_ids": ["ev_b"],
    })
    assert parsed["answer_evidence_ids"] == ["ev_a"]
    assert parsed["open_evidence_ids"] == ["ev_b"]
    default = validate_evidence_review(base)
    assert default["answer_evidence_ids"] == [] and default["open_evidence_ids"] == []
    for bad in (["ev_a", "ev_a"], ["  "], "ev_a", [1]):
        with pytest.raises(ValueError):
            validate_evidence_review({**base, "answer_evidence_ids": bad})


def test_answerer_only_sees_reviewer_selected_evidence():
    session = FakeSession([text_unit("u1", "alpha knowledge"), text_unit("u2", "beta knowledge")])
    captured = {}

    class SelectingReviewer:
        def review(self, question, contexts, evidence_view, previous_reviews, *, budget):
            ids = [row["evidence_id"] for row in evidence_view["evidence"]]
            captured["ids"] = ids
            return review("ready", answer_ids=[ids[-1]])

    answerer = StubAnswerer()
    engine = make_engine(session, StubPlanner(make_plan()), SelectingReviewer(), answerer)
    result = engine.run_turn("问题", {})
    assert result["status"] == "answered"
    sent_ids = [row["evidence_id"] for row in answerer.calls[0][2]["evidence"]]
    assert sent_ids == [captured["ids"][-1]]


def asset_search_unit(uid: str) -> dict:
    return {
        "schema_version": "retrieval-asset-search.v1",
        "unit_id": uid, "asset_unit_id": uid.rsplit(":inventory", 1)[0],
        "document_id": "doc1", "parent_id": "parent:doc1", "source_parent_id": "p1",
        "kind": "flat", "content_kinds": ["image"],
        "asset_refs": [{
            "block_id": "block:img", "path": "assets/a.png",
            "file": {"schema_version": "asset-file.v1", "path": "assets/aa/a.png",
                     "sha256": "0" * 64, "size_bytes": 1, "mime_type": "image/png"},
        }],
        "quality_status": "pass", "quality": {"status": "pass"},
        "body_text": "", "context_prefix": "", "text_indexed": False,
        "search_text": "asset inventory: page 1; type image; caption: none",
        "search_text_indexed": True, "search_text_origin": "asset_inventory",
        "search_text_sources": [], "search_text_content_hash": None,
        "source_refs": [{"block_id": "block:img", "page_number": 1}],
        "native_refs": [], "page_numbers": [1],
        "security": {"classification": "internal", "allowed_principals": ["group:dev"]},
        "provenance": {"producer": "native_fixed"},
        "block_metadata": [{"block_id": "block:img", "metadata": {"raw_label": "image"}}],
        "page_contexts": [],
    }


def test_reviewer_open_request_injects_figure_body_next_round():
    base = "chapter_tree:doc1:figure"
    visual = text_unit(base, "figure body bbox1 bbox2")
    visual["content_kinds"] = ["image"]
    visual["source_refs"] = [{"block_id": "block:img", "page_number": 1}]
    asset = asset_search_unit(f"{base}:assets:inventory")
    session = FakeSession([visual, asset], responder=lambda query, options: [asset["unit_id"]])

    class OpenThenReadyReviewer:
        def __init__(self):
            self.views = []

        def review(self, question, contexts, evidence_view, previous_reviews, *, budget):
            rows = evidence_view["evidence"]
            self.views.append([
                (row["unit_id"], row.get("retrieval_mode")) for row in rows
            ])
            if len(self.views) == 1:
                target = next(row for row in rows if row["unit_id"] == asset["unit_id"])
                return review(
                    "need_more", query="look at the figure",
                    groups=[{"group_id": "g1", "query": "look at the figure",
                             "required": True}],
                    reason="需要图块正文", open_ids=[target["evidence_id"]],
                )
            return review("ready", reason="已看到图块正文")

    reviewer = OpenThenReadyReviewer()
    answerer = StubAnswerer()
    engine = make_engine(session, StubPlanner(make_plan()), reviewer, answerer)
    result = engine.run_turn("问题", {})
    assert result["status"] == "answered"
    assert len(reviewer.views) == 2
    assert [unit for unit, _ in reviewer.views[0]] == [asset["unit_id"]]
    assert (base, "opened") in reviewer.views[1]


def _materialized_open_asset(tmp_path: Path) -> dict:
    asset = asset_search_unit("chapter_tree:doc1:figure:assets:inventory")
    payloads = {"crop": b"fake-crop-png", "page": b"fake-page-png"}
    crop_sha = hashlib.sha256(payloads["crop"]).hexdigest()
    relative = f"assets/{crop_sha[:2]}/{crop_sha}.png"
    target = tmp_path / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(payloads["crop"])
    asset["asset_refs"][0]["file"] = {
        "schema_version": "asset-file.v1", "path": relative, "sha256": crop_sha,
        "size_bytes": len(payloads["crop"]), "mime_type": "image/png",
    }
    asset["source_refs"][0]["page_image_ref"] = "pages/0001.png"
    page_dir = tmp_path / "parsed" / "doc"
    page = page_dir / "pages" / "0001.png"
    page.parent.mkdir(parents=True, exist_ok=True)
    page.write_bytes(payloads["page"])
    (page_dir / "manifest.json").write_text(json.dumps({"document_id": "doc1"}), encoding="utf-8")
    return asset


@pytest.mark.parametrize("review_status", ["ready", "need_more"])
def test_final_open_ready_and_last_round_send_crop_and_page_to_answerer(
    tmp_path, review_status,
):
    asset = _materialized_open_asset(tmp_path)
    session = FakeSession([asset])

    class OpenReviewer:
        def review(self, question, contexts, evidence_view, previous_reviews, *, budget):
            evidence_id = evidence_view["evidence"][0]["evidence_id"]
            if review_status == "ready":
                # 图片只出现在 open_ids；最终视图仍必须保留它的 evidence_id。
                return review("ready", answer_ids=[], open_ids=[evidence_id])
            return review(
                "need_more", query="inspect image", open_ids=[evidence_id],
                groups=[{"group_id": "g1", "query": "inspect image", "required": True}],
            )

    answerer = StubAnswerer()
    engine = make_engine(
        session, StubPlanner(make_plan()), OpenReviewer(), answerer,
        max_replan_rounds=0, vision_asset_root=str(tmp_path),
        vision_page_root=str(tmp_path / "parsed"),
    )
    budget = ModelCallBudget(max_calls=2, max_tokens=30000)
    result = engine.run_turn("图里是什么", {}, budget=budget)
    assert result["status"] == ("answered" if review_status == "ready" else "partial")
    assert len(answerer.calls) == 1
    answer_view = answerer.calls[0][2]
    open_id = answer_view["evidence"][0]["evidence_id"]
    assert answer_view["limit_chars"] == 8000
    assert result["answer_view"] == {
        "mode": "vision_priority_compact", "limit_chars": 8000,
        "used_chars": answer_view["used_chars"], "priority_evidence_ids": [open_id],
    }
    images = answerer.calls[0][3]
    assert len(images) == 2
    assert {image["audit"]["source_type"] for image in images} == {"crop", "page"}
    assert result["vision_final_open"]["image_count"] == 2
    assert result["vision_final_open"]["estimated_image_tokens"] == 2048
    assert result["model_usage"]["reserved_tokens"] > 0
    assert budget.reserved_tokens == 0
    serialized = json.dumps(result, ensure_ascii=False)
    assert "ZmFrZS1jcm9wLXBuZw==" not in serialized and str(tmp_path) not in serialized


def test_final_open_skips_flat_blocks_before_crop_quota_and_keeps_small_icon(tmp_path):
    from online.vision import build_final_open_images

    unit_id = "chapter_tree:doc1:visual-assets"
    specs = [
        ("b0", "flat-a", (0, 148, 152)),
        ("b1", "icon", (255, 255, 255)),
        ("b2", "flat-b", (2, 149, 155)),
        ("b3", "photo-a", None),
        ("b4", "photo-b", None),
    ]
    refs = []
    for index, (block_id, kind, color) in enumerate(specs):
        image = Image.new("RGB", (100, 120), color or (30, 60, 90))
        draw = ImageDraw.Draw(image)
        if kind.startswith("flat"):
            draw.rectangle((0, 0, 99, 119), outline=(255, 255, 255), width=2)
        elif kind == "icon":
            draw.rectangle((35, 40, 65, 80), fill=(20, 20, 20))
        else:
            for x in range(4, 96, 8):
                shade = 30 + ((x + index * 17) % 200)
                draw.line((x, 4, x, 115), fill=(shade, shade // 2, 240 - shade // 2), width=4)
        staging = tmp_path / f"{block_id}.png"
        image.save(staging)
        payload = staging.read_bytes()
        digest = hashlib.sha256(payload).hexdigest()
        relative = f"assets/{digest[:2]}/{digest}.png"
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
        staging.unlink()
        refs.append({
            "block_id": block_id, "kind": "image", "path": relative,
            "file": {
                "schema_version": "asset-file.v1", "path": relative,
                "sha256": hashlib.sha256(payload).hexdigest(),
                "size_bytes": len(payload), "mime_type": "image/png",
            },
        })
    catalog = {
        "unit_id": unit_id, "asset_refs": refs, "block_metadata": [],
        "source_refs": [], "page_numbers": [1],
    }

    class Service:
        sessions = {"knowledge_units": type("Session", (), {"units_by_id": {unit_id: catalog}})()}

    context = {
        "evidence_id": "ev_assets", "unit_id": unit_id, "document_id": "doc1",
        "asset_refs": refs, "source_refs": [], "page_numbers": [1],
    }
    images, trace = build_final_open_images(
        [{"evidence_id": "ev_assets", "evidence": [context]}], ["ev_assets"],
        service=Service(), asset_root=tmp_path, max_crops=3, max_pages=0,
    )
    assert [item["audit"]["block_id"] for item in images] == ["b1", "b3", "b4"], trace["rejected"]
    assert trace["crop_count"] == 3
    assert {item["block_id"] for item in trace["rejected"]} == {"b0", "b2"}
    assert all(item["reason"] == "vision_crop_blank_or_flat" for item in trace["rejected"])


def test_final_open_images_can_promote_resolved_partial_answer(tmp_path):
    asset = _materialized_open_asset(tmp_path)
    session = FakeSession([asset])

    class OpenReviewer:
        def review(self, question, contexts, evidence_view, previous_reviews, *, budget):
            evidence_id = evidence_view["evidence"][0]["evidence_id"]
            return review(
                "need_more", query="inspect image", open_ids=[evidence_id],
                groups=[{"group_id": "g1", "query": "inspect image", "required": True}],
            )

    answerer = StubAnswerer({
        "schema_version": "chat-answer.v1", "status": "answered",
        "answer": "0 [ev_a]", "evidence_ids": ["ev_a"],
    })
    engine = make_engine(
        session, StubPlanner(make_plan()), OpenReviewer(), answerer,
        max_replan_rounds=0, vision_asset_root=str(tmp_path),
        vision_page_root=str(tmp_path / "parsed"),
    )
    result = engine.run_turn("图中有几只猫", {})
    assert answerer.calls[0][1] == "partial"
    assert len(answerer.calls[0][3]) == 2
    assert result["status"] == "answered"
    assert result["answer_promoted_from_partial"] is True
    assert "error" not in result


def test_complete_json_multimodal_budget_does_not_count_base64_as_text():
    transport = QueueTransport(model_response({
        "schema_version": "chat-answer.v1", "status": "answered",
        "answer": "图中是甲 [ev_a]", "evidence_ids": ["ev_a"],
    }))
    huge_but_valid_base64 = "a" * 30000
    images = [{
        "mime_type": "image/png", "data_base64": huge_but_valid_base64,
        "audit": {"evidence_id": "ev_a", "block_id": "b1", "page_number": 1,
                  "source_type": "crop"},
    }]
    budget = ModelCallBudget(max_calls=1, max_tokens=5000)
    result = complete_json(
        fake_client(transport), system_prompt="test", payload={"evidence": "short"},
        validator=lambda value: value, budget=budget, max_tokens=128, images=images,
    )
    assert result["status"] == "answered"
    content = transport.payloads[0]["messages"][-1]["content"]
    assert [block["type"] for block in content].count("image_url") == 1
    assert budget.estimate_messages(transport.payloads[0]["messages"]) < 2000
    with pytest.raises(ModelBudgetExceeded, match="token_budget"):
        complete_json(
            fake_client(QueueTransport(model_response({"ok": True}))),
            system_prompt="test", payload={}, validator=lambda value: value,
            budget=ModelCallBudget(max_calls=1, max_tokens=128), max_tokens=128,
            images=images,
        )


def test_light_reading_reviewer_selection_fallback_when_ids_unknown():
    session = FakeSession([text_unit("u1", "alpha knowledge"), text_unit("u2", "beta knowledge")])

    class BadSelectingReviewer:
        def review(self, question, contexts, evidence_view, previous_reviews, *, budget):
            return review("ready", answer_ids=["ev_not_in_view"])

    answerer = StubAnswerer()
    engine = make_engine(session, StubPlanner(make_plan()), BadSelectingReviewer(), answerer)
    result = engine.run_turn("问题", {})
    assert result["status"] == "answered"
    # 选中的 id 全无效时退回全量视图，不能让回答器空手。
    assert len(answerer.calls[0][2]["evidence"]) == 2
