"""DeepSeek 官方关思考参数、HTTP 传输有界重试、三阶段 length 关思考重试测试（纯离线）。"""
from __future__ import annotations

import io
import json
from pathlib import Path
import sys
from urllib import error

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from online import PlanGuardrails, build_query_plan
from online.answering import EvidenceAnswerer
from online.chat import AdaptiveChatEngine
from online.model_client import (
    ModelCallBudget, OpenAICompatibleChatClient, complete_json,
)
from online.planner import EvidenceReviewer, QueryPlanner


def _ok_response(content: str) -> dict:
    return {
        "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
        "usage": {"total_tokens": 50},
    }


def _length_empty_response() -> dict:
    return {
        "choices": [{"message": {"content": ""}, "finish_reason": "length"}],
        "usage": {"total_tokens": 8192},
    }


def test_deepseek_official_disable_thinking_payload_and_per_call_override():
    payloads = []

    def transport(payload):
        payloads.append(payload)
        return _ok_response('{"ok": true}')

    client = OpenAICompatibleChatClient(
        base_url="https://api.deepseek.com/v1", model="deepseek-flash",
        transport=transport, disable_thinking=False,
    )
    # 单次调用覆盖关闭思考，不修改 client 的全局 disable_thinking
    client.complete(
        [{"role": "user", "content": "hi"}], budget=ModelCallBudget(max_calls=5, max_tokens=100000),
        max_tokens=512, disable_thinking=True,
    )
    # 下一次普通调用恢复客户端默认（不残留 thinking 字段）
    client.complete(
        [{"role": "user", "content": "hi2"}], budget=ModelCallBudget(max_calls=5, max_tokens=100000),
        max_tokens=512,
    )
    assert payloads[0]["thinking"] == {"type": "disabled"}
    assert "enable_thinking" not in payloads[0] and "chat_template_kwargs" not in payloads[0]
    assert "thinking" not in payloads[1] and client.disable_thinking is False

    # 客户端级 disable_thinking=True 也走官方字段
    payloads.clear()
    client2 = OpenAICompatibleChatClient(
        base_url="https://api.deepseek.com/v1", model="deepseek-flash",
        transport=transport, disable_thinking=True,
    )
    complete_json(
        client2, system_prompt="s", payload={"q": 1},
        validator=lambda v: v, budget=ModelCallBudget(max_calls=5, max_tokens=100000),
        max_tokens=512,
    )
    assert payloads[0]["thinking"] == {"type": "disabled"}


def test_non_deepseek_endpoint_keeps_qwen_thinking_fields():
    payloads = []

    def transport(payload):
        payloads.append(payload)
        return _ok_response("ok")

    client = OpenAICompatibleChatClient(
        base_url="http://localhost:8000/v1", model="qwen-local",
        transport=transport, disable_thinking=False,
    )
    client.complete(
        [{"role": "user", "content": "hi"}], budget=ModelCallBudget(max_calls=2, max_tokens=10000),
        max_tokens=512, disable_thinking=True,
    )
    assert payloads[0]["enable_thinking"] is False
    assert payloads[0]["chat_template_kwargs"] == {"enable_thinking": False}
    assert "thinking" not in payloads[0]


def test_transport_retries_connection_reset_and_counts_budget_once():
    calls = []
    sleeps = []

    def transport(payload):
        calls.append(payload)
        if len(calls) <= 2:
            raise ConnectionResetError(10054, "远程主机强迫关闭了一个现有的连接。")
        return _ok_response("ok-content")

    client = OpenAICompatibleChatClient(
        base_url="https://api.deepseek.com/v1", model="deepseek-flash",
        transport=transport, max_transport_retries=2, transport_backoff_seconds=1.0,
        sleep_fn=sleeps.append,
    )
    budget = ModelCallBudget(max_calls=5, max_tokens=100000)
    text = client.complete(
        [{"role": "user", "content": "hello"}], budget=budget, max_tokens=512,
    )
    assert text == "ok-content"
    assert len(calls) == 3 and client.transport_retries_total == 2 and client.transport_attempts_total == 3
    assert sleeps == [1.0, 2.0]
    # 逻辑预算只记 1 次调用；token 按真实 usage 结算一次，不把失败尝试重复记 calls
    assert budget.calls == 1 and budget.tokens == 50


def test_transport_retry_exhaustion_and_non_retryable_cases():
    sleeps = []
    state = {"n": 0}

    def always_reset(_payload):
        state["n"] += 1
        raise ConnectionResetError(10054, "reset")

    client = OpenAICompatibleChatClient(
        base_url="https://api.deepseek.com/v1", model="deepseek-flash",
        transport=always_reset, max_transport_retries=2, transport_backoff_seconds=1.0,
        sleep_fn=sleeps.append,
    )
    budget = ModelCallBudget(max_calls=5, max_tokens=100000)
    with pytest.raises(RuntimeError, match="chat_model_request_failed:ConnectionResetError"):
        client.complete([{"role": "user", "content": "x"}], budget=budget, max_tokens=512)
    assert state["n"] == 3 and client.transport_retries_total == 2
    assert sleeps == [1.0, 2.0] and budget.calls == 1

    # HTTP 400 不可重试，立即失败
    def http_400(_payload):
        raise error.HTTPError(
            "https://api.deepseek.com/v1/chat/completions", 400, "Bad Request",
            hdrs=None, fp=io.BytesIO(b'{"error":"bad request"}'),
        )
    c400 = OpenAICompatibleChatClient(
        base_url="https://api.deepseek.com/v1", model="deepseek-flash",
        transport=http_400, max_transport_retries=2, transport_backoff_seconds=0.0,
    )
    with pytest.raises(RuntimeError, match="chat_model_http_400"):
        c400.complete([{"role": "user", "content": "x"}], budget=ModelCallBudget(max_calls=5, max_tokens=10000), max_tokens=512)
    assert c400.transport_attempts_total == 1 and c400.transport_retries_total == 0

    # HTTP 503 带 Retry-After 可重试，按 Retry-After 休眠后成功
    seq = {"i": 0}

    def flaky_503(_payload):
        seq["i"] += 1
        if seq["i"] == 1:
            raise error.HTTPError(
                "https://api.deepseek.com/v1/chat/completions", 503, "Service Unavailable",
                hdrs={"Retry-After": "2"}, fp=io.BytesIO(b"busy"),
            )
        return _ok_response("recovered")
    sleeps_503 = []
    c503 = OpenAICompatibleChatClient(
        base_url="https://api.deepseek.com/v1", model="deepseek-flash",
        transport=flaky_503, max_transport_retries=2, transport_backoff_seconds=1.0,
        sleep_fn=sleeps_503.append,
    )
    assert c503.complete([{"role": "user", "content": "x"}], budget=ModelCallBudget(max_calls=5, max_tokens=10000), max_tokens=512) == "recovered"
    assert sleeps_503 == [2.0] and c503.transport_retries_total == 1

    # 普通业务 ValueError 不重试
    cval = OpenAICompatibleChatClient(
        base_url="https://api.deepseek.com/v1", model="deepseek-flash",
        transport=lambda p: (_ for _ in ()).throw(ValueError("bad_schema")),
    )
    with pytest.raises(ValueError, match="bad_schema"):
        cval.complete([{"role": "user", "content": "x"}], budget=ModelCallBudget(max_calls=5, max_tokens=10000), max_tokens=512)
    assert cval.transport_attempts_total == 1 and cval.transport_retries_total == 0


class _Service:
    evidence_source = "knowledge_units"
    index_id = "fake"
    routing_allow_fallback = False
    routing_chapter_scope_fallback = False

    def build_task_context(self, plan, *, principals):
        return {
            "status": "sufficient", "task_id": "t", "evidence_source": "knowledge_units",
            "query_plan": plan, "coverage": {}, "conflicts": [], "gaps": [],
            "evidence_groups": [{"group_id": "g1", "group_ids": []}],
            "evidence": [{"evidence_id": "ev_a", "unit_id": "u1", "body_text": "value is 62%", "page_numbers": [1]}],
        }


def test_engine_length_retry_uses_official_disable_thinking_only_on_retry():
    plan_json = json.dumps(build_query_plan(
        "value?", task_type="semantic",
        evidence_groups=[{"group_id": "g1", "query": "value"}],
        limits={"top_k": 2, "candidate_k": 2, "max_refill_rounds": 0},
    ), ensure_ascii=False)
    review_json = json.dumps({
        "schema_version": "evidence-review.v1", "status": "ready", "reason": "ok",
        "clarification": "", "query": "", "task_type": "semantic",
        "document_ids": [], "new_evidence_groups": [],
        "answer_evidence_ids": ["ev_a"], "open_evidence_ids": [], "limits": {},
    }, ensure_ascii=False)
    answer_json = json.dumps({
        "schema_version": "chat-answer.v1", "status": "answered",
        "answer": "62% [ev_a]", "evidence_ids": ["ev_a"],
    }, ensure_ascii=False)

    # 严格按 planner(失败,成功) → reviewer(失败,成功) → answerer(失败,成功) 共 6 次调用
    scripted = [
        _length_empty_response(), _ok_response(plan_json),
        _length_empty_response(), _ok_response(review_json),
        _length_empty_response(), _ok_response(answer_json),
    ]
    payloads = []

    def transport(payload):
        payloads.append(payload)
        idx = len(payloads) - 1
        return scripted[idx]

    client = OpenAICompatibleChatClient(
        base_url="https://api.deepseek.com/v1", model="deepseek-flash",
        transport=transport, disable_thinking=False,
    )
    guardrails = PlanGuardrails()
    engine = AdaptiveChatEngine(
        service=_Service(), principals={"group:dev"},
        planner=QueryPlanner(client, guardrails=guardrails, max_tokens=2400),
        reviewer=EvidenceReviewer(client, max_tokens=4000, guardrails=guardrails),
        answerer=EvidenceAnswerer(client, max_tokens=8192),
        guardrails=guardrails, max_replan_rounds=0,
        max_model_calls=20, max_model_tokens=200000,
    )
    result = engine.run_turn("value?", {})
    assert result["status"] == "answered" and result["answer"] == "62% [ev_a]"
    assert len(payloads) == 6
    # 第 0/2/4 次是首次调用（不主动关思考），第 1/3/5 次是对应重试（官方字段关思考）
    assert [("thinking" in p) for p in payloads] == [False, True, False, True, False, True]
    for idx in (1, 3, 5):
        assert payloads[idx]["thinking"] == {"type": "disabled"}
    assert result["planner_retry_count"] == 1 and result["planner_retry_strategy"] == "disable_thinking"
    assert result["reviewer_retry_count"] == 1 and result["reviewer_retry_strategy"] == "disable_thinking_keep_view"
    assert result["answer_retry_count"] == 1 and result["answer_retry_strategy"] == "disable_thinking_keep_view"
    # 重试没有改变客户端全局思考配置，后续新题仍然默认开启思考
    assert client.disable_thinking is False
