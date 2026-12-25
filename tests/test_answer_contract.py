from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from online.answering import (
    ANSWER_SYSTEM_PROMPT, EVAL_ANSWER_CONTRACT_PROMPT, EvidenceAnswerer,
)
from online.model_client import ModelCallBudget

from test_online_chat import fake_client, model_response, QueueTransport


def test_default_system_prompt_is_natural_for_human_chat_not_eval_only():
    # 默认面向人的对话 prompt：含语言跟随、干净拒答，但不含评测专属 JSON 字符串数组与评测腔。
    assert "用用户的语言" in ANSWER_SYSTEM_PROMPT
    assert "用一两句话清楚说明缺什么" in ANSWER_SYSTEM_PROMPT
    assert "JSON 字符串数组" not in ANSWER_SYSTEM_PROMPT
    assert "本次是" not in ANSWER_SYSTEM_PROMPT and "基准评测" not in ANSWER_SYSTEM_PROMPT
    assert EVAL_ANSWER_CONTRACT_PROMPT not in ANSWER_SYSTEM_PROMPT
    assert "仍必须给出并标注 evidence_id，不得只回复“证据不足”" not in ANSWER_SYSTEM_PROMPT


def test_eval_contract_only_injected_via_output_instruction():
    assert "英文问题必须用英文短答案" in EVAL_ANSWER_CONTRACT_PROMPT
    assert "JSON 字符串数组" in EVAL_ANSWER_CONTRACT_PROMPT
    assert "禁止输出对象/字典数组" in EVAL_ANSWER_CONTRACT_PROMPT
    assert "B —" in EVAL_ANSWER_CONTRACT_PROMPT  # 禁止选项字母前缀的示例
    assert "下级部门/科室后缀" in EVAL_ANSWER_CONTRACT_PROMPT

    # 默认对话回答器不注入评测契约；传入 output_instruction（评测开关）时才注入。
    t_default = QueueTransport(model_response({
        "schema_version": "chat-answer.v1", "status": "answered",
        "answer": "44.0% [ev_a]", "evidence_ids": ["ev_a"],
    }))
    EvidenceAnswerer(fake_client(t_default)).answer(
        "LinkedIn 占比多少？", {"evidence": [{"evidence_id": "ev_a", "text": "LinkedIn 44%"}]},
        answer_mode="answered", gaps=[], budget=ModelCallBudget(),
    )
    prompt_default = t_default.payloads[0]["messages"][0]["content"]
    assert "评测输出契约" not in prompt_default and "JSON 字符串数组" not in prompt_default

    t_eval = QueueTransport(model_response({
        "schema_version": "chat-answer.v1", "status": "answered",
        "answer": "44.0% [ev_a]", "evidence_ids": ["ev_a"],
    }))
    from evaluation.runner import _answer_output_instruction
    EvidenceAnswerer(
        fake_client(t_eval), output_instruction=_answer_output_instruction({"answer_spec": {"type": "unanswerable"}}),
    ).answer(
        "LinkedIn 占比多少？", {"evidence": [{"evidence_id": "ev_a", "text": "LinkedIn 44%"}]},
        answer_mode="answered", gaps=[], budget=ModelCallBudget(),
    )
    prompt_eval = t_eval.payloads[0]["messages"][0]["content"]
    assert EVAL_ANSWER_CONTRACT_PROMPT in prompt_eval


def test_partial_answerer_prompt_prioritizes_direct_answer_and_clean_refusal():
    transport = QueueTransport(model_response({
        "schema_version": "chat-answer.v1", "status": "partial",
        "answer": "Missing Prosecution Services Staff names [ev_a]", "evidence_ids": ["ev_a"],
    }))
    answerer = EvidenceAnswerer(fake_client(transport))
    result = answerer.answer(
        "How many Prosecution Services Staff are there?",
        {"evidence": [{"evidence_id": "ev_a", "text": "MQA Executive Leadership lists 4 people."}]},
        answer_mode="partial", gaps=[{"reason": "missing staff table"}],
        budget=ModelCallBudget(), disable_thinking=False,
    )
    assert result["status"] == "partial"
    system_prompt = transport.payloads[0]["messages"][0]["content"]
    assert "不等于本题答不了" in system_prompt
    assert "用一两句话清楚说明缺什么" in system_prompt
    assert "不要顺带堆砌无关数值或候选名单" in system_prompt


def test_engine_allows_model_honest_downgrade_to_partial_on_ready_runtime():
    from test_online_chat import FakeSession, StubPlanner, StubReviewer, make_engine, make_plan, review, text_unit

    class HonestRefusalAnswerer:
        def answer(self, question, evidence_view, *, answer_mode, gaps, budget, images=()):
            eid = evidence_view["evidence"][0]["evidence_id"]
            return {
                "schema_version": "chat-answer.v1", "status": "partial",
                "answer": f"现有证据没有该机构的地址 [{eid}]", "evidence_ids": [eid],
            }

    engine = make_engine(
        FakeSession([text_unit("u1", "正文")]), StubPlanner(make_plan()),
        StubReviewer(review("ready")), HonestRefusalAnswerer(),
    )
    result = engine.run_turn("某机构地址是多少？", {})
    assert result["status"] == "partial"
    assert result.get("error") is None
    assert result.get("answer_downgraded_from_ready") is True
    assert "现有证据没有该机构的地址" in result["answer"]


def test_citation_mismatch_contract_slip_recovers_via_one_outer_retry():
    import json
    from test_online_chat import FakeSession, StubPlanner, StubReviewer, make_engine, make_plan, review, text_unit, model_response, fake_client

    class MismatchThenOkTransport:
        def __init__(self):
            self.payloads = []
            self.eid = None

        def __call__(self, payload):
            self.payloads.append(payload)
            if self.eid is None:
                user_text = payload["messages"][1]["content"]
                self.eid = json.loads(user_text)["evidence"]["evidence"][0]["evidence_id"]
            eid = self.eid
            if len(self.payloads) <= 2:
                # complete_json 内部首次 + 1 次纠错都故意漏写正文引用，触发 must_match
                return model_response({
                    "schema_version": "chat-answer.v1", "status": "answered",
                    "answer": "没有标注引用", "evidence_ids": [eid],
                })
            return model_response({
                "schema_version": "chat-answer.v1", "status": "answered",
                "answer": f"恢复答案 [{eid}]", "evidence_ids": [eid],
            })

    transport = MismatchThenOkTransport()
    answerer = EvidenceAnswerer(fake_client(transport))
    engine = make_engine(
        FakeSession([text_unit("u1", "正文")]), StubPlanner(make_plan()),
        StubReviewer(review("ready")), answerer,
    )
    result = engine.run_turn("问题", {})
    assert result["status"] == "answered"
    assert result.get("error") is None
    assert result.get("answer_retry_count") == 1
    assert result.get("answer_retry_strategy") == "disable_thinking_contract_hint"
    assert len(transport.payloads) == 3
    assert "重要纠错提示" in transport.payloads[-1]["messages"][0]["content"]
    assert "千分位逗号" in EVAL_ANSWER_CONTRACT_PROMPT
