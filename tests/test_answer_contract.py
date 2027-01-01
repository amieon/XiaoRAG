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


# ---------------------------------------------------------------------------
# 兼容 List 题 answer 输出为 JSON 数组（v6.6 跑批线上故障修复，0 API）
# ---------------------------------------------------------------------------

def _answer_with_payload(payload_dict, *, citation_repair="id_sync", view_ids=("ev_a", "ev_b")):
    import pytest
    from online.answering import EvidenceAnswerer
    transport = QueueTransport(model_response(payload_dict))
    answerer = EvidenceAnswerer(fake_client(transport), citation_repair=citation_repair)
    view = {"evidence": [{"evidence_id": eid, "text": f"evidence {eid}"} for eid in view_ids]}
    return answerer, view


def test_list_answer_array_is_normalized_with_ids_sync_and_raw_audit_kept():
    raw = {
        "schema_version": "chat-answer.v1", "status": "answered",
        "answer": ["Taste", "Smell", "Hearing", "Touch", "Sight"],
        "evidence_ids": ["ev_a", "ev_b"],
    }
    answerer, view = _answer_with_payload(raw, citation_repair="id_sync")
    out = answerer.answer(
        "What are the five senses?", view, answer_mode="answered", gaps=[],
        budget=ModelCallBudget(),
    )
    # 正文包含全部 5 项且带合法 [ev_] 引用（与 evidence_ids 一致），可过严格契约与后续抽取器
    assert "Taste" in out["answer"] and "Sight" in out["answer"] and "\n" in out["answer"]
    assert "[ev_a]" in out["answer"] and "[ev_b]" in out["answer"]
    assert set(out["evidence_ids"]) == {"ev_a", "ev_b"}
    # 审计字段 last_raw_candidate 保留模型未修改的原始数组
    assert isinstance(answerer.last_raw_candidate["answer"], list)
    assert answerer.last_raw_candidate["answer"][0] == "Taste"


def test_list_answer_array_with_inline_citations_passes_without_duplication():
    raw = {
        "schema_version": "chat-answer.v1", "status": "answered",
        "answer": ["Alpha [ev_a]", "Beta [ev_b]"],
        "evidence_ids": ["ev_a", "ev_b"],
    }
    answerer, view = _answer_with_payload(raw, citation_repair="id_sync")
    out = answerer.answer(
        "List items", view, answer_mode="answered", gaps=[], budget=ModelCallBudget(),
    )
    assert "Alpha [ev_a]" in out["answer"] and "Beta [ev_b]" in out["answer"]
    assert out["evidence_ids"] == ["ev_a", "ev_b"]


def test_list_answer_array_numeric_items_supported():
    raw = {
        "schema_version": "chat-answer.v1", "status": "answered",
        "answer": [3, 5], "evidence_ids": ["ev_a"],
    }
    answerer, view = _answer_with_payload(raw, citation_repair="id_sync")
    out = answerer.answer(
        "List numbers", view, answer_mode="answered", gaps=[], budget=ModelCallBudget(),
    )
    assert "3" in out["answer"] and "5" in out["answer"]


def test_empty_or_invalid_array_answer_still_rejected():
    import pytest
    # 空数组属于真·无答案，即使重试也拒绝（QueueTransport 给两次响应供 complete_json 内部重试）
    from online.answering import EvidenceAnswerer
    raw = {
        "schema_version": "chat-answer.v1", "status": "answered",
        "answer": [], "evidence_ids": ["ev_a"],
    }
    transport = QueueTransport(model_response(raw), model_response(raw))
    answerer = EvidenceAnswerer(fake_client(transport), citation_repair="id_sync")
    view = {"evidence": [{"evidence_id": "ev_a", "text": "x"}]}
    with pytest.raises(Exception):
        answerer.answer("Q", view, answer_mode="answered", gaps=[], budget=ModelCallBudget())



def test_v3_contract_e_g_fixed_for_anls_and_unit_preservation():
    """契约 v3 的 E/G 修订回归测试（0 API）：
    - G：动词开头的动作短语/界面指令用 The text is <原文短语> 简短陈述壳包裹（避免裸祈使句被官方抽取器误判为
      Fail to answer / Not answerable，抽取器剥掉引导壳后答案本体仍为原文短语，不影响 ANLS）；
      非动词开头的普通名词短语仍直写原文短语、不加引导前缀；
    - E：保留 million/billion 等数量级后缀，同时不破坏 D 条百分比换算写整数与 0 计数规则；
    - 日常对话 ANSWER_SYSTEM_PROMPT 红线与历史 V2 契约完全不动，且不写入任何具体金标数字/短语字面。
    """
    from online.answering import EVAL_ANSWER_CONTRACT_V3_EXTRA, EVAL_ANSWER_CONTRACT_V2_EXTRA
    from evaluation.runner import _answer_output_instruction

    v3 = EVAL_ANSWER_CONTRACT_V3_EXTRA
    # G：动词短语用 The text is 陈述壳包裹（F 条特例如外），非动词短语仍不加引导前缀
    assert "The text is " in v3
    assert "G）动作短语与界面原文表述" in v3
    assert "以动词开头" in v3
    assert "F 条的特例如外" in v3
    assert "末尾不加句号" in v3
    assert "非动词开头" in v3 and "不加任何引导前缀或解释句" in v3

    # E 新规则保留数量级后缀，且明确区分 D 条换算整数与 0 计数
    assert "million" in v3 and "billion" in v3
    assert "保留该数量级后缀" in v3
    assert "不得省略单位只写裸数字" in v3
    assert "按 D 条由百分比换算所得的人数仍写整数" in v3
    assert "直接写纯数字 0" in v3

    # 禁止具体金标字面泄漏（含本次复盘题的数字与短语）
    for gold_literal in ("Start new search", "399", "155.98", "4087", "1251"):
        assert gold_literal not in v3

    # 日常对话红线与 V2 历史冻结契约不动
    assert "million" not in ANSWER_SYSTEM_PROMPT
    assert "补充契约 v3" not in ANSWER_SYSTEM_PROMPT
    assert "只写整数本身" in EVAL_ANSWER_CONTRACT_V2_EXTRA

    inst = _answer_output_instruction({}, eval_contract_v3=True)
    assert v3 in inst and "The text is " in inst
