from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from online.answering import ANSWER_CONTRACT_PROMPT, ANSWER_SYSTEM_PROMPT, EvidenceAnswerer
from online.model_client import ModelCallBudget

from test_online_chat import fake_client, model_response, QueueTransport


def test_answer_contract_three_rules_are_in_system_prompt():
    assert "语言跟随问题" in ANSWER_CONTRACT_PROMPT
    assert "英文问题必须用英文回答" in ANSWER_CONTRACT_PROMPT
    assert "JSON 字符串数组" in ANSWER_CONTRACT_PROMPT
    assert "不得把多个独立条目合并" in ANSWER_CONTRACT_PROMPT
    assert "禁止自矛盾脏拒答" in ANSWER_CONTRACT_PROMPT
    assert ANSWER_CONTRACT_PROMPT in ANSWER_SYSTEM_PROMPT
    # 旧的 partial 强制写出部分取值的指令不得回流。
    assert "仍必须给出并标注 evidence_id，不得只回复“证据不足”" not in ANSWER_SYSTEM_PROMPT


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
    assert "不代表本题必然无法回答" in system_prompt
    assert "严禁以“证据不足”“无法确定”等拒答措辞开头或收尾" in system_prompt
    assert "不要额外罗列容易误导的邻近数值、百分比或候选名单" in system_prompt
    assert "干净 JSON 字符串数组" in system_prompt or "干净的 JSON 字符串数组" in system_prompt
