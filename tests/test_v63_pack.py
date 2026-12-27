"""v6.3 三件套测试：评测契约 v3 + 零附图清单计数窄补图（全部 0 网络 / 0 API）。"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from evaluation.runner import _answer_output_instruction, _engine_for_task
from online.answering import (
    ANSWER_SYSTEM_PROMPT, EVAL_ANSWER_CONTRACT_V2_EXTRA, EVAL_ANSWER_CONTRACT_V3_EXTRA,
)
from online.answer_context_delivery import (
    apply_answer_context_delivery, delivery_gate, list_count_intent,
)
import online.answer_context_delivery as acd


# ---------------------------------------------------------------------------
# 1. 评测契约 v3：开关互斥、v2 原样可复现、无金标字面泄漏
# ---------------------------------------------------------------------------

def test_eval_contract_v3_is_isolated_and_gold_free():
    # 严禁把复盘目标题的金标字面写进 prompt 示例
    assert "Start new search" not in EVAL_ANSWER_CONTRACT_V3_EXTRA
    assert "155.98" not in EVAL_ANSWER_CONTRACT_V3_EXTRA
    assert "4087" not in EVAL_ANSWER_CONTRACT_V3_EXTRA
    assert "1251" not in EVAL_ANSWER_CONTRACT_V3_EXTRA

    # 日常对话系统提示词红线不动
    assert "补充契约 v3" not in ANSWER_SYSTEM_PROMPT
    assert "JSON 字符串数组" not in ANSWER_SYSTEM_PROMPT
    assert "基准评测" not in ANSWER_SYSTEM_PROMPT

    # 默认与 v2 输出逐字保持原样（可随时复现纯 v6.2）
    assert _answer_output_instruction({}) == _answer_output_instruction({}, eval_contract_v2=False)
    assert "补充契约 v3" not in _answer_output_instruction({})
    v2_only = _answer_output_instruction({}, eval_contract_v2=True)
    assert EVAL_ANSWER_CONTRACT_V2_EXTRA in v2_only
    assert EVAL_ANSWER_CONTRACT_V3_EXTRA not in v2_only

    # v3 替代而非叠加，避免两段 D 规则互相打架
    v3_only = _answer_output_instruction({}, eval_contract_v3=True)
    assert EVAL_ANSWER_CONTRACT_V3_EXTRA in v3_only
    assert EVAL_ANSWER_CONTRACT_V2_EXTRA not in v3_only
    v2_and_v3 = _answer_output_instruction({}, eval_contract_v2=True, eval_contract_v3=True)
    assert v2_and_v3 == v3_only


def test_runner_v3_uses_v3_answer_prompt_but_keeps_v62_reviewer_prompt():
    cfg = {
        "guardrails": {"max_groups": 4, "max_top_k": 10, "max_candidate_k": 20,
                       "max_context_budget_chars": 12000, "max_refill_rounds": 1},
        "response_format": True, "principals": ["group:dev"],
        "planner_max_tokens": 100, "reviewer_max_tokens": 100, "answer_max_tokens": 100,
        "chat": {"max_replan_rounds": 0, "max_search_calls": 5, "evidence_view_chars": 1000,
                 "max_model_calls": 10, "max_model_tokens": 10000},
        "concise_answers": True, "eval_contract_v2": True, "eval_contract_v3": True,
        "ready_list_count_delivery": "on",
    }
    service = SimpleNamespace(session=SimpleNamespace(index_dir="idx"))
    eng = _engine_for_task(
        service=service, client=object(), task={"documents": [{"document_id": "doc1"}]}, config=cfg,
    )
    assert EVAL_ANSWER_CONTRACT_V3_EXTRA in eng.answerer.output_instruction
    assert EVAL_ANSWER_CONTRACT_V2_EXTRA not in eng.answerer.output_instruction
    from online.planner import REVIEWER_REFILL_QUERY_V2_EXTRA
    assert eng.reviewer.extra_system_rules == REVIEWER_REFILL_QUERY_V2_EXTRA
    assert eng.ready_list_count_delivery == "on"


# ---------------------------------------------------------------------------
# 2. list_count_intent：通用清单计数意图正反例
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("q", [
    "How many strengths and weaknesses are metioned in Appendix C? Represent these two numbers as format of list.",
    "How many types of ecosystem players are listed in the slide?",
    "How many recorded videos in the Recorded Demonstration section?",
    "How many people are there in total in the MQA Executive Leadership and the Prosecution Services Staff?",
    "How many instances of Lufthansa's official website are presented?",
])
def test_list_count_intent_positive(q):
    assert list_count_intent(q) is True


@pytest.mark.parametrize("q", [
    "How many people are there in the images on the cover?",
    "How many people can be found in the figures in Pages 18-19?",
    "How many pictures are shown in Pages 25-28?",
    "What is the total percentage of college graduate?",
    "How many steps are needed to apply for housing and themed engagement communities?",
    "How many companies do Mr. A and Mr. B collectively hold directorships of?",
    "How many items in total of Amazon related datasets in the paper?",
    "How many types of wheels are introduced in total?",
    "",
    None,
])
def test_list_count_intent_negative(q):
    assert list_count_intent(q) is False


# ---------------------------------------------------------------------------
# 3. delivery_gate 窄触发与原有非 ready 分支互不干扰
# ---------------------------------------------------------------------------

def test_delivery_gate_narrow_ready_zero_image_branch():
    q = "How many types of ecosystem players are listed in the slide?"
    rev_ready = [{"status": "ready"}]
    rev_nm = [{"status": "need_more"}]

    # 默认 off：完全保持原行为
    g_off = delivery_gate(q, rev_ready, mode="conservative_append")
    assert g_off["trigger"] is False and g_off["reason"] == "review_latest_status_ready"

    # on + ready + 无图 + 清单计数：窄触发
    g_on = delivery_gate(q, rev_ready, mode="conservative_append", ready_list_count_delivery="on", has_images=False)
    assert g_on["trigger"] is True and g_on["reason"] == "ready_zero_image_list_count_gate"

    # 已有图时不触发窄补图
    g_img = delivery_gate(q, rev_ready, mode="conservative_append", ready_list_count_delivery="on", has_images=True)
    assert g_img["trigger"] is False

    # 非 ready 仍走原分支原因
    g_nm = delivery_gate(q, rev_nm, mode="conservative_append", ready_list_count_delivery="on", has_images=False)
    assert g_nm["trigger"] is True and g_nm["reason"] == "nonready_review_page_delivery_gate"

    with pytest.raises(ValueError, match="ready_list_count_delivery_mode_invalid"):
        delivery_gate(q, rev_ready, mode="conservative_append", ready_list_count_delivery="bad")


# ---------------------------------------------------------------------------
# 4. 窄补图实际合并：page_cap_override=2，只增不减、不放大配额
# ---------------------------------------------------------------------------

def _img(sha, page, eid="ev_1"):
    return {
        "mime_type": "image/png", "data_base64": "aGVsbG8=",
        "audit": {"evidence_id": eid, "page_number": page, "source_type": "page", "sha256": sha, "document_id": "d1"},
    }


def test_narrow_delivery_caps_added_pages_at_two(monkeypatch):
    contexts = [{
        "evidence": [
            {"evidence_id": f"ev_{p}", "document_id": "d1", "page_numbers": [p],
             "source_refs": [{"page_number": p, "page_image_ref": f"p{p}.png"}]}
            for p in (10, 11, 12)
        ],
    }]
    ev_view = {"evidence": [{"evidence_id": f"ev_{p}"} for p in (10, 11, 12)]}
    reviews = [{"status": "ready", "answer_evidence_ids": ["ev_10", "ev_11", "ev_12"], "open_evidence_ids": []}]

    fake_map = {
        "ev_10": {( "d1", 10): _img("s10", 10, "ev_10")},
        "ev_11": {( "d1", 11): _img("s11", 11, "ev_11")},
        "ev_12": {( "d1", 12): _img("s12", 12, "ev_12")},
    }
    monkeypatch.setattr(acd, "_build_single_eid_pages", lambda _ctx, eid, **_kw: fake_map.get(eid, {}))

    q = "How many types of ecosystem players are listed in the slide?"
    merged, trace, prompt = apply_answer_context_delivery(
        mode="conservative_append", question=q, contexts=contexts, evidence_view=ev_view,
        reviews=reviews, current_images=[], service=object(), asset_root="assets",
        page_root=None, max_crops=4, max_pages=2, ready_list_count_delivery="on",
    )
    assert trace["status"] == "applied"
    assert trace["gate"]["reason"] == "ready_zero_image_list_count_gate"
    assert trace["delivery_page_cap"] == 2
    assert len(merged) == 2  # 普通 conservative_append 上限是 4，窄补图限制最多 2 页
    assert prompt is not None and prompt["mode"] == "conservative_append"
    assert set(prompt["attached_delivery_evidence_ids"]) <= {r["evidence_id"] for r in ev_view["evidence"]}

    # 原有非 ready conservative_append 上限仍为 4（不受 page_cap_override 影响）
    merged4, trace4, _ = apply_answer_context_delivery(
        mode="conservative_append", question="What is revenue?", contexts=contexts, evidence_view=ev_view,
        reviews=[{"status": "need_more", "answer_evidence_ids": ["ev_10", "ev_11", "ev_12"]}],
        current_images=[], service=object(), asset_root="assets",
        page_root=None, max_crops=4, max_pages=2,
    )
    assert trace4["delivery_page_cap"] == 4 and len(merged4) == 3


# ---------------------------------------------------------------------------
# 5. review_handoff 去数值锚定：审稿只给覆盖意见，回答器独立核算数值与单位
# ---------------------------------------------------------------------------

def test_review_handoff_prompt_forbids_anchoring_to_reviewer_numbers():
    import json as _json
    from online.answering import EvidenceAnswerer
    from online.model_client import ModelCallBudget, OpenAICompatibleChatClient

    sent = []

    def transport(payload):
        sent.append(payload)
        return {
            "choices": [{"message": {"content": _json.dumps({
                "schema_version": "chat-answer.v1", "status": "answered",
                "answer": "1251 [ev_1]", "evidence_ids": ["ev_1"],
            }, ensure_ascii=False)}, "finish_reason": "stop"}],
            "usage": {"total_tokens": 50},
        }

    client = OpenAICompatibleChatClient(
        base_url="http://offline.invalid", model="fake", require_api_key=False, transport=transport,
    )
    ans = EvidenceAnswerer(client)
    view = {
        "evidence": [{"evidence_id": "ev_1", "body_text": "71% and 11%, n=1526"}],
        "review_handoff": {"review_status": "ready", "note": "71%+11% giving a combined 82%"},
    }
    out = ans.answer("How many people?", view, answer_mode="answered", gaps=[], budget=ModelCallBudget(max_tokens=5000))
    assert out["answer"] == "1251 [ev_1]"
    sys_msg = sent[0]["messages"][0]["content"]
    assert "请优先参考其中已核实的数值" not in sys_msg
    assert "严禁直接照抄为答案" in sys_msg
    assert "独立核算" in sys_msg
