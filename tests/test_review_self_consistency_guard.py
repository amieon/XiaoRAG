"""审稿自证冲突护栏单元与引擎集成测试（全部本地构造，0 网络 / 0 API）。"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from online import build_query_plan, validate_evidence_review
from online.chat import AdaptiveChatEngine
from online.planner import PlanGuardrails, validate_evidence_review as validate_rev
from online.review_guard import (
    REVIEW_SELF_CONSISTENCY_GATE_MODES,
    apply_review_self_consistency_guard,
    detect_review_self_conflict,
)


def _ready_review(reason: str, *, open_ids=(), answer_ids=("ev_1",)) -> dict:
    return validate_evidence_review({
        "schema_version": "evidence-review.v1",
        "status": "ready",
        "reason": reason,
        "clarification": "",
        "query": "survey 2022",
        "task_type": "generic",
        "document_ids": ["doc1"],
        "new_evidence_groups": [],
        "limits": {},
        "answer_evidence_ids": list(answer_ids),
        "open_evidence_ids": list(open_ids),
    })


# ---------------------------------------------------------------------------
# 正例：真实跑批中出现过的审稿自认改题 reason
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("reason", [
    # 000220 (v6.2 英文自认 typo)
    "The report is Pew's Older Adults survey conducted July 18–September 30, 2013 "
    "(the question's 2022 appears to be a typo). The senior sample is n=1,526.",
    # 000224 (中文“年份笔误”)
    "报告脚注一致标注调查时间为2013年，题干中的2022年应为年份笔误，按报告实际调查口径可答。",
    # 000226 (中文“年份不一致，按最自然口径采信”)
    "在证据中唯一对应的是 2013 年该追踪调查（题面所写 2020 与文档中的 2013 不一致，按最自然口径采信该同名调查）。",
    # 000228 (英文“Infants 视为 seniors 的 typo”)
    "The evidence directly covers the College graduate subgroup. “Infants” is treated as a typo for seniors "
    "because no infant data is present in the document.",
    # 000400 (中文“HAQ 是 MQA 的笔误或 OCR 误读”)
    "证据中的对应条目应为 MQA Executive Leadership（HAQ 最可能是 MQA 的笔误或 OCR 误读），下仅有四人。",
    # Holdout 000356 (“In the Russian” 视为笔误)
    "问题中的“In the Russian”按现有证据最自然地视为笔误或无关限定；唯一直接对应的是美国成年人调查图表。",
])
def test_guard_catches_self_admitted_condition_override(reason):
    original = _ready_review(reason, open_ids=["ev_1"], answer_ids=["ev_1"])
    out, trace = apply_review_self_consistency_guard("How many in 2022?", original, mode="on")
    assert trace["triggered"] is True
    assert out["status"] == "impossible"
    assert out["answer_evidence_ids"] == [] and out["open_evidence_ids"] == []
    assert out["new_evidence_groups"] == []
    # 输出契约必须合法，且给下游的 reason 不夹带替代年份/数字，避免模型或抽取器误抓替代数值
    validate_rev(out)
    assert re.search(r"\d", out["reason"]) is None
    # 原 dict 不被就地修改，原始理由保留在审计 trace 中
    assert original["status"] == "ready" and original["reason"] == reason
    assert trace["original_reason"] == reason


def test_guard_catches_nonexistent_requested_pages_only():
    reason = (
        "该文档的全量视觉单元与资产清单最大页码仅到第 30 页，全部证据中不存在任何第 40-50 页的图题或资产，"
        "因此第 40-50 页在本文档中并不存在，这些页上的图片数为 0，问题可以作答。"
    )
    out, trace = apply_review_self_consistency_guard(
        "How many pictures are shown in Pages 40-50?", _ready_review(reason), mode="on",
    )
    assert trace["triggered"] is True
    assert trace["reason_code"] == "self_admitted_nonexistent_pages"
    assert out["status"] == "impossible"


# ---------------------------------------------------------------------------
# 反例：跨 7 个真实跑批验证中总结出的易误伤正常句式，必须零误伤
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("question,reason", [
    # 000450：问 GPT-4o 示例数、金标就是 0（可答题），审稿用“最自然口径”理解 GPT-4o→GPT-4V 但没说笔误/年份冲突
    ("How many GPT-4o examples are listed in the paper?",
     "问题字面写的是 GPT-4o，但全文只使用 GPT-4V；按最自然口径将其理解为论文中 GPT-4V 的示例，证据直接给出完整枚举。"),
    # “最自然理解 / natural reading” 的正常歧义消解（eighth side / China or Japan / 财年起止）
    ("What is on the eighth side?",
     "“eighth side”按最自然口径理解为第 8 页幻灯片。证据视图中第 8 页有直接对应记录。"),
    ("What percentage chose China or Japan?",
     "问题问“China or Japan”的比例，最自然口径为两者之和，即 53%+6%=59%。"),
    ("How much higher in 2002 than 2001?",
     "The values are 1923.78 and 1767.80. On the natural fiscal-year reading both comparative years are present."),
    # 否定笔误：明确说“并非笔误 / not a typo”
    ("What is the value for 2013?",
     "The year 2013 is not a typo; the report explicitly states it and all figures match the question."),
    ("2013 年的数值是多少？",
     "原文明确写 2013 年，题面年份并非笔误，证据与问题完全对应。"),
    # 跨页否定陷阱：第 5 页没有图表，但第 8 页（题目真正问的页）有答案
    ("What is shown in the chart on page 8?",
     "第 5 页不存在任何图表，但第 8 页正文与图题明确给出了该图表标题，证据充分。"),
    ("What is shown on page 8?",
     "不存在第 5 页的图表，不过第 8 页有完整图题，可以直接回答。"),
    # 审稿本身就不是 ready：护栏只管 ready 误判，不碰 need_more / impossible
])
def test_guard_never_triggers_on_legitimate_reviews(question, reason):
    review = _ready_review(reason)
    out, trace = apply_review_self_consistency_guard(question, review, mode="on")
    assert trace["triggered"] is False
    assert out == review


def test_guard_off_and_non_ready_passthrough_and_invalid_mode():
    review = _ready_review("题面 2022 为笔误，按 2013 作答。")
    out_off, tr_off = apply_review_self_consistency_guard("2022?", review, mode="off")
    assert tr_off["triggered"] is False and out_off == review

    need_more = validate_evidence_review({
        "schema_version": "evidence-review.v1", "status": "need_more",
        "reason": "题面年份疑似笔误，需要补检", "clarification": "", "query": "q",
        "task_type": "generic", "document_ids": [], "new_evidence_groups": [{"query": "q"}],
        "limits": {}, "answer_evidence_ids": [], "open_evidence_ids": [],
    })
    out_nm, tr_nm = apply_review_self_consistency_guard("2022?", need_more, mode="on")
    assert tr_nm["triggered"] is False and out_nm["status"] == "need_more"

    assert REVIEW_SELF_CONSISTENCY_GATE_MODES == ("off", "on")
    with pytest.raises(ValueError, match="review_self_consistency_gate_mode_invalid"):
        apply_review_self_consistency_guard("q", review, mode="bad")


# ---------------------------------------------------------------------------
# 引擎集成测试：改判 impossible 后走诚实拒答路径（无图、无替代页图、handoff 无数字）
# ---------------------------------------------------------------------------

class _Service:
    evidence_source = "knowledge_units"
    routing_allow_fallback = False
    routing_chapter_scope_fallback = False

    def build_task_context(self, plan, *, principals, **kwargs):
        return {
            "status": "sufficient",
            "task_id": "t",
            "evidence_source": "knowledge_units",
            "query_plan": plan,
            "coverage": {},
            "conflicts": [],
            "gaps": [],
            "evidence_groups": [{
                "group_id": "g1", "group_ids": [], "required": True,
                "answer_evidence_ids": [], "search_attempts": [],
            }],
            "evidence": [{
                "evidence_id": "ev_1", "unit_id": "u1", "document_id": "doc1",
                "record_type": "text", "evidence_origin": "original_document_text",
                "body_text": "Pew 2013 survey reports 41% not online and 27% SNS.",
                "context_prefix": "", "page_numbers": [3],
                "title_path": ["Report"], "source_refs": [{"block_id": "b1", "page_number": 3}],
            }],
        }


class _Planner:
    client = None

    def plan(self, question, history, *, budget):
        return build_query_plan(
            question, task_type="generic",
            evidence_groups=[{"group_id": "g1", "query": question, "required": True}],
            limits={"top_k": 5, "candidate_k": 10, "max_refill_rounds": 0, "context_budget_chars": 12000},
        )


class _Reviewer:
    def __init__(self, review):
        self._review = review
        self.calls = 0

    def review(self, question, contexts, evidence_view, previous_reviews, *, budget):
        self.calls += 1
        return dict(self._review)


class _Answerer:
    response_format = True
    max_tokens = 3200
    client = None
    last_raw_candidate = None

    def __init__(self):
        self.seen = []

    def answer(self, question, evidence_view, *, answer_mode, gaps, budget, images=(), **kwargs):
        self.seen.append({"answer_mode": answer_mode, "images": list(images), "view": evidence_view})
        if answer_mode == "partial":
            return {
                "schema_version": "chat-answer.v1", "status": "partial",
                "answer": "文档未提供所问年份下的对应数据 [ev_1]", "evidence_ids": ["ev_1"],
            }
        return {
            "schema_version": "chat-answer.v1", "status": "answered",
            "answer": "1038 [ev_1]", "evidence_ids": ["ev_1"],
        }


def _engine(review, *, gate_mode):
    ans = _Answerer()
    eng = AdaptiveChatEngine(
        service=_Service(), principals={"group:dev"}, planner=_Planner(),
        reviewer=_Reviewer(review), answerer=ans, guardrails=PlanGuardrails(),
        max_replan_rounds=1,
        review_self_consistency_gate=gate_mode,
        review_handoff="on",
        answer_context_page_delivery="conservative_append",
        promotion_gate="strict_image_citation",
        vision_asset_root="unused_assets_dir",
    )
    return eng, ans


def test_engine_gate_off_keeps_ready_answer_unchanged():
    review = _ready_review("题面 2022 为笔误，按 2013 口径作答。", open_ids=["ev_1"], answer_ids=["ev_1"])
    eng, ans = _engine(review, gate_mode="off")
    res = eng.run_turn("How many in 2022?", {})
    assert eng.reviewer.calls == 1
    assert res["stop_reason"] == "ready" and res["status"] == "answered"
    assert "review_self_consistency_events" not in res
    assert ans.seen[0]["answer_mode"] == "answered"


def test_engine_gate_on_converts_conflicted_ready_to_clean_refusal_without_images():
    review = _ready_review(
        "报告调查期为 2013 年，题面中的 2022 年应为年份笔误，按 2013 年口径计算约 1038 人。",
        open_ids=["ev_1"], answer_ids=["ev_1"],
    )
    eng, ans = _engine(review, gate_mode="on")
    res = eng.run_turn("How many in 2022?", {})

    assert eng.reviewer.calls == 1  # 直接改判 impossible 终止循环，不多烧补检与审稿调用
    assert res["stop_reason"] == "reviewer_impossible"
    assert res["status"] == "partial"
    assert not res.get("error")
    events = res.get("review_self_consistency_events") or []
    assert len(events) == 1 and events[0]["triggered"] is True
    assert "笔误" in events[0]["original_reason"]  # 审计保留原始自证理由

    # 回答器以 partial + 无图被调用，未附上审稿 open 的替代年份图，也未补交付页图
    assert len(ans.seen) == 1
    assert ans.seen[0]["answer_mode"] == "partial"
    assert ans.seen[0]["images"] == []
    delivery = res.get("answer_context_page_delivery") or {}
    assert delivery.get("reason") == "promotion_gate_impossible_no_delivery"

    # review_handoff 交给回答器的备注是护栏生成的干净理由，不含任何替代年份或数字
    handoff = ans.seen[0]["view"].get("review_handoff") or {}
    assert "自证冲突护栏" in handoff.get("note", "")
    assert re.search(r"\d", handoff["note"]) is None


def test_engine_gate_rejects_invalid_mode():
    with pytest.raises(ValueError, match="review_self_consistency_gate_invalid"):
        AdaptiveChatEngine(
            service=_Service(), principals={"group:dev"}, planner=_Planner(),
            reviewer=_Reviewer(_ready_review("x")), answerer=_Answerer(),
            guardrails=PlanGuardrails(), review_self_consistency_gate="bad",
        )
