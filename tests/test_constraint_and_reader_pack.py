from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "eval"))

from online.answer_context_delivery import apply_answer_context_delivery, delivery_gate
from online.answering import (
    ANSWER_SYSTEM_PROMPT, CONDITION_FIDELITY_ANSWERER_EXTRA,
    CONDITION_FIDELITY_EVAL_EXTRA, EVAL_ANSWER_CONTRACT_PROMPT, EvidenceAnswerer,
)
from online.chat import AdaptiveChatEngine
from online.constraint_check import apply_constraint_gate, extract_years
from online.model_client import ModelCallBudget
from online import PlanGuardrails, build_query_plan, validate_evidence_review
from online.planner import (
    CONDITION_FIDELITY_REVIEWER_EXTRA, REVIEWER_SYSTEM_PROMPT, EvidenceReviewer,
)
import online.vision as vision_module
import run_xiaorag


def _ready_review(eids, reason="ok"):
    return validate_evidence_review({
        "schema_version": "evidence-review.v1", "status": "ready",
        "reason": reason, "clarification": "", "query": "",
        "task_type": "generic", "document_ids": [], "new_evidence_groups": [],
        "answer_evidence_ids": list(eids), "open_evidence_ids": [], "limits": {},
    })


def test_extract_years_ignores_embedded_numbers():
    assert extract_years("in 2022 and 2013 (n=12022, code 202301)") == {2022, 2013}
    assert extract_years("") == set()
    assert extract_years(None) == set()


def test_year_gate_triggers_only_on_disjoint_years_without_mutating_input():
    contexts = [{"evidence": [
        {"evidence_id": "ev_2013", "body_text": "2013 survey results", "context_prefix": ""},
        {"evidence_id": "ev_2022", "body_text": "2022 revenue", "context_prefix": ""},
    ]}]
    review = _ready_review(["ev_2013"])
    snapshot = deepcopy(review)
    out, trace = apply_constraint_gate(
        mode="year_consistency", question="What was the rate in 2022?",
        review=review, contexts=contexts,
    )
    assert review == snapshot  # 不原地修改
    assert trace["triggered"] is True
    assert out["status"] == "impossible"
    assert out["answer_evidence_ids"] == [] and out["new_evidence_groups"] == []
    # 改写结果仍通过审稿 schema 校验
    assert validate_evidence_review(out)["status"] == "impossible"

    # 年份有交集不触发
    out_ok, tr_ok = apply_constraint_gate(
        mode="year_consistency", question="Compare 2022 with 2013.",
        review=review, contexts=contexts,
    )
    assert tr_ok["triggered"] is False and out_ok["status"] == "ready"

    # 问题无年份不触发
    out_nq, tr_nq = apply_constraint_gate(
        mode="year_consistency", question="What was the rate?",
        review=review, contexts=contexts,
    )
    assert tr_nq["triggered"] is False and out_nq["status"] == "ready"

    # 证据无年份不触发（如纯定义句）
    contexts_no_year = [{"evidence": [{"evidence_id": "ev_2013", "body_text": "Definition text"}]}]
    out_ne, tr_ne = apply_constraint_gate(
        mode="year_consistency", question="What was the rate in 2022?",
        review=review, contexts=contexts_no_year,
    )
    assert tr_ne["triggered"] is False and out_ne["status"] == "ready"

    # 非 ready 不触发
    need_more = dict(review, status="need_more", answer_evidence_ids=[], query="q",
                     new_evidence_groups=[{"group_id": "g1", "query": "q"}])
    out_nm, tr_nm = apply_constraint_gate(
        mode="year_consistency", question="What was the rate in 2022?",
        review=need_more, contexts=contexts,
    )
    assert tr_nm["triggered"] is False and out_nm["status"] == "need_more"


def test_conservative_append_all_triggers_on_ready_and_keeps_existing_images(monkeypatch):
    def fake_build(_contexts, ids, **_kwargs):
        imgs = []
        for eid in ids:
            pg = int(eid.split("_p")[1])
            imgs.append({
                "mime_type": "image/png", "data_base64": "aGVsbG8=",
                "audit": {
                    "evidence_id": eid, "document_id": "d1", "page_number": pg,
                    "source_type": "page", "sha256": f"sha_p{pg}",
                },
            })
        return imgs, {"image_count": len(imgs), "page_count": len(imgs)}

    monkeypatch.setattr(vision_module, "build_final_open_images", fake_build)
    reviews = [_ready_review(["ev_p10"])]
    assert delivery_gate("What is the value?", reviews, mode="conservative_append")["trigger"] is False
    assert delivery_gate("What is the value?", reviews, mode="conservative_append_all")["trigger"] is True

    contexts = [{"evidence": [
        {"evidence_id": f"ev_p{p}", "document_id": "d1",
         "source_refs": [{"page_number": p, "page_image_ref": f"pages/{p}.png"}]}
        for p in (10, 11, 12, 13, 14)
    ]}]
    evidence_view = {"evidence": [{"evidence_id": f"ev_p{p}"} for p in (10, 11, 12, 13, 14)]}
    current = [{
        "mime_type": "image/png", "data_base64": "b2xk",
        "audit": {"evidence_id": "ev_p30", "document_id": "d1", "page_number": 30,
                  "source_type": "page", "sha256": "sha_p30"},
    }]
    merged, trace, prompt = apply_answer_context_delivery(
        mode="conservative_append_all", question="What is the title of the diagram?",
        contexts=contexts, evidence_view=evidence_view, reviews=reviews,
        current_images=current, service=object(), asset_root="managed", page_root=None,
        max_crops=4, max_pages=2,
    )
    assert trace["status"] == "applied" and prompt is not None
    assert prompt["mode"] == "conservative_append_all"
    # 原图页 30 保留，追加页 10 优先，总页数不超过上限 4
    page_nums = [im["audit"]["page_number"] for im in merged if im["audit"]["source_type"] == "page"]
    assert page_nums[0] == 30 and 10 in page_nums and len(page_nums) <= 4


class _Svc:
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
                {"evidence_id": "ev_a", "unit_id": "u1", "body_text": "2013 survey value 42", "page_numbers": [3]},
            ],
        }


class _Planner:
    client = None

    def plan(self, question, history, *, budget):
        return build_query_plan(
            question, task_type="semantic",
            evidence_groups=[{"group_id": "g1", "query": question}],
            limits={"top_k": 2, "candidate_k": 2, "max_refill_rounds": 0},
        )


class _WrongYearReviewer:
    def review(self, question, contexts, evidence_view, previous_reviews, *, budget):
        return _ready_review(["ev_a"], reason="found 2013 value")


class _SpyAnswerer:
    response_format = True
    max_tokens = 3200
    client = None

    def __init__(self):
        self.modes = []

    def answer(self, question, evidence_view, *, answer_mode, gaps, budget, images=()):
        self.modes.append(answer_mode)
        return {
            "schema_version": "chat-answer.v1", "status": "partial" if not images else "answered",
            "answer": f"The document does not provide 2022 data [ev_a]" if not images else f"2022 value 50 [ev_a]",
            "evidence_ids": ["ev_a"],
        }


def test_engine_year_gate_end_to_end_off_vs_on(monkeypatch):
    def fake_build(_contexts, ids, **kwargs):
        if kwargs.get("max_crops") == 0 and ids:
            return [{
                "mime_type": "image/png", "data_base64": "aGVsbG8=",
                "audit": {"evidence_id": ids[0], "document_id": "d1", "page_number": 3,
                          "source_type": "page", "sha256": "p3sha"},
            }], {"image_count": 1, "page_count": 1}
        return [], {"image_count": 0, "page_count": 0}

    monkeypatch.setattr(vision_module, "build_final_open_images", fake_build)
    off_ans = _SpyAnswerer()
    off_engine = AdaptiveChatEngine(
        service=_Svc(), principals={"group:dev"}, planner=_Planner(), reviewer=_WrongYearReviewer(),
        answerer=off_ans, guardrails=PlanGuardrails(), max_replan_rounds=0,
        vision_asset_root="managed-assets", answer_context_page_delivery="conservative",
    )
    off_res = off_engine.run_turn("What is the value in 2022?", {})
    assert off_res["stop_reason"] == "ready" and off_ans.modes == ["answered"]
    assert "constraint_gate_events" not in off_res

    on_ans = _SpyAnswerer()
    on_engine = AdaptiveChatEngine(
        service=_Svc(), principals={"group:dev"}, planner=_Planner(), reviewer=_WrongYearReviewer(),
        answerer=on_ans, guardrails=PlanGuardrails(), max_replan_rounds=0,
        vision_asset_root="managed-assets",
        answer_context_page_delivery="conservative_append_all",
        constraint_gate="year_consistency",
    )
    on_res = on_engine.run_turn("What is the value in 2022?", {})
    assert on_res["stop_reason"] == "reviewer_impossible"
    assert on_ans.modes == ["partial"]  # partial + 页图 触发 promoted_by_vision 检查
    assert len(on_res.get("constraint_gate_events") or []) == 1


def test_prompt_defaults_are_byte_identical_and_extra_is_opt_in():
    from online.model_client import OpenAICompatibleChatClient
    c = OpenAICompatibleChatClient(
        base_url="http://offline.invalid", model="fake", require_api_key=False,
        transport=lambda payload: {"choices": [{"message": {"content": "{}"}}]},
    )
    gr = PlanGuardrails()
    r_default = EvidenceReviewer(c, guardrails=gr)
    assert r_default.system_prompt == REVIEWER_SYSTEM_PROMPT + (
        "\n运行时检索预算（need_more 补检会按此执行，仍须输出 limits 字段）："
        f"top_k={gr.max_top_k}，candidate_k={gr.max_candidate_k}，"
        f"context_budget_chars={gr.max_context_budget_chars}。"
    )
    r_extra = EvidenceReviewer(c, guardrails=gr, extra_system_rules=CONDITION_FIDELITY_REVIEWER_EXTRA)
    assert CONDITION_FIDELITY_REVIEWER_EXTRA in r_extra.system_prompt

    a_default = EvidenceAnswerer(c)
    assert a_default.system_prompt == ANSWER_SYSTEM_PROMPT
    a_extra = EvidenceAnswerer(c, system_prompt_extra=CONDITION_FIDELITY_ANSWERER_EXTRA)
    assert CONDITION_FIDELITY_ANSWERER_EXTRA in a_extra.system_prompt
    assert "基准评测" not in a_extra.system_prompt

    from evaluation.runner import _answer_output_instruction
    base_instr = _answer_output_instruction({"task_id": "x"})
    extra_instr = _answer_output_instruction({"task_id": "x"}, condition_fidelity=True)
    # 不随 answer_spec 金标字段变化
    assert base_instr == _answer_output_instruction(
        {"task_id": "x", "answer_spec": {"value": 999}}, condition_fidelity=False,
    )
    assert CONDITION_FIDELITY_EVAL_EXTRA not in base_instr
    assert extra_instr == base_instr + CONDITION_FIDELITY_EVAL_EXTRA


def test_run_xiaorag_cli_new_flags_default_to_baseline():
    parser = run_xiaorag.build_parser()
    base_args = parser.parse_args([
        "--tasks", "t.jsonl", "--task-manifest", "m.json", "--index", "idx",
        "--output-dir", "out", "--principal", "group:engineering",
    ])
    cfg = run_xiaorag._config(base_args)
    assert cfg["constraint_gate"] == "off"
    assert cfg["condition_fidelity_prompt"] is False
    assert cfg["answer_context_page_delivery"] == "off"

    arm_args = parser.parse_args([
        "--tasks", "t.jsonl", "--task-manifest", "m.json", "--index", "idx",
        "--output-dir", "out", "--principal", "group:engineering",
        "--constraint-gate", "year_consistency", "--condition-fidelity-prompt",
        "--answer-context-page-delivery", "conservative_append_all",
    ])
    acfg = run_xiaorag._config(arm_args)
    assert acfg["constraint_gate"] == "year_consistency"
    assert acfg["condition_fidelity_prompt"] is True
    assert acfg["answer_context_page_delivery"] == "conservative_append_all"


@pytest.mark.parametrize("bad_mode", ["bogus"])
def test_constraint_gate_rejects_unknown_mode(bad_mode):
    with pytest.raises(ValueError):
        apply_constraint_gate(mode=bad_mode, question="q", review=_ready_review(["ev_a"]), contexts=[])
