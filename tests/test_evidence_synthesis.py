from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from online.answering import EvidenceAnswerer
from online.evidence_synthesis import (
    EVIDENCE_SYNTHESIS_SCHEMA, evidence_synthesis_intent, reconcile_synthesis_rows,
    run_evidence_synthesis, run_visual_evidence_synthesis,
)
from online.model_client import ModelCallBudget, OpenAICompatibleChatClient


def evidence(eid: str, text: str, page: int = 1):
    return {
        "evidence_id": eid, "text": text, "context_prefix": "",
        "page_numbers": [page], "source_refs": [{"page_number": page}],
    }


def numeric_row(eid, quote, value, *, entity="Alpha", period="2024", metric="Revenue", unit="%", scope="", page=1):
    return {
        "kind": "numeric", "entity": entity, "period": period, "metric": metric,
        "value_raw": value, "unit": unit, "scope": scope,
        "quote": quote, "evidence_id": eid, "page_number": page,
    }


def test_intent_routing_excludes_visual_count_and_simple_fact():
    ev = {"evidence": [evidence("ev_a", "x"), evidence("ev_b", "y")]}
    assert not evidence_synthesis_intent("How many people are there in the images?", ev)["trigger"]
    assert not evidence_synthesis_intent("What is the revenue in 2024?", ev)["trigger"]
    intent = evidence_synthesis_intent("What is the difference between Alpha and Beta revenue?", ev)
    assert intent["trigger"] and intent["operation"] == "difference"
    assert evidence_synthesis_intent("List all countries in the table", ev)["operation"] == "list_consolidate"
    assert evidence_synthesis_intent("What is the gap between A and B?", ev)["operation"] == "difference"
    assert evidence_synthesis_intent("How much higher was X in 2002 than in 2001?", ev)["operation"] == "difference"


def test_difference_is_computed_only_after_quote_and_alignment_checks():
    evidence_map = {
        "ev_a": evidence("ev_a", "Alpha revenue was 45% in 2024."),
        "ev_b": evidence("ev_b", "Beta revenue was 30% in 2024."),
    }
    rows = [
        numeric_row("ev_a", "Alpha revenue was 45%", "45%"),
        numeric_row("ev_b", "Beta revenue was 30%", "30%", entity="Beta"),
    ]
    prompt, trace = reconcile_synthesis_rows(
        rows, evidence_by_id=evidence_map, record_kind="numeric", operation="difference",
    )
    assert trace["grounded_row_count"] == 2 and not prompt["conflicts"]
    calc = prompt["calculation_results"][0]
    assert calc["value"] == "15" and calc["unit"] == "%"
    assert set(calc["evidence_ids"]) == {"ev_a", "ev_b"}


def test_cross_year_difference_works_but_misaligned_or_bad_quote_does_not():
    evidence_map = {
        "ev_a": evidence("ev_a", "Revenue was 1,000 million in 2023.", 3),
        "ev_b": evidence("ev_b", "Revenue was 1,200 million in 2024.", 4),
    }
    rows = [
        numeric_row("ev_a", "Revenue was 1,000 million", "1,000 million", unit="million USD", period="2023", page=3),
        numeric_row("ev_b", "Revenue was 1,200 million", "1,200 million", unit="million USD", period="2024", page=4),
    ]
    prompt, trace = reconcile_synthesis_rows(
        rows, evidence_by_id=evidence_map, record_kind="numeric", operation="difference",
    )
    assert trace["grounded_row_count"] == 2
    # 两侧都有 million 尺度时可比较；数值保留 1000/1200，展示单位保留 million USD。
    assert prompt["calculation_results"][0]["value"] == "-200"
    assert prompt["calculation_results"][0]["unit"] == "million USD"

    bad = [dict(rows[0], quote="Invented quote"), dict(rows[1], page_number=99)]
    prompt, trace = reconcile_synthesis_rows(
        bad, evidence_by_id=evidence_map, record_kind="numeric", operation="difference",
    )
    assert prompt["records"] == []
    assert {item["reason"] for item in trace["rejected_rows"]} == {
        "quote_not_grounded_in_evidence", "page_number_not_in_source_evidence",
    }


def test_same_unit_aligned_values_calculate_and_conflicts_are_retained():
    evidence_map = {
        "ev_a": evidence("ev_a", "Alpha revenue was 45 USD."),
        "ev_b": evidence("ev_b", "Beta revenue was 30 USD."),
        "ev_c": evidence("ev_c", "Alpha revenue was 46 USD."),
    }
    rows = [
        numeric_row("ev_a", "Alpha revenue was 45 USD", "45", unit="USD"),
        numeric_row("ev_b", "Beta revenue was 30 USD", "30", entity="Beta", unit="USD"),
    ]
    prompt, _ = reconcile_synthesis_rows(
        rows, evidence_by_id=evidence_map, record_kind="numeric", operation="difference",
    )
    assert prompt["calculation_results"][0]["value"] == "15"

    conflict_rows = rows + [
        numeric_row("ev_c", "Alpha revenue was 46 USD", "46", unit="USD"),
    ]
    prompt, trace = reconcile_synthesis_rows(
        conflict_rows, evidence_by_id=evidence_map, record_kind="numeric", operation="difference",
    )
    assert trace["conflicts"] and prompt["records"]
    assert all(row["conflict"] is False or row["conflict"] for row in prompt["records"])
    assert any(row["conflict"] for row in prompt["records"])


def test_list_dedup_preserves_sources():
    evidence_map = {
        "ev_a": evidence("ev_a", "Countries: France."),
        "ev_b": evidence("ev_b", "See France again."),
    }
    base = {"kind": "list", "item": "France", "category": "country", "list_id": "L1"}
    rows = [
        {**base, "quote": "Countries: France.", "evidence_id": "ev_a", "page_number": 1},
        {**base, "quote": "See France again.", "evidence_id": "ev_b", "page_number": 1},
    ]
    prompt, trace = reconcile_synthesis_rows(
        rows, evidence_by_id=evidence_map, record_kind="list", operation="list_consolidate",
    )
    assert trace["reconciled_row_count"] == 1
    assert prompt["records"][0]["evidence_ids"] == ["ev_a", "ev_b"]


def test_synthesis_failure_and_success_contract():
    evidence_view = {"evidence": [evidence("ev_a", "Alpha 45 USD"), evidence("ev_b", "Beta 30 USD")]}
    intent = evidence_synthesis_intent("What is the difference between Alpha and Beta?", evidence_view)

    def transport(payload):
        return {
            "choices": [{"message": {"content": json.dumps({
                "schema_version": EVIDENCE_SYNTHESIS_SCHEMA,
                "scope": {"platforms": [], "sections": [], "resolution_evidence": []},
                "rows": [
                    numeric_row("ev_a", "Alpha 45", "45", unit="USD"),
                    numeric_row("ev_b", "Beta 30", "30", entity="Beta", unit="USD"),
                ],
            })}, "finish_reason": "stop"}],
            "usage": {"total_tokens": 100},
        }

    client = OpenAICompatibleChatClient(
        base_url="http://offline.invalid", model="fake", require_api_key=False,
        transport=transport,
    )
    prompt, trace = run_evidence_synthesis(
        question="What is the difference?", evidence_view=evidence_view,
        intent=intent, client=client, budget=ModelCallBudget(),
    )
    assert trace["status"] == "applied" and prompt["records"]

    answer_transport_calls = []

    def answer_transport(payload):
        answer_transport_calls.append(payload)
        return {
            "choices": [{"message": {"content": json.dumps({
                "schema_version": "chat-answer.v1", "status": "answered",
                "answer": "15 USD [ev_a] [ev_b]", "evidence_ids": ["ev_a", "ev_b"],
            })}, "finish_reason": "stop"}],
            "usage": {"total_tokens": 50},
        }

    answer_client = OpenAICompatibleChatClient(
        base_url="http://offline.invalid", model="fake", require_api_key=False,
        transport=answer_transport,
    )
    answerer = EvidenceAnswerer(answer_client)
    result = answerer.answer(
        "What is the difference?", {**evidence_view, "evidence_synthesis": prompt},
        answer_mode="answered", gaps=[], budget=ModelCallBudget(),
    )
    assert result["answer"] == "15 USD [ev_a] [ev_b]"
    payload_text = json.dumps(answer_transport_calls[0]["messages"], ensure_ascii=False)
    assert "calculation_results" in payload_text

    # 抽取预算不足时不能抛出整题错误，必须返回 fallback 供原回答器接管。
    tiny_budget = ModelCallBudget(max_calls=2, max_tokens=128)
    prompt, trace = run_evidence_synthesis(
        question="What is the difference?", evidence_view=evidence_view,
        intent=intent, client=client, budget=tiny_budget, max_tokens=1600,
    )
    assert prompt is None and trace["status"] == "fallback"
    assert trace["reason"].startswith("budget_exceeded:")

    # 空正文/推理耗尽不做第二次格式纠错，避免抽取失败翻倍消耗 token。
    calls = {"count": 0}

    def empty_transport(payload):
        calls["count"] += 1
        return {
            "choices": [{"message": {"content": ""}, "finish_reason": "length"}],
            "usage": {"total_tokens": 9000},
        }

    empty_client = OpenAICompatibleChatClient(
        base_url="http://offline.invalid", model="fake", require_api_key=False,
        transport=empty_transport,
    )
    budget = ModelCallBudget()
    prompt, trace = run_evidence_synthesis(
        question="What is the difference?", evidence_view=evidence_view,
        intent=intent, client=empty_client, budget=budget,
    )
    assert prompt is None and trace["status"] == "fallback"
    assert calls["count"] == 1 and trace["calls_after"] == trace["calls_before"] + 1
    assert 0 < trace["tokens_after"] - trace["tokens_before"] < 9000


def scoped_evidence(eid, text, title, page, *, unit_id=None, table=None):
    row = evidence(eid, text, page)
    row.update({
        "context_prefix": title, "title_path": title.split(" > "),
        "document_id": "doc_test", "unit_id": unit_id or f"u:{eid}", "record_type": "text",
    })
    if table:
        row["record_type"] = "table_row"
        row["unit_id"] = f"chapter:doc_test:table:{table}:row1"
    return row


def test_platform_scope_rejects_cross_platform_and_ungrounded_model_labels():
    question = "What is the total percentage of LinkedIn education categories on the LinkedIn platform?"
    ev_li = scoped_evidence("ev_li", "College graduate 50%", "LinkedIn Usage Among Key Demographics", 20)
    ev_tw = scoped_evidence(
        "ev_tw", "High school grad or less 17 16", "Twitter users", 15,
        unit_id="chapter:doc_test:table:doc_test_p0015_b0002:row11", table="doc_test_p0015_b0002",
    )
    evidence_map = {"ev_li": ev_li, "ev_tw": ev_tw}
    rows = [
        {**numeric_row("ev_li", "College graduate 50%", "50%", entity="College graduate", metric="Education", page=20), "platform": "LinkedIn"},
        {**numeric_row("ev_tw", "High school grad or less 17 16", "16%", entity="High school", metric="Education", page=15), "platform": "Twitter"},
        # 模型把 Twitter 行误标成 LinkedIn 也不能通过本节标题核验。
        {**numeric_row("ev_tw", "High school grad or less 17 16", "16%", entity="High school", metric="Education", page=15), "platform": "LinkedIn"},
    ]
    prompt, trace = reconcile_synthesis_rows(
        rows, evidence_by_id=evidence_map, record_kind="numeric", operation="sum",
        question=question, scope={"platforms": ["LinkedIn"], "sections": [], "resolution_evidence": []},
    )
    assert trace["scope"]["platforms"] == ["LinkedIn"]
    assert trace["grounded_row_count"] == 1
    assert trace["calculation"]["value"] == "50"
    assert trace["calculation"]["evidence_ids"] == ["ev_li"]
    assert {row["reason"] for row in trace["rejected_rows"]} == {
        "row_platform_mismatch_with_question_scope", "row_platform_not_grounded_in_local_source",
    }
    assert prompt["target_scope"]["platforms"] == ["LinkedIn"]


def test_indirect_platform_scope_needs_question_constraint_and_grounded_quote():
    question = "What is the total percentage of `college graduate` and `high school or less` on the platform whose measurement tools include Google Analytics?"
    data = scoped_evidence(
        "ev_data", "COLLEGE GRADUATE 22% HIGH SCHOOL OR LESS 10%",
        "Twitter Content Types > LinkedIn Usage Among Key Demographics", 20,
    )
    tools = scoped_evidence(
        "ev_tools", "LinkedIn Measurement Tools\nGoogle Analytics",
        "LinkedIn Content Types > LinkedIn Measurement Tools", 24,
    )
    evidence_map = {"ev_data": data, "ev_tools": tools}
    scope = {
        "platforms": ["LinkedIn"], "sections": [],
        "resolution_evidence": [{
            "platform": "LinkedIn", "constraint": "Google Analytics",
            "evidence_id": "ev_tools", "page_number": 24, "quote": "Google Analytics",
        }],
    }
    rows = [
        {**numeric_row("ev_data", "COLLEGE GRADUATE 22%", "22%", entity="College graduate", metric="Education", page=20), "platform": "LinkedIn"},
        {**numeric_row("ev_data", "HIGH SCHOOL OR LESS 10%", "10%", entity="High school or less", metric="Education", page=20), "platform": "LinkedIn"},
    ]

    def transport(_payload):
        return {
            "choices": [{"message": {"content": json.dumps({
                "schema_version": EVIDENCE_SYNTHESIS_SCHEMA, "scope": scope, "rows": rows,
            })}, "finish_reason": "stop"}], "usage": {"total_tokens": 100},
        }

    client = OpenAICompatibleChatClient(
        base_url="http://offline.invalid", model="fake", require_api_key=False, transport=transport,
    )
    evidence_view = {"evidence": [data, tools]}
    intent = evidence_synthesis_intent(question, evidence_view)
    prompt, trace = run_evidence_synthesis(
        question=question, evidence_view=evidence_view, intent=intent,
        client=client, budget=ModelCallBudget(),
    )
    assert prompt["calculation_results"][0]["value"] == "32"  # 仅说明旧文本能算出值，下一步必须视觉复核
    assert trace["scope"]["platforms"] == ["LinkedIn"]
    assert trace["scope"]["indirect_platforms"] == ["LinkedIn"]
    assert trace["visual_check_request"]["needed"] is True
    assert trace["visual_check_request"]["discard_text_if_unresolved"] is True
    assert trace["visual_check_request"]["evidence_ids"][0] == "ev_data"

    bad_scope = {
        **scope,
        "resolution_evidence": [{**scope["resolution_evidence"][0], "constraint": "Facebook Insights"}],
    }
    _, bad_trace = reconcile_synthesis_rows(
        rows, evidence_by_id=evidence_map, record_kind="numeric", operation="sum",
        question=question, scope=bad_scope,
    )
    assert bad_trace["scope"]["platforms"] == []
    assert any(item["reason"] == "scope_link_constraint_not_in_question" for item in bad_trace["scope_rejected"])


def test_sum_and_mean_do_not_mix_different_metric_dimensions():
    evidence_map = {
        "ev_a": evidence("ev_a", "College graduate 50%."),
        "ev_b": evidence("ev_b", "Income over 75K 44%."),
    }
    rows = [
        numeric_row("ev_a", "College graduate 50%", "50%", entity="College graduate", metric="Education"),
        numeric_row("ev_b", "Income over 75K 44%", "44%", entity=">75K", metric="Income"),
    ]
    _, trace = reconcile_synthesis_rows(
        rows, evidence_by_id=evidence_map, record_kind="numeric", operation="sum",
    )
    assert trace["calculation"] is None
    assert trace["calculation_not_performed_reason"] == "metric_or_unit_mismatch"


def test_visual_scope_check_uses_attached_pages_and_requires_value_in_quote():
    import base64

    question = "What is the total percentage of college graduate and high school or less for LinkedIn?"
    data = scoped_evidence(
        "ev_page", "LinkedIn Usage Among Key Demographics",
        "Twitter Content Types > LinkedIn Usage Among Key Demographics", 20,
    )
    evidence_view = {"evidence": [data]}
    intent = {"record_kind": "numeric", "operation": "sum"}
    image = {
        "mime_type": "image/png", "data_base64": base64.b64encode(b"offline-image").decode("ascii"),
        "audit": {"evidence_id": "ev_page", "page_number": 20, "block_id": None, "source_type": "page", "sha256": "x"},
    }
    rows = [
        {**numeric_row("ev_page", "COLLEGE GRADUATE 50%", "50%", entity="College graduate", metric="Education", page=20), "platform": "LinkedIn"},
        {**numeric_row("ev_page", "HIGH SCHOOL OR LESS 12%", "12%", entity="High school or less", metric="Education", page=20), "platform": "LinkedIn"},
        {**numeric_row("ev_page", "HIGH SCHOOL OR LESS 12%", "99%", entity="Other", metric="Education", page=20), "platform": "LinkedIn"},
    ]
    calls = []

    def transport(payload):
        calls.append(payload)
        assert any(block.get("type") == "image_url" for block in payload["messages"][1]["content"])
        return {
            "choices": [{"message": {"content": json.dumps({
                "schema_version": EVIDENCE_SYNTHESIS_SCHEMA, "rows": rows,
            })}, "finish_reason": "stop"}], "usage": {"total_tokens": 300},
        }

    client = OpenAICompatibleChatClient(
        base_url="http://offline.invalid", model="fake", require_api_key=False, transport=transport,
    )
    prompt, trace = run_visual_evidence_synthesis(
        question=question, evidence_view=evidence_view, intent=intent,
        scope={"platforms": ["LinkedIn"], "sections": [], "resolution_evidence": []},
        images=[image], client=client, budget=ModelCallBudget(),
    )
    assert trace["status"] == "applied" and len(calls) == 1
    assert prompt["calculation_results"][0]["value"] == "62"
    assert any(item["reason"] == "visual_value_not_present_in_quote" for item in trace["rejected_rows"])
    assert trace["calculation"]["input_platforms"] == ["linkedin"]
    assert prompt["source_mode"] == "verified_page_images"
    assert prompt["records"][0]["quote_source"] == "page_image"

    # 未经允许的证据 ID 在进入模型前就被拒绝。
    bad_image = {**image, "audit": {**image["audit"], "evidence_id": "ev_other"}}
    _, bad_trace = run_visual_evidence_synthesis(
        question=question, evidence_view=evidence_view, intent=intent,
        scope={"platforms": ["LinkedIn"]}, images=[bad_image], client=client,
        budget=ModelCallBudget(),
    )
    assert bad_trace["status"] == "fallback" and len(calls) == 1


def test_explicit_platform_phrase_survives_empty_model_scope_and_triggers_page_selection():
    question = "What is the total percentage of income > 75k for the LinkedIn platform?"
    data = scoped_evidence(
        "ev_page", "LinkedIn Usage Among Key Demographics",
        "Twitter Content Types > LinkedIn Usage Among Key Demographics", 20,
    )
    evidence_view = {"evidence": [data, scoped_evidence("ev_other", "Twitter tools", "Twitter users", 15)]}
    scope = {"platforms": [], "sections": [], "resolution_evidence": []}

    def transport(_payload):
        return {
            "choices": [{"message": {"content": json.dumps({
                "schema_version": EVIDENCE_SYNTHESIS_SCHEMA, "scope": scope, "rows": [],
            })}, "finish_reason": "stop"}], "usage": {"total_tokens": 100},
        }

    client = OpenAICompatibleChatClient(
        base_url="http://offline.invalid", model="fake", require_api_key=False, transport=transport,
    )
    prompt, trace = run_evidence_synthesis(
        question=question, evidence_view=evidence_view,
        intent=evidence_synthesis_intent(question, evidence_view),
        client=client, budget=ModelCallBudget(),
    )
    assert prompt is None and trace["status"] == "fallback"
    assert trace["scope"]["platforms"] == ["LinkedIn"]
    assert trace["visual_check_request"]["needed"] is True
    assert trace["visual_check_request"]["evidence_ids"] == ["ev_page"]
