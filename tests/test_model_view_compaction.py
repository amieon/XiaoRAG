from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from online.answering import EvidenceAnswerer
from online.context_views import (
    build_reviewer_answer_view, evidence_prompt_view,
    model_evidence_row, model_evidence_view,
)
from online.model_client import ModelCallBudget

from test_online_chat import QueueTransport, model_response


def _rich_contexts() -> list[dict]:
    rows = [
        {
            "evidence_id": "ev_t1", "document_id": "doc1", "unit_id": "chapter_tree:doc1:table:b1:row0",
            "source_unit_id": "chapter_tree:doc1:c1", "parent_id": "chapter_tree:doc1",
            "record_type": "table_row", "evidence_origin": "derived_table_row_text",
            "body_text": "", "search_text": None, "context_prefix": "Chapter > Methods",
            "title_path": ["Chapter", "Methods"], "page_numbers": [5],
            "source_refs": [{"block_id": "b1", "page_number": 5, "polygon": [[1.0, 2.0]] * 40}],
            "table_row": {
                "row_index": 0, "table_row_count": 2, "header_row_count": 1,
                "headers": [{"col_index": 0, "text": "Platform"}, {"col_index": 1, "text": "Users"}],
                "cells": [
                    {"col_index": 0, "col_span": 1, "text": "LinkedIn"},
                    {"col_index": 1, "col_span": 1, "text": "44.0%"},
                ],
            },
        },
        {
            "evidence_id": "ev_x1", "document_id": "doc1", "unit_id": "u2",
            "record_type": "text", "body_text": "正常正文", "page_numbers": [6],
            "title_path": ["Chapter"], "source_refs": [{"block_id": "b2", "page_number": 6}],
            "retrieval": {"mode": "full_scan", "full_scan_kind": "visual_unit"},
        },
    ]
    return [{"evidence_source": "knowledge_units", "evidence": rows}]


def test_table_row_compact_text_is_readable_and_rich_view_keeps_internal_fields():
    contexts = _rich_contexts()
    view = evidence_prompt_view(contexts, max_chars=5000)
    rich_tr = next(r for r in view["evidence"] if r["evidence_id"] == "ev_t1")
    # 富视图保留内部字段，级联/交付等模块不受影响；原始 contexts 不被修改。
    assert "table_row" in rich_tr and "unit_id" in rich_tr
    assert contexts[0]["evidence"][0]["body_text"] == ""

    compact_tr = model_evidence_row(rich_tr)
    assert "LinkedIn" in compact_tr["text"] and "44.0%" in compact_tr["text"]
    assert "Platform" in compact_tr["text"]
    assert compact_tr["row_index"] == 0 and compact_tr["table_row_count"] == 2
    for forbidden in ("source_refs", "unit_id", "table_row", "context_prefix", "parent_id", "document_id"):
        assert forbidden not in compact_tr

    compact_text = model_evidence_row(view["evidence"][1])
    assert compact_text["retrieval_mode"] == "full_scan"
    assert compact_text["full_scan_kind"] == "visual_unit"


def test_parent_table_otsl_text_is_cleaned_for_model_and_budget_stays_exact():
    clean_ot = (
        "Month\n\n<fcel>Month<fcel>High<fcel>Low<nl>"
        "<fcel>April<fcel>390.00<fcel>340.00<nl>"
    )
    messy_ot = "<fcel>A<fcel>B<nl><fcel>1<fcel>2<fcel>3<nl>"
    rows = [
        {"evidence_id": "ev_tparent", "record_type": "text", "body_text": clean_ot,
         "page_numbers": [3], "title_path": ["Sec"]},
        {"evidence_id": "ev_tbad", "record_type": "text", "body_text": messy_ot,
         "page_numbers": [4]},
    ]
    contexts = [{"evidence_source": "knowledge_units", "evidence": rows}]
    view = evidence_prompt_view(contexts, max_chars=5000)
    compact = model_evidence_view(view)
    assert "<fcel>" not in json.dumps(compact["evidence"], ensure_ascii=False)
    r0 = compact["evidence"][0]["text"]
    assert "Month | High | Low" in r0 and "April | 390.00 | 340.00" in r0
    # 内部富视图与原始输入原文保持不动
    assert view["evidence"][0]["text"] == clean_ot
    assert contexts[0]["evidence"][0]["body_text"] == clean_ot
    # 紧凑化投影（含清洗后 text）必须满足真实序列化预算
    view_small = evidence_prompt_view(contexts, max_chars=150)
    assert view_small["used_chars"] <= 150


def test_budget_matches_real_serialized_model_payload():
    rows = []
    for i in range(40):
        if i % 2 == 0:
            rows.append({
                "evidence_id": f"ev_r{i}", "record_type": "table_row", "body_text": "",
                "page_numbers": [i + 1], "title_path": ["Sec"],
                "table_row": {
                    "row_index": i, "table_row_count": 40,
                    "headers": [{"col_index": 0, "text": "Name"}],
                    "cells": [{"col_index": 0, "text": f"Item {i} with some text"}],
                },
            })
        else:
            rows.append({
                "evidence_id": f"ev_r{i}", "record_type": "text",
                "body_text": f"Evidence text number {i} " + "x" * 150,
                "page_numbers": [i + 1], "title_path": ["Sec"],
            })
    contexts = [{"evidence_source": "knowledge_units", "evidence": rows}]
    view = evidence_prompt_view(contexts, max_chars=3000)
    compact = model_evidence_view(view)
    actual = len(json.dumps(compact["evidence"], ensure_ascii=False))
    assert view["used_chars"] <= 3000
    assert actual <= 3000
    assert "omitted_evidence_ids" not in compact

    # 经过 reviewer 过滤与图片紧凑视图两种分支后，同样满足真实预算约束。
    # 回答器视图装填计费与发送统一走 model_evidence_row / model_evidence_view（保留完整 title_path）。
    review = {"status": "ready", "answer_evidence_ids": ["ev_r2", "ev_r4"]}
    fview, _only, _vc, _vt, _tr = build_reviewer_answer_view(
        contexts, view_chars=3000, latest_review=review,
        final_open_ids=["ev_r2"], has_vision_assets=True,
        filter_mode="conservative_append", max_extra_items=8,
    )
    ans_sent = model_evidence_view(fview)["evidence"]
    assert len(json.dumps(ans_sent, ensure_ascii=False)) <= fview["limit_chars"]
    assert all("title_path" in row for row in ans_sent)


def test_answerer_sends_compact_rows_and_keeps_evidence_id_citation_contract():
    transport = QueueTransport(model_response({
        "schema_version": "chat-answer.v1", "status": "answered",
        "answer": "44.0% [ev_t1]", "evidence_ids": ["ev_t1"],
    }))
    from test_online_chat import fake_client
    answerer = EvidenceAnswerer(fake_client(transport))
    rich_view = evidence_prompt_view(_rich_contexts(), max_chars=5000)
    result = answerer.answer(
        "LinkedIn 占比多少？", rich_view, answer_mode="answered", gaps=[],
        budget=ModelCallBudget(),
    )
    assert result["status"] == "answered"
    user_payload = json.loads(transport.payloads[0]["messages"][1]["content"])
    sent_rows = user_payload["evidence"]["evidence"]
    assert all("source_refs" not in row and "unit_id" not in row for row in sent_rows)
    assert any("Platform：LinkedIn" in row["text"] and "Users：44.0%" in row["text"] for row in sent_rows)
    # 回答器与审稿器共用完整 title_path（章节树定位路径完整保留）
    assert any(row.get("title_path") == ["Chapter", "Methods"] for row in sent_rows)
    assert any(row.get("title_path") == ["Chapter"] for row in sent_rows)
