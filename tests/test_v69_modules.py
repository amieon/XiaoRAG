"""v6.9 内建修复与精简序列化单测（全部内建于默认代码路径，无 v6.9 开关参数；纯本地 0 API）。"""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "eval"))

from online import EvidenceTaskService, build_query_plan
from online.answering import ANSWER_SYSTEM_PROMPT, EvidenceAnswerer
from online.context_views import (
    _candidate_row, build_reviewer_answer_view, evidence_prompt_view,
    filter_evidence_ids_by_locked_pages, filter_view_rows_to_locked_pages,
    model_answer_evidence_row, model_answer_evidence_view, model_evidence_view,
)
from online.page_labels import (
    apply_footer_page_labels_to_view, build_footer_page_label_index,
    build_header_fallback_labels, explicit_page_scope,
)
import run_v69_eval as v69_script  # noqa: E402


def _unit(uid: str, text: str, *, page: int, security=None) -> dict:
    return {
        "schema_version": "retrieval-unit.v1", "unit_id": uid, "document_id": "doc1",
        "unit_type": "paragraph", "record_type": "text", "parent_id": f"{uid}_parent",
        "embedding_text": text, "body_text": text, "context_prefix": "Chapter A",
        "title_path": ["Chapter A"], "clause_path": [],
        "source_refs": [{"block_id": f"b_{uid}", "page_number": page, "bbox": [0, 0, 10, 10]}],
        "page_numbers": [page], "security": deepcopy(security or {"classification": "public", "allowed_principals": ["group:dev"]}),
        "quality_status": "unknown", "asset_refs": [], "kind": "section", "content_hash": f"h_{uid}",
    }


class _FakeSession:
    def __init__(self, units, *, ordered_ids=None):
        self.units_by_id = {u["unit_id"]: u for u in units}
        self.parents_by_id = {}
        self.local_manifest = {"page_number_offsets": {}}
        self._ordered_ids = ordered_ids

    def search(self, query, **options):
        allowed = set(options["allowed_unit_ids"])
        pool = self._ordered_ids if self._ordered_ids is not None else sorted(self.units_by_id)
        out = [u for u in pool if u in allowed][:options["top_k"]]
        return [{"unit_id": uid, "mode": "hybrid_rrf", "rank": r, "score": 1.0 / r} for r, uid in enumerate(out, 1)]


def _plan() -> dict:
    return build_query_plan(
        "items", task_type="semantic", document_ids=["doc1"],
        limits={"top_k": 10, "candidate_k": 50, "context_budget_chars": 20000},
    )


# ---------------------------------------------------------------------------
# 1. 内建：显式页码完整解析（无 strict 参数）+ 服务层页码锁定
# ---------------------------------------------------------------------------

def test_explicit_page_scope_is_full_clause_without_switch():
    assert explicit_page_scope("Models on pages 10 and 11?") == [10, 11]
    assert explicit_page_scope("Models on pages 10, 11, and 12?") == [10, 11, 12]
    assert explicit_page_scope("Models on pages 10 & 11?") == [10, 11]
    assert explicit_page_scope("Models on pages 10 to 12?") == [10, 11, 12]
    assert explicit_page_scope("Models on page 10 and page 11?") == [10, 11]
    assert explicit_page_scope("Models on pages 10–12 and page 14?") == [10, 11, 12, 14]
    assert explicit_page_scope("Models on pages 10, 11 and 12?") == [10, 11, 12]
    assert explicit_page_scope("Which items appear on pages 5, 7 and 9?") == [5, 7, 9]
    # 不安全/不完整表达式一律拒绝锁定（None），绝不返回半截子集
    assert explicit_page_scope("Models on pages 10, 11 or 12?") is None
    assert explicit_page_scope("Models on pages 10, 12.5?") is None
    assert explicit_page_scope("Models on page 0?") is None
    assert explicit_page_scope("Summarize pages 1-200") is None
    assert explicit_page_scope("How many pages does the document have?") is None
    assert explicit_page_scope("According to pages 10 and 11, ...") is None
    assert explicit_page_scope(None) is None
    with pytest.raises(TypeError):
        explicit_page_scope("Models on pages 10 and 11?", strict=True)


def test_service_scope_lock_default_full_clause():
    units = [
        _unit("u1", "p10 body", page=10), _unit("u2", "p11 body", page=11),
        _unit("u3", "p12 body", page=12), _unit("u4", "p13 body", page=13),
    ]
    svc = EvidenceTaskService(
        _FakeSession(units, ordered_ids=["u1", "u2", "u3", "u4"]), index_id="idx",
        accepted_quality_statuses=("unknown",),
        routing={"enum_page_boost": True, "v68_scope_page_lock": True, "parent_expansion": "off"},
    )
    # 所有 v69 开关属性都不存在
    for attr in ("v69_footer_header_fallback", "v69_answer_slim_json", "v69_ready_page_fill"):
        assert not hasattr(svc, attr)
    ctx = svc.build_task_context(_plan(), principals={"group:dev"}, question="What models on pages 10, 11, and 12?")
    assert ctx["expansion"]["enum_page_boost"]["scope_locked_pages"] == [10, 11, 12]
    ctx_or = svc.build_task_context(_plan(), principals={"group:dev"}, question="What models on pages 10, 11 or 12?")
    assert "scope_locked_pages" not in ctx_or["expansion"]["enum_page_boost"]


# ---------------------------------------------------------------------------
# 2. 内建：页脚只清非正估算 + 页眉一致性回退直接并入 build_footer_page_label_index
# ---------------------------------------------------------------------------

def test_footer_default_keeps_positive_clears_nonpositive():
    view = {"evidence": [
        {"evidence_id": "a", "document_id": "d", "page_numbers": [5], "printed_page_numbers": [4]},
        {"evidence_id": "b", "document_id": "d", "page_numbers": [2], "printed_page_numbers": [-6]},
        {"evidence_id": "c", "document_id": "d", "page_numbers": [1], "printed_page_numbers": [0]},
        {"evidence_id": "e", "document_id": "d2", "page_numbers": [4], "printed_page_numbers": [3]},
    ]}
    labels = {"d2": {4: "iii"}}
    out, st = apply_footer_page_labels_to_view(view, labels)
    by_id = {r["evidence_id"]: r for r in out["evidence"]}
    assert by_id["a"]["printed_page_numbers"] == [4]
    assert "printed_page_numbers" not in by_id["b"]
    assert "printed_page_numbers" not in by_id["c"]
    assert by_id["e"]["printed_page_numbers"] == ["iii"]
    assert st == {"updated_rows": 1, "cleared_estimated_rows": 2}


def _header_page(pn: int, header_text: str | None) -> dict:
    blocks = []
    if header_text is not None:
        blocks.append({"block_type": "number", "bbox": [10, 10, 40, 28], "text": header_text})
    blocks.append({"block_type": "footer", "bbox": [10, 950, 100, 965], "text": "www.example.org"})
    return {"page_no": pn, "width": 800, "height": 1000, "blocks": blocks}


def test_header_fallback_builtin_in_label_index(tmp_path: Path):
    pages = [_header_page(pn, str(pn - 1)) for pn in range(1, 11)]
    out = build_header_fallback_labels(pages, {})
    assert len(out) == 9 and 1 not in out and out[2] == "1" and out[10] == "9"
    assert 3 not in build_header_fallback_labels(pages, {3: "custom"})
    assert build_header_fallback_labels(pages[:4], {}) == {}
    bad_pages = [_header_page(pn, txt) for pn, txt in zip(range(1, 11), ["5", "99", "3", "88", "2", "77", "9", "66", "1", "55"])]
    assert build_header_fallback_labels(bad_pages, {}) == {}
    assert build_header_fallback_labels(pages, {2: "50", 3: "60", 4: "70"}) == {}

    sub = tmp_path / "parsed"
    doc_dir = sub / "docA"
    (doc_dir / "results").mkdir(parents=True)
    (doc_dir / "manifest.json").write_text(json.dumps({"document_id": "docA"}), encoding="utf-8")
    (doc_dir / "results" / "document.json").write_text(
        json.dumps({"document_id": "docA", "pages": pages}), encoding="utf-8",
    )
    # 无参数默认即包含页眉一致性回退
    idx_default = build_footer_page_label_index(sub, ["docA"])
    assert idx_default["docA"][2] == "1" and idx_default["docA"][10] == "9"


# ---------------------------------------------------------------------------
# 3. 内建：范围守卫过滤纯函数
# ---------------------------------------------------------------------------

def test_scope_filter_helpers():
    contexts = [{"evidence": [
        {"evidence_id": "e10", "page_numbers": [10]},
        {"evidence_id": "e1314", "page_numbers": [13, 14]},
        {"evidence_id": "e_multi", "page_numbers": [11, 13]},
    ]}]
    assert filter_evidence_ids_by_locked_pages(["e10", "e1314", "e_multi", "e10", "missing"], contexts, [10, 11]) == ["e10", "e_multi"]
    assert filter_evidence_ids_by_locked_pages(["e1314", "e10"], contexts, None) == ["e1314", "e10"]

    vrows = [
        {"evidence_id": "pack12", "derivation": "enum_page_pack", "page_numbers": [12]},
        {"evidence_id": "keep_p10", "derivation": None, "page_numbers": [10]},
        {"evidence_id": "out_p13", "derivation": None, "page_numbers": [13]},
        {"evidence_id": "fo_img", "derivation": None, "page_numbers": [20]},
    ]
    kept, dropped = filter_view_rows_to_locked_pages(vrows, [10, 11], keep_ids=["fo_img"])
    assert [r["evidence_id"] for r in kept] == ["pack12", "keep_p10", "fo_img"]
    assert dropped == ["out_p13"]
    kept_all, dropped_none = filter_view_rows_to_locked_pages(vrows, [])
    assert len(kept_all) == 4 and dropped_none == []


# ---------------------------------------------------------------------------
# 4. 内建：回答器精简 JSON 固定序列化 + 装填计费同源 + 审稿器格式不变
# ---------------------------------------------------------------------------

def _rich_ctx() -> list[dict]:
    rows = []
    for i in range(12):
        rows.append({
            "evidence_id": f"ev_{i}", "document_id": "doc1", "unit_id": f"u{i}",
            "record_type": "text", "evidence_origin": "original_document_text",
            "body_text": f"item {i} value", "context_prefix": "Sec",
            "title_path": ["Chapter Four: Experimental Evaluation of Methods", f"{i+1} Subsection Detailed Analysis of Results"],
            "page_numbers": [10], "retrieval": {"mode": "full_scan", "full_scan_kind": "section_unit"},
            "source_refs": [],
        })
    rows.append({
        "evidence_id": "ev_tr", "document_id": "doc1", "unit_id": "utr",
        "record_type": "table_row", "body_text": "", "context_prefix": "Tab",
        "title_path": ["Results"], "page_numbers": [10],
        "table_row": {
            "headers": [{"col_index": 0, "text": "Model"}], "row_index": 2, "table_row_count": 9,
            "cells": [{"col_index": 0, "text": "GPT"}],
        },
        "source_refs": [],
    })
    return [{"evidence_source": "knowledge_units", "evidence": rows}]


def test_model_answer_evidence_row_fields_and_billing_match():
    ctx = _rich_ctx()
    cand = _candidate_row(ctx[0]["evidence"][0], page_offset=-1)
    m = model_answer_evidence_row(cand)
    assert m["evidence_id"] == "ev_0" and m["text"] == "item 0 value"
    assert m["page_numbers"] == [10] and m["printed_page_numbers"] == [9]
    assert m["title"] == "1 Subsection Detailed Analysis of Results"[:60]
    for banned in ("title_path", "retrieval_mode", "full_scan_kind"):
        assert banned not in m

    tr_m = model_answer_evidence_row(_candidate_row(ctx[0]["evidence"][-1], page_offset=None))
    assert tr_m["text"] == "Model：GPT" and tr_m["row_index"] == 2 and tr_m["table_row_count"] == 9

    many_rows = []
    for i in range(40):
        r = dict(ctx[0]["evidence"][0])
        r["evidence_id"] = f"ev_bulk_{i}"
        r["body_text"] = f"row {i} content text. " * 8
        many_rows.append(r)
    bulk_ctx = [{"evidence_source": "knowledge_units", "evidence": many_rows}]
    std_view = evidence_prompt_view(bulk_ctx, max_chars=10000, pool_mode="content_first")
    ans_view = evidence_prompt_view(bulk_ctx, max_chars=10000, pool_mode="content_first", for_answer=True)
    expected_used = sum(
        len(json.dumps(model_answer_evidence_row(r), ensure_ascii=False)) + 2
        for r in ans_view["evidence"]
    )
    assert ans_view["used_chars"] == expected_used
    assert len(ans_view["evidence"]) > len(std_view["evidence"])
    view_payload = model_answer_evidence_view(ans_view)
    assert all("title_path" not in r for r in view_payload["evidence"])
    # 审稿器序列化保持原格式（仍保留 title_path）
    reviewer_payload = model_evidence_view(ans_view)
    assert "title_path" in reviewer_payload["evidence"][0]


def test_build_reviewer_answer_view_uses_answer_billing_and_no_fill_trace():
    ctx = _rich_ctx()
    kw = dict(
        view_chars=20000, latest_review={"status": "ready", "answer_evidence_ids": ["ev_0", "ev_1"]},
        has_vision_assets=False, filter_mode="conservative_append", max_extra_items=2,
        pool_mode="content_first",
    )
    ev, *_rest, ft = build_reviewer_answer_view(ctx, **kw)
    expected_used = sum(
        len(json.dumps(model_answer_evidence_row(r), ensure_ascii=False)) + 2
        for r in ev["evidence"]
    )
    assert ev["used_chars"] == expected_used
    assert "ready_page_fill" not in ft


def test_evidence_answerer_always_sends_compact_json_with_prompt_unchanged(monkeypatch):
    captured = []

    def fake_complete_json(client, *, system_prompt, payload, validator, **kwargs):
        captured.append((system_prompt, payload))
        return validator({
            "schema_version": "chat-answer.v1", "status": "answered",
            "answer": "item 0 [ev_0]", "evidence_ids": ["ev_0"],
        })

    monkeypatch.setattr("online.answering.complete_json", fake_complete_json)
    from online.model_client import ModelCallBudget
    ans = EvidenceAnswerer(client=object(), max_tokens=100)
    ev_view = evidence_prompt_view(_rich_ctx(), max_chars=20000)
    b1 = ModelCallBudget(max_calls=5, max_tokens=10000)
    ans.answer("q?", ev_view, answer_mode="answered", gaps=[], budget=b1)
    (sys_p, pay) = captured[0]
    assert sys_p == ANSWER_SYSTEM_PROMPT
    row0 = pay["evidence"]["evidence"][0]
    assert "title" in row0 and "title_path" not in row0
    assert "retrieval_mode" not in row0 and "full_scan_kind" not in row0


# ---------------------------------------------------------------------------
# 5. 评测脚本：无 --v69-* 参数，v6.8 底座全开，dry-run 0 API
# ---------------------------------------------------------------------------

def test_run_v69_eval_args_builder_has_no_v69_flags():
    from pathlib import Path as P
    args = v69_script.build_v69_run_args(
        tasks=P("t.jsonl"), task_manifest=P("m.json"), run_dir=P("out"), resume=False,
    )
    assert not any(str(a).startswith("--v69-") for a in args)
    for flag in v69_script.V68_BASE_FLAGS:
        assert v69_script._flag_value(args, flag) == "on"
    assert v69_script._flag_value(args, "--enum-page-boost") == "on"
    assert v69_script._flag_value(args, "--candidate-ledger") == "on"


@pytest.mark.skipif(not v69_script.INDEX_DIR.is_dir(), reason="本地 holdout 索引不存在时跳过 dry-run 集成预检")
def test_run_v69_eval_dry_run_zero_api():
    assert v69_script.main(["--dry-run"]) == 0
