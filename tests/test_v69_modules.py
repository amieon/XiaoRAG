"""页码严格解析与范围守卫内建单测（无开关参数；回答视图统一走完整 title_path 的 model_evidence_row；纯本地 0 API）。"""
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
    model_evidence_row, model_evidence_view,
)
from online.page_labels import (
    apply_footer_page_labels_to_view, build_footer_page_label_index, explicit_page_scope,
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
    # 完整消费的 or 表达式合法（10, 11 or 12 对应候选页全集 [10,11,12]，不丢页）；
    # 不安全/不完整表达式一律拒绝锁定（None），绝不返回半截子集
    assert explicit_page_scope("Models on pages 10, 11 or 12?") == [10, 11, 12]
    assert explicit_page_scope("Models on pages 10, 12.5?") is None
    assert explicit_page_scope("Models on page 0?") is None
    assert explicit_page_scope("Summarize pages 1-200") is None
    assert explicit_page_scope("How many pages does the document have?") is None
    assert explicit_page_scope("Starting from page 62, how many pages have figures?") is None
    assert explicit_page_scope("According to pages 10 and 11, ...") == [10, 11]
    # 英文数词前缀重叠回归守卫（fourteen 不能被截成 four）
    assert explicit_page_scope("What is INF SERCRL LLP FAX No on page fourteen?") == [14]
    assert explicit_page_scope("Models on page nineteen?") == [19]
    assert explicit_page_scope("Models on page eighteen?") == [18]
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
    assert ctx_or["expansion"]["enum_page_boost"]["scope_locked_pages"] == [10, 11, 12]
    ctx_decimal = svc.build_task_context(_plan(), principals={"group:dev"}, question="What models on pages 10, 11, 12.5?")
    assert "scope_locked_pages" not in ctx_decimal["expansion"]["enum_page_boost"]


# ---------------------------------------------------------------------------
# 2. 页脚真实标签回填：无页脚标签时一律清除线性估算（不把估算页码喂给模型），不做页眉猜测补齐
# ---------------------------------------------------------------------------

def test_footer_clears_all_unverified_estimates_and_writes_real_labels():
    view = {"evidence": [
        {"evidence_id": "a", "document_id": "d", "page_numbers": [5], "printed_page_numbers": [4]},
        {"evidence_id": "b", "document_id": "d", "page_numbers": [2], "printed_page_numbers": [-6]},
        {"evidence_id": "c", "document_id": "d", "page_numbers": [1], "printed_page_numbers": [0]},
        {"evidence_id": "e", "document_id": "d2", "page_numbers": [4], "printed_page_numbers": [3]},
    ]}
    labels = {"d2": {4: "iii"}}
    out, st = apply_footer_page_labels_to_view(view, labels)
    by_id = {r["evidence_id"]: r for r in out["evidence"]}
    assert "printed_page_numbers" not in by_id["a"]
    assert "printed_page_numbers" not in by_id["b"]
    assert "printed_page_numbers" not in by_id["c"]
    assert by_id["e"]["printed_page_numbers"] == ["iii"]
    assert st == {"updated_rows": 1, "cleared_estimated_rows": 3}


def test_footer_label_index_does_not_guess_from_page_headers(tmp_path: Path):
    # 页眉区有纯数字但页脚无页码：不得用页眉数字猜标签
    pages = [
        {
            "page_no": pn, "width": 800, "height": 1000,
            "blocks": [{"block_type": "number", "bbox": [10, 10, 40, 28], "text": str(pn - 1)}],
        }
        for pn in range(1, 11)
    ]
    sub = tmp_path / "parsed"
    doc_dir = sub / "docA"
    (doc_dir / "results").mkdir(parents=True)
    (doc_dir / "manifest.json").write_text(json.dumps({"document_id": "docA"}), encoding="utf-8")
    (doc_dir / "results" / "document.json").write_text(
        json.dumps({"document_id": "docA", "pages": pages}), encoding="utf-8",
    )
    assert build_footer_page_label_index(sub, ["docA"]) == {}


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
# 4. 回答器视图统一走 model_evidence_row（保留完整 title_path）+ 计费发送同源 + 提示词不变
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


def test_model_evidence_row_keeps_full_title_path_and_billing_matches():
    ctx = _rich_ctx()
    cand = _candidate_row(ctx[0]["evidence"][0], page_offset=-1)
    m = model_evidence_row(cand)
    assert m["evidence_id"] == "ev_0" and m["text"] == "item 0 value"
    assert m["page_numbers"] == [10] and m["printed_page_numbers"] == [9]
    assert m["title_path"] == ["Chapter Four: Experimental Evaluation of Methods", "1 Subsection Detailed Analysis of Results"]
    assert "title" not in m

    tr_m = model_evidence_row(_candidate_row(ctx[0]["evidence"][-1], page_offset=None))
    assert tr_m["text"] == "Model：GPT" and tr_m["row_index"] == 2 and tr_m["table_row_count"] == 9

    many_rows = []
    for i in range(40):
        r = dict(ctx[0]["evidence"][0])
        r["evidence_id"] = f"ev_bulk_{i}"
        r["body_text"] = f"row {i} content text. " * 8
        many_rows.append(r)
    bulk_ctx = [{"evidence_source": "knowledge_units", "evidence": many_rows}]
    view = evidence_prompt_view(bulk_ctx, max_chars=10000, pool_mode="content_first")
    expected_used = sum(
        len(json.dumps(model_evidence_row(r), ensure_ascii=False)) + 2
        for r in view["evidence"]
    )
    assert view["used_chars"] == expected_used
    view_payload = model_evidence_view(view)
    assert all("title_path" in r for r in view_payload["evidence"])


def test_build_reviewer_answer_view_uses_same_billing_and_no_fill_trace():
    ctx = _rich_ctx()
    kw = dict(
        view_chars=20000, latest_review={"status": "ready", "answer_evidence_ids": ["ev_0", "ev_1"]},
        has_vision_assets=False, filter_mode="conservative_append", max_extra_items=2,
        pool_mode="content_first",
    )
    ev, *_rest, ft = build_reviewer_answer_view(ctx, **kw)
    expected_used = sum(
        len(json.dumps(model_evidence_row(r), ensure_ascii=False)) + 2
        for r in ev["evidence"]
    )
    assert ev["used_chars"] == expected_used
    assert "ready_page_fill" not in ft


def test_evidence_answerer_sends_full_title_path_with_prompt_unchanged(monkeypatch):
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
    assert row0["title_path"] == [
        "Chapter Four: Experimental Evaluation of Methods",
        "1 Subsection Detailed Analysis of Results",
    ]
    assert "title" not in row0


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
