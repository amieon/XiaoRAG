"""v6.4 修复测试：partial 上浮门控不抹答案、full_scan 全量清单保护、handoff 分流与页码口径（0 API）。"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "eval"))

import online.answering as answering_module
from online.answering import (
    ANSWER_SYSTEM_PROMPT, EVAL_ANSWER_CONTRACT_V2_EXTRA, EVAL_ANSWER_CONTRACT_V3_EXTRA,
    EvidenceAnswerer,
)
from online.chat import AdaptiveChatEngine
from online.context_views import (
    build_reviewer_answer_view, evidence_prompt_view, is_full_scan_inventory_row,
)
from online import build_query_plan
from online.planner import PlanGuardrails, REVIEWER_REFILL_QUERY_V2_EXTRA
from evaluation.runner import run_from_chat_result
import run_holdout100 as hrun
import run_v6fix_exp116 as v6s


def _inv_row(eid: str, page: int, rank: int, tp: str = "image") -> dict:
    return {
        "evidence_id": eid,
        "unit_id": f"u_{eid}",
        "document_id": "doc1",
        "record_type": "asset",
        "evidence_origin": "derived_asset_inventory_text",
        "body_text": f"asset inventory: page {page}; type {tp}; caption: none",
        "context_prefix": "asset inventory",
        "page_numbers": [page],
        # 模拟长 title_path 膨胀导致 JSON 行远超 80 字
        "title_path": ["SOME QUITE LONG SECTION HEADING ABOUT DOCUMENT OVERVIEW " * 2],
        "source_refs": [{"block_id": f"b_{eid}", "page_number": page}],
        "retrieval": {"mode": "full_scan", "full_scan_kind": "asset_inventory", "full_scan_rank": rank},
    }


def _text_row(eid: str, page: int = 1) -> dict:
    return {
        "evidence_id": eid,
        "unit_id": f"u_{eid}",
        "document_id": "doc1",
        "record_type": "text",
        "evidence_origin": "original_document_text",
        "body_text": "original text body " + "x" * 120,
        "context_prefix": "ctx",
        "page_numbers": [page],
        "title_path": ["Sec"],
        "source_refs": [{"block_id": f"b_{eid}", "page_number": page}],
        "retrieval": {"mode": "hybrid_rrf"},
    }


def _context(evidence: list[dict]) -> dict:
    return {
        "status": "sufficient",
        "evidence_source": "knowledge_units",
        "evidence": evidence,
        "evidence_groups": [{"group_id": "g1", "required": True, "answer_evidence_ids": [], "search_attempts": []}],
        "gaps": [],
        "conflicts": [],
    }


# ---------------------------------------------------------------------------
# 1. full_scan 全量资产清单保护
# ---------------------------------------------------------------------------

def test_full_scan_inventory_protection_ignores_card_cap_and_keeps_page_order():
    # 故意倒序放入 contexts，验证内部按页序/full_scan_rank 装填
    inv_rows = [_inv_row(f"ev_inv{p:02d}", p, p) for p in range(35, 0, -1)]
    rows = [_text_row("ev_txt0")] + inv_rows
    ctx = _context(rows)

    off_view = evidence_prompt_view(
        [ctx], max_chars=20000, pool_mode="content_first",
        asset_card_max_items=5, asset_card_char_ratio=0.1,
    )
    off_inv_pages = [r["page_numbers"][0] for r in off_view["evidence"] if is_full_scan_inventory_row(r)]
    assert len(off_inv_pages) <= 5  # 旧逻辑被卡片上限卡死

    on_view = evidence_prompt_view(
        [ctx], max_chars=20000, pool_mode="content_first",
        asset_card_max_items=5, asset_card_char_ratio=0.1,
        protect_full_scan_inventory=True,
    )
    on_inv_pages = [r["page_numbers"][0] for r in on_view["evidence"] if is_full_scan_inventory_row(r)]
    # 不受 5 条卡片上限限制、严格按连续页序装填至清单预算耗尽，且覆盖到第 20 页之后
    assert on_inv_pages == list(range(1, len(on_inv_pages) + 1))
    assert len(on_inv_pages) > len(off_inv_pages) and max(on_inv_pages) > 20
    assert on_view["used_chars"] <= on_view["limit_chars"]
    # 非卡片正文仍在视图中
    assert any(r["evidence_id"] == "ev_txt0" for r in on_view["evidence"])


def test_full_scan_inventory_protection_respects_only_ids_and_budget_and_validation():
    inv_rows = [_inv_row(f"ev_inv{p:02d}", p, p) for p in range(1, 31)]
    txt = [_text_row(f"ev_txt{i}", i) for i in range(5)]
    ctx = _context(inv_rows + txt)

    wanted_inv = {f"ev_inv{p:02d}" for p in range(1, 10)}
    only_ids = list(wanted_inv | {"ev_txt0"})
    v = evidence_prompt_view(
        [ctx], max_chars=20000, only_ids=only_ids, pool_mode="content_first",
        protect_full_scan_inventory=True,
    )
    got_ids = {r["evidence_id"] for r in v["evidence"]}
    assert got_ids <= set(only_ids)
    assert {eid for eid in got_ids if eid.startswith("ev_inv")} == wanted_inv

    # 小预算下清单预算不突破比例，同时总字符不超 max_chars
    tiny = evidence_prompt_view(
        [ctx], max_chars=4000, pool_mode="content_first",
        asset_card_char_ratio=0.01, protect_full_scan_inventory=True,
    )
    assert tiny["used_chars"] <= 4000

    # 关闭开关时与默认行为完全一致
    default_v = evidence_prompt_view([ctx], max_chars=4000, pool_mode="content_first", asset_card_char_ratio=0.01)
    assert tiny["used_chars"] != 0 and default_v["evidence"] != tiny["evidence"]

    with pytest.raises(ValueError, match="protect_full_scan_inventory_must_be_bool"):
        evidence_prompt_view([ctx], max_chars=20000, protect_full_scan_inventory="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="protect_full_scan_inventory_must_be_bool"):
        build_reviewer_answer_view(
            [ctx], view_chars=20000, latest_review=None, has_vision_assets=False,
            protect_full_scan_inventory=1,  # type: ignore[arg-type]
        )


# ---------------------------------------------------------------------------
# 2. partial 门控拦截上浮时不再抹答案或记 run_error
# ---------------------------------------------------------------------------

class _StubPlanner:
    def plan(self, question, history, *, budget):
        return build_query_plan(
            question, task_type="semantic", document_ids=["doc1"],
            limits={"top_k": 5, "candidate_k": 10, "context_budget_chars": 12000},
        )


class _StubReviewer:
    def __init__(self, item):
        self.item = item

    def review(self, question, contexts, evidence_view, previous_reviews, *, budget):
        return deepcopy(self.item)


class _StubService:
    index_id = "sha256:stub"

    def __init__(self, evidence):
        self._evidence = evidence

    def build_task_context(self, plan, principals, open_evidence=()):
        return _context(self._evidence)


class _StubAnswerer:
    max_tokens = 1000

    def __init__(self, result):
        self.result = result
        self.last_raw_candidate = None

    def answer(self, question, evidence_view, *, answer_mode, gaps, budget, images=(), **kw):
        return deepcopy(self.result)


def _review(status: str, reason: str = "r") -> dict:
    return {
        "schema_version": "evidence-review.v1", "status": status, "reason": reason,
        "clarification": "", "query": "", "task_type": "generic",
        "document_ids": [], "new_evidence_groups": [], "limits": {},
        "answer_evidence_ids": [], "open_evidence_ids": [],
    }


@pytest.mark.parametrize("promotion_mode", ["strict_image_citation", "baseline"])
def test_partial_gate_block_preserves_prediction_and_avoids_run_error(promotion_mode):
    evidence = [_text_row("ev_t", page=3)]
    ans = {"schema_version": "chat-answer.v1", "status": "answered", "answer": "4 [ev_t]", "evidence_ids": ["ev_t"]}
    engine = AdaptiveChatEngine(
        service=_StubService(evidence), principals={"group:dev"},
        planner=_StubPlanner(), reviewer=_StubReviewer(_review("need_more")),
        answerer=_StubAnswerer(ans), guardrails=PlanGuardrails(),
        max_replan_rounds=0, promotion_gate=promotion_mode,
        review_handoff="on",
    )
    res = engine.run_turn("How many cars appear on page three?", {})
    assert res["status"] == "partial"
    assert res.get("error") is None
    assert res["answer"] == "4 [ev_t]"
    assert res["rejected_promotion_candidate"] == ans

    run = run_from_chat_result(
        {"task_id": "mmlongbench-doc:000482", "documents": [{"document_id": "doc1"}]},
        res, [],
    )
    assert run["status"] != "error"
    assert run["error"] is None
    assert run["prediction"] == "4"


def test_engine_and_runner_wire_protect_full_scan_inventory():
    from types import SimpleNamespace
    from evaluation.runner import _engine_for_task

    for flag, expected in [(False, False), (True, True)]:
        cfg = {
            "guardrails": {"max_groups": 4, "max_top_k": 10, "max_candidate_k": 20,
                           "max_context_budget_chars": 12000, "max_refill_rounds": 1},
            "response_format": True, "principals": ["group:dev"],
            "planner_max_tokens": 100, "reviewer_max_tokens": 100, "answer_max_tokens": 100,
            "chat": {"max_replan_rounds": 0, "max_search_calls": 5, "evidence_view_chars": 1000,
                     "max_model_calls": 10, "max_model_tokens": 10000},
            "evidence_pool_mode": "content_first",
            "protect_full_scan_inventory": flag,
        }
        service = SimpleNamespace(session=SimpleNamespace(index_dir="idx"))
        eng = _engine_for_task(
            service=service, client=object(), task={"documents": [{"document_id": "doc1"}]}, config=cfg,
        )
        assert eng.protect_full_scan_inventory is expected
        assert eng._pool_kwargs()["protect_full_scan_inventory"] is expected


# ---------------------------------------------------------------------------
# 3. handoff_prompt 按审稿状态分流，不碰 ANSWER_SYSTEM_PROMPT / V2 常量
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("status,expect_in,expect_not_in", [
    (
        "ready",
        ["若备注明确指出缺少题目要求的特定年份", "句中不要夹带替代数值"],
        ["need_more 只代表", "备注状态为 impossible"],
    ),
    (
        "need_more",
        ["need_more 只代表审稿人希望继续补全或核对", "只有当你自己确认所问特定对象"],
        ["句中不要夹带替代数值", "status 必须保持 partial", "备注状态为 impossible"],
    ),
    (
        "impossible",
        ["备注状态为 impossible", "把缺失信息当作计数 0"],
        ["句中不要夹带替代数值", "status 必须保持 partial", "need_more 只代表"],
    ),
])
def test_handoff_prompt_branches(monkeypatch, status, expect_in, expect_not_in):
    captured = {}

    def fake_complete_json(
        client, *, system_prompt, payload, validator, budget, max_tokens,
        response_format=True, images=(), use_reserved=False, disable_thinking=None,
    ):
        captured["system"] = system_prompt
        return {
            "schema_version": "chat-answer.v1", "status": "partial",
            "answer": "4 [ev_a]", "evidence_ids": ["ev_a"],
        }

    monkeypatch.setattr(answering_module, "complete_json", fake_complete_json)
    answerer = EvidenceAnswerer(object(), max_tokens=512)
    view = {
        "evidence": [{"evidence_id": "ev_a", "text": "x", "record_type": "fact"}],
        "review_handoff": {"review_status": status, "note": "审稿备注内容"},
    }
    answerer.answer("q", view, answer_mode="partial", gaps=[], budget=object())
    for s in expect_in:
        assert s in captured["system"]
    for s in expect_not_in:
        assert s not in captured["system"]


def test_red_line_prompts_and_no_gold_literals():
    # 红线常量保持原样，未加入任何目标题答案字面
    assert "你是基于文档证据的回答器" in ANSWER_SYSTEM_PROMPT
    assert "A）纯数字输出" in EVAL_ANSWER_CONTRACT_V2_EXTRA
    assert "F）答案本体开头、禁止否定头" in EVAL_ANSWER_CONTRACT_V3_EXTRA
    for bad in ("Start new search", "155.98", "4087", "1251"):
        assert bad not in REVIEWER_REFILL_QUERY_V2_EXTRA
        assert bad not in EVAL_ANSWER_CONTRACT_V3_EXTRA


def test_reviewer_extra_and_scripts_wiring():
    assert "5）全量资产清单与页码口径" in REVIEWER_REFILL_QUERY_V2_EXTRA
    assert "物理页码" in REVIEWER_REFILL_QUERY_V2_EXTRA and "印刷页码" in REVIEWER_REFILL_QUERY_V2_EXTRA

    assert v6s.NEW_FROZEN_DEFAULTS["protect_full_scan_inventory"] is False
    args_on = v6s.build_v6fix_run_args(
        [], evidence_pool_mode="content_first", citation_repair="id_sync",
        promotion_gate="strict_image_citation", asset_card_max_items=20,
        asset_card_char_ratio=0.25, protect_full_scan_inventory="on",
    )
    assert args_on[args_on.index("--protect-full-scan-inventory") + 1] == "on"

    import run_xiaorag as rx
    ap = rx.build_parser()
    ns = ap.parse_args(["--tasks", "t.jsonl", "--task-manifest", "m.json",
                        "--index", "idx", "--output-dir", "out",
                        "--principal", "group:dev", "--protect-full-scan-inventory", "on"])
    assert rx._config(ns)["protect_full_scan_inventory"] is True
