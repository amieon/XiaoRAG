from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import re
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "eval"))

from online import build_query_plan
from online.answering import ANSWER_SYSTEM_PROMPT, EvidenceAnswerer
from online.answer_context_delivery import plan_candidate_delivery_pages
from online.chat import AdaptiveChatEngine
from online.context_views import evidence_prompt_view
from online.model_client import ModelCallBudget
from online.planner import PlanGuardrails, REVIEWER_REFILL_QUERY_V2_EXTRA
from evaluation.runner import _engine_for_task


def _row(eid: str, text: str, page: int, *, record_type="text", asset=False) -> dict:
    return {
        "evidence_id": eid,
        "unit_id": f"u_{eid}",
        "document_id": "doc1",
        "record_type": record_type,
        "evidence_origin": "derived_asset_inventory_text" if asset else "original_document_text",
        "body_text": text,
        "search_text": text if asset else "",
        "context_prefix": "",
        "page_numbers": [page],
        "title_path": ["Sec"],
        "source_refs": [{"block_id": f"b_{eid}", "page_number": page, "page_image_ref": f"pages/{page:04d}.png"}],
        "retrieval": {"mode": "full_scan" if asset else "hybrid"},
    }


def _card(eid: str, page: int) -> dict:
    return _row(eid, f"asset inventory: page {page}; type image; caption: none", page, record_type="asset", asset=True)


def _ctx(rows: list[dict]) -> dict:
    return {
        "status": "sufficient", "evidence_source": "knowledge_units",
        "evidence": rows,
        "evidence_groups": [{"group_id": "g1", "required": True, "evidence_ids": [r["evidence_id"] for r in rows], "search_attempts": []}],
        "gaps": [], "conflicts": [],
    }


# ---------------------------------------------------------------------------
# 1. review_handoff：answering 层与 engine 层双向验证，默认 off 不变
# ---------------------------------------------------------------------------

def test_answerer_receives_review_handoff_only_when_present(monkeypatch):
    captured = []

    def fake_complete_json(client, *, system_prompt, payload, validator, **kw):
        captured.append({"system_prompt": system_prompt, "payload": payload})
        return {"schema_version": "chat-answer.v1", "status": "partial", "answer": "缺少对应年份数据 [ev_1]", "evidence_ids": ["ev_1"]}

    monkeypatch.setattr("online.answering.complete_json", fake_complete_json)
    rows = [_row("ev_1", "some text body", 3)]
    view_rows = [{**r, "text": r["body_text"]} for r in rows]
    ans = EvidenceAnswerer(client=object(), max_tokens=512)
    budget = ModelCallBudget(max_calls=5, max_tokens=20000)

    ans.answer(
        "Question?", {"evidence": view_rows, "review_handoff": {"review_status": "need_more", "note": "只有2013年数据，没有2022年目标口径"}},
        answer_mode="partial", gaps=[], budget=budget, images=(),
    )
    assert "review_handoff" in captured[0]["payload"]
    assert captured[0]["payload"]["review_handoff"]["note"] == "只有2013年数据，没有2022年目标口径"
    assert "review_handoff" in captured[0]["system_prompt"]

    # 未传 review_handoff 时完全不出现该字段（旧行为不变）
    ans.answer("Question?", {"evidence": view_rows}, answer_mode="partial", gaps=[], budget=budget, images=())
    assert "review_handoff" not in captured[1]["payload"]
    assert "review_handoff" not in captured[1]["system_prompt"]
    assert "review_handoff" not in ANSWER_SYSTEM_PROMPT


# ---------------------------------------------------------------------------
# 2. 显式页码优先选页：多页范围不塞无关页，单页含偏移页，序数页识别
# ---------------------------------------------------------------------------

def test_plan_explicit_page_ranges_and_offsets():
    # Pages 25-28：即使页 5 有大量含关键词的正文，也优先且只给 25/26/27/28
    rows = [_row(f"ev_p{p}", f"paragraph on page {p} about pictures", p) for p in (25, 26, 27, 28)]
    rows += [_row(f"ev_noise{i}", "pictures photos count pictures gallery", 5 + i) for i in range(3)]
    plan = plan_candidate_delivery_pages(
        [_ctx(rows)], {"evidence": []}, [{"status": "need_more", "open_evidence_ids": []}],
        "How many pictures are shown in Pages 25-28?", [],
    )
    assert [it["key"][1] for it in plan] == [25, 26, 27, 28]
    assert all(it["direct"] for it in plan)

    # Pages 18-19：只给 [18, 19]，不再硬塞第 8、9 页凑满 4 页
    rows2 = [_row(f"ev_a{p}", f"figure text {p}", p) for p in (18, 19)]
    rows2 += [_row("ev_p8", "figure people figure people", 8), _row("ev_p9", "figure people figure people", 9)]
    plan2 = plan_candidate_delivery_pages(
        [_ctx(rows2)], {"evidence": []}, [],
        "How many people can be found in the figures in Pages 18-19?", [],
    )
    assert [it["key"][1] for it in plan2] == [18, 19]

    # 单页 Page 3 + 页码偏移 -8：前两位为物理页 3 与偏移物理页 11，并允许后续实体页补位
    rows3 = [_row("ev_3", "map description", 3), _row("ev_11", "largest font city map", 11), _row("ev_17", "1890 census Aurora 1,862", 17)]
    plan3 = plan_candidate_delivery_pages(
        [_ctx(rows3)], {"evidence": []}, [],
        "What was the population of the city with the largest font on the map on Page 3 in 1890?",
        [], page_offsets={"doc1": -8},
    )
    assert [it["key"][1] for it in plan3[:2]] == [3, 11]
    assert 17 in [it["key"][1] for it in plan3]  # 含 1890 年份加权的人口表行页也排进计划

    # 序数 second page：直接优先页 2（即使页 2 在上下文中 0 行也能用同文档锚点直取原图）
    plan4 = plan_candidate_delivery_pages(
        [_ctx([_row("ev_5", "some text", 5)])], {"evidence": [_row("ev_5", "some text", 5)]}, [],
        "What date is mentioned on the second page?", [],
    )
    assert plan4[0]["key"][1] == 2 and plan4[0]["direct"] is True


def test_hint_asset_cards_become_visible_in_reviewer_view():
    cards = [_card(f"ev_c{p}_{i}", p) for p in (25, 26, 27, 28) for i in range(3)]
    texts = [_row(f"ev_t{i}", f"general document paragraph number {i} " * 10, (i % 10) + 1) for i in range(40)]

    engine = _make_engine([], delivery_page_mode="candidate_pages")
    prio_ids = engine._hint_asset_priority_ids([_ctx(texts + cards)], "How many pictures are shown in Pages 25-28?")
    assert prio_ids and set(prio_ids) <= {c["evidence_id"] for c in cards}

    view = evidence_prompt_view(
        [_ctx(texts + cards)], max_chars=12000,
        priority_ids=prio_ids, pool_mode="content_first", asset_card_max_items=3, asset_card_char_ratio=0.1,
    )
    view_ids = {r["evidence_id"] for r in view["evidence"]}
    assert set(prio_ids) <= view_ids  # 全部目标页卡片进入审稿可见视图（不受普通卡片配额去重裁掉）

    engine_legacy = _make_engine([], delivery_page_mode="legacy")
    assert engine_legacy._hint_asset_priority_ids([_ctx(cards)], "Pages 25-28") is None


# ---------------------------------------------------------------------------
# 3. review_handoff 在 chat.py 的挂载与默认关闭
# ---------------------------------------------------------------------------

class _SP:
    def __init__(self, task_type="semantic"):
        self.task_type = task_type

    def plan(self, question, history, *, budget):
        return build_query_plan(
            question, task_type=self.task_type, document_ids=["doc1"],
            limits={"top_k": 5, "candidate_k": 10, "context_budget_chars": 12000, "max_refill_rounds": 0},
        )


class _SR:
    def __init__(self, review):
        self.item = review

    def review(self, question, contexts, evidence_view, previous_reviews, *, budget):
        return deepcopy(self.item)


class _SS:
    index_id = "sha256:v61"

    def __init__(self, rows):
        self.rows = rows

    def build_task_context(self, plan, principals, open_evidence=()):
        return _ctx(self.rows)


class _Ans:
    max_tokens = 1000
    response_format = True

    def __init__(self, result, client=None):
        self.result = result
        self.last_raw_candidate = None
        self.client = client
        self.views = []

    def answer(self, question, evidence_view, *, answer_mode, gaps, budget, images=(), **kw):
        self.views.append(deepcopy(evidence_view))
        return deepcopy(self.result)


def _review(status="need_more", reason="missing 2022 value; only 2013 value 37% exists", open_ids=None):
    return {
        "schema_version": "evidence-review.v1", "status": status, "reason": reason,
        "clarification": "", "query": "", "task_type": "semantic", "document_ids": [],
        "new_evidence_groups": [], "limits": {},
        "answer_evidence_ids": [], "open_evidence_ids": list(open_ids or []),
    }


def _make_engine(rows, **overrides):
    kwargs = dict(
        service=_SS(rows), principals={"group:engineering"},
        planner=_SP(), reviewer=_SR(_review()),
        answerer=_Ans({"schema_version": "chat-answer.v1", "status": "partial", "answer": "缺数据 [ev_1]", "evidence_ids": ["ev_1"]}),
        guardrails=PlanGuardrails(max_groups=4), max_replan_rounds=0,
    )
    kwargs.update(overrides)
    return AdaptiveChatEngine(**kwargs)


def test_chat_review_handoff_injection_default_off_and_on():
    rows = [_row("ev_1", "body content on page 3", 3)]
    ans_off = _Ans({"schema_version": "chat-answer.v1", "status": "partial", "answer": "缺数据 [ev_1]", "evidence_ids": ["ev_1"]})
    eng_off = _make_engine(rows, answerer=ans_off)
    eng_off.run_turn("问题", {})
    assert "review_handoff" not in ans_off.views[-1]

    ans_on = _Ans({"schema_version": "chat-answer.v1", "status": "partial", "answer": "缺数据 [ev_1]", "evidence_ids": ["ev_1"]})
    eng_on = _make_engine(rows, answerer=ans_on, review_handoff="on")
    eng_on.run_turn("问题", {})
    hv = ans_on.views[-1].get("review_handoff")
    assert hv and hv["review_status"] == "need_more"
    assert "2022" in hv["note"]


# ---------------------------------------------------------------------------
# 4. promotion_verify：开启后只在准备上浮时调用 1 次，拦截走无数字 partial 非 error 路径
# ---------------------------------------------------------------------------

def _setup_promotion_engine(monkeypatch, verify_return=None, verify_exc=None, promotion_verify="on"):
    fake_img = {
        "mime_type": "image/png", "data_base64": "AAAA",
        "audit": {
            "evidence_id": "ev_img_anchor", "document_id": "doc1",
            "page_number": 7, "source_type": "page", "sha256": "ab" * 32,
        },
    }

    def fake_delivery(**kw):
        return [fake_img], {
            "status": "applied", "schema_version": "answer-context-page-delivery.v1",
            "attached_delivery_evidence_ids": ["ev_img_anchor"], "attached_delivery_pages": [7],
        }, {"attached_delivery_evidence_ids": ["ev_img_anchor"]}

    monkeypatch.setattr("online.answer_context_delivery.apply_answer_context_delivery", fake_delivery)

    verify_calls = []

    def fake_verify_complete(client, **kw):
        verify_calls.append(kw)
        if verify_exc is not None:
            raise verify_exc
        return verify_return

    if promotion_verify == "on":
        monkeypatch.setattr("online.chat.complete_json", fake_verify_complete)

    cand = {
        "schema_version": "chat-answer.v1", "status": "answered",
        "answer": "23 [ev_img_anchor]", "evidence_ids": ["ev_img_anchor"],
    }
    rows = [_row("ev_img_anchor", "37 percent in 2013 text", 7)]
    engine = AdaptiveChatEngine(
        service=_SS(rows), principals={"group:engineering"},
        planner=_SP(), reviewer=_SR(_review(status="need_more", reason="没有任何 2022 年份数据，37% 是 2013 年值")),
        answerer=_Ans(cand, client=object()), guardrails=PlanGuardrails(max_groups=4),
        max_replan_rounds=0, vision_asset_root="unused_assets",
        answer_context_page_delivery="conservative_append",
        promotion_gate="strict_image_citation", promotion_verify=promotion_verify,
    )
    return engine, verify_calls, cand


def test_promotion_verify_off_by_default_allows_gate_promotion(monkeypatch):
    eng, calls, cand = _setup_promotion_engine(monkeypatch, promotion_verify="off")
    res = eng.run_turn("What is the gap for 2022?", {})
    assert res["status"] == "answered" and res["answer"] == cand["answer"]
    assert "promotion_verify_trace" not in res
    assert len(calls) == 0


def test_promotion_verify_reject_produces_scorable_partial_without_error(monkeypatch):
    eng, calls, cand = _setup_promotion_engine(
        monkeypatch, verify_return={"supported": False, "reason": "图里只有2013数据"}, promotion_verify="on",
    )
    res = eng.run_turn("What is the gap for 2022?", {})
    assert len(calls) == 1  # 恰好 1 次复核调用，不做纠错循环重试
    assert calls[0]["max_corrections"] == 0
    assert calls[0].get("images")  # 带了已发送的原图给核验器

    assert res["status"] == "partial"
    assert not res.get("error")  # 关键：不带 error，评测层不会标成 run_error
    assert not re.search(r"\d", res["answer"])  # 不含任何数字，避免抽取器误抓替代数值
    assert res["promotion_verify_trace"]["supported"] is False
    assert res["promotion_gate_trace"]["promoted_by_vision"] is False
    assert res["promotion_gate_trace"]["reason"] == "promotion_verify_rejected"
    assert res["rejected_promotion_candidate"] == cand

    # 模拟 runner.py 映射规则：status=partial 且无 error -> 不会 mapped='error'
    from evaluation.runner import run_from_chat_result
    # run_from_chat_result 需要 task_id 等字段，这里直接验证其判断条件对应的输入属性
    assert res["status"] in {"answered", "partial"} and not res.get("error")


def test_promotion_verify_support_keeps_promotion_and_error_fails_open(monkeypatch):
    eng_ok, _, cand = _setup_promotion_engine(
        monkeypatch, verify_return={"supported": True, "reason": "附图中明确印有该值"}, promotion_verify="on",
    )
    res_ok = eng_ok.run_turn("What is the value?", {})
    assert res_ok["status"] == "answered" and res_ok["answer"] == cand["answer"]
    assert res_ok["promotion_verify_trace"]["supported"] is True

    eng_err, _, cand2 = _setup_promotion_engine(
        monkeypatch, verify_exc=RuntimeError("upstream timeout"), promotion_verify="on",
    )
    res_err = eng_err.run_turn("What is the value?", {})
    assert res_err["status"] == "answered" and res_err["answer"] == cand2["answer"]
    assert res_err["promotion_verify_trace"]["status"] == "verify_error"


# ---------------------------------------------------------------------------
# 5. CLI / runner / 契约文案断言与冻结默认值
# ---------------------------------------------------------------------------

def test_v61_cli_and_runner_plumbing(tmp_path):
    import run_xiaorag as rx

    argv = [
        "--tasks", str(tmp_path / "t.jsonl"), "--task-manifest", str(tmp_path / "m.json"),
        "--index", str(tmp_path / "idx"), "--output-dir", str(tmp_path / "out"),
        "--principal", "group:engineering", "--review-handoff", "on", "--promotion-verify", "on",
    ]
    parser = rx.build_parser() if hasattr(rx, "build_parser") else None
    if parser is None:
        for fname in ("_build_parser", "make_parser", "create_parser"):
            if hasattr(rx, fname):
                parser = getattr(rx, fname)()
                break
    cfg_on = rx._config(parser.parse_args(argv))
    assert cfg_on["review_handoff"] == "on" and cfg_on["promotion_verify"] == "on"
    cfg_def = rx._config(parser.parse_args(argv[:10]))
    assert cfg_def["review_handoff"] == "off" and cfg_def["promotion_verify"] == "off"

    service = type("S", (), {"session": type("Se", (), {"index_dir": tmp_path})()})()
    eng = _engine_for_task(service=service, client=object(), task={"documents": [{"document_id": "doc1"}]}, config=cfg_on)
    assert eng.review_handoff == "on" and eng.promotion_verify == "on"

    # 契约 v2 与审稿补丁关键文案检查
    from online.answering import EVAL_ANSWER_CONTRACT_V2_EXTRA
    assert "括号年份注释" in EVAL_ANSWER_CONTRACT_V2_EXTRA
    assert "Apple Inc." in REVIEWER_REFILL_QUERY_V2_EXTRA
    assert "缺失不等于零" in REVIEWER_REFILL_QUERY_V2_EXTRA

    from run_v6fix_exp116 import NEW_FROZEN_DEFAULTS
    assert NEW_FROZEN_DEFAULTS["review_handoff"] == "off"
    assert NEW_FROZEN_DEFAULTS["promotion_verify"] == "off"
