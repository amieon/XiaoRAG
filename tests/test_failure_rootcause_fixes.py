from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from online.answering import (
    EvidenceAnswerer,
    normalize_chat_answer_citations,
    validate_chat_answer,
)
from online.chat import AdaptiveChatEngine, _evaluate_vision_promotion
from online.context_views import (
    build_reviewer_answer_view,
    evidence_prompt_view,
    model_evidence_view,
)
from online.model_client import ModelCallBudget, OpenAICompatibleChatClient, complete_json
from online import build_query_plan
from online.planner import PlanGuardrails
from online.service import EvidenceTaskService


# ---------------------------------------------------------------------------
# 通用测试夹具（全部本地构造，0 网络 / 0 API）
# ---------------------------------------------------------------------------

def _row(eid: str, text: str, *, record_type="text", page=1, kind="text", origin="original_document_text"):
    return {
        "evidence_id": eid,
        "unit_id": f"u_{eid}",
        "document_id": "doc1",
        "record_type": record_type,
        "evidence_origin": origin,
        "body_text": text,
        "context_prefix": "ctx",
        "page_numbers": [page],
        "title_path": ["Sec"],
        "source_refs": [{"block_id": f"b_{eid}", "page_number": page}],
        "retrieval": {"mode": "full_scan" if kind == "asset" else "hybrid", "full_scan_kind": "asset_inventory" if kind == "asset" else None},
    }


def _card(eid: str, page: int, caption: str = "none") -> dict:
    return _row(
        eid, f"asset inventory: page {page}; type image; caption: {caption}",
        record_type="asset", page=page, kind="asset", origin="derived_asset_inventory_text",
    )


def _context(evidence: list[dict], status: str = "sufficient") -> dict:
    return {
        "status": status,
        "evidence_source": "knowledge_units",
        "evidence": evidence,
        "evidence_groups": [{
            "group_id": "g1", "required": True,
            "answer_evidence_ids": [], "search_attempts": [],
        }],
        "gaps": [],
        "conflicts": [],
    }


def _text_unit(uid: str, text: str, page: int = 1) -> dict:
    return {
        "schema_version": "retrieval-unit.v1",
        "unit_id": uid,
        "document_id": "doc1",
        "parent_id": f"p:{uid}",
        "kind": "section",
        "embedding_text": text,
        "body_text": text,
        "context_prefix": "",
        "title_path": ["Chapter"],
        "clause_path": [],
        "content_kinds": ["text"],
        "source_refs": [{"block_id": f"blk_{uid}", "page_number": page}],
        "page_numbers": [page],
        "security": {"classification": "internal", "allowed_principals": ["group:dev"]},
        "quality_status": "pass",
        "content_hash": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "asset_refs": [],
    }


def _asset_unit(uid: str, page: int) -> dict:
    text = f"asset inventory: page {page}; type image; caption: none"
    return {
        "schema_version": "retrieval-asset-search.v1",
        "unit_id": uid,
        "document_id": "doc1",
        "parent_id": f"pa:{uid}",
        "embedding_text": text,
        "body_text": "",
        "search_text": text,
        "search_text_origin": "asset_inventory",
        "context_prefix": "",
        "title_path": ["Chapter"],
        "clause_path": [],
        "content_kinds": ["image"],
        "inventory_asset_kind": "image",
        "inventory_page_number": page,
        "source_refs": [{"block_id": f"ablk_{uid}", "page_number": page}],
        "page_numbers": [page],
        "security": {"classification": "internal", "allowed_principals": ["group:dev"]},
        "quality_status": "pass",
        "content_hash": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "asset_refs": [{
            "block_id": f"ablk_{uid}", "kind": "image", "path": f"assets/{uid}.png",
            "file": {
                "schema_version": "asset-file.v1", "path": f"assets/{uid}.png",
                "sha256": "ab" * 32, "bytes": 128,
            },
        }],
    }


# ---------------------------------------------------------------------------
# 1. evidence_prompt_view 分池
# ---------------------------------------------------------------------------

def test_baseline_pool_keeps_asset_first_for_backward_compat():
    rows = [_card(f"c{i}", 4) for i in range(10)] + [
        _row(f"t{i}", f"real content sentence {i} " * 20, page=i + 2) for i in range(5)
    ]
    view = evidence_prompt_view([_context(rows)], max_chars=20000)
    assert view["evidence"][0]["record_type"] == "asset"
    # baseline 非点名卡片不去重：10 张完全相同的卡片全部保留
    texts = [r["text"] for r in view["evidence"] if r["record_type"] == "asset"]
    assert texts.count("asset inventory: page 4; type image; caption: none") == 10


def test_content_first_prioritizes_text_and_dedupes_and_caps_cards():
    # 复刻 000312：40 条卡片（其中大量同文本重复）在前，正文在下标 40 以后
    cards = [_card(f"c{i}", 4) for i in range(11)] + [_card(f"p{i}", 1) for i in range(11)]
    texts = [_row(f"t{i}", f"Table {i} appendix column value {i} " * 12, page=31, record_type="table_row" if i % 2 else "text") for i in range(10)]
    view = evidence_prompt_view(
        [_context(cards + texts)], max_chars=20000,
        pool_mode="content_first", asset_card_max_items=6, asset_card_char_ratio=0.25,
    )
    ev = view["evidence"]
    # 全部 10 条正文都保住，且排在非点名清单卡片前面
    text_ids = [r["evidence_id"] for r in ev if r["record_type"] != "asset"]
    assert len(text_ids) == 10
    first_card_pos = next((i for i, r in enumerate(ev) if r["record_type"] == "asset"), len(ev))
    last_text_pos = max(i for i, r in enumerate(ev) if r["record_type"] != "asset")
    assert last_text_pos < first_card_pos
    # 非点名卡片文本去重后每种文本最多 1 条，且总数不超过上限
    card_texts = [r["text"] for r in ev if r["record_type"] == "asset"]
    assert len(card_texts) == len(set(card_texts))
    assert len(card_texts) <= 6
    assert view["used_chars"] <= 20000


def test_content_first_preserves_priority_cards_and_only_ids():
    cards = [_card("card_a", 12), _card("card_b", 13)]
    texts = [_row(f"t{i}", "正文内容 " * 80, page=20 + i) for i in range(8)]
    rows = cards + texts
    # priority_ids 显式点名的卡片即使是非代表文本，也必须保留其 evidence_id（防止附图被裁掉）
    view = evidence_prompt_view(
        [_context(rows)], max_chars=20000, priority_ids=["card_a"],
        pool_mode="content_first", asset_card_max_items=1,
    )
    ids = [r["evidence_id"] for r in view["evidence"]]
    assert "card_a" in ids

    # only_ids 白名单绝不能被 priority_ids 或分池逻辑绕过
    only = ["t0", "t1", "card_b"]
    view2 = evidence_prompt_view(
        [_context(rows)], max_chars=20000, only_ids=only, priority_ids=["card_a", "t0"],
        pool_mode="content_first",
    )
    assert {r["evidence_id"] for r in view2["evidence"]} <= set(only)


def test_content_first_reviewer_view_keeps_full_budget_and_image_ids():
    cards = [_card("card_p12", 12), _card("card_p13", 13)] + [_card(f"c{i}", 4) for i in range(30)]
    texts = [_row(f"t{i}", f"正文段落 {i} " * 30, page=31) for i in range(10)]
    contexts = [_context(cards + texts)]
    ev, only_ids, view_chars, vtrace, ftrace = build_reviewer_answer_view(
        contexts, view_chars=20000, latest_review={"status": "need_more"},
        final_open_ids=["card_p12"], has_vision_assets=True, filter_mode="conservative_append",
        pool_mode="content_first",
    )
    # 不再砍半到 10000
    assert view_chars == 20000
    assert vtrace["limit_chars"] == 20000
    ids = [r["evidence_id"] for r in ev["evidence"]]
    # 图片 evidence_id 保留在视图内，且正文不被卡片挤没
    assert "card_p12" in ids
    assert any(r["record_type"] != "asset" for r in ev["evidence"])


def test_build_reviewer_answer_view_conservative_append_extras_prefer_content():
    cards = [_card(f"c{i}", 4) for i in range(30)]
    texts = [_row(f"t{i}", f"第 {i} 段正文内容", page=i + 5) for i in range(15)]
    contexts = [_context(cards + texts)]
    ev, _, _, _, ftrace = build_reviewer_answer_view(
        contexts, view_chars=20000, latest_review={"status": "ready", "answer_evidence_ids": ["t0"]},
        final_open_ids=[], has_vision_assets=False, filter_mode="conservative_append",
        max_extra_items=5, pool_mode="content_first",
    )
    assert ftrace["applied"] is True
    extra = ftrace["extra_included_ids"]
    assert len(extra) == 5
    ev_by_id = {r["evidence_id"]: r for r in ev["evidence"]}
    assert all(ev_by_id[eid]["record_type"] != "asset" for eid in extra)


def test_pool_options_validation():
    with pytest.raises(ValueError, match="evidence_pool_mode_invalid"):
        evidence_prompt_view([_context([])], max_chars=1000, pool_mode="weird")
    with pytest.raises(ValueError, match="asset_card_max_items_invalid"):
        evidence_prompt_view([_context([])], max_chars=1000, pool_mode="content_first", asset_card_max_items=-1)


# ---------------------------------------------------------------------------
# 2. service.py 截留层 content_first（真实 EvidenceTaskService，0 API）
# ---------------------------------------------------------------------------

class _FakeSession:
    def __init__(self, units):
        self.units_by_id = {u["unit_id"]: u for u in units}
        self.local_manifest = None

    def search(self, query, *, top_k=10, candidate_k=50, allowed_unit_ids=None, **kw):
        allowed = set(allowed_unit_ids or self.units_by_id)
        # 故意让资产卡片排在搜索命中前面（模拟模型对 "chart/how many" 的高分匹配）
        ordered = [uid for uid in self.units_by_id if uid in allowed and uid.startswith("a_")] + [
            uid for uid in self.units_by_id if uid in allowed and not uid.startswith("a_")
        ]
        return [
            {"unit_id": uid, "rank": rank, "score": 1.0 / rank}
            for rank, uid in enumerate(ordered[:candidate_k], 1)
        ]


def _build_service_with_cards(context_pool_mode: str) -> EvidenceTaskService:
    units = [_asset_unit(f"a_{i}", page=i + 1) for i in range(12)]
    units += [
        _text_unit(f"u_{i}", f"Chart {i} shows partisan difference values for groups " * 3, page=i + 20)
        for i in range(6)
    ]
    return EvidenceTaskService(
        _FakeSession(units), index_id="sha256:pool-test",
        accepted_quality_statuses=("pass",),
        routing={"context_pool_mode": context_pool_mode},
    )


def test_service_retention_content_first_keeps_text_before_cards():
    plan = build_query_plan(
        "How many charts are in the report?",
        task_type="semantic", document_ids=["doc1"],
        limits={"top_k": 18, "candidate_k": 18, "context_budget_chars": 1100, "max_refill_rounds": 0},
    )
    # 小预算下 baseline 被排在最前的 12 张卡片吃满字符；content_first 应先保留正文单元
    svc_old = _build_service_with_cards("baseline")
    ctx_old = svc_old.build_task_context(plan, principals={"group:dev"}, question="How many charts are in the report?")
    svc_new = _build_service_with_cards("content_first")
    ctx_new = svc_new.build_task_context(plan, principals={"group:dev"}, question="How many charts are in the report?")

    old_text_n = sum(1 for r in ctx_old["evidence"] if r["record_type"] != "asset")
    new_text_n = sum(1 for r in ctx_new["evidence"] if r["record_type"] != "asset")
    assert new_text_n > old_text_n
    assert new_text_n == 6  # 6 条真实正文全部截留成功

    with pytest.raises(ValueError, match="routing_context_pool_mode_invalid"):
        EvidenceTaskService(
            _FakeSession([_text_unit("u0", "hello")]), index_id="sha256:x",
            routing={"context_pool_mode": "invalid"},
        )


# ---------------------------------------------------------------------------
# 3. 引用 ID 自动对齐（normalize_chat_answer_citations + EvidenceAnswerer）
# ---------------------------------------------------------------------------

def test_normalize_citations_fixes_missing_extra_and_fake_ids():
    raw = {
        "schema_version": "chat-answer.v1", "status": "answered",
        "answer": "UK [ev_a] 和 France [ev_b]，另有假引用 [ev_fake]。",
        "evidence_ids": ["ev_a"],  # 漏了 ev_b
    }
    out = normalize_chat_answer_citations(raw, allowed_evidence_ids={"ev_a", "ev_b"})
    checked = validate_chat_answer(out, allowed_evidence_ids={"ev_a", "ev_b"})
    assert set(checked["evidence_ids"]) == {"ev_a", "ev_b"}
    assert "UK" in checked["answer"] and "France" in checked["answer"]
    assert "ev_fake" not in checked["answer"]
    assert raw["evidence_ids"] == ["ev_a"]  # 不修改调用方原字典


def test_normalize_citations_appends_brackets_when_body_lacks_them():
    raw = {
        "schema_version": "chat-answer.v1", "status": "partial",
        "answer": "答案是甲和乙", "evidence_ids": ["ev_a", "ev_b", "ev_outside"],
    }
    out = normalize_chat_answer_citations(raw, allowed_evidence_ids={"ev_a", "ev_b"})
    checked = validate_chat_answer(out, allowed_evidence_ids={"ev_a", "ev_b"})
    assert checked["evidence_ids"] == ["ev_a", "ev_b"]
    assert "[ev_a]" in checked["answer"] and "[ev_b]" in checked["answer"]


def test_normalize_citations_never_fabricates_or_overrides_status_errors():
    bad = {
        "schema_version": "chat-answer.v1", "status": "answered",
        "answer": "猜的 [ev_unknown]", "evidence_ids": ["ev_unknown"],
    }
    out = normalize_chat_answer_citations(bad, allowed_evidence_ids={"ev_real"})
    with pytest.raises(ValueError):
        validate_chat_answer(out, allowed_evidence_ids={"ev_real"})

    wrong_status = {
        "schema_version": "chat-answer.v1", "status": "bogus",
        "answer": "甲 [ev_a]", "evidence_ids": ["ev_a"],
    }
    with pytest.raises(ValueError):
        validate_chat_answer(
            normalize_chat_answer_citations(wrong_status, allowed_evidence_ids={"ev_a"}),
            allowed_evidence_ids={"ev_a"},
        )


class _QueueTransport:
    def __init__(self, *payloads):
        self.items = list(payloads)
        self.calls = 0

    def __call__(self, payload):
        self.calls += 1
        item = self.items.pop(0)
        content = item if isinstance(item, str) else json.dumps(item, ensure_ascii=False)
        return {
            "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
            "usage": {"total_tokens": 10},
        }


def _client(transport) -> OpenAICompatibleChatClient:
    return OpenAICompatibleChatClient(
        base_url="http://model.invalid/v1", model="fake", transport=transport,
        require_api_key=False,
    )


def test_answerer_id_sync_succeeds_in_one_call_without_losing_candidate():
    mismatched = {
        "schema_version": "chat-answer.v1", "status": "answered",
        "answer": "答案甲 [ev_a] 与乙 [ev_b]", "evidence_ids": ["ev_a"],
    }
    transport = _QueueTransport(mismatched, mismatched)
    answerer = EvidenceAnswerer(_client(transport), citation_repair="id_sync")
    evidence = {"evidence": [
        {"evidence_id": "ev_a", "text": "甲"}, {"evidence_id": "ev_b", "text": "乙"},
    ]}
    res = answerer.answer("问题", evidence, answer_mode="answered", gaps=[], budget=ModelCallBudget())
    assert set(res["evidence_ids"]) == {"ev_a", "ev_b"}
    assert transport.calls == 1  # 没有触发纠错重试，省下额外模型调用
    assert answerer.last_raw_candidate["evidence_ids"] == ["ev_a"]  # 原始未对齐版本留痕


def test_answerer_default_off_still_strict_and_records_raw_candidate():
    mismatched = {
        "schema_version": "chat-answer.v1", "status": "answered",
        "answer": "答案甲 [ev_a] 与乙 [ev_b]", "evidence_ids": ["ev_a"],
    }
    transport = _QueueTransport(mismatched, mismatched)
    answerer = EvidenceAnswerer(_client(transport))  # 默认 citation_repair="off"
    evidence = {"evidence": [
        {"evidence_id": "ev_a", "text": "甲"}, {"evidence_id": "ev_b", "text": "乙"},
    ]}
    with pytest.raises(ValueError, match="chat_answer_body_and_evidence_id_list_must_match"):
        answerer.answer("问题", evidence, answer_mode="answered", gaps=[], budget=ModelCallBudget())
    assert answerer.last_raw_candidate is not None


# ---------------------------------------------------------------------------
# 4. promotion_gate（严格上浮门控 + 候选留痕 + impossible 不附错图）
# ---------------------------------------------------------------------------

def test_evaluate_vision_promotion_modes():
    sent = [{"audit": {"evidence_id": "ev_img1"}}]
    ans_cite_img = {"status": "answered", "answer": "red [ev_img1]", "evidence_ids": ["ev_img1"]}
    ans_cite_text = {"status": "answered", "answer": "red [ev_t]", "evidence_ids": ["ev_t"]}

    # baseline：只要有图就放行
    assert _evaluate_vision_promotion(
        answer_mode="partial", answer=ans_cite_text, sent_images=sent,
        stop_reason="reviewer_impossible", latest_review={"status": "impossible"}, mode="baseline",
    )[0] is True

    # strict：引用错对象/错页文本 ID 但没用图 ID → 不放行
    ok, why = _evaluate_vision_promotion(
        answer_mode="partial", answer=ans_cite_text, sent_images=sent,
        stop_reason="replan_budget_exhausted", latest_review={"status": "need_more"}, mode="strict_image_citation",
    )
    assert ok is False and why == "answer_does_not_cite_sent_images"

    # strict：impossible 审稿即使答里带了图 ID 也不放行
    ok, why = _evaluate_vision_promotion(
        answer_mode="partial", answer=ans_cite_img, sent_images=sent,
        stop_reason="reviewer_impossible", latest_review={"status": "impossible"}, mode="strict_image_citation",
    )
    assert ok is False and why == "impossible_or_no_progress_stop"

    # strict：no_new_evidence_progress 停止也不放行
    ok, _ = _evaluate_vision_promotion(
        answer_mode="partial", answer=ans_cite_img, sent_images=sent,
        stop_reason="no_new_evidence_progress", latest_review={"status": "need_more"}, mode="strict_image_citation",
    )
    assert ok is False

    # strict：正常部分缺口下引用了本次发出的图片 ID → 合法上浮
    ok, why = _evaluate_vision_promotion(
        answer_mode="partial", answer=ans_cite_img, sent_images=sent,
        stop_reason="replan_budget_exhausted", latest_review={"status": "need_more"}, mode="strict_image_citation",
    )
    assert ok is True and why == "cited_sent_image_evidence"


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


def test_engine_rejected_promotion_keeps_candidate_audit():
    evidence = [_row("ev_t", "一些正文", page=3)]
    ans = {"schema_version": "chat-answer.v1", "status": "answered", "answer": "硬答 42 [ev_t]", "evidence_ids": ["ev_t"]}
    engine = AdaptiveChatEngine(
        service=_StubService(evidence), principals={"group:dev"},
        planner=_StubPlanner(), reviewer=_StubReviewer(_review("need_more")),
        answerer=_StubAnswerer(ans), guardrails=PlanGuardrails(),
        max_replan_rounds=0, promotion_gate="baseline",
    )
    res = engine.run_turn("问题", {})
    # 无图情况下 partial 不上浮 answered：运行状态保持 partial，但保留模型候选答案文本且不置 error
    assert res["status"] == "partial"
    assert res.get("error") is None
    assert res["answer"] == ans["answer"]
    assert res["rejected_promotion_candidate"] == ans
    assert res["promotion_gate_trace"]["promoted_by_vision"] is False


def test_engine_strict_promotion_gate_skips_delivery_on_impossible():
    evidence = [_row("ev_t", "一些正文", page=3)]
    ans = {"schema_version": "chat-answer.v1", "status": "answered", "answer": "2082 [ev_t]", "evidence_ids": ["ev_t"]}
    engine = AdaptiveChatEngine(
        service=_StubService(evidence), principals={"group:dev"},
        planner=_StubPlanner(), reviewer=_StubReviewer(_review("impossible")),
        answerer=_StubAnswerer(ans), guardrails=PlanGuardrails(),
        vision_asset_root="unused_root_for_skip_branch",
        answer_context_page_delivery="conservative_append",
        promotion_gate="strict_image_citation",
    )
    res = engine.run_turn("How many people?", {})
    assert res["stop_reason"] == "reviewer_impossible"
    assert res["answer_context_page_delivery"]["reason"] == "promotion_gate_impossible_no_delivery"
    assert res["answer_context_page_delivery"]["status"] == "no_op"
    assert res["promotion_gate_trace"]["promoted_by_vision"] is False
    assert res["rejected_promotion_candidate"] == ans


def test_content_first_full_scan_enumeration_not_capped_at_max_extra_whitelist():
    scan_rows = []
    for i in range(30):
        r = _row(f"fs_{i}", f"Chapter title number {i} about NATO security policy", page=i + 3)
        r["retrieval"] = {"mode": "full_scan", "full_scan_kind": "section_unit"}
        scan_rows.append(r)
    review = {"status": "ready", "answer_evidence_ids": ["fs_0", "fs_1"]}

    ev_old, _, _, _, _ = build_reviewer_answer_view(
        [_context(scan_rows)], view_chars=20000, latest_review=review,
        final_open_ids=[], has_vision_assets=False, filter_mode="conservative_append",
        max_extra_items=3, pool_mode="baseline",
    )
    assert len(ev_old["evidence"]) == 5  # baseline：点名 2 + 补 3 = 5 条封顶

    ev_new, _, _, _, ftrace_new = build_reviewer_answer_view(
        [_context(scan_rows)], view_chars=20000, latest_review=review,
        final_open_ids=[], has_vision_assets=False, filter_mode="conservative_append",
        max_extra_items=3, pool_mode="content_first",
    )
    new_ids = {r["evidence_id"] for r in ev_new["evidence"]}
    # content_first：白名单不再卡死在 3+3，full_scan 正文按真实字符预算充分进入视图
    assert len(new_ids) >= 25
    assert {"fs_0", "fs_1"} <= new_ids
    assert len(new_ids) > ftrace_new["reviewer_selected_count"] + 3


def test_runner_config_and_engine_plumbing(tmp_path):
    sys.path.insert(0, str(ROOT / "scripts" / "eval"))
    import importlib
    rx = importlib.import_module("run_xiaorag")
    from evaluation.runner import _engine_for_task

    argv = [
        "--tasks", str(tmp_path / "t.jsonl"), "--task-manifest", str(tmp_path / "m.json"),
        "--index", str(tmp_path / "idx"), "--output-dir", str(tmp_path / "out"),
        "--principal", "group:engineering", "--evidence-pool-mode", "content_first",
        "--asset-card-max-items", "12", "--asset-card-char-ratio", "0.2",
        "--citation-repair", "id_sync", "--promotion-gate", "strict_image_citation",
    ]
    ns = rx.build_parser().parse_args(argv) if hasattr(rx, "build_parser") else None
    if ns is None:
        # 模块函数名不是 build_parser 时走内部构建函数
        for fname in ("_build_parser", "make_parser", "create_parser"):
            if hasattr(rx, fname):
                ns = getattr(rx, fname)().parse_args(argv)
                break
    assert ns is not None, "run_xiaorag 未找到参数解析器"
    cfg = rx._config(ns)
    # 模拟 canonical_config 写进 frozen 后的读取
    frozen_cfg = json.loads(json.dumps(cfg))
    service = type("S", (), {"session": type("Se", (), {"index_dir": tmp_path})()})()
    task = {"documents": [{"document_id": "doc1"}]}
    engine = _engine_for_task(service=service, client=object(), task=task, config=frozen_cfg)
    assert engine.evidence_pool_mode == "content_first"
    assert engine.asset_card_max_items == 12
    assert abs(engine.asset_card_char_ratio - 0.2) < 1e-9
    assert engine.promotion_gate == "strict_image_citation"
    assert engine.answerer.citation_repair == "id_sync"
    assert engine.service is service
