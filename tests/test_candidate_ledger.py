"""List／计数候选登记簿与交卷完备性核对测试（0 API，全部本地桩）。"""
from __future__ import annotations

from copy import deepcopy
import json
from types import SimpleNamespace

import pytest

from online.answering import EvidenceAnswerer
from online.chat import AdaptiveChatEngine
from online.ledger import (
    LEDGER_REVIEWER_EXTRA,
    LedgerStore,
    assess_answer_completeness,
    build_answer_ledger_instruction,
    is_refusal_text,
    ledger_question_intent,
    sanitize_ledger_notes,
)
from online.model_client import ModelCallBudget, OpenAICompatibleChatClient
from online.planner import EvidenceReviewer, PlanGuardrails, validate_evidence_review
from evaluation.runner import _engine_for_task, run_from_chat_result
from online import build_query_plan


# ---------------------------------------------------------------------------
# 1. 意图识别（只读题面，不读金标）
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("question,expected", [
    ("List all countries, except U.S. and German, mentioned in surveys.", "list"),
    ("Enumerate all chapter names that discussed NATO.", "list"),
    ('How many pages does websites address appeared? List all the pages in list format, for example ["p1","p2"]', "list"),
    ("What models of cars are introduced on pages 10 and 11?", "list"),
    ("What are the counties mentioned in the document?", "list"),
    ("What three tabs can be seen on Garmin Connect's interface in the image?", "list"),
    ("What three factors led to the decline?", "list"),
    ("How many quizzes are there in the entire course?", "count"),
    ("how many tables are included in the document?", "count"),
    ("What is the total number of learning outcomes in Unit 8?", "count"),
    ("文档里一共列出了多少门课程？", "count"),
    ("What is the least number of satellites required for coverage?", None),
    ("What is the largest number of columns in the appendix table?", None),
    ("What is the number of chapters in this document?", "count"),
    ("How many percent of people cite testing?", None),
    ("How many % of Rep/Lean Rep people think cases have risen?", None),
    ("What is the average number of words per user in the dataset?", None),
    ("When did the number of tweets exceed 200,000?", None),
    ("What's the phone number of the Office of Housing?", None),
    ("How much higher is the increase rate of number of daily users in 23Q1?", None),
    ("How many more debit card users in millions were there in 2015?", None),
    ("Who is the author of this report?", None),
    ("What is the revenue in 2020?", None),
    ("How to prepare for Tomorrow's Workplace Skills for QUARTER 3?", None),
])
def test_ledger_question_intent(question, expected):
    assert ledger_question_intent(question) == expected


# ---------------------------------------------------------------------------
# 2. 宽松清洗与审稿契约向后兼容
# ---------------------------------------------------------------------------

def test_sanitize_ledger_notes_never_raises_and_caps():
    for bad in (None, "bad", 123, {"items": None}, {"items": "x"}, {"items": [1, None, {}]}):
        assert sanitize_ledger_notes(bad) == {"items": []}

    raw = {
        "items": [
            {"value": "  “ORACLE”  [ev_fake] ", "status": "yes", "page": "5",
             "evidence_id": "ev_ok", "note": "fits"},
            {"value": "", "status": "include"},
            {"value": "Microsoft", "status": "bogus_status", "page": -3,
             "evidence_ids": ["bad id", "ev_ok2", "ev_ok2", "ev_ok3"]},
        ] + [{"value": f"item{i}", "status": "include"} for i in range(60)]
    }
    clean = sanitize_ledger_notes(raw)
    assert len(clean["items"]) == 40
    first, second = clean["items"][0], clean["items"][1]
    assert first["value"] == "“ORACLE”"
    assert first["status"] == "include"
    assert first["page"] == 5
    assert first["evidence_ids"] == ["ev_ok"]
    assert second["status"] == "unsure"
    assert second["page"] is None
    assert second["evidence_ids"] == ["ev_ok2", "ev_ok3"]


def _base_review_dict() -> dict:
    return {
        "schema_version": "evidence-review.v1", "status": "ready", "reason": "ok",
        "clarification": "", "query": "", "task_type": "generic",
        "document_ids": [], "new_evidence_groups": [], "limits": {},
        "answer_evidence_ids": ["ev_a"], "open_evidence_ids": [],
    }


def test_validate_evidence_review_optional_ledger_notes_compatibility():
    base = _base_review_dict()
    out_default = validate_evidence_review(deepcopy(base))
    assert "ledger_notes" not in out_default

    out_with_bad = validate_evidence_review({**base, "ledger_notes": {"items": "garbage"}})
    assert out_with_bad["ledger_notes"] == {"items": []}

    out_with_good = validate_evidence_review({
        **base, "ledger_notes": {"items": [{"value": "A", "status": "include", "page": 2}]},
    })
    assert out_with_good["ledger_notes"]["items"][0]["value"] == "A"

    with pytest.raises(ValueError, match="evidence_review_unknown_fields"):
        validate_evidence_review({**base, "unexpected_field": 1})


# ---------------------------------------------------------------------------
# 3. 拒答判定与交卷核对纯函数
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("text,expected", [
    ("Not answerable", True),
    ("Not answerable [ev_a]", True),
    ("The document does not provide this information.", True),
    ("Insufficient evidence to determine the count.", True),
    ("无法确定答案", True),
    ("0", False),
    ('["SE", "TRD"]', False),
    ("0 [ev_a]", False),
    ("Not all models are listed, but SE and TRD are shown.", False),  # 非纯拒答短语不以 not mentioned 等匹配；下面单独验证常规正面句
    ("The revenue is not specified for 2020", True),
])
def test_is_refusal_text(text, expected):
    if text.startswith("Not all models"):
        assert is_refusal_text(text) is False
        return
    assert is_refusal_text(text) is expected


def test_assess_answer_completeness_triggers():
    items = [
        {"value": "SE", "status": "include", "pages": [10], "evidence_ids": ["ev_a"]},
        {"value": "TRD", "status": "include", "pages": [11], "evidence_ids": ["ev_b"]},
        {"value": "Camry", "status": "exclude", "pages": [9], "evidence_ids": ["ev_c"], "note": "wrong page"},
    ]
    a = assess_answer_completeness("list", "Not answerable", items)
    assert a["trigger"] and a["code"] == "refusal_with_include_items"

    b = assess_answer_completeness("list", '["SE"]', items)
    assert b["trigger"] and b["missing_include_values"] == ["TRD"]

    c = assess_answer_completeness("list", '["SE", "TRD", "Camry"]', items)
    assert c["trigger"] and c["included_exclude_values"] == ["Camry"]

    ok = assess_answer_completeness("list", '["TRD", "SE"] [ev_a][ev_b]', items)
    assert not ok["trigger"]

    # 计数题 include >= 2 且数字不一致时触发；只有 1 条 include 时不贸然触发
    cnt_items = items[:2]
    ct = assess_answer_completeness("count", "1", cnt_items)
    assert ct["trigger"] and ct["code"] == "count_candidate_mismatch"
    ct_ok = assess_answer_completeness("count", "2", cnt_items)
    assert not ct_ok["trigger"]
    one_item = assess_answer_completeness("count", "3", items[:1])
    assert not one_item["trigger"]

    # v6.5.1 事后核对防误触发：大数直读表（8980）与少量候选条目不属同一口径，不触发
    many_include = [{"value": f"dataset-{i}", "status": "include", "pages": [1], "evidence_ids": []} for i in range(4)]
    big_num = assess_answer_completeness("count", "8980", many_include)
    assert not big_num["trigger"]
    # List 模型列出 2 项而笔记只有 1 条可疑 include 时，不因未包含该可疑项而触发核对
    list_more = assess_answer_completeness("list", '["A", "B"]', [
        {"value": "WrongInclude", "status": "include", "pages": [1], "evidence_ids": []},
    ])
    assert not list_more["trigger"]
    # 真漏项（笔记 2 条 include，模型只列 1 条）仍触发
    real_missing = assess_answer_completeness("list", '["A"]', [
        {"value": "A", "status": "include", "pages": [1], "evidence_ids": []},
        {"value": "B", "status": "include", "pages": [1], "evidence_ids": []},
    ])
    assert real_missing["trigger"] and real_missing["code"] == "list_candidate_mismatch"


# ---------------------------------------------------------------------------
# 4. LedgerStore 合并、去重与真实证据溯源
# ---------------------------------------------------------------------------

def _row(eid: str, text: str, pages: list[int], record_type: str = "text") -> dict:
    return {
        "evidence_id": eid, "document_id": "doc1", "unit_id": f"u_{eid}",
        "record_type": record_type, "evidence_origin": "original_document_text",
        "body_text": text, "page_numbers": pages, "title_path": [],
        "source_refs": [], "quality_status": "pass",
    }


def _ctx(rows: list[dict]) -> dict:
    return {
        "task_id": "t1", "status": "ok", "query_plan": {},
        "evidence": rows, "evidence_groups": [], "gaps": [],
        "coverage": {}, "context_budget": {},
    }


def test_ledger_store_merge_status_and_page_dedup():
    rows = [
        _row("ev_a", "Course list includes Land Law and Urban Economics", [3]),
        _row("ev_b", "Urban Economics continues on this page", [4]),
    ]
    store = LedgerStore(question="List all pages with courses", intent="list")
    assert store.page_key_mode is True
    store.update_from_review({
        "items": [
            {"value": "p3", "status": "include", "page": 3, "evidence_id": "ev_a", "note": ""},
            {"value": "4", "status": "include", "page": 4, "evidence_id": "ev_b", "note": ""},
        ],
    }, contexts=[_ctx(rows)], round_idx=0)
    # p3 与 4 是不同页；再把 4 与 p4 合并验证同页去重
    assert store.counts()["include"] == 2
    store.update_from_review({
        "items": [{"value": "p4", "status": "unsure", "page": 4, "note": "unsure repeat"}],
    }, contexts=[_ctx(rows)], round_idx=1)
    assert len(store.items_snapshot()) == 2  # 4 与 p4 合并，不新增
    snap = {it["value"]: it for it in store.items_snapshot()}
    assert snap["4"]["status"] == "include"  # unsure 不冲掉 include

    # 明确 exclude 推翻 include，再由明确 include 恢复
    store.update_from_review({
        "items": [{"value": "4", "status": "exclude", "page": 4, "note": "not course page"}],
    }, contexts=[_ctx(rows)], round_idx=2)
    assert {it["value"]: it for it in store.items_snapshot()}["4"]["status"] == "exclude"
    assert "exclude" in build_answer_ledger_instruction("list", store)


def test_ledger_store_grounds_hallucinated_eid_via_page_and_text():
    rows = [
        _row("ev_real", "Oracle and IBM both provide BI tools", [5]),
        _row("ev_other", "Unrelated notes", [5]),
        _row("ev_card", "asset inventory", [5], record_type="asset"),
    ]
    store = LedgerStore(question="List companies with BI", intent="list")
    store.update_from_review({
        "items": [{
            "value": "Oracle", "status": "include", "page": 5,
            "evidence_id": "ev_hallucinated", "note": "BI vendor",
        }],
    }, contexts=[_ctx(rows)], round_idx=0)
    item = store.items_snapshot()[0]
    assert "ev_hallucinated" not in item["evidence_ids"]
    assert "ev_real" in item["evidence_ids"]
    # 视图保留 ID 不含 exclude 项的证据
    store.update_from_review({
        "items": [{"value": "OtherCo", "status": "exclude", "page": 5, "note": "no BI"}],
    }, contexts=[_ctx(rows)], round_idx=1)
    assert "ev_other" not in store.evidence_ids_for_view()


# ---------------------------------------------------------------------------
# 5. EvidenceReviewer 真实调用链路：ledger_active 注入与笔记回传
# ---------------------------------------------------------------------------

def _fake_client_with_capture(captured: list, response_obj: dict) -> OpenAICompatibleChatClient:
    def transport(payload: dict) -> dict:
        captured.append(payload)
        return {
            "choices": [{"message": {"role": "assistant", "content": json.dumps(response_obj)}}],
            "usage": {"total_tokens": 100},
        }
    return OpenAICompatibleChatClient(
        base_url="http://model.invalid/v1", model="fake", transport=transport,
        require_api_key=False,
    )


def test_reviewer_receives_ledger_context_and_returns_notes():
    captured: list = []
    resp = {
        **_base_review_dict(),
        "ledger_notes": {"items": [{"value": "Land Law", "status": "include", "page": 3, "evidence_id": "ev_a"}]},
    }
    client = _fake_client_with_capture(captured, resp)
    reviewer = EvidenceReviewer(client)
    prev = [{**_base_review_dict(), "ledger_notes": {"items": [{"value": "old"}]}}]
    out = reviewer.review(
        "List courses", [_ctx([_row("ev_a", "Land Law", [3])])],
        {"evidence": [{"evidence_id": "ev_a", "text": "Land Law", "page_numbers": [3]}]},
        prev, budget=ModelCallBudget(max_calls=5, max_tokens=10000),
        ledger_active=True, ledger_context={"include_count": 0, "items": []},
    )
    assert out["ledger_notes"]["items"][0]["value"] == "Land Law"
    sent = captured[0]["messages"]
    assert "ledger_notes" in sent[0]["content"]
    user_payload = json.loads(sent[1]["content"])
    assert "candidate_ledger" in user_payload
    assert all("ledger_notes" not in r for r in user_payload["previous_reviews"])

    # ledger_active=False（默认）时完全不注入笔记本规则或字段
    captured.clear()
    resp2 = _base_review_dict()
    client2 = _fake_client_with_capture(captured, resp2)
    reviewer2 = EvidenceReviewer(client2)
    out2 = reviewer2.review(
        "Who is CEO?", [], {"evidence": []}, [], budget=ModelCallBudget(max_calls=5, max_tokens=10000),
    )
    assert "ledger_notes" not in out2
    sent2 = captured[0]["messages"]
    assert LEDGER_REVIEWER_EXTRA[:20] not in sent2[0]["content"]
    assert "candidate_ledger" not in json.loads(sent2[1]["content"])


# ---------------------------------------------------------------------------
# 6. AdaptiveChatEngine 端到端（本地桩）：跨轮视图保留、兼容窄签名替身、交卷核对护栏
# ---------------------------------------------------------------------------

class _SeqPlanner:
    def plan(self, question, history, *, budget):
        return build_query_plan(
            question, task_type="semantic", document_ids=["doc1"],
            limits={"top_k": 5, "candidate_k": 10, "context_budget_chars": 12000},
        )


class _MultiRoundService:
    """每轮检索返回不同证据行，模拟跨轮累积上下文。"""

    def __init__(self, rounds_rows: list[list[dict]]):
        self.rounds_rows = rounds_rows

    def build_task_context(self, plan, principals, open_evidence=()):
        idx = min(getattr(self, "_n", 0), len(self.rounds_rows) - 1)
        self._n = getattr(self, "_n", 0) + 1
        rows = self.rounds_rows[idx]
        return {
            "task_id": f"t_{idx}", "status": "ok", "query_plan": plan,
            "evidence": rows, "evidence_groups": [], "gaps": [],
            "coverage": {}, "context_budget": {},
        }


def _need_more_review(query: str, notes: dict, open_ids=()) -> dict:
    return {
        "schema_version": "evidence-review.v1", "status": "need_more", "reason": "need more pages",
        "clarification": "", "query": query, "task_type": "generic", "document_ids": [],
        "new_evidence_groups": [{
            "group_id": "g_refill", "query": query, "required": True, "document_ids": [],
            "depends_on": [], "min_evidence_count": 1, "min_document_count": 1, "refill_queries": [],
        }],
        "answer_evidence_ids": [], "open_evidence_ids": list(open_ids), "limits": {
            "top_k": 5, "candidate_k": 10, "rrf_k": 60, "dense_weight": 1.0,
            "bm25_weight": 1.0, "max_refill_rounds": 1, "context_budget_chars": 12000,
        },
        "ledger_notes": notes,
    }


def _ready_review(answer_ids: list[str], notes: dict | None = None, status: str = "ready") -> dict:
    d = {
        "schema_version": "evidence-review.v1", "status": status,
        "reason": "checked" if status == "ready" else "cannot answer",
        "clarification": "", "query": "", "task_type": "generic", "document_ids": [],
        "new_evidence_groups": [], "answer_evidence_ids": list(answer_ids) if status == "ready" else [],
        "open_evidence_ids": [], "limits": {},
    }
    if notes is not None:
        d["ledger_notes"] = notes
    return d


class _ScriptReviewer:
    """窄签名替身：不声明 ledger_active / ledger_context / disable_thinking。"""

    def __init__(self, reviews: list[dict]):
        self._reviews = [deepcopy(r) for r in reviews]
        self.calls = 0

    def review(self, question, contexts, evidence_view, previous_reviews, *, budget):
        item = self._reviews[min(self.calls, len(self._reviews) - 1)]
        self.calls += 1
        return deepcopy(item)


class _ScriptAnswerer:
    """可配置窄签名（不支持 extra_instruction）或宽签名以录制指令。"""

    max_tokens = 1000
    last_raw_candidate = None

    def __init__(self, outputs: list, narrow: bool = False):
        self._outputs = list(outputs)
        self.narrow = narrow
        self.calls = []

    def _next(self, evidence_view):
        item = self._outputs.pop(0) if self._outputs else self._outputs_default
        if isinstance(item, Exception):
            raise item
        if callable(item):
            return item(evidence_view)
        return deepcopy(item)

    @property
    def _outputs_default(self):
        return {
            "schema_version": "chat-answer.v1", "status": "answered",
            "answer": "fallback [ev_a]", "evidence_ids": ["ev_a"],
        }

    def answer(self, question, evidence_view, *, answer_mode, gaps, budget, images=(), **kw):
        self.calls.append({"evidence_view": deepcopy(evidence_view), "extra_instruction": kw.get("extra_instruction", "")})
        return self._next(evidence_view)


def _ans(text: str, eids: list[str], status: str = "answered") -> dict:
    return {"schema_version": "chat-answer.v1", "status": status, "answer": text, "evidence_ids": eids}


def _make_engine(rows_per_round, reviews, answerer, **kwargs):
    opts = {
        "candidate_ledger": "on", "max_replan_rounds": 2,
        "answer_view_filter_mode": "strict", "max_model_calls": 20, "max_model_tokens": 200000,
    }
    opts.update(kwargs)
    return AdaptiveChatEngine(
        service=_MultiRoundService(rows_per_round), principals={"group:dev"},
        planner=_SeqPlanner(), reviewer=_ScriptReviewer(reviews), answerer=answerer,
        guardrails=PlanGuardrails(), **opts,
    )


def test_cross_round_evidence_survives_strict_view_filter_only_when_ledger_on():
    r1 = [_row("ev_a", "SE Nightshade is a model", [10]), _row("ev_c", "TRD trim introduced", [11])]
    r2 = [_row("ev_b", "General overview paragraph", [20])]
    reviews = [
        _need_more_review("more models page 11", {
            "items": [
                {"value": "SE Nightshade", "status": "include", "page": 10, "evidence_id": "ev_a"},
                {"value": "TRD", "status": "include", "page": 11, "evidence_id": "ev_c"},
            ],
        }),
        # 最后一轮 ready 只点名 ev_b，把前几轮找到的 ev_a / ev_c 全漏点
        _ready_review(["ev_b"]),
    ]
    on_ans = _ScriptAnswerer([_ans('["SE Nightshade", "TRD"] [ev_a][ev_c]', ["ev_a", "ev_c"])])
    res_on = _make_engine([r1, r2], reviews, on_ans, max_replan_rounds=1).run_turn(
        "What models of cars are introduced on pages 10 and 11?", {},
        budget=ModelCallBudget(max_calls=20, max_tokens=200000),
    )
    assert {"ev_a", "ev_c"}.issubset(set(res_on["answer_view_evidence_ids"]))
    view_ids_sent = {row["evidence_id"] for row in on_ans.calls[0]["evidence_view"]["evidence"]}
    assert {"ev_a", "ev_c"}.issubset(view_ids_sent)
    assert res_on["candidate_ledger"]["final_check"]["trigger"] is False
    assert len(on_ans.calls) == 1  # 答案已覆盖 include 项时不额外复核

    # 对照：关闭 candidate_ledger 时 strict 只保留审稿最后一轮点名的 ev_b
    reviews_off = [
        _need_more_review("more models page 11", {}),
        _ready_review(["ev_b"]),
    ]
    off_ans = _ScriptAnswerer([_ans("overview [ev_b]", ["ev_b"])])
    res_off = _make_engine(
        [r1, r2], reviews_off, off_ans, candidate_ledger="off", max_replan_rounds=1,
    ).run_turn("What models of cars are introduced on pages 10 and 11?", {}, budget=ModelCallBudget(max_calls=20, max_tokens=200000))
    assert "ev_a" not in res_off["answer_view_evidence_ids"]
    assert "candidate_ledger" not in res_off


def test_non_list_count_question_does_not_activate_ledger_even_when_on():
    rows = [[_row("ev_a", "CEO is Alice", [1])]]
    reviews = [_ready_review(["ev_a"], notes={"items": [{"value": "Alice", "status": "include"}]})]
    ans = _ScriptAnswerer([_ans("Alice [ev_a]", ["ev_a"])])
    res = _make_engine(rows, reviews, ans).run_turn(
        "Who is the CEO?", {}, budget=ModelCallBudget(max_calls=20, max_tokens=100000),
    )
    assert res["candidate_ledger"] == {"active": False, "skip_reason": "non_list_count_intent"}
    assert ans.calls[0]["extra_instruction"] == ""
    assert len(ans.calls) == 1


def test_reconcile_rescues_false_refusal_and_passes_instructions():
    r1 = [_row("ev_a", "Models include SE on page 10", [10])]
    r2 = [_row("ev_b", "TRD model on page 11", [11])]
    reviews = [
        _need_more_review("models page 11", {
            "items": [{"value": "SE", "status": "include", "page": 10, "evidence_id": "ev_a"}],
        }),
        _ready_review(["ev_b"], notes={
            "items": [{"value": "TRD", "status": "include", "page": 11, "evidence_id": "ev_b"}],
        }),
    ]
    ans = _ScriptAnswerer([
        _ans("Not answerable", ["ev_b"]),
        _ans('["SE", "TRD"] [ev_a][ev_b]', ["ev_a", "ev_b"]),
    ])
    res = _make_engine([r1, r2], reviews, ans, max_replan_rounds=1).run_turn(
        "What models of cars are introduced on pages 10 and 11?", {},
        budget=ModelCallBudget(max_calls=20, max_tokens=200000),
    )
    assert len(ans.calls) == 2
    assert "笔记本核对" in ans.calls[0]["extra_instruction"]
    assert "交卷完备性核对" in ans.calls[1]["extra_instruction"]
    assert res["candidate_ledger"]["reconcile"]["accepted"] is True
    assert res["candidate_ledger"]["reconcile"]["code"] == "refusal_with_include_items"
    assert "TRD" in res["answer"] and "Not answerable" not in res["answer"]
    assert "error" not in res

    # run_from_chat_result 正常产出可评 prediction，不记 error
    run = run_from_chat_result(
        {"task_id": "t", "documents": [{"document_id": "doc1"}]}, res, [],
    )
    assert run["status"] == "answered" and run["error"] is None


def test_reconcile_non_regression_and_exception_guards():
    # (a) 非拒答被核对改成拒答 -> 拒绝采纳，保留原答案
    rows = [[_row("ev_a", "Three quizzes: Q1 Q2 Q3", [2])]]
    notes = {
        "items": [
            {"value": "Q1", "status": "include", "page": 2, "evidence_id": "ev_a"},
            {"value": "Q2", "status": "include", "page": 2, "evidence_id": "ev_a"},
            {"value": "Q3", "status": "include", "page": 2, "evidence_id": "ev_a"},
        ],
    }
    ans_a = _ScriptAnswerer([_ans("2 [ev_a]", ["ev_a"]), _ans("Not answerable [ev_a]", ["ev_a"])])
    res_a = _make_engine(rows, [_ready_review(["ev_a"], notes=notes)], ans_a).run_turn(
        "How many quizzes are there in the course?", {},
        budget=ModelCallBudget(max_calls=20, max_tokens=100000),
    )
    assert res_a["answer"] == "2 [ev_a]"
    assert res_a["candidate_ledger"]["reconcile"]["accepted"] is False
    assert res_a["candidate_ledger"]["reconcile"]["reject_reason"] == "non_refusal_became_refusal"

    # (b) 核对调用抛错 -> 原答案原状态保留，绝不写 error
    ans_b = _ScriptAnswerer([
        _ans("2 [ev_a]", ["ev_a"]),
        RuntimeError("chat_model_contract_validation_failed:boom"),
    ])
    res_b = _make_engine(rows, [_ready_review(["ev_a"], notes=notes)], ans_b).run_turn(
        "How many quizzes are there in the course?", {},
        budget=ModelCallBudget(max_calls=20, max_tokens=100000),
    )
    assert res_b["answer"] == "2 [ev_a]"
    assert res_b["status"] == "answered"
    assert res_b.get("error") is None
    assert res_b["candidate_ledger"]["reconcile"]["accepted"] is False
    assert "error" in res_b["candidate_ledger"]["reconcile"]

    # (c) 审稿 impossible 时不做拒答挽救（尊重诚实拒答与自证护栏）
    rows_imp = [[_row("ev_a", "Other year data 2019", [1])]]
    notes_imp = {"items": [{"value": "2019", "status": "include", "page": 1, "evidence_id": "ev_a"}]}
    ans_c = _ScriptAnswerer([_ans("Not answerable [ev_a]", ["ev_a"]), _ans("2019 [ev_a]", ["ev_a"])])
    eng_c = _make_engine(rows_imp, [_ready_review([], notes=notes_imp, status="impossible")], ans_c)
    res_c = eng_c.run_turn("How many quizzes are there in 2024?", {}, budget=ModelCallBudget(max_calls=20, max_tokens=100000))
    assert len(ans_c.calls) == 1
    assert "Not answerable" in res_c["answer"]
    assert res_c["candidate_ledger"]["reconcile"]["skip_reason"] == "respect_reviewer_impossible"

    # (d) List 核对后一致性变得更差 -> 拒绝采纳
    list_notes = {
        "items": [
            {"value": "SE", "status": "include", "page": 1, "evidence_id": "ev_a"},
            {"value": "TRD", "status": "include", "page": 1, "evidence_id": "ev_a"},
        ] + [
            {"value": "Bad", "status": "exclude", "page": 1, "evidence_id": "ev_a"},
        ],
    }
    ans_d = _ScriptAnswerer([
        _ans('["SE", "Bad"] [ev_a]', ["ev_a"]),  # 漏 TRD + 混入 Bad -> penalty 2，触发核对
        _ans('["Bad"] [ev_a]', ["ev_a"]),          # 漏 SE、TRD + 混入 Bad -> penalty 3，更差
    ])
    res_d = _make_engine([[_row("ev_a", "SE TRD Bad", [1])]], [_ready_review(["ev_a"], notes=list_notes)], ans_d).run_turn(
        "List models", {}, budget=ModelCallBudget(max_calls=20, max_tokens=100000),
    )
    assert res_d["answer"] == '["SE", "Bad"] [ev_a]'
    assert res_d["candidate_ledger"]["reconcile"]["reject_reason"] == "list_consistency_worsened"


def test_budget_gate_skips_reconcile_without_calling_answerer():
    rows = [[_row("ev_a", "Q1 Q2 Q3", [1])]]
    notes = {"items": [
        {"value": "Q1", "status": "include", "page": 1, "evidence_id": "ev_a"},
        {"value": "Q2", "status": "include", "page": 1, "evidence_id": "ev_a"},
        {"value": "Q3", "status": "include", "page": 1, "evidence_id": "ev_a"},
    ]}

    class _BudgetConsumingAnswerer:
        max_tokens = 1000
        last_raw_candidate = None

        def __init__(self):
            self.calls = 0

        def answer(self, question, evidence_view, *, answer_mode, gaps, budget, images=(), extra_instruction=""):
            self.calls += 1
            budget.calls += 1  # 模拟真实客户端调用后占用一次调用额度
            return _ans("1 [ev_a]", ["ev_a"])

    ans = _BudgetConsumingAnswerer()
    eng = _make_engine(rows, [_ready_review(["ev_a"], notes=notes)], ans, max_model_calls=1)
    res = eng.run_turn("How many quizzes are there?", {}, budget=ModelCallBudget(max_calls=1, max_tokens=100000))
    assert ans.calls == 1
    assert res["candidate_ledger"]["reconcile"]["skip_reason"] == "model_call_budget_exhausted"
    assert res["answer"] == "1 [ev_a]"


def test_narrow_signature_stubs_work_when_ledger_on():
    rows = [[_row("ev_a", "SE and TRD models", [10])]]
    notes = {"items": [{"value": "SE", "status": "include", "page": 10, "evidence_id": "ev_a"}]}

    class _NarrowAnswerer:
        max_tokens = 1000
        last_raw_candidate = None

        def answer(self, question, evidence_view, *, answer_mode, gaps, budget, images=()):
            eid = evidence_view["evidence"][0]["evidence_id"]
            return _ans(f"SE [{eid}]", [eid])

    eng = _make_engine(rows, [_ready_review(["ev_a"], notes=notes)], _NarrowAnswerer())
    res = eng.run_turn("List models", {}, budget=ModelCallBudget(max_calls=10, max_tokens=100000))
    assert res["status"] == "answered"
    assert "SE" in res["answer"]


def test_runner_and_cli_wire_candidate_ledger():
    import importlib.util
    from pathlib import Path

    # 通过文件路径加载 scripts/eval 下的两个脚本模块，避免包路径差异
    root = Path(__file__).resolve().parents[1]
    def load_mod(name, rel):
        spec = importlib.util.spec_from_file_location(name, root / rel)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    rx = load_mod("run_xiaorag_test", "scripts/eval/run_xiaorag.py")
    parser = rx.build_parser()
    ns_default = parser.parse_args([
        "--tasks", "t.jsonl", "--task-manifest", "m.json", "--index", "idx",
        "--output-dir", "out", "--principal", "group:dev",
    ])
    assert rx._config(ns_default)["candidate_ledger"] == "off"
    ns_on = parser.parse_args([
        "--tasks", "t.jsonl", "--task-manifest", "m.json", "--index", "idx",
        "--output-dir", "out", "--principal", "group:dev", "--candidate-ledger", "on",
    ])
    assert rx._config(ns_on)["candidate_ledger"] == "on"

    for flag, expected in [(False, False), (True, True)]:
        cfg = {
            "guardrails": {"max_groups": 4, "max_top_k": 10, "max_candidate_k": 20,
                           "max_context_budget_chars": 12000, "max_refill_rounds": 1},
            "response_format": True, "principals": ["group:dev"],
            "planner_max_tokens": 100, "reviewer_max_tokens": 100, "answer_max_tokens": 100,
            "chat": {"max_replan_rounds": 0, "max_search_calls": 5, "evidence_view_chars": 1000,
                     "max_model_calls": 10, "max_model_tokens": 10000},
            "candidate_ledger": "on" if flag else "off",
        }
        service = SimpleNamespace(session=SimpleNamespace(index_dir="idx"))
        eng = _engine_for_task(
            service=service, client=object(), task={"documents": [{"document_id": "doc1"}]}, config=cfg,
        )
        assert eng.candidate_ledger == ("on" if expected else "off")

    v6s = load_mod("run_v6fix_exp116_test", "scripts/eval/run_v6fix_exp116.py")
    assert v6s.NEW_FROZEN_DEFAULTS["candidate_ledger"] == "off"
    base_args = ["prog", "--output-dir", "x"]
    args_on = v6s.build_v6fix_run_args(
        base_args, evidence_pool_mode="content_first", citation_repair="id_sync",
        promotion_gate="strict_image_citation", asset_card_max_items=20,
        asset_card_char_ratio=0.25, candidate_ledger="on",
    )
    assert args_on[args_on.index("--candidate-ledger") + 1] == "on"


# ---------------------------------------------------------------------------
# 7. v6.5.1：混合否定尾本体提纯、干净格式门槛与审稿关思考开关
# ---------------------------------------------------------------------------

from online.ledger import is_clean_answer_form  # noqa: E402


def test_is_clean_answer_form():
    assert is_clean_answer_form("count", "3 [ev_a]") is True
    assert is_clean_answer_form("count", "3") is True
    assert is_clean_answer_form("count", "[2, 0]") is True
    assert is_clean_answer_form("count", "Three cases are confirmed, but others missing [ev_a]") is False
    assert is_clean_answer_form("count", "Not answerable") is False
    assert is_clean_answer_form("list", '["SE", "TRD"] [ev_a][ev_b]') is True
    assert is_clean_answer_form("list", 'The chart shows three: ["SE", "TRD"]') is False
    assert is_clean_answer_form("list", "Not answerable") is False


def test_assess_wrapped_conclusion_triggers_and_clean_una_safe():
    items = [
        {"value": "UBER Hits a Bumpy Road", "status": "include", "pages": [5], "evidence_ids": ["ev_a"]},
        {"value": "We Want Our MTV", "status": "include", "pages": [6], "evidence_ids": ["ev_a"]},
        {"value": "Discrimination in the Workplace Continues", "status": "include", "pages": [9], "evidence_ids": ["ev_a"]},
    ]
    mixed_count = (
        'Three Critical Thinking Case Studies are confirmed ("UBER Hits a Bumpy Road", '
        '"We Want Our MTV"), but the rest are not shown, so the total cannot be confirmed. [ev_a]'
    )
    a = assess_answer_completeness("count", mixed_count, items)
    assert a["trigger"] and a["code"] == "wrapped_conclusion_needs_cleaning"

    b = assess_answer_completeness(
        "list", 'The chart shows three such companies, not two: ["ORACLE", "Microsoft", "IBM"] [ev_a]', [],
    )
    assert b["trigger"] and b["code"] == "wrapped_conclusion_needs_cleaning"

    # 干净纯拒答且 include 为空：绝不触发任何核对（保护 UNA）
    c = assess_answer_completeness("count", "Not answerable [ev_a]", items[3:] or [])
    assert not c["trigger"] and c["code"] == "none"

    # 提示规则文本精简检查（v6.5.1 已压缩，避免审稿 prompt 膨胀推高 token）
    assert len(LEDGER_REVIEWER_EXTRA) < 900
    assert "need_more" in LEDGER_REVIEWER_EXTRA


def test_engine_wrapped_count_purifies_to_clean_integer():
    rows = [[_row("ev_a", "UBER Hits a Bumpy Road; We Want Our MTV; Discrimination in the Workplace", [5])]]
    notes = {"items": [
        {"value": "UBER Hits a Bumpy Road", "status": "include", "page": 5, "evidence_id": "ev_a"},
        {"value": "We Want Our MTV", "status": "include", "page": 5, "evidence_id": "ev_a"},
        {"value": "Discrimination in the Workplace Continues", "status": "include", "page": 5, "evidence_id": "ev_a"},
    ]}
    mixed = (
        'Three Critical Thinking Case Studies are confirmed ("UBER Hits a Bumpy Road", '
        '"We Want Our MTV", "Discrimination in the Workplace Continues"), '
        "but Units 11 and 13 are not shown, so the total cannot be confirmed. [ev_a]"
    )
    # (a) 提纯成纯整数 -> 采纳
    ans_ok = _ScriptAnswerer([_ans(mixed, ["ev_a"], status="partial"), _ans("3 [ev_a]", ["ev_a"])])
    res_ok = _make_engine(rows, [_ready_review(["ev_a"], notes=notes)], ans_ok).run_turn(
        "How many critical thinking case studies are included in all the assignments?", {},
        budget=ModelCallBudget(max_calls=20, max_tokens=100000),
    )
    assert len(ans_ok.calls) == 2
    assert res_ok["answer"] == "3 [ev_a]"
    assert res_ok["candidate_ledger"]["reconcile"]["accepted"] is True
    assert is_clean_answer_form("count", res_ok["answer"])
    assert res_ok.get("error") is None

    # (b) 核对后仍写解释长句 -> 拒绝采纳，保留原文
    ans_prose = _ScriptAnswerer([
        _ans(mixed, ["ev_a"], status="partial"),
        _ans("The count is 3 but remaining units are unknown [ev_a]", ["ev_a"]),
    ])
    res_prose = _make_engine(rows, [_ready_review(["ev_a"], notes=notes)], ans_prose).run_turn(
        "How many critical thinking case studies are included in all the assignments?", {},
        budget=ModelCallBudget(max_calls=20, max_tokens=100000),
    )
    assert res_prose["candidate_ledger"]["reconcile"]["accepted"] is False
    assert res_prose["candidate_ledger"]["reconcile"]["reject_reason"] == "reconcile_not_clean_answer_form"
    assert res_prose["answer"] == mixed

    # (c) 核对后改成拒答 -> 不替换原混合答案
    ans_ref = _ScriptAnswerer([_ans(mixed, ["ev_a"], status="partial"), _ans("Not answerable [ev_a]", ["ev_a"])])
    res_ref = _make_engine(rows, [_ready_review(["ev_a"], notes=notes)], ans_ref).run_turn(
        "How many critical thinking case studies are included in all the assignments?", {},
        budget=ModelCallBudget(max_calls=20, max_tokens=100000),
    )
    assert res_ref["answer"] == mixed
    assert res_ref["candidate_ledger"]["reconcile"]["accepted"] is False


def test_reviewer_disable_thinking_flag_passes_only_to_capable_reviewer():
    rows = [[_row("ev_a", "body", [1])]]

    class _RecordingReviewer:
        def __init__(self):
            self.seen_disable = []

        def review(self, question, contexts, evidence_view, previous_reviews, *, budget, disable_thinking=None):
            self.seen_disable.append(disable_thinking)
            return _ready_review(["ev_a"])

    for flag, expected in [(False, None), (True, True)]:
        rev = _RecordingReviewer()
        ans = _ScriptAnswerer([_ans("ok [ev_a]", ["ev_a"])])
        eng = AdaptiveChatEngine(
            service=_MultiRoundService(rows), principals={"group:dev"},
            planner=_SeqPlanner(), reviewer=rev, answerer=ans,
            guardrails=PlanGuardrails(), reviewer_disable_thinking=flag,
        )
        res = eng.run_turn("Who is mentioned?", {}, budget=ModelCallBudget(max_calls=10, max_tokens=100000))
        assert res["status"] == "answered"
        assert rev.seen_disable == [expected]

    # 窄签名审稿器（不接受 disable_thinking）开启开关也不会报错
    eng_narrow = _make_engine(rows, [_ready_review(["ev_a"])], _ScriptAnswerer([_ans("ok [ev_a]", ["ev_a"])]))
    eng_narrow.reviewer_disable_thinking = True
    res_n = eng_narrow.run_turn("Who is mentioned?", {}, budget=ModelCallBudget(max_calls=10, max_tokens=100000))
    assert res_n["status"] == "answered"
