"""online 全链路代码审计发现的通用 bug 复现与回归测试（全部本地 0 API、合成夹具）。"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from online.chat import AdaptiveChatEngine
from online.context_views import _interleave_by_page
from online.planner import EVIDENCE_REVIEW_SCHEMA, PlanGuardrails, validate_evidence_review
from online.planning import build_query_plan


class _RecordingService:
    index_id = "sha256:audit-stub"
    routing_allow_fallback = False
    routing_chapter_scope_fallback = False

    def __init__(self, doc_id: str = "doc1", body_len: int = 60):
        self.doc_id = doc_id
        self.body_len = body_len
        self.plans_seen: list[dict] = []

    def build_task_context(self, plan, principals, **kwargs):
        self.plans_seen.append(plan)
        body = "x" * self.body_len + f" 批次{len(self.plans_seen)}"
        rows = [
            {
                "evidence_id": f"ev_r{len(self.plans_seen)}_{i}",
                "unit_id": f"u{len(self.plans_seen)}_{i}",
                "document_id": self.doc_id,
                "record_type": "text",
                "evidence_origin": "original_document_text",
                "body_text": body,
                "context_prefix": "",
                "page_numbers": [i + 1],
                "title_path": ["Sec"],
                "source_refs": [{"block_id": f"b{i}", "page_number": i + 1}],
                "retrieval": {"mode": "hybrid", "matched_tokens": []},
            }
            for i in range(24)
        ]
        return {
            "status": "sufficient", "evidence_source": "knowledge_units",
            "evidence": rows,
            "evidence_groups": [{"group_id": "g1", "required": True, "answer_evidence_ids": [], "search_attempts": []}],
            "gaps": [], "conflicts": [],
        }


class _PlannerStub:
    def plan(self, question, history, *, budget):
        return build_query_plan(
            question, task_type="semantic", document_ids=["doc1"],
            limits={"top_k": 5, "candidate_k": 10, "max_refill_rounds": 0, "context_budget_chars": 20000},
        )


class _SeqReviewer:
    def __init__(self, items):
        self.items = list(items)
        self.calls = 0
        self.seen_kwargs: list[dict] = []

    def review(self, question, contexts, evidence_view, previous_reviews, **kwargs):
        self.seen_kwargs.append(dict(kwargs))
        item = self.items[min(self.calls, len(self.items) - 1)]
        self.calls += 1
        if isinstance(item, Exception):
            raise item
        return dict(item)


class _RecordingAnswerer:
    def __init__(self):
        self.extra_instructions: list[str | None] = []
        self.views: list[dict] = []

    def answer(self, question, evidence_view, **kwargs):
        self.extra_instructions.append(kwargs.get("extra_instruction"))
        self.views.append(evidence_view)
        eid = evidence_view["evidence"][0]["evidence_id"]
        return {
            "schema_version": "chat-answer.v1",
            "status": "answered",
            "answer": f"答案 [${eid}]".replace("$", ""),
            "evidence_ids": [eid],
        }


def _review(status: str, **extra) -> dict:
    base = {
        "schema_version": EVIDENCE_REVIEW_SCHEMA,
        "status": status, "reason": "测试审稿",
        "answer_evidence_ids": ["ev_r1_0"] if status == "ready" else [],
        "open_evidence_ids": [], "new_evidence_groups": [],
        "query": "", "document_ids": [], "limits": {},
    }
    base.update(extra)
    return validate_evidence_review(base)


def _engine(service, reviewer, answerer, *, guardrails=None):
    return AdaptiveChatEngine(
        service=service, principals={"group:dev"},
        planner=_PlannerStub(), reviewer=reviewer, answerer=answerer,
        guardrails=guardrails or PlanGuardrails(allowed_document_ids=("doc1",)),
        max_replan_rounds=1, evidence_view_chars=20000,
        answer_view_filter_mode="conservative_append", answer_view_filter_max_extra=24,
        vision_asset_root=None, review_handoff="off",
    )


def test_bug1_replan_survives_dirty_review_limits():
    # 审稿 schema 允许 limits 为任意 Mapping；若含非法 max_refill_rounds=5 或未知键，原代码 plan_from_review 直接抛错报废补检
    bad_limits_review = _review(
        "need_more", query="补充查询A",
        new_evidence_groups=[{"group_id": "g1", "query": "补充查询A"}],
        limits={"max_refill_rounds": 5, "unknown_extra_limit": 99},
    )
    r2 = _review("ready", query="", answer_evidence_ids=[])
    service = _RecordingService()
    reviewer = _SeqReviewer([bad_limits_review, r2])
    ans = _RecordingAnswerer()
    eng = _engine(service, reviewer, ans)
    res = eng.run_turn("测试问题", {})
    assert res.get("stop_reason") != "replan_contract_error", f"补检被脏 limits 搞崩: {res.get('error')}"
    assert len(service.plans_seen) >= 2, "第 2 轮补检检索未实际执行"


def test_bug1_replan_survives_out_of_scope_review_document_ids():
    # 审稿填了越界/幻觉 document_ids，原代码 guardrails.constrain 抛 scope_escapes 导致补检直接终止
    bad_doc_review = _review(
        "need_more", query="补充查询B",
        new_evidence_groups=[{"group_id": "g1", "query": "补充查询B"}],
        document_ids=["doc_hallucinated_other_paper"],
    )
    r2 = _review("ready", query="", answer_evidence_ids=[])
    service = _RecordingService(doc_id="doc1")
    reviewer = _SeqReviewer([bad_doc_review, r2])
    ans = _RecordingAnswerer()
    eng = _engine(service, reviewer, ans)
    res = eng.run_turn("测试问题", {})
    assert res.get("stop_reason") != "replan_contract_error", f"补检被越界 document_ids 搞崩: {res.get('error')}"
    assert len(service.plans_seen) >= 2
    # 补检范围必须收敛在本题文档 doc1 内，不得拿幻觉文档去检索
    assert set(service.plans_seen[1]["document_ids"]) <= {"doc1"}


def test_bug2_reviewer_retry_view_shrink_does_not_leak_to_answer_view():
    # 审稿第一次非 length 空响应触发视图减半重试（20000→10000）；原代码把减半后的 view_chars 沿用到最终回答视图
    retryable_err = ValueError("chat_model_response_content_empty")
    r_ok = _review("ready", answer_evidence_ids=[f"ev_r1_{i}" for i in range(24)])
    service = _RecordingService(body_len=1500)
    reviewer = _SeqReviewer([retryable_err, r_ok])
    ans = _RecordingAnswerer()
    eng = _engine(service, reviewer, ans)
    eng.run_turn("测试问题", {})
    final_view_chars = int(ans.views[0].get("used_chars") or 0)
    assert reviewer.calls == 2, "测试应触发审稿重试"
    assert final_view_chars > 15000, f"回答器最终视图被审稿重试腰斩: used_chars={final_view_chars}"


def test_bug3_conversation_history_reaches_reviewer_and_answerer_only_when_present():
    history = {
        "summary": "前文讨论的是苹果公司营收",
        "recent_turns": [
            {"user": "苹果公司营收多少", "assistant": "1000 亿美元", "standalone_query": "Apple revenue", "status": "answered"},
        ],
    }
    # 单轮无 history：不注入任何历史文本
    r_ok = _review("ready")
    rev1 = _SeqReviewer([r_ok])
    ans1 = _RecordingAnswerer()
    _engine(_RecordingService(), rev1, ans1).run_turn("什么是资本支出？", {})
    assert "conversation_context" not in rev1.seen_kwargs[0]
    assert not (ans1.extra_instructions[0] and "苹果公司营收" in ans1.extra_instructions[0])

    # 多轮有 history：审稿与回答都应拿到对话背景以理解指代
    rev2 = _SeqReviewer([_review("ready")])
    ans2 = _RecordingAnswerer()
    _engine(_RecordingService(), rev2, ans2).run_turn("那它的资本支出呢？", history)
    rcv = str(rev2.seen_kwargs[0].get("conversation_context") or "")
    assert "苹果公司营收" in rcv or "1000 亿美元" in rcv, f"审稿未收到对话历史: {rcv}"
    extra = ans2.extra_instructions[0] or ""
    assert "苹果公司营收" in extra or "1000 亿美元" in extra, f"回答器未收到对话历史: {extra}"


def test_bug4_interleave_by_page_scopes_cap_per_document():
    def _r(eid, doc_id, page):
        return {"evidence_id": eid, "document_id": doc_id, "page_numbers": [page]}

    rows = [_r("a1", "docA", 1), _r("a2", "docA", 1), _r("b1", "docB", 1)]
    out_ids = [r["evidence_id"] for r in _interleave_by_page(rows, 1)]
    # cap=1 应让 docA 和 docB 各自的第 1 页都在第一轮先装，而不是跨文档抢同一个第 1 页名额
    assert out_ids == ["a1", "b1", "a2"], f"跨文档同页码互相挤占: {out_ids}"
