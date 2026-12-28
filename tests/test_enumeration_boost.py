"""枚举增强（检索预算装满 + 父块补全）与覆盖不全型拒答拦截测试（0 API）。"""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from online import EvidenceTaskService, build_query_plan
from online.answering import validate_chat_answer
from online.chat import AdaptiveChatEngine
from online.ledger import (
    LedgerStore,
    assess_answer_completeness,
    has_coverage_uncertainty,
)
from online.planner import PlanGuardrails


SECURITY = {"classification": "internal", "allowed_principals": ["group:dev"]}


def _unit(uid, text, *, parent_id="p_a", page=1, security=None):
    return {
        "schema_version": "retrieval-unit.v1", "unit_id": uid, "document_id": "doc1",
        "parent_id": parent_id, "embedding_text": text, "body_text": text,
        "context_prefix": "Chapter A", "title_path": ["Chapter A"], "clause_path": [],
        "source_refs": [{"block_id": f"b_{uid}", "page_number": page}],
        "page_numbers": [page], "security": deepcopy(security or SECURITY),
        "quality_status": "pass", "asset_refs": [], "kind": "section",
    }


def _parent(pid, text, *, page=1, security=None):
    return {
        "schema_version": "retrieval-parent.v1", "parent_id": pid, "document_id": "doc1",
        "body_text": text, "text": text, "context_prefix": "Chapter A", "title_path": ["Chapter A"],
        "clause_path": [], "source_refs": [{"block_id": f"pb_{pid}", "page_number": page}],
        "page_numbers": [page], "security": deepcopy(security or SECURITY),
        "quality_status": "pass", "asset_refs": [], "child_ids": [],
    }


class _FakeSession:
    def __init__(self, units, parents=(), *, ordered_ids=None):
        self.units_by_id = {u["unit_id"]: u for u in units}
        self.parents_by_id = {p["parent_id"]: p for p in parents}
        self.local_manifest = {"page_number_offsets": {}}
        self._ordered_ids = ordered_ids
        self.calls = []

    def search(self, query, **options):
        self.calls.append((query, deepcopy(options)))
        allowed = set(options["allowed_unit_ids"])
        top_k = options["top_k"]
        pool = self._ordered_ids if self._ordered_ids is not None else sorted(self.units_by_id)
        seq = [u for u in pool if u in allowed]
        # 候选池最多返回 pool 中全部可用单元（不超过 top_k）
        out = seq[:top_k]
        return [
            {"unit_id": uid, "mode": "hybrid_rrf", "rank": rank, "score": 1.0 / rank}
            for rank, uid in enumerate(out, 1)
        ]


def _plan(top_k=10, candidate_k=50, context_budget_chars=20000):
    return build_query_plan(
        "List all items", task_type="semantic", document_ids=["doc1"],
        limits={"top_k": top_k, "candidate_k": candidate_k, "context_budget_chars": context_budget_chars},
    )


# ---------------------------------------------------------------------------
# 第 1 招：检索按预算装满（不被 top_k=10 截断浪费 20k 预算）
# ---------------------------------------------------------------------------

def test_fill_budget_pulls_candidate_pool_and_packs_context_budget():
    units = [_unit(f"u{i:03d}", f"Item {i} " + "x" * 480, parent_id=f"p{i}") for i in range(60)]
    sess = _FakeSession(units)
    svc = EvidenceTaskService(
        sess, index_id="sha256:enum1", accepted_quality_statuses=("pass",),
        routing={"retrieval_enumeration_boost": True, "context_pool_mode": "content_first"},
    )
    ctx_list = svc.build_task_context(
        _plan(top_k=10, candidate_k=50), principals={"group:dev"}, question="List all the items in Chapter A",
    )
    first_attempt = ctx_list["evidence_groups"][0]["search_attempts"][0]
    assert first_attempt["hit_count"] == 50, f"expected 50 candidates, got {first_attempt['hit_count']}"
    # 10 条只装约 5.2k 字符，50 条候选应把 20k 预算用到 15k 以上但仍不超预算
    used = ctx_list["context_budget"]["used_chars"]
    assert 12000 < used <= 20000, f"unexpected used_chars={used}"
    assert ctx_list["context_budget"]["limit_chars"] == 20000

    # 非 List/count 题（text 意图）：不激活 fill_budget，仍只取 top_k=10
    ctx_text = svc.build_task_context(
        _plan(top_k=10, candidate_k=50), principals={"group:dev"}, question="What color is the car?",
    )
    assert ctx_text["evidence_groups"][0]["search_attempts"][0]["hit_count"] == 10
    assert ctx_text["expansion"]["enum_parent_boost"]["active"] is False


def test_enumeration_boost_default_off_keeps_legacy_top_k():
    units = [_unit(f"u{i:03d}", f"Item {i} " + "x" * 480) for i in range(60)]
    svc = EvidenceTaskService(
        _FakeSession(units), index_id="sha256:enum2", accepted_quality_statuses=("pass",),
        routing={"context_pool_mode": "content_first"},
    )
    ctx = svc.build_task_context(
        _plan(), principals={"group:dev"}, question="List all items in the document",
    )
    assert ctx["evidence_groups"][0]["search_attempts"][0]["hit_count"] == 10
    assert ctx["expansion"]["enum_parent_boost"]["active"] is False


def test_fill_budget_respects_rerank_and_boilerplate_no_truncation():
    # 覆盖 fill_budget 下 demote_boilerplate_hits 不得把结果截回 top_k 的分支
    units = [_unit(f"u{i:03d}", f"Unique body number {i} with distinct terms " + "z" * 100, page=i + 1) for i in range(40)]
    sess = _FakeSession(units)
    svc = EvidenceTaskService(
        sess, index_id="sha256:enum3", accepted_quality_statuses=("pass",),
        boilerplate_demotion=True,
        routing={"retrieval_enumeration_boost": True},
    )
    limits = _plan()["limits"]
    hits = svc._search(
        "List all items", limits=limits, allowed=set(sess.units_by_id),
        candidate_k=50, source="knowledge_units", fill_budget=True,
    )
    assert len(hits) == 40


# ---------------------------------------------------------------------------
# 第 2 招：父块补全进上下文并在 ready 视图白名单中保留
# ---------------------------------------------------------------------------

class _StaticPlanner:
    def plan(self, question, history, *, budget):
        return _plan(top_k=10, candidate_k=50)


class _ReadyOnlyFirstReviewer:
    def review(self, question, contexts, evidence_view, previous_reviews, *, budget):
        first_id = contexts[-1]["evidence"][0]["evidence_id"]
        return {
            "schema_version": "evidence-review.v1", "status": "ready", "reason": "found list",
            "clarification": "", "query": "", "task_type": "semantic", "document_ids": [],
            "new_evidence_groups": [], "limits": {}, "answer_evidence_ids": [first_id],
            "open_evidence_ids": [],
        }


class _ViewCaptureAnswerer:
    max_tokens = 500

    def __init__(self, text="Alpha"):
        self.text = text
        self.views = []

    def answer(self, question, evidence_view, *, answer_mode, gaps, budget, images=(), extra_instruction=None):
        self.views.append(deepcopy(evidence_view))
        ids = [evidence_view["evidence"][0]["evidence_id"]] if evidence_view.get("evidence") else []
        return {
            "schema_version": "chat-answer.v1", "status": "answered",
            "answer": f"{self.text} [{ids[0]}]" if ids else self.text,
            "evidence_ids": ids,
        }


def _two_fragment_service(*, parent_security=None, boost=True):
    frag1 = _unit("u_frag1", "• Alpha item", parent_id="p_full", page=8)
    frag2 = _unit("u_frag2", "• Beta item", parent_id="p_full", page=8)
    full_text = (
        "LEARNING OUTCOMES LIST:\n• Alpha item\n• Beta item\n• Gamma item\n"
        "• Delta item\n• Epsilon item\n• Zeta item\n" + "Detailed syllabus notes " * 15
    )
    assert len(full_text) > 200
    par = _parent("p_full", full_text, page=8, security=parent_security)
    sess = _FakeSession([frag1, frag2], [par], ordered_ids=["u_frag1", "u_frag2"])
    svc = EvidenceTaskService(
        sess, index_id="sha256:pboost", accepted_quality_statuses=("pass",),
        routing={
            "retrieval_enumeration_boost": boost,
            "context_pool_mode": "content_first", "parent_expansion": "off",
        },
    )
    return svc


def test_parent_boost_injects_full_parent_and_survives_ready_only_ids():
    svc = _two_fragment_service(boost=True)
    ctx = svc.build_task_context(
        _plan(), principals={"group:dev"}, question="List all learning outcomes in Unit A",
    )
    p_rows = [r for r in ctx["evidence"] if r.get("expansion_kind") == "parent"]
    assert len(p_rows) == 1, f"expected 1 parent row, got {len(p_rows)}"
    assert "Zeta item" in p_rows[0]["body_text"]
    assert ctx["expansion"]["enum_parent_boost"]["active"] is True
    p_eid = p_rows[0]["evidence_id"]

    ans = _ViewCaptureAnswerer()
    engine = AdaptiveChatEngine(
        service=svc, principals={"group:dev"},
        planner=_StaticPlanner(), reviewer=_ReadyOnlyFirstReviewer(), answerer=ans,
        guardrails=PlanGuardrails(), max_replan_rounds=0,
        evidence_pool_mode="content_first", answer_view_filter_mode="strict",
    )
    res = engine.run_turn("List all learning outcomes in Unit A", {})
    assert res["status"] in ("answered", "partial")
    view_ids = {r["evidence_id"] for r in ans.views[0]["evidence"]}
    assert p_eid in view_ids, "parent boost row was filtered out by ready only_ids whitelist!"
    assert p_eid in set(res["answer_view_evidence_ids"])


def test_parent_boost_respects_permission_gate_and_non_enum_intent():
    other_sec = {"classification": "internal", "allowed_principals": ["group:other"]}
    svc_forbidden = _two_fragment_service(parent_security=other_sec, boost=True)
    ctx_f = svc_forbidden.build_task_context(
        _plan(), principals={"group:dev"}, question="List all learning outcomes in Unit A",
    )
    assert [r for r in ctx_f["evidence"] if r.get("expansion_kind") == "parent"] == []

    svc_ok = _two_fragment_service(boost=True)
    ctx_text = svc_ok.build_task_context(
        _plan(), principals={"group:dev"}, question="What color is the cover page?",
    )
    assert [r for r in ctx_text["evidence"] if r.get("expansion_kind") == "parent"] == []
    assert ctx_text["expansion"]["enum_parent_boost"]["active"] is False


# ---------------------------------------------------------------------------
# 第 3 招：覆盖不全型拒答拦截（严格护栏，保护真拒答与 impossible）
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("text,expected", [
    ("A complete list cannot be determined from the provided evidence: only selected chart pages are included", True),
    ("The supplied evidence covers only part of the report, so the complete count cannot be determined.", True),
    ("The available evidence lacks the complete visual content and image inventory for the figures", True),
    ("当前资产清单只到第20页，未覆盖后续页面的表格清单", True),
    ("证据已找到 3 个标题，但无法确认是否为完整清单，可能还有遗漏", True),
    # 真·主题缺失/条件不符（不能误判成覆盖焦虑去救）
    ("The term 'Shopee' is not mentioned anywhere in the paper.", False),
    ("Not answerable", False),
    ("The document does not provide tax rates for the year 2022.", False),
    ("These entries are for 2018, not the requested year 2020.", False),
])
def test_has_coverage_uncertainty(text, expected):
    assert has_coverage_uncertainty(text) is expected


def test_assess_coverage_uncertainty_is_opt_in():
    refusal = "Not answerable"
    assert assess_answer_completeness("list", refusal, [])["trigger"] is False
    a = assess_answer_completeness("list", refusal, [], coverage_uncertainty=True)
    assert a["trigger"] is True and a["code"] == "incomplete_coverage_refusal"


class _CoverageReviewer:
    def __init__(self, status="need_more", reason="only selected pages are covered; no complete list can be confirmed"):
        self._status = status
        self._reason = reason

    def review(self, question, contexts, evidence_view, previous_reviews, *, budget):
        return {
            "schema_version": "evidence-review.v1", "status": self._status, "reason": self._reason,
            "clarification": "", "query": "items", "task_type": "semantic", "document_ids": ["doc1"],
            "new_evidence_groups": [], "limits": {}, "answer_evidence_ids": [], "open_evidence_ids": [],
        }


class _ScriptedAnswerer:
    max_tokens = 1000

    def __init__(self, script):
        self.script = list(script)
        self.calls = []
        self.extra_instructions = []

    def answer(self, question, evidence_view, *, answer_mode, gaps, budget, images=(), extra_instruction=None):
        self.calls.append(deepcopy(evidence_view))
        self.extra_instructions.append(extra_instruction)
        # 找到视图里前两行真实 ID 用来构造合法引用
        eids = [r["evidence_id"] for r in evidence_view["evidence"][:2]]
        raw = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        ans = raw.format(e0=eids[0] if eids else "ev_x", e1=eids[-1] if eids else "ev_x")
        refs = [i for i in eids[:2] if f"[{i}]" in ans]
        payload = {
            "schema_version": "chat-answer.v1",
            "status": "partial" if "cannot" in ans.lower() or "not answerable" in ans.lower() else "answered",
            "answer": ans, "evidence_ids": refs,
        }
        return validate_chat_answer(payload, allowed_evidence_ids={r["evidence_id"] for r in evidence_view["evidence"]})


def _engine_for_reconcile(reviewer, answerer):
    units = [_unit("u_a", "Item Alpha and Item Beta are listed here " + "x" * 120, page=1),
             _unit("u_b", "More supporting text about Alpha Beta " + "y" * 120, page=2)]
    svc = EvidenceTaskService(
        _FakeSession(units), index_id="sha256:rec", accepted_quality_statuses=("pass",),
        routing={"context_pool_mode": "content_first"},
    )
    return AdaptiveChatEngine(
        service=svc, principals={"group:dev"},
        planner=_StaticPlanner(), reviewer=reviewer, answerer=answerer,
        guardrails=PlanGuardrails(), max_replan_rounds=0,
        evidence_pool_mode="content_first", candidate_ledger="on",
    )


def test_coverage_refusal_reconcile_saves_even_with_empty_ledger():
    # 笔记本为空（审稿未输出 ledger_notes），靠覆盖焦虑特征触发核对并救成干净数组
    ans = _ScriptedAnswerer([
        "A complete list cannot be determined, only selected pages are shown [{e0}]",
        '["Alpha", "Beta"] [{e0}]',
    ])
    eng = _engine_for_reconcile(_CoverageReviewer(), ans)
    res = eng.run_turn("List all items mentioned in the report", {})
    assert '"Alpha"' in res["answer"] or "Alpha" in res["answer"]
    rec = res["candidate_ledger"]["reconcile"]
    assert rec["attempted"] is True and rec["accepted"] is True
    assert rec["code"] == "incomplete_coverage_refusal"
    assert "不要因『怕还有遗漏』交白卷" in ans.extra_instructions[-1]


@pytest.mark.parametrize("second_answer", [
    "Still Not answerable, cannot be confirmed [{e0}]",
    '["Alpha"] but other pages cannot be confirmed [{e0}]',
])
def test_coverage_refusal_reconcile_guards_reject_bad_rewrites(second_answer):
    first = "A complete list cannot be determined, only selected pages shown [{e0}]"
    ans = _ScriptedAnswerer([first, second_answer])
    eng = _engine_for_reconcile(_CoverageReviewer(), ans)
    res = eng.run_turn("List all items mentioned in the report", {})
    assert "A complete list cannot be determined" in res["answer"]
    rec = res["candidate_ledger"]["reconcile"]
    assert rec["attempted"] is True and rec["accepted"] is False
    assert rec["reject_reason"] in {
        "refusal_not_resolved_or_cleaned_to_refusal", "reconcile_not_clean_answer_form",
    }


def test_coverage_refusal_never_overrides_reviewer_impossible():
    ans = _ScriptedAnswerer(["A complete list cannot be determined, only selected pages [{e0}]"])
    eng = _engine_for_reconcile(
        _CoverageReviewer(status="impossible", reason="document does not contain a complete list"), ans,
    )
    res = eng.run_turn("List all items mentioned in the report", {})
    assert len(ans.calls) == 1, "answerer must not be called again when reviewer is impossible"
    assert res["stop_reason"] == "reviewer_impossible"


# ---------------------------------------------------------------------------
# 严格超集不变量与视图合并/限额规则
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("budget_chars,top_k", [(20000, 10), (8000, 5), (12000, 8)])
def test_enum_boost_context_pool_is_strict_superset(budget_chars, top_k):
    units = [
        _unit(f"u{i:03d}", f"Item {i} " + ("alpha " if i % 3 else "beta ") * 40, parent_id=f"p{i // 3}", page=(i % 12) + 1)
        for i in range(50)
    ]
    off_svc = EvidenceTaskService(
        _FakeSession(units, ordered_ids=[u["unit_id"] for u in units]),
        index_id="sha256:sup", accepted_quality_statuses=("pass",),
        routing={"retrieval_enumeration_boost": False, "context_pool_mode": "content_first"},
    )
    on_svc = EvidenceTaskService(
        _FakeSession(units, ordered_ids=[u["unit_id"] for u in units]),
        index_id="sha256:sup", accepted_quality_statuses=("pass",),
        routing={"retrieval_enumeration_boost": True, "context_pool_mode": "content_first"},
    )
    plan = _plan(top_k=top_k, candidate_k=50, context_budget_chars=budget_chars)
    off_ctx = off_svc.build_task_context(plan, principals={"group:dev"}, question="List all items in the list")
    on_ctx = on_svc.build_task_context(plan, principals={"group:dev"}, question="List all items in the list")
    off_ids = {r["evidence_id"] for r in off_ctx["evidence"]}
    on_ids = {r["evidence_id"] for r in on_ctx["evidence"]}
    assert off_ids <= on_ids, f"enum boost dropped baseline rows: {off_ids - on_ids}"


def test_order_enum_boost_contexts_dedup_and_extra_cap():
    from online.context_views import order_enum_boost_contexts_for_view

    p_text = "• Alpha\n• Beta\n• Gamma\n完整父块内容"
    parent_row = {
        "evidence_id": "ev_par", "derivation": "expanded_parent_context", "expansion_kind": "parent",
        "body_text": p_text, "document_id": "doc1", "page_numbers": [1], "context_prefix": "",
    }
    child_row = _unit("u_c1", "• Alpha", parent_id="p1", page=1)
    child_row["evidence_id"] = "ev_child_covered"
    other_row = _unit("u_o1", "Unrelated baseline body line", parent_id="p9", page=2)
    other_row["evidence_id"] = "ev_other_base"
    extra_rows = [
        {
            "evidence_id": f"ev_ex{i}", "body_text": f"extra candidate {i} " + "x" * 200,
            "context_prefix": "", "document_id": "doc1", "page_numbers": [10],
        }
        for i in range(10)
    ]
    ctx = {
        "evidence": [parent_row, child_row, other_row, *extra_rows],
        "expansion": {
            "enum_parent_boost": {
                "active": True,
                "extra_fill_ids": [r["evidence_id"] for r in extra_rows],
            },
        },
    }
    out = order_enum_boost_contexts_for_view([ctx], max_extra_chars=1500)
    ids = [r["evidence_id"] for r in out[0]["evidence"]]
    # 父块包含子块全文 -> 子块在视图中去重；父块与其他基线行在前，额外行在后且受 1500 字符与同页 2 行上限约束
    assert ids[0] == "ev_par" and "ev_other_base" in ids
    assert "ev_child_covered" not in ids
    extra_in = [i for i in ids if i.startswith("ev_ex")]
    assert len(extra_in) <= 2
    assert out[0]["evidence"] != ctx["evidence"]
    # 原 context 不被修改
    assert ctx["evidence"][1]["evidence_id"] == "ev_child_covered"
    # 非激活题原样返回同一列表对象内容
    plain = [{"evidence": [other_row], "expansion": {}}]
    assert order_enum_boost_contexts_for_view(plain) == plain
