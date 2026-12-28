"""v6.7 kNN 页序扩展 + 最终视图整页原子装填测试（0 API）。"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "eval"))

from online import EvidenceTaskService, build_query_plan
from online.chat import AdaptiveChatEngine
from online.context_views import build_enum_page_view, evidence_prompt_view
from online.planner import PlanGuardrails

import run_holdout100 as hrun
from enum_pack_eval_common import build_pack_run_args


SECURITY = {"classification": "internal", "allowed_principals": ["group:dev"]}


def _unit(uid, text, *, page=1, security=None, quality="pass", doc_id="doc1"):
    return {
        "schema_version": "retrieval-unit.v1", "unit_id": uid, "document_id": doc_id,
        "parent_id": f"{uid}_parent", "embedding_text": text, "body_text": text,
        "context_prefix": "Chapter A", "title_path": ["Chapter A"], "clause_path": [],
        "source_refs": [{"block_id": f"b_{uid}", "page_number": page}],
        "page_numbers": [page], "security": deepcopy(security or SECURITY),
        "quality_status": quality, "asset_refs": [], "kind": "section",
        "content_hash": f"h_{uid}",
    }


class _FakeSession:
    def __init__(self, units, *, ordered_ids=None, vec_map=None):
        self.units_by_id = {u["unit_id"]: u for u in units}
        self.parents_by_id = {}
        self.local_manifest = {"page_number_offsets": {}}
        self._ordered_ids = ordered_ids
        self.calls = []
        if vec_map is not None:
            self.embedding_unit_ids = list(vec_map.keys())
            self.embeddings = np.array([vec_map[u] for u in self.embedding_unit_ids], dtype=np.float32)

    def search(self, query, **options):
        self.calls.append((query, deepcopy(options)))
        allowed = set(options["allowed_unit_ids"])
        top_k = options["top_k"]
        pool = self._ordered_ids if self._ordered_ids is not None else sorted(self.units_by_id)
        seq = [u for u in pool if u in allowed]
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


class _StaticPlanner:
    def plan(self, question, history, *, budget):
        return _plan(top_k=10, candidate_k=50)


class _ReadyOnlyFirstReviewer:
    """审稿 ready 且只点名第一条证据（最苛刻的视图白名单截断场景）。"""
    def review(self, question, contexts, evidence_view, previous_reviews, *, budget):
        first_id = contexts[-1]["evidence"][0]["evidence_id"]
        return {
            "schema_version": "evidence-review.v1", "status": "ready", "reason": "found some",
            "clarification": "", "query": "", "task_type": "semantic", "document_ids": [],
            "new_evidence_groups": [], "limits": {}, "answer_evidence_ids": [first_id],
            "open_evidence_ids": [],
        }


class _ViewCaptureAnswerer:
    max_tokens = 500

    def __init__(self):
        self.views = []

    def answer(self, question, evidence_view, *, answer_mode, gaps, budget, images=(), extra_instruction=None):
        self.views.append(deepcopy(evidence_view))
        ids = [evidence_view["evidence"][0]["evidence_id"]] if evidence_view.get("evidence") else []
        return {
            "schema_version": "chat-answer.v1", "status": "answered",
            "answer": f"done [{ids[0]}]" if ids else "done",
            "evidence_ids": ids,
        }


def _multi_page_session(*, with_vecs=True):
    units = [
        _unit("u_p1_a", "Intro section describing the topic", page=1),
        _unit("u_p2_a", "County list part one Alpha County", page=2),
        _unit("u_p2_b", "County list part two Beta County", page=2),
        _unit("u_p2_c", "County list part three Gamma County", page=2),
        _unit("u_p3_secret", "Secret County must never leak", page=3,
              security={"classification": "internal", "allowed_principals": ["group:other"]}),
        _unit("u_p3_fail", "Failed OCR County", page=3, quality="fail"),
        _unit("u_p4_a", "Delta County found by semantic neighbor", page=4),
        _unit("u_p4_b", "Epsilon County on same neighbor page", page=4),
    ]
    vec_map = {
        "u_p1_a": [1.0, 0.0],
        "u_p2_a": [0.8, 0.2], "u_p2_b": [0.8, 0.2], "u_p2_c": [0.8, 0.2],
        "u_p3_secret": [0.0, 1.0], "u_p3_fail": [0.0, 1.0],
        "u_p4_a": [0.99, 0.01], "u_p4_b": [0.99, 0.01],
    }
    return _FakeSession(
        units, ordered_ids=["u_p1_a"], vec_map=(vec_map if with_vecs else None),
    )


def _make_service(*, enabled=True, **extra_routing):
    routing = {"enum_page_boost": enabled, "context_pool_mode": "content_first", "parent_expansion": "off"}
    routing.update(extra_routing)
    return EvidenceTaskService(
        _multi_page_session(), index_id="sha256:enum_page_test",
        accepted_quality_statuses=("pass", "unknown"), routing=routing,
    )


# ---------------------------------------------------------------------------
# 参数校验与默认关闭隔离
# ---------------------------------------------------------------------------

def test_param_validation_and_defaults():
    sess = _multi_page_session()
    svc = EvidenceTaskService(sess, index_id="idx", accepted_quality_statuses=("pass",))
    assert svc.enum_page_boost is False
    assert svc.enum_page_view_chars == 40000

    with pytest.raises(ValueError):
        EvidenceTaskService(sess, index_id="idx", routing={"enum_page_boost": "on"})
    with pytest.raises(ValueError):
        EvidenceTaskService(sess, index_id="idx", routing={"enum_page_view_chars": 100})
    with pytest.raises(ValueError):
        EvidenceTaskService(sess, index_id="idx", routing={"enum_page_max_pages": 0})


def test_default_off_emits_no_payload_and_preserves_v66_context():
    sess1 = _multi_page_session()
    sess2 = _multi_page_session()
    svc_default = EvidenceTaskService(sess1, index_id="idx", accepted_quality_statuses=("pass", "unknown"))
    svc_explicit_off = EvidenceTaskService(
        sess2, index_id="idx", accepted_quality_statuses=("pass", "unknown"),
        routing={"enum_page_boost": False},
    )
    q = "List all counties mentioned in the document"
    ctx1 = svc_default.build_task_context(_plan(), principals={"group:dev"}, question=q)
    ctx2 = svc_explicit_off.build_task_context(_plan(), principals={"group:dev"}, question=q)
    assert "enum_page_boost" not in ctx1["expansion"]
    assert "enum_page_boost" not in ctx2["expansion"]
    assert ctx1["evidence"] == ctx2["evidence"]
    assert ctx1["status"] == ctx2["status"]


def test_non_enum_intent_does_not_activate():
    svc = _make_service(enabled=True)
    ctx = svc.build_task_context(
        _plan(), principals={"group:dev"}, question="What color is the cover page?",
    )
    assert "enum_page_boost" not in ctx["expansion"]


# ---------------------------------------------------------------------------
# kNN 页序与权限/质量门禁
# ---------------------------------------------------------------------------

def test_knn_expands_pages_and_respects_permission_and_quality():
    svc = _make_service(enabled=True)
    ctx = svc.build_task_context(
        _plan(), principals={"group:dev"}, question="List all counties mentioned in the document",
    )
    ep = ctx["expansion"].get("enum_page_boost")
    assert ep is not None and ep["active"] is True

    page_keys = [tuple(p["page_key"]) for p in ep["pages"]]
    assert ("doc1", 1) in page_keys
    assert ("doc1", 2) in page_keys
    assert ("doc1", 4) in page_keys  # kNN 把第 4 页补进来了（基线只搜到第 1 页）

    # 第 2 页必须包含全部 3 个允许块，不能缺块
    p2_entry = next(p for p in ep["pages"] if p["page_key"] == ["doc1", 2])
    assert set(p2_entry["unit_ids"]) == {"u_p2_a", "u_p2_b", "u_p2_c"}

    packed = set().union(*(set(r.get("packed_unit_ids") or []) for r in ep["extra_evidence"]))
    assert "u_p3_secret" not in packed  # 权限不符绝不放行
    assert "u_p3_fail" not in packed    # 质量 fail 绝不放行
    assert "u_p4_a" in packed and "u_p4_b" in packed
    assert all("Secret County" not in r["body_text"] for r in ep["extra_evidence"])


def test_knn_degrades_gracefully_without_local_embeddings():
    sess = _multi_page_session(with_vecs=False)
    svc = EvidenceTaskService(
        sess, index_id="idx", accepted_quality_statuses=("pass", "unknown"),
        routing={"enum_page_boost": True, "parent_expansion": "off"},
    )
    ctx = svc.build_task_context(
        _plan(), principals={"group:dev"}, question="List all counties mentioned",
    )
    ep = ctx["expansion"].get("enum_page_boost")
    assert ep is not None and ep["active"] is True
    assert [tuple(p["page_key"]) for p in ep["pages"]] == [("doc1", 1)]


def test_cross_page_unit_included_in_every_covered_page():
    units = [
        _unit("u_p1", "Page one anchor", page=1),
        _unit("u_cross", "Cross-page table row continued", page=2),
    ]
    # 把跨页块改成同时覆盖第 2、3 页
    units[1]["page_numbers"] = [2, 3]
    sess = _FakeSession(units, ordered_ids=["u_p1", "u_cross"])
    svc = EvidenceTaskService(
        sess, index_id="idx", accepted_quality_statuses=("pass", "unknown"),
        routing={"enum_page_boost": True, "parent_expansion": "off"},
    )
    ctx = svc.build_task_context(
        _plan(), principals={"group:dev"}, question="List all items",
    )
    ep = ctx["expansion"]["enum_page_boost"]
    pages_map = {tuple(p["page_key"]): p["unit_ids"] for p in ep["pages"]}
    assert ("doc1", 2) in pages_map and ("doc1", 3) in pages_map
    assert "u_cross" in pages_map[("doc1", 2)]
    assert "u_cross" in pages_map[("doc1", 3)]  # 第 3 页组装整页时绝不能漏掉跨页块


def test_enum_page_intent_which_plural_but_not_dual_how_many():
    from online.service import enum_page_question_intent
    assert enum_page_question_intent("Which figures include line plots in the paper?") == "list"
    assert enum_page_question_intent("Which pages contain the summary table?") == "list"
    assert enum_page_question_intent("List all counties mentioned in the report") == "list"
    # 问两个独立数值百分比的题不是开放清单枚举，保持不激活以免引入无关整页
    assert enum_page_question_intent("How many % of people think A and how many % think B?") is None
    # count 计数题不触发整页扩展（保护 v6.6 笔记本在计数题上的 70%+ 成绩）
    assert enum_page_question_intent("How many counties are mentioned in the document?") is None


def test_service_count_intent_does_not_activate_page_boost():
    svc = _make_service(enabled=True)
    ctx = svc.build_task_context(
        _plan(), principals={"group:dev"},
        question="How many counties are mentioned in the document?",
    )
    assert "enum_page_boost" not in ctx["expansion"]


# ---------------------------------------------------------------------------
# 视图层整页原子装填
# ---------------------------------------------------------------------------

def _to_service_row(u):
    return {
        "evidence_id": f"ev_{u['unit_id']}", "document_id": u["document_id"],
        "unit_id": u["unit_id"], "source_unit_id": u["unit_id"], "parent_id": u["parent_id"],
        "record_type": "text", "body_text": u["body_text"], "context_prefix": "",
        "title_path": [], "page_numbers": u["page_numbers"], "source_refs": u["source_refs"],
        "quality_status": "pass", "evidence_source": "knowledge_units", "retrieval": {"mode": "hybrid_rrf", "rank": 1},
    }


def _real_page_cost(rows):
    # 用线上视图函数自身核算一组行全部装入时的真实字符开销，避免测试与生产计费口径漂移。
    return evidence_prompt_view([{"evidence": rows}], max_chars=1000000)["used_chars"]


def test_view_atomic_page_packing_never_emits_half_page_and_keeps_adjacency():
    rows_p1 = [_to_service_row(_unit("a1", "Alpha", page=1)), _to_service_row(_unit("a2", "Beta", page=1))]
    rows_p2 = [_to_service_row(_unit(f"b{i}", "Long block " + "x" * 500, page=2)) for i in range(4)]
    rows_p3 = [_to_service_row(_unit("c1", "Gamma", page=3)), _to_service_row(_unit("c2", "Delta", page=3))]
    all_rows = rows_p1 + rows_p2 + rows_p3
    cost_p1 = _real_page_cost(rows_p1)
    cost_p3 = _real_page_cost(rows_p3)
    budget = cost_p1 + cost_p3 + 10  # 足够装第 1、3 页，但装不下第 2 页

    pages = [
        {"page_key": ["doc1", 1], "unit_ids": ["a1", "a2"]},
        {"page_key": ["doc1", 2], "unit_ids": [r["unit_id"] for r in rows_p2]},
        {"page_key": ["doc1", 3], "unit_ids": ["c1", "c2"]},
    ]
    view = build_enum_page_view([{"evidence": all_rows}], pages, max_chars=budget)
    got_uids = [r["unit_id"] for r in view["evidence"]]
    assert got_uids == ["a1", "a2", "c1", "c2"], f"unexpected page packing result: {got_uids}"
    assert view["used_chars"] <= budget
    assert view["limit_chars"] == budget


def test_view_preserve_ids_keeps_asset_rows_first():
    r_text1 = _to_service_row(_unit("t1", "Body text", page=2))
    r_text2 = _to_service_row(_unit("t2", "More body", page=2))
    r_img = {
        **_to_service_row(_unit("img1", "chart image caption", page=5)),
        "record_type": "asset", "asset_refs": [{"file": {"path": "a.png", "sha256": "x"}}],
    }
    view = build_enum_page_view(
        [{"evidence": [r_text1, r_text2, r_img]}],
        [{"page_key": ["doc1", 2], "unit_ids": ["t1", "t2"]}],
        max_chars=20000, preserve_ids=[r_img["evidence_id"]],
    )
    assert view["evidence"][0]["evidence_id"] == r_img["evidence_id"]
    assert [r["unit_id"] for r in view["evidence"][1:]] == ["t1", "t2"]


# ---------------------------------------------------------------------------
# chat 端到端集成：审稿 ready 严格白名单下整页存活，off 时与 v6.6 完全一致
# ---------------------------------------------------------------------------

def test_chat_v67_survives_strict_ready_whitelist_and_records_observable_context():
    svc = _make_service(enabled=True, enum_page_view_chars=40000)
    ans = _ViewCaptureAnswerer()
    engine = AdaptiveChatEngine(
        service=svc, principals={"group:dev"},
        planner=_StaticPlanner(), reviewer=_ReadyOnlyFirstReviewer(), answerer=ans,
        guardrails=PlanGuardrails(), max_replan_rounds=0,
        evidence_view_chars=20000, answer_view_filter_mode="strict",
        evidence_pool_mode="content_first",
    )
    res = engine.run_turn("List all counties mentioned in the document", {})
    assert res["status"] in ("answered", "partial")
    view_texts = [r.get("text") or "" for r in ans.views[0]["evidence"]]
    # 第 2 页被合成一条连续整页文本（Alpha/Beta/Gamma 在同一条里且顺序正确），审稿只点 1 条也挡不住
    p2_rows = [t for t in view_texts if "Alpha County" in t and "Gamma County" in t]
    assert len(p2_rows) == 1, f"expected one packed page2 row, got {len(p2_rows)}"
    assert p2_rows[0].index("Alpha County") < p2_rows[0].index("Beta County") < p2_rows[0].index("Gamma County")
    # 第 4 页整页也在（kNN 扩展页）
    p4_rows = [t for t in view_texts if "Delta County" in t and "Epsilon County" in t]
    assert len(p4_rows) == 1
    # 越权与质量 fail 内容绝不进视图
    assert all("Secret County" not in t for t in view_texts)
    assert all("Failed OCR County" not in t for t in view_texts)

    # runner 的 _context_observations 能从 task_contexts 反查到所有 answer_view_evidence_ids
    known_in_ctx = {
        r["evidence_id"]
        for c in res["task_contexts"] for r in c.get("evidence", [])
    }
    for eid in res["answer_view_evidence_ids"]:
        assert eid in known_in_ctx
    ep_trace = res["answer_view_filter"].get("enum_page_boost")
    assert ep_trace and ep_trace["applied"] is True and ep_trace["view_chars"] == 40000


def test_chat_engine_v67_off_matches_disabled_behavior_exactly():
    views = []
    ctx_counts = []
    for enabled in (False, False):
        svc = _make_service(enabled=enabled)
        ans = _ViewCaptureAnswerer()
        engine = AdaptiveChatEngine(
            service=svc, principals={"group:dev"},
            planner=_StaticPlanner(), reviewer=_ReadyOnlyFirstReviewer(), answerer=ans,
            guardrails=PlanGuardrails(), max_replan_rounds=0,
            evidence_view_chars=20000, answer_view_filter_mode="strict",
            evidence_pool_mode="content_first",
        )
        res = engine.run_turn("List all counties mentioned in the document", {})
        views.append([r["evidence_id"] for r in ans.views[0]["evidence"]])
        ctx_counts.append(len(res["task_contexts"]))
        assert "enum_page_boost" not in res["answer_view_filter"]
    assert views[0] == views[1] and ctx_counts[0] == ctx_counts[1]


# ---------------------------------------------------------------------------
# 跑批脚本对称性：v6.6 与 v6.7 只差 --enum-page-boost 开关
# ---------------------------------------------------------------------------

def test_v66_and_v67_scripts_differ_only_in_enum_page_boost_flag(tmp_path):
    common = dict(
        tasks=Path("t.jsonl"), task_manifest=Path("m.json"), run_dir=tmp_path / "run", resume=False,
    )
    a66 = build_pack_run_args(version="v66", **common)
    a67 = build_pack_run_args(version="v67", **common)
    i6 = a66.index("--enum-page-boost")
    i7 = a67.index("--enum-page-boost")
    assert a66[i6 + 1] == "off" and a67[i7 + 1] == "on"
    assert a66[:i6] + a66[i6 + 2:] == a67[:i7] + a67[i7 + 2:]

    # 默认 build_holdout_run_args 也不开 v6.7（保护已有子集脚本等调用方保持纯 v6.6）
    default_args = hrun.build_holdout_run_args(
        tasks=Path("t.jsonl"), task_manifest=Path("m.json"), index_dir=Path("idx"),
        run_dir=tmp_path / "d", vision_page_root=Path("vis"), arm="improved",
    )
    assert default_args[default_args.index("--enum-page-boost") + 1] == "off"
