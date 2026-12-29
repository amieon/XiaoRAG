"""AdaNav ① 搜索范围解耦（specific / local / global + 章节/图表定位）内建单测（纯本地 0 API）。"""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import sys

from PIL import Image
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from online import EvidenceTaskService, build_query_plan
from online.chat import AdaptiveChatEngine
from online.page_labels import explicit_page_scope
from online.planner import PlanGuardrails
from online.search_scope import (
    detect_search_scope, locate_figure_table_anchors, locate_section_anchors,
)


SECURITY = {"classification": "public", "allowed_principals": ["group:dev"]}


# ---------------------------------------------------------------------------
# 1. 纯代码分类器：锚点提取、格式示例剥离、排除项守卫
# ---------------------------------------------------------------------------

def test_detect_scope_global_default_and_chapter_names():
    assert detect_search_scope("Enumerate all chapter names in this document.")["scope"] == "global"
    assert detect_search_scope("List all countries mentioned in this report.")["scope"] == "global"
    assert detect_search_scope("")["scope"] == "global"
    assert detect_search_scope(None)["scope"] == "global"


def test_detect_scope_strips_format_examples():
    q1 = "Which chapters discuss policy? Write your answer like ['Chapter 1', 'Chapter 3']."
    r1 = detect_search_scope(q1)
    assert r1["scope"] == "global" and r1["section_anchors"] == []
    q2 = "List chapter titles (for example, ['Chapter 5', 'Chapter 6']) in the document."
    r2 = detect_search_scope(q2)
    assert r2["scope"] == "global" and r2["section_anchors"] == []
    q3 = 'List the no. of chapters, example ["Chapter 5", "Chapter 6"].'
    assert detect_search_scope(q3)["scope"] == "global"


def test_detect_scope_multi_anchors_and_ranges():
    r1 = detect_search_scope("what are the names of Unit 1 and Unit 2 in Semester 1:quarter 1?")
    assert r1["scope"] == "specific" and r1["kind"] == "section_unit"
    assert [a["code"] for a in r1["section_anchors"]] == ["1", "2"]

    r2 = detect_search_scope("How many quizzes are there in units 4, 5, and 6?")
    assert [a["code"] for a in r2["section_anchors"]] == ["4", "5", "6"]

    r3 = detect_search_scope("For all the examples given in Figure 5 and Figure 6, how many are correct?")
    assert r3["kind"] == "figure_table"
    assert [a["code"] for a in r3["figure_anchors"]] == ["5", "6"]

    r4 = detect_search_scope("What are the compared item with blue color in Table1-1?")
    assert r4["kind"] == "figure_table"
    assert r4["figure_anchors"] == [{"kind": "table", "code": "1-1"}]

    r5 = detect_search_scope("Among figure 1-4, how many figures show more than one breccia gash?")
    assert [a["code"] for a in r5["figure_anchors"]] == ["1", "2", "3", "4"]

    r6 = detect_search_scope("How many strengths and weaknesses are mentioned in Appendix C?")
    assert r6["kind"] == "section_unit" and r6["section_anchors"][0]["code"] == "C"

    # 冠词 a 小写不能被当成 Appendix A 编号
    assert detect_search_scope("Write down the pseudo code from appendix for step 5")["scope"] == "local"


def test_detect_scope_local_and_exclusions():
    r_local = detect_search_scope("In the figure that has a tree shape, what is the name of the branch with the least leafs?")
    assert r_local["scope"] == "local" and r_local["kind"] == "container"

    r_excl = detect_search_scope("How many pictures are used in the chat example figures, excluding the Appendix?")
    assert not (r_excl["scope"] == "local" and "附录" in r_excl["scope_note"])

    r_force = detect_search_scope("In the whole document, how many items appear in the table?")
    assert r_force["scope"] == "global"


def test_explicit_page_scope_word_numbers_and_from_ranges():
    assert explicit_page_scope("How many cars appear on page three?") == [3]
    assert explicit_page_scope("How many people appear on pages three and four?") == [3, 4]
    assert explicit_page_scope("What is the FAX No on page fourteen?") == [14]
    assert explicit_page_scope("List senses according to Page 20") == [20]
    assert explicit_page_scope("How many people from page 19 to page 21?") == [19, 20, 21]
    assert explicit_page_scope("How many figures from Page 3 to Page 10?") == list(range(3, 11))
    assert explicit_page_scope("Starting from page 62, how many pages have figures?") is None
    assert explicit_page_scope("Models on pages 10, 12.5?") is None
    assert explicit_page_scope("Models on pages 10, 11 or 12?") == [10, 11, 12]


# ---------------------------------------------------------------------------
# 2. 锚点定位器：只走标题/图注首行，不碰正文引用，不误中相邻编号
# ---------------------------------------------------------------------------

def _u(uid: str, text: str, *, page: int, tp=None, security=None, quality="pass") -> dict:
    return {
        "schema_version": "retrieval-unit.v1", "unit_id": uid, "document_id": "doc1",
        "parent_id": f"{uid}_parent", "embedding_text": text, "body_text": text,
        "context_prefix": "", "title_path": list(tp) if tp else ["Course"], "clause_path": [],
        "source_refs": [{"block_id": f"b_{uid}", "page_number": page, "page_image_ref": f"pages/{page:04d}.png"}],
        "page_numbers": [page], "security": deepcopy(security or SECURITY),
        "quality_status": quality, "asset_refs": [], "kind": "section",
        "content_hash": f"h_{uid}",
    }


def test_locate_section_anchors_boundaries():
    units = [
        _u("u_toc", "Unit 1 and Unit 8 listed in contents", page=1, tp=["Contents"]),
        _u("u1", "UNIT 1: Introduction to Business", page=2, tp=["Semester 1", "UNIT 1: Introduction to Business"]),
        _u("u1a", "Unit 1 Key Assignments: outcome A", page=3, tp=["Semester 1", "Unit 1 Key Assignments:"]),
        _u("u8", "UNIT 8: Managing Human Resources and Labor Relations", page=6, tp=["Semester 1", "UNIT 8: Managing Human Resources and Labor Relations"]),
        _u("u8a", "Unit 8 Key Assignments: learning outcomes here", page=7, tp=["Semester 1", "Unit 8 Key Assignments:"]),
        _u("u9", "UNIT 9: Marketing", page=8, tp=["Semester 1", "UNIT 9: Marketing"]),
        _u("u10", "UNIT 10: Finance", page=10, tp=["Semester 1", "UNIT 10: Finance"]),
        _u("urev", "Units 1-8 Review Sheet", page=12, tp=["Semester 1", "Units 1-8 Review Sheet"]),
        # 正文里提到 UNIT 8 但标题不是 Unit 8：不应被当成 Unit 8 锚点单元
        _u("ubody", "Students in UNIT 8 must read the syllabus carefully.", page=20, tp=["Semester 1", "Other Notes"]),
    ]
    r8 = locate_section_anchors(units, [{"kind": "unit", "code": "8"}])
    assert r8["pages"] == [6, 7]
    assert set(r8["unit_ids"]) == {"u8", "u8a"}

    r1 = locate_section_anchors(units, [{"kind": "unit", "code": "1"}])
    assert 10 not in r1["pages"] and 12 not in r1["pages"] and 20 not in r1["pages"]
    assert 2 in r1["pages"]


def test_locate_figure_table_anchors_caption_not_reference():
    units = [
        _u("f1", "Figure 3. Architecture of the proposed method with green and red squares", page=5,
           tp=["Results", "Figure 3. Architecture of the proposed method"]),
        _u("f1_body", "Green squares in Figure 3 denote encoders and red squares denote decoders.", page=6,
           tp=["Results", "Discussion"]),
        _u("f31", "Figure 31. Another figure much later in the paper", page=40, tp=["Appendix", "Figure 31. Another figure"]),
        _u("t11", "Table 1-1 Comparison of blue and red items\nColA | ColB", page=9, tp=["Tables", "Table 1-1 Comparison"]),
        _u("c5", "Figure 12. Accuracy chart for top models", page=15, tp=["Experiments"]),
    ]
    r3 = locate_figure_table_anchors(units, [{"kind": "figure", "code": "3"}])
    assert r3["pages"] == [5] and r3["unit_ids"] == ["f1"]

    rt = locate_figure_table_anchors(units, [{"kind": "table", "code": "1-1"}])
    assert rt["pages"] == [9] and rt["unit_ids"] == ["t11"]

    # chart 找不到 "Chart X" 图注时回退到 "Figure X" 图注
    rc = locate_figure_table_anchors(units, [{"kind": "chart", "code": "12"}])
    assert rc["pages"] == [15] and rc["fallback_pages"] == [15]


# ---------------------------------------------------------------------------
# 3. service 与 chat 端到端集成：局部整页包、窄白名单绕过、权限与回退保护
# ---------------------------------------------------------------------------

class _FakeSession:
    def __init__(self, units, *, ordered_ids=None, offsets=None):
        self.units_by_id = {u["unit_id"]: u for u in units}
        self.parents_by_id = {}
        self.local_manifest = {"page_number_offsets": dict(offsets or {})}
        self._ordered_ids = ordered_ids

    def search(self, query, **options):
        allowed = set(options["allowed_unit_ids"])
        pool = self._ordered_ids if self._ordered_ids is not None else sorted(self.units_by_id)
        out = [u for u in pool if u in allowed][:options["top_k"]]
        return [{"unit_id": uid, "mode": "hybrid_rrf", "rank": r, "score": 1.0 / r} for r, uid in enumerate(out, 1)]


def _plan(top_k=4) -> dict:
    return build_query_plan(
        "items", task_type="semantic", document_ids=["doc1"],
        limits={"top_k": top_k, "candidate_k": 20, "context_budget_chars": 20000},
    )


def _svc(units, *, ordered_ids=None, offsets=None, enum_page=True):
    sess = _FakeSession(units, ordered_ids=ordered_ids, offsets=offsets)
    return EvidenceTaskService(
        sess, index_id="idx", accepted_quality_statuses=("pass", "unknown"),
        routing={
            "enum_page_boost": enum_page, "v68_scope_page_lock": True,
            "v68_aligned_page_images": True, "parent_expansion": "off",
        },
    )


def test_service_global_and_local_keep_baseline():
    units = [
        _u("u1", "some body on page 1", page=1),
        _u("u2", "some body on page 2", page=2),
    ]
    svc = _svc(units, ordered_ids=["u1", "u2"])
    g = svc.build_task_context(_plan(), principals={"group:dev"}, question="List all topics in this document.")
    # global 完全不写 search_scope trace
    assert "search_scope" not in g["expansion"]

    l = svc.build_task_context(_plan(), principals={"group:dev"}, question="How many people are in the photo?")
    assert l["expansion"]["search_scope"]["action"] == "keep_baseline"
    assert "enum_page_boost" not in l["expansion"]
    assert "instruction" not in l["expansion"]["search_scope"]


def test_service_page_range_count_soft_priority_with_offset_no_hard_lock():
    units = [
        _u("u_p11", "physical 11 content = printed page 3", page=11),
        _u("u_p3", "physical 3 content = printed page -5", page=3),
    ]
    # offset = printed - physical = 3 - 11 = -8，因此印刷页 3 -> 物理页 11
    svc = _svc(units, ordered_ids=["u_p3", "u_p11"], offsets={"doc1": -8})
    ctx = svc.build_task_context(
        _plan(), principals={"group:dev"},
        question="What was the population on Page 3? Answer in int format.",
    )
    ss = ctx["expansion"]["search_scope"]
    assert ss["action"] == "page_range_soft_priority"
    # 不挂整页包，不硬锁页
    assert "enum_page_boost" not in ctx["expansion"]
    # 只有物理页 11（印刷页 3）的行进入软优先，物理页 3 的行不混入
    by_eid = {r["evidence_id"]: r for r in ctx["evidence"]}
    prio_pages = {by_eid[e]["page_numbers"][0] for e in ss["priority_evidence_ids"]}
    assert prio_pages == {11}
    # append-only 标记：不插队挤掉基线视图行
    assert ss.get("append_only") is True


def test_service_page_object_locator_keeps_baseline_completely():
    units = [
        _u("u_map", "MAP OF CITY POPULATION", page=11, tp=["Maps"]),
        _u("u_tab", "1890 population table: 1862", page=19, tp=["Tables"]),
    ]
    svc = _svc(units, ordered_ids=["u_tab", "u_map"], offsets={"doc1": -8})
    q = "What was the population of the city with the largest font on the map on Page 3 in 1890? Answer in int format"
    ctx = svc.build_task_context(_plan(), principals={"group:dev"}, question=q)
    ss = ctx["expansion"]["search_scope"]
    assert ss["action"] == "keep_baseline_object_locator_page"
    assert "instruction" not in ss
    assert "priority_evidence_ids" not in ss
    assert "enum_page_boost" not in ctx["expansion"]


def test_service_section_unit_count_local_pack_and_permission():
    secret_sec = {"classification": "internal", "allowed_principals": ["group:admin"]}
    units = [
        _u("u6a", "UNIT 8: Managing Human Resources\nSection intro on page 6", page=6,
           tp=["Course", "UNIT 8: Managing Human Resources and Labor Relations"]),
        _u("u6secret", "CONFIDENTIAL_SALARY_SECRET outcome on page 6", page=6,
           tp=["Course", "UNIT 8: Managing Human Resources and Labor Relations"], security=secret_sec),
        _u("u7a", "Unit 8 Key Assignments:\n1. Explain hiring\n2. Explain training", page=7,
           tp=["Course", "Unit 8 Key Assignments:"]),
        _u("u8other", "UNIT 9: Marketing learning outcomes (distractor)", page=8,
           tp=["Course", "UNIT 9: Marketing"]),
    ]
    svc = _svc(units, ordered_ids=["u8other", "u6a"])
    ctx = svc.build_task_context(
        _plan(), principals={"group:dev"},
        question="how many LEARNING OUTCOMES should be ANSWERed in UNIT 8?",
    )
    ss = ctx["expansion"]["search_scope"]
    assert ss["action"] == "local_anchor_page_pack"
    assert ss["anchor_pages"] == [6, 7]
    payload = ctx["expansion"]["enum_page_boost"]
    assert [pg["page_key"][1] for pg in payload["pages"]] == [6, 7]
    assert "scope_locked_pages" not in payload  # 不做硬删基线行的页锁
    # 越权单元的机密文本绝不进入整页包或上下文证据
    for row in payload["extra_evidence"]:
        assert "CONFIDENTIAL_SALARY_SECRET" not in row["body_text"]
    for row in ctx["evidence"]:
        assert "CONFIDENTIAL_SALARY_SECRET" not in (row.get("body_text") or "")


def test_service_unresolved_anchor_falls_back_cleanly():
    units = [_u("u1", "intro page 1", page=1)]
    svc = _svc(units, ordered_ids=["u1"])
    ctx = svc.build_task_context(
        _plan(), principals={"group:dev"},
        question="In Figure 999, how many bars are shown?",
    )
    ss = ctx["expansion"]["search_scope"]
    assert ss["action"] == "fallback_baseline_anchor_unresolved"
    assert "enum_page_boost" not in ctx["expansion"]
    assert "instruction" not in ss
    assert not ss.get("priority_evidence_ids")


# --- chat 端到端 ---

def _prepare_page_root(tmp_path, max_page: int):
    page_root = tmp_path / "parsed_pages"
    doc_dir = page_root / "doc1_dir"
    (doc_dir / "pages").mkdir(parents=True)
    (doc_dir / "results").mkdir(parents=True)
    (doc_dir / "manifest.json").write_text(json.dumps({"document_id": "doc1"}), encoding="utf-8")
    pages_json = []
    for pn in range(1, max_page + 1):
        im = Image.new("RGB", (64, 80), color=(20 + pn * 10, 60, 90))
        im.save(doc_dir / "pages" / f"{pn:04d}.png")
        pages_json.append({"page_no": pn, "height": 1651, "blocks": []})
    (doc_dir / "results" / "document.json").write_text(
        json.dumps({"document_id": "doc1", "pages": pages_json}), encoding="utf-8",
    )
    return page_root


class _NarrowReadyReviewer:
    """第一轮就 ready，且只点名检索上下文第一条（模拟审稿窄白名单漏页）。"""

    def __init__(self):
        self.seen_contexts = []

    def review(self, question, contexts, evidence_view, previous_reviews, *, budget, **kwargs):
        self.seen_contexts.append(deepcopy(contexts))
        rows = [r for c in contexts for r in (c.get("evidence") or [])]
        ids = [rows[0]["evidence_id"]] if rows else []
        return {
            "schema_version": "evidence-review.v1", "status": "ready",
            "reason": "covered", "clarification": "", "query": "",
            "task_type": "semantic", "document_ids": [], "limits": {},
            "answer_evidence_ids": ids, "open_evidence_ids": [],
        }


class _StaticPlanner:
    def plan(self, question, history, *, budget):
        return _plan(top_k=2)


class _CaptureAnswerer:
    max_tokens = 500

    def __init__(self):
        self.views = []
        self.images = []
        self.instructions = []

    def answer(self, question, evidence_view, *, answer_mode, gaps, budget, images=(), extra_instruction=None):
        self.views.append(deepcopy(evidence_view))
        self.images.append(list(images))
        self.instructions.append(extra_instruction or "")
        ids = [r["evidence_id"] for r in evidence_view["evidence"][:2]]
        return {
            "schema_version": "chat-answer.v1", "status": "answered",
            "answer": f"ok [{' '.join(ids)}]" if ids else "none",
            "evidence_ids": ids,
        }


def _make_engine(svc, tmp_path, page_root=None, strict_mode=True):
    ans = _CaptureAnswerer()
    rev = _NarrowReadyReviewer()
    kwargs = {}
    if page_root is not None:
        kwargs.update({
            "vision_asset_root": str(tmp_path / "asset_root"),
            "vision_page_root": str(page_root),
        })
    engine = AdaptiveChatEngine(
        service=svc, principals={"group:dev"},
        planner=_StaticPlanner(), reviewer=rev, answerer=ans,
        guardrails=PlanGuardrails(), max_replan_rounds=1,
        evidence_view_chars=20000, answer_view_filter_mode="strict" if strict_mode else "conservative_append",
        candidate_ledger="off",
        answer_context_page_delivery="off",
        **kwargs,
    )
    return engine, ans, rev


def test_chat_section_unit_count_bypasses_narrow_ready_whitelist(tmp_path):
    # 检索排序第一条是第 7 页的行，审稿 ready 只点名第 7 页；局部整页包必须把第 6 页和第 7 页完整放进回答视图
    units = [
        _u("u6a", "UNIT 8: Managing Human Resources\nChapter 8 body details on page 6", page=6,
           tp=["Course", "UNIT 8: Managing Human Resources and Labor Relations"]),
        _u("u7a", "Unit 8 Key Assignments:\nOutcome 1\nOutcome 2\nOutcome 3", page=7,
           tp=["Course", "Unit 8 Key Assignments:"]),
        _u("u9a", "UNIT 9: Marketing unrelated outcomes A B C D E", page=9,
           tp=["Course", "UNIT 9: Marketing"]),
    ]
    svc = _svc(units, ordered_ids=["u7a", "u6a"])
    engine, ans, rev = _make_engine(svc, tmp_path)
    res = engine.run_turn("how many LEARNING OUTCOMES should be ANSWERed in UNIT 8?", {})

    # 审稿器确实只点名了 1 条
    assert len(rev.seen_contexts[0]) == 1
    pack_pages = {
        r["page_numbers"][0]
        for r in ans.views[0]["evidence"]
        if r.get("derivation") == "enum_page_pack"
    }
    assert pack_pages == {6, 7}
    # 全部 pack evidence_id 都进入合法引用白名单（answer_view_evidence_ids）
    view_ids = set(res["answer_view_evidence_ids"])
    pack_eids = {r["evidence_id"] for r in ans.views[0]["evidence"] if r.get("derivation") == "enum_page_pack"}
    assert pack_eids <= view_ids
    # 范围提醒通过 extra_instruction 传给回答器
    assert "范围限定提醒" in ans.instructions[0] and "Unit 8" in ans.instructions[0]


def test_chat_figure_table_count_attaches_local_pack_and_page_image(tmp_path):
    page_root = _prepare_page_root(tmp_path, 12)
    units = [
        _u("f3", "Figure 3. Icons of animals and plants\n[icon row 1] [icon row 2]", page=5,
           tp=["Results", "Figure 3. Icons of animals and plants"]),
        _u("f4", "Figure 4. Different chart on page 8", page=8,
           tp=["Results", "Figure 4. Different chart on page 8"]),
    ]
    svc = _svc(units, ordered_ids=["f4", "f3"])
    engine, ans, _ = _make_engine(svc, tmp_path, page_root=page_root)
    res = engine.run_turn("In Figure 3, how many different icons are shown?", {})

    pack_pages = {
        r["page_numbers"][0]
        for r in ans.views[0]["evidence"]
        if r.get("derivation") == "enum_page_pack"
    }
    assert pack_pages == {5}
    sent_pages = {
        im["audit"]["page_number"] for im in ans.images[0]
        if im.get("audit", {}).get("source_type") == "page"
    }
    assert 5 in sent_pages and 8 not in sent_pages
    view_ids = set(res["answer_view_evidence_ids"])
    for im in ans.images[0]:
        assert im["audit"]["evidence_id"] in view_ids
    assert "指定图表" in ans.instructions[0]


class _AlwaysNeedMoreReviewer:
    def review(self, question, contexts, evidence_view, previous_reviews, *, budget, **kwargs):
        return {
            "schema_version": "evidence-review.v1", "status": "need_more",
            "reason": "need more", "clarification": "", "query": "more",
            "task_type": "semantic", "document_ids": [], "limits": {},
            "answer_evidence_ids": [], "open_evidence_ids": [],
            "new_evidence_groups": [{
                "group_id": "g_more", "query": question, "required": True,
                "document_ids": [], "depends_on": [], "min_evidence_count": 1,
                "min_document_count": 1, "refill_queries": [],
            }],
        }


def test_chat_page_range_count_non_ready_view_identical_to_global_baseline(tmp_path, monkeypatch):
    import online.service as svc_mod

    units = [
        _u("u16", "mobile phone on page 16 once", page=16),
        _u("u18", "mobile phone on page 18 twice", page=18),
        _u("u1", "other page 1 mobile phone ads", page=1),
        _u("u2", "other page 2 stuff", page=2),
    ]
    svc = _svc(units, ordered_ids=["u1", "u2", "u16", "u18"])
    q = "How many times does mobile phone appear on pages 16 and 18?"

    # 非 ready（补检预算耗尽）时，page_range 软优先不得改变最终视图行集合与顺序
    engine_b, _, _ = _make_engine(svc, tmp_path, strict_mode=False)
    engine_b.reviewer = _AlwaysNeedMoreReviewer()
    res_b = engine_b.run_turn(q, {})

    monkeypatch.setattr(svc_mod, "detect_search_scope", lambda _q: {
        "schema_version": "search-scope.v1", "scope": "global", "kind": "global_default",
        "pages": [], "section_anchors": [], "figure_anchors": [], "scope_note": "",
    })
    engine_a, _, _ = _make_engine(svc, tmp_path, strict_mode=False)
    engine_a.reviewer = _AlwaysNeedMoreReviewer()
    res_a = engine_a.run_turn(q, {})

    assert res_b["answer_view_evidence_ids"] == res_a["answer_view_evidence_ids"]


def test_chat_global_list_answer_input_unchanged(tmp_path):
    # global 题：不带任何范围提醒，也不注入额外 search_scope trace
    units = [
        _u("u1", "country list page 1: Alpha, Beta", page=1, tp=["Survey", "Results"]),
        _u("u2", "country list page 2: Gamma", page=2, tp=["Survey", "Results"]),
    ]
    svc = _svc(units, ordered_ids=["u1", "u2"])
    engine, ans, _ = _make_engine(svc, tmp_path)
    res = engine.run_turn("List all countries mentioned in the surveys of this report.", {})
    for c in res["task_contexts"]:
        assert "search_scope" not in (c.get("expansion") or {})
    assert all("范围限定提醒" not in s and "页码范围提醒" not in s for s in ans.instructions)
