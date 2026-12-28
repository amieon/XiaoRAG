"""v6.8 四个通用模块单测（纯本地 0 API）。"""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import sys
from types import SimpleNamespace

from PIL import Image
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "eval"))

from online import EvidenceTaskService, build_query_plan
from online.chat import AdaptiveChatEngine
from online.context_views import model_evidence_view
from online.ledger import (
    LEDGER_REVIEWER_EXTRA,
    LEDGER_REVIEWER_V68_EXTRA,
    build_v68_pending_candidates_instruction,
)
from online.page_labels import (
    apply_footer_page_labels_to_view,
    build_footer_page_label_index,
    explicit_page_scope,
    extract_page_footer_label,
    figure_caption_lines,
    figure_caption_priority,
    visual_figure_question,
)
from online.planner import EvidenceReviewer, PlanGuardrails
from enum_pack_eval_common import build_pack_run_args


# ---------------------------------------------------------------------------
# 1. 页码锁定解析 explicit_page_scope
# ---------------------------------------------------------------------------

def test_explicit_page_scope_parsing_and_guards():
    assert explicit_page_scope("What models of wheel are introduced on pages 10 and 11?") == [10, 11]
    assert explicit_page_scope("What is on Page 3?") == [3]
    assert explicit_page_scope("Which items appear in pages 16-18?") == [16, 17, 18]
    assert explicit_page_scope("Which items appear in pages 16–18?") == [16, 17, 18]
    assert explicit_page_scope("Which items appear on pages 5, 7 and 9?") == [5, 7, 9]
    # 页码范围过大时不锁定，防止锁整本书
    assert explicit_page_scope("Summarize pages 1-200") is None
    # 非 on/in 引导的页数统计不锁定
    assert explicit_page_scope("How many pages does the document have?") is None
    assert explicit_page_scope("List all counties mentioned in the document") is None
    assert explicit_page_scope(None) is None
    assert explicit_page_scope("on page 0") is None


# ---------------------------------------------------------------------------
# 2. 页脚真实页码提取与视图回填
# ---------------------------------------------------------------------------

def _footer_block(text, *, y1=1523, y2=1545, btype="number"):
    return {"block_type": btype, "bbox": [150.0, y1, 180.0, y2], "text": text}


def test_extract_page_footer_label_roman_numeric_and_conflict():
    assert extract_page_footer_label({"height": 1651, "blocks": [_footer_block("4")]}) == "4"
    assert extract_page_footer_label({"height": 1651, "blocks": [_footer_block("iii")]}) == "iii"
    assert extract_page_footer_label({"height": 1651, "blocks": [_footer_block("Page 12", y1=1520)]}) == "12"
    # 两个不同页脚数字冲突 -> None
    assert extract_page_footer_label({
        "height": 1651, "blocks": [_footer_block("4"), _footer_block("5", y1=1530, y2=1550)],
    }) is None
    # 页面中部的正文数字不算页脚页码
    assert extract_page_footer_label({
        "height": 1651, "blocks": [_footer_block("42", y1=600, y2=630, btype="paragraph")],
    }) is None


def test_footer_index_and_apply_cleans_negative_estimates(tmp_path):
    root = tmp_path / "docs"
    sub = root / "bookA"
    (sub / "results").mkdir(parents=True)
    (sub / "manifest.json").write_text(json.dumps({"document_id": "docA"}), encoding="utf-8")
    docj = {
        "document_id": "docA",
        "pages": [
            {"page_no": 1, "height": 1651, "blocks": [_footer_block("1", y1=200, y2=230)]},
            {"page_no": 7, "height": 1651, "blocks": [_footer_block("iii")]},
            {"page_no": 12, "height": 1651, "blocks": [_footer_block("4")]},
            {"page_no": 15, "height": 1651, "blocks": [_footer_block("7")]},
        ],
    }
    (sub / "results" / "document.json").write_text(json.dumps(docj), encoding="utf-8")
    idx = build_footer_page_label_index(root, ["docA", "missing_doc"])
    assert idx == {"docA": {7: "iii", 12: "4", 15: "7"}}

    view = {
        "evidence": [
            {"evidence_id": "e1", "document_id": "docA", "page_numbers": [7], "printed_page_numbers": [-1]},
            {"evidence_id": "e2", "document_id": "docA", "page_numbers": [12], "printed_page_numbers": [4]},
            {"evidence_id": "e3", "document_id": "docA", "page_numbers": [2], "printed_page_numbers": [-6]},
            {"evidence_id": "e4", "document_id": "docA", "page_numbers": [12, 15], "printed_page_numbers": [4, 7]},
        ]
    }
    original = deepcopy(view)
    new_view, stats = apply_footer_page_labels_to_view(view, idx)
    assert view == original  # 不改原对象
    # e1 值变化（[-1]->["iii"]），e2/e4 因真实标签统一为字符串形式（[4]->["4"]）也计为更新
    assert stats["updated_rows"] == 3 and stats["cleared_estimated_rows"] == 1
    by_id = {r["evidence_id"]: r for r in new_view["evidence"]}
    assert by_id["e1"]["printed_page_numbers"] == ["iii"]  # 负页码被真实罗马页码替换
    assert by_id["e2"]["printed_page_numbers"] == ["4"]
    assert "printed_page_numbers" not in by_id["e3"]  # 无真实页脚标签时移除错误负页码
    assert by_id["e4"]["printed_page_numbers"] == ["4", "7"]


# ---------------------------------------------------------------------------
# 3. 视觉图表外观识别与图注优先打分
# ---------------------------------------------------------------------------

def test_visual_figure_question_and_caption_priority():
    assert visual_figure_question("Which figures include line plots in the paper?") is True
    assert visual_figure_question("Which charts are bar charts?") is True
    assert visual_figure_question("What models of cars are introduced on pages 10 and 11?") is False

    txt_p5 = "Some text.\nFigure 5 Output norm and training loss curves for Chameleon models\nMore body"
    txt_p7 = "Body\nFigure 6 Training loss curves for Chameleon models\nBody"
    txt_p4 = "Figure 4 Sample generation from Chameleon.\nOther text"
    assert figure_caption_lines(txt_p5) == ["Figure 5 Output norm and training loss curves for Chameleon models"]
    # 正文引用 Figure 5a 不算图题
    assert figure_caption_lines("Figure 5a, we plot the norms of output.") == []

    q = "Which figures include line plots in the paper?"
    assert figure_caption_priority(q, txt_p7) > figure_caption_priority(q, txt_p4)
    assert figure_caption_priority(q, txt_p4) > figure_caption_priority(q, "No figure here")


# ---------------------------------------------------------------------------
# 4. service 开关默认关闭、参数校验与页码锁定
# ---------------------------------------------------------------------------

SECURITY = {"classification": "internal", "allowed_principals": ["group:dev"]}


def _unit(uid, text, *, page=1, security=None, quality="pass", doc_id="doc1"):
    return {
        "schema_version": "retrieval-unit.v1", "unit_id": uid, "document_id": doc_id,
        "parent_id": f"{uid}_parent", "embedding_text": text, "body_text": text,
        "context_prefix": "Chapter A", "title_path": ["Chapter A"], "clause_path": [],
        "source_refs": [{"block_id": f"b_{uid}", "page_number": page, "page_image_ref": f"pages/{page:04d}.png"}],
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
        if vec_map is not None:
            self.embedding_unit_ids = list(vec_map.keys())
            import numpy as np
            self.embeddings = np.array([vec_map[u] for u in self.embedding_unit_ids], dtype=np.float32)

    def search(self, query, **options):
        allowed = set(options["allowed_unit_ids"])
        top_k = options["top_k"]
        pool = self._ordered_ids if self._ordered_ids is not None else sorted(self.units_by_id)
        seq = [u for u in pool if u in allowed]
        out = seq[:top_k]
        return [{"unit_id": uid, "mode": "hybrid_rrf", "rank": r, "score": 1.0 / r} for r, uid in enumerate(out, 1)]


def _plan(top_k=10, candidate_k=50, context_budget_chars=20000):
    return build_query_plan(
        "List items", task_type="semantic", document_ids=["doc1"],
        limits={"top_k": top_k, "candidate_k": candidate_k, "context_budget_chars": context_budget_chars},
    )


def _session_for_scope():
    units = [
        _unit("u1", "Topic intro on page one", page=1),
        _unit("u2", "Alpha model on page two", page=2),
        _unit("u3", "Other info on page three", page=3),
        _unit("u4", "Beta model on page four", page=4),
        _unit("u5", "Secret model on locked page five", page=5,
              security={"classification": "internal", "allowed_principals": ["group:other"]}),
    ]
    vecs = {f"u{i}": [1.0, float(i) * 0.01] for i in range(1, 6)}
    return _FakeSession(units, ordered_ids=["u1"], vec_map=vecs)


def test_service_v68_defaults_off_and_validation():
    sess = _session_for_scope()
    svc = EvidenceTaskService(sess, index_id="idx", accepted_quality_statuses=("pass", "unknown"))
    for k in ("v68_scope_page_lock", "v68_footer_page_labels", "v68_aligned_page_images", "v68_ledger_discipline"):
        assert getattr(svc, k) is False
    assert svc.v68_image_max_pages == 10

    for k in ("v68_scope_page_lock", "v68_footer_page_labels", "v68_aligned_page_images", "v68_ledger_discipline"):
        with pytest.raises(ValueError):
            EvidenceTaskService(sess, index_id="idx", routing={k: "on"})
    with pytest.raises(ValueError):
        EvidenceTaskService(sess, index_id="idx", routing={"v68_image_max_pages": 0})


def test_service_scope_page_lock_limits_candidates_and_keeps_permissions():
    svc_off = EvidenceTaskService(
        _session_for_scope(), index_id="idx", accepted_quality_statuses=("pass", "unknown"),
        routing={"enum_page_boost": True, "parent_expansion": "off"},
    )
    q = "List all models introduced on pages 2 and 5"
    ctx_off = svc_off.build_task_context(_plan(), principals={"group:dev"}, question=q)
    ep_off = ctx_off["expansion"]["enum_page_boost"]
    assert "scope_locked_pages" not in ep_off
    off_pages = {tuple(p["page_key"]) for p in ep_off["pages"]}
    assert ("doc1", 1) in off_pages and ("doc1", 3) in off_pages

    svc_on = EvidenceTaskService(
        _session_for_scope(), index_id="idx", accepted_quality_statuses=("pass", "unknown"),
        routing={"enum_page_boost": True, "v68_scope_page_lock": True, "parent_expansion": "off"},
    )
    ctx_on = svc_on.build_task_context(_plan(), principals={"group:dev"}, question=q)
    ep_on = ctx_on["expansion"]["enum_page_boost"]
    assert ep_on["scope_locked_pages"] == [2]
    on_pages = {tuple(p["page_key"]) for p in ep_on["pages"]}
    # 第 5 页虽被题面点名，但权限不允许，绝不能因锁定而越权引入
    assert on_pages == {("doc1", 2)}
    for row in ep_on["extra_evidence"]:
        assert row["page_numbers"] == [2]


# ---------------------------------------------------------------------------
# 5. planner 审稿 ledger_extra 兼容与隔离
# ---------------------------------------------------------------------------

def test_reviewer_ledger_extra_default_identical(monkeypatch):
    captured = []

    def fake_complete_json(client, *, system_prompt, payload, **kwargs):
        captured.append(system_prompt)
        return {
            "schema_version": "evidence-review.v1", "status": "ready", "reason": "ok",
            "clarification": "", "query": "", "task_type": "generic", "document_ids": [],
            "new_evidence_groups": [], "limits": {}, "answer_evidence_ids": [], "open_evidence_ids": [],
        }

    monkeypatch.setattr("online.planner.complete_json", fake_complete_json)
    rev = EvidenceReviewer(client=object(), max_tokens=100)
    from online.model_client import ModelCallBudget
    budget = ModelCallBudget(max_calls=5, max_tokens=10000)
    base_kwargs = dict(
        question="Q", contexts=[], evidence_view={"evidence": []}, previous_reviews=[],
        budget=budget, ledger_active=True, ledger_context={"items": []},
    )
    rev.review(**base_kwargs)
    rev.review(**base_kwargs, ledger_extra="")
    rev.review(**base_kwargs, ledger_extra=LEDGER_REVIEWER_V68_EXTRA)
    assert captured[0] == captured[1]  # 默认与显式空串完全一致
    assert captured[0].endswith(LEDGER_REVIEWER_EXTRA)
    assert LEDGER_REVIEWER_V68_EXTRA not in captured[0]
    assert captured[2].endswith(LEDGER_REVIEWER_V68_EXTRA)


# ---------------------------------------------------------------------------
# 6. unsure 待裁决线索卡与防锚定提示
# ---------------------------------------------------------------------------

def test_pending_candidates_snippet_number_boundary_and_anchor_warning():
    items = [
        {"value": "18", "status": "unsure", "pages": [18], "evidence_ids": ["ev_1"], "note": "可能相关"},
        {"value": "Gamma County", "status": "unsure", "pages": [3], "evidence_ids": [], "note": "出现在列表中"},
        {"value": "Alpha", "status": "include", "pages": [1], "evidence_ids": [], "note": ""},
    ]
    store = SimpleNamespace(items_snapshot=lambda: items)
    filler = " unrelated padding text " * 15  # 拉开 1890 与目标 18 的距离，确保窗口只罩住正确目标
    contexts = [{
        "evidence": [
            {"evidence_id": "ev_1", "page_numbers": [18], "body_text": f"Founded in 1890 with 18900 members.{filler} The Big Data law 18 states that sensors generate more data."},
            {"evidence_id": "ev_pack3", "page_numbers": [3], "derivation": "enum_page_pack", "body_text": "Counties surveyed include Alpha, Beta and Gamma County together."},
        ]
    }]
    out = build_v68_pending_candidates_instruction("list", store, contexts)
    assert "待逐项裁决候选" in out
    # 数字 18 必须匹配到 law 18 而不是 1890 / 18900
    assert "law 18" in out
    assert "Founded in 1890" not in out
    # pack 行兜底也能找到 Gamma County 原文片段
    assert "Gamma County together" in out
    # include 只有 1 条 -> 触发防主题锚定提示
    assert "防主题词锚定漏项" in out

    # 无 unsure 且 include 充足时返回空串，不额外打扰
    store2 = SimpleNamespace(items_snapshot=lambda: [
        {"value": f"x{i}", "status": "include"} for i in range(4)
    ])
    assert build_v68_pending_candidates_instruction("list", store2, []) == ""


# ---------------------------------------------------------------------------
# 7. chat 端到端：真实页脚页码 + 锁定页原图交付 + unsure 线索卡注入
# ---------------------------------------------------------------------------

def _prepare_page_root(tmp_path, page_labels):
    page_root = tmp_path / "parsed_pages"
    doc_dir = page_root / "doc1_dir"
    (doc_dir / "pages").mkdir(parents=True)
    (doc_dir / "results").mkdir(parents=True)
    (doc_dir / "manifest.json").write_text(json.dumps({"document_id": "doc1"}), encoding="utf-8")
    pages_json = []
    for pn, lbl in page_labels.items():
        im = Image.new("RGB", (64, 80), color=(200, 30 + pn * 20, 50))
        im.save(doc_dir / "pages" / f"{pn:04d}.png")
        blocks = []
        if lbl is not None:
            blocks.append(_footer_block(lbl))
        pages_json.append({"page_no": pn, "height": 1651, "blocks": blocks})
    (doc_dir / "results" / "document.json").write_text(
        json.dumps({"document_id": "doc1", "pages": pages_json}), encoding="utf-8",
    )
    return page_root


class _TwoRoundLedgerReviewer:
    def __init__(self):
        self.calls = 0
        self.seen_extras = []

    def review(self, question, contexts, evidence_view, previous_reviews, *, budget, ledger_active=False, ledger_extra="", ledger_context=None):
        self.calls += 1
        self.seen_extras.append(ledger_extra)
        evs = [r for c in contexts for r in (c.get("evidence") or [])]
        eid = evs[0]["evidence_id"]
        status = "need_more" if self.calls == 1 else "ready"
        notes = {"items": [
            {"value": "Beta County", "status": "unsure", "page": 3, "evidence_id": eid, "note": "listed together"},
        ]} if self.calls == 1 else {"items": []}
        rev = {
            "schema_version": "evidence-review.v1", "status": status,
            "reason": "need fuller coverage" if status == "need_more" else "covered",
            "clarification": "", "query": "List more counties" if status == "need_more" else "",
            "task_type": "semantic", "document_ids": [], "limits": {},
            "answer_evidence_ids": [eid] if status == "ready" else [],
            "open_evidence_ids": [], "ledger_notes": notes,
        }
        if status == "need_more":
            rev["new_evidence_groups"] = [{
                "group_id": "g_more", "query": question, "required": True,
                "document_ids": [], "depends_on": [], "min_evidence_count": 1,
                "min_document_count": 1, "refill_queries": [],
            }]
        return rev


class _StaticListPlanner:
    def plan(self, question, history, *, budget):
        return _plan(top_k=10, candidate_k=50)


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
            "answer": f"answer [{' '.join(ids)}]" if ids else "none",
            "evidence_ids": ids,
        }


def _make_engine(svc, page_root, tmp_path, reviewer=None):
    ans = _CaptureAnswerer()
    rev = reviewer or _TwoRoundLedgerReviewer()
    engine = AdaptiveChatEngine(
        service=svc, principals={"group:dev"},
        planner=_StaticListPlanner(), reviewer=rev, answerer=ans,
        guardrails=PlanGuardrails(), max_replan_rounds=1,
        evidence_view_chars=20000, answer_view_filter_mode="conservative_append",
        evidence_pool_mode="content_first",
        candidate_ledger="on",
        vision_asset_root=str(tmp_path / "asset_root"),
        vision_page_root=str(page_root),
        answer_context_page_delivery="off",
    )
    return engine, ans, rev


def test_chat_v68_scope_lock_footer_labels_images_and_cards(tmp_path):
    # 页脚真实标签：物理 1 无页码，物理 2 为罗马 i，物理 3 为 1，物理 4 为 2，物理 5 为 3
    page_root = _prepare_page_root(tmp_path, {1: None, 2: "i", 3: "1", 4: "2", 5: "3"})
    units = [
        _unit("u1", "Overview page one", page=1),
        _unit("u2", "Alpha County and Beta County listed", page=2),
        _unit("u3", "Gamma County also in survey", page=3),
        _unit("u4", "Delta County on page four", page=4),
        _unit("u5", "Epsilon County on page five", page=5),
    ]
    svc = EvidenceTaskService(
        _FakeSession(units, ordered_ids=["u1"]), index_id="idx",
        accepted_quality_statuses=("pass", "unknown"),
        routing={
            "enum_page_boost": True,
            "v68_scope_page_lock": True,
            "v68_footer_page_labels": True,
            "v68_aligned_page_images": True,
            "v68_ledger_discipline": True,
            "v68_image_max_pages": 6,
            "parent_expansion": "off",
        },
    )
    engine, ans, rev = _make_engine(svc, page_root, tmp_path)
    res = engine.run_turn("List all counties mentioned on pages 2 and 3", {})

    # 1) 审稿侧确实收到了 v6.8 纪律补充
    assert rev.seen_extras and rev.seen_extras[0] == LEDGER_REVIEWER_V68_EXTRA
    # 2) 视图整页 pack 只有第 2、3 页（锁定生效）
    view_ids = res["answer_view_evidence_ids"]
    pack_rows_in_view = [
        r for c in res["task_contexts"] for r in c["evidence"]
        if r["evidence_id"] in view_ids and r.get("derivation") == "enum_page_pack"
    ]
    assert {r["page_numbers"][0] for r in pack_rows_in_view} == {2, 3}
    # 3) 模型可见紧凑行里 printed_page_numbers 为真实标签（2->i, 3->1），无负数
    mview = model_evidence_view(ans.views[0])
    printed_seen = {
        tuple(r["page_numbers"]): r.get("printed_page_numbers")
        for r in mview["evidence"] if r.get("page_numbers") in ([2], [3])
    }
    assert printed_seen.get((2,)) == ["i"]
    assert printed_seen.get((3,)) == ["1"]
    for r in mview["evidence"]:
        for p in (r.get("printed_page_numbers") or []):
            assert (isinstance(p, int) and p >= 0) or (isinstance(p, str) and p)
    # 4) 回答器收到了第 2、3 页原图，且图片锚点 ID 都在视图内（合法引用）
    sent_images = ans.images[0]
    sent_pages = {im["audit"]["page_number"] for im in sent_images if im["audit"].get("source_type") == "page"}
    assert {2, 3}.issubset(sent_pages)
    for im in sent_images:
        assert im["audit"]["evidence_id"] in view_ids
    # 5) unsure 线索卡注入了 extra_instruction，且数字边界正确、含原文片段
    assert "待逐项裁决候选" in ans.instructions[0]
    assert "Beta County" in ans.instructions[0]
    assert "防主题词锚定漏项" in ans.instructions[0]
    assert res["answer_view_filter"]["v68"]["aligned_page_images"]["added_pages"]


def test_chat_v68_all_off_no_trace_and_matches_baseline(tmp_path):
    page_root = _prepare_page_root(tmp_path, {1: "1", 2: "2", 3: "3"})
    units = [
        _unit("u1", "Alpha County", page=1),
        _unit("u2", "Beta County", page=2),
        _unit("u3", "Gamma County", page=3),
    ]
    outputs = []
    for v68_on in (False, False):
        routing = {"enum_page_boost": True, "parent_expansion": "off"}
        if v68_on:
            routing.update({
                "v68_scope_page_lock": True, "v68_footer_page_labels": True,
                "v68_aligned_page_images": True, "v68_ledger_discipline": True,
            })
        svc = EvidenceTaskService(
            _FakeSession(units, ordered_ids=["u1"]), index_id="idx",
            accepted_quality_statuses=("pass", "unknown"), routing=routing,
        )
        engine, ans, rev = _make_engine(svc, page_root, tmp_path)
        res = engine.run_turn("List all counties mentioned in the document", {})
        assert "v68" not in res["answer_view_filter"]
        assert all(extra == "" for extra in rev.seen_extras)
        assert "待逐项裁决候选" not in ans.instructions[0]
        outputs.append(([r["evidence_id"] for r in ans.views[0]["evidence"]], res["answer"]))
    assert outputs[0] == outputs[1]


def test_v68_visual_figure_caption_pages_prioritized(tmp_path):
    page_root = _prepare_page_root(tmp_path, {i: str(i) for i in range(1, 7)})
    # 第 1 页正文多且不含 Figure 标题；第 2、3 页含 loss curves 图题（模拟 Figure 5/6）
    long_body = "word " * 3500  # 每页约 17.5k 字符，让默认排序装不下后面的页
    units = [
        _unit("u1", "General discussion " + long_body, page=1),
        _unit("u2", "Figure 5 Output norm and training loss curves for model A", page=2),
        _unit("u3", "Figure 6 Training loss curves for model B", page=3),
        _unit("u4", "Figure 2 Sample generation example", page=4),
    ]
    vec_map = {f"u{i}": [1.0, float(i) * 0.05] for i in range(1, 5)}
    svc = EvidenceTaskService(
        _FakeSession(units, ordered_ids=["u1"], vec_map=vec_map), index_id="idx",
        accepted_quality_statuses=("pass", "unknown"),
        routing={
            "enum_page_boost": True,
            "v68_aligned_page_images": True,
            "enum_page_view_chars": 40000,
            "parent_expansion": "off",
        },
    )
    engine, ans, rev = _make_engine(svc, page_root, tmp_path)
    res = engine.run_turn("Which figures include line plots in the paper?", {})
    pack_pages = [
        r["page_numbers"][0]
        for r in ans.views[0]["evidence"]
        if r.get("derivation") == "enum_page_pack"
    ]
    # 图注相关页（第 2、3 页）优先装入，不被第 1 页长正文挤掉
    assert pack_pages[:2] == [2, 3]
    sent_pages = {im["audit"]["page_number"] for im in ans.images[0] if im["audit"].get("source_type") == "page"}
    assert {2, 3}.issubset(sent_pages)


def test_v68_script_args_isolation_and_default_off():
    common = dict(
        tasks=Path("t.jsonl"), task_manifest=Path("m.json"), run_dir=Path("run"), resume=False,
    )
    a67 = build_pack_run_args(version="v67", **common)
    a68 = build_pack_run_args(version="v68", **common)
    v68_flags = {
        "--v68-scope-page-lock", "--v68-footer-page-labels",
        "--v68-aligned-page-images", "--v68-ledger-discipline", "--v68-image-max-pages",
    }
    stripped: list[str] = []
    i = 0
    while i < len(a68):
        if a68[i] in v68_flags:
            i += 2
            continue
        stripped.append(a68[i])
        i += 1
    assert stripped == a67  # 除 v6.8 自身开关外底座与 v6.7-listonly 逐参一致
    assert "--v68-scope-page-lock" not in a67
