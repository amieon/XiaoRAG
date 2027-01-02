"""G4 视觉交付与契约通用机制单测（全部 0 API、合成抽象夹具）：
M1: ready 零图计数补图优先最新审稿 answer_evidence_ids 页（review_answer_pages_first）；
M2: 夹心漏页纯追加（section_sandwich_extra_pages，不挤占原有补图名额）；
M3: 多图表碎片页在保留裁块基础上追加整页原图（append_multichart_full_pages）；
M4: 契约 C2 题面格式示例粒度对齐条款及防泄漏。
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import online.vision as vision_module  # noqa: E402
from online.answer_context_delivery import (  # noqa: E402
    apply_answer_context_delivery, plan_candidate_delivery_pages, section_sandwich_extra_pages,
)
from online.answering import EVAL_ANSWER_CONTRACT_V3_EXTRA  # noqa: E402
from online.visual_answer_delivery import append_answer_evidence_crops  # noqa: E402


def _page_img(sha: str, doc: str, page: int, eid: str) -> dict:
    return {
        "mime_type": "image/png", "data_base64": "aGVsbG8=",
        "audit": {
            "evidence_id": eid, "document_id": doc, "page_number": page,
            "source_type": "page", "sha256": sha, "block_id": None,
        },
    }


def _row(eid: str, doc: str, page: int, text: str = "body text", title: str | None = None, asset_refs=None) -> dict:
    r = {
        "evidence_id": eid, "unit_id": f"u_{eid}", "document_id": doc,
        "body_text": text, "page_numbers": [page],
        "source_refs": [{"page_number": page, "page_image_ref": f"pages/{page:04d}.png"}],
    }
    if title is not None:
        r["title_path"] = [title]
    if asset_refs is not None:
        r["asset_refs"] = asset_refs
    return r


# ---------------------------------------------------------------- M1
def test_m1_review_answer_pages_first_prioritizes_latest_review(monkeypatch):
    doc = "docA"
    rows = [
        _row("ev_decoy12", doc, 12, text="component listed alpha beta gamma delta"),
        _row("ev_decoy10", doc, 10, text="component listed alpha beta gamma delta"),
        _row("ev_p13", doc, 13, text="component selected item three"),
        _row("ev_p11", doc, 11, text="component selected item one"),
    ]
    ctxs = [{"evidence": rows}]
    view = {"evidence": rows}  # 全部可见，排除视图裁剪因素
    reviews = [
        {"status": "need_more", "answer_evidence_ids": ["ev_decoy10"], "open_evidence_ids": []},
        {"status": "ready", "answer_evidence_ids": ["ev_p13", "ev_p11"], "open_evidence_ids": []},
    ]

    # 默认 review_answer_pages_first=False：保持原梯队顺序（泛词匹配页在前）
    plan_default = plan_candidate_delivery_pages(
        ctxs, view, reviews, "How many types of components are listed in the table?", [], page_offsets=None,
    )
    assert plan_default[0]["key"][1] in (10, 12)

    # 开启 review_answer_pages_first：最新审稿点名的 p13、p11 排最前，且不被旧轮 p10 抢位
    plan_m1 = plan_candidate_delivery_pages(
        ctxs, view, reviews, "How many types of components are listed in the table?", [],
        page_offsets=None, review_answer_pages_first=True,
    )
    assert [x["key"][1] for x in plan_m1[:2]] == [13, 11]

    # 端到端走 apply_answer_context_delivery：ready_zero_image_list_count_gate 上限 2 页时恰好交付 [13, 11]
    def fake_build(_contexts, ids, **_kw):
        eid = ids[0]
        p = {"ev_decoy12": 12, "ev_decoy10": 10, "ev_p13": 13, "ev_p11": 11}[eid]
        return [_page_img(f"sha_{p}", doc, p, eid)], {"image_count": 1}

    monkeypatch.setattr(vision_module, "build_final_open_images", fake_build)
    merged, trace, prompt = apply_answer_context_delivery(
        mode="conservative_append", question="How many types of components are listed in the table?",
        contexts=ctxs, evidence_view=view, reviews=reviews, current_images=[],
        service=object(), asset_root="managed", page_root=None, max_crops=4, max_pages=2,
        selection_mode="candidate_pages", ready_list_count_delivery="on",
    )
    assert trace["status"] == "applied"
    assert trace["delivery_page_cap"] == 2
    assert sorted(im["audit"]["page_number"] for im in merged) == [11, 13]
    assert 12 not in [im["audit"]["page_number"] for im in merged]
    assert prompt is not None


# ---------------------------------------------------------------- M2
def _sandwich_fixture():
    doc = "docB"
    title = "Quarterly Activity Figures Overview"
    rows = [
        _row("ev_p17", doc, 17, text="page seventeen body text", title=title),
        _row("ev_p18", doc, 18, text="page eighteen body text", title=title),
        _row("ev_p19", doc, 19, text="page nineteen body text", title=title),
    ]
    ctxs = [{"evidence": rows}]
    cur = [_page_img("sha_17", doc, 17, "ev_p17"), _page_img("sha_19", doc, 19, "ev_p19")]
    revs = [{"status": "need_more", "open_evidence_ids": ["ev_p17", "ev_p19"], "answer_evidence_ids": []}]
    return doc, rows, ctxs, cur, revs


def test_m2_section_sandwich_pure_rules():
    doc, rows, ctxs, cur, revs = _sandwich_fixture()
    got = section_sandwich_extra_pages(ctxs, cur, revs, max_extra=1)
    assert len(got) == 1 and got[0][0] == (doc, 18)

    # 1) 中间页已被审稿显式点名 open -> 不补
    revs_open_mid = [{"status": "need_more", "open_evidence_ids": ["ev_p17", "ev_p18", "ev_p19"]}]
    assert section_sandwich_extra_pages(ctxs, cur, revs_open_mid, max_extra=1) == []

    # 2) 右 flank 页整图不在桌面上 -> 不补
    cur_only_17 = [_page_img("sha_17", doc, 17, "ev_p17")]
    assert section_sandwich_extra_pages(ctxs, cur_only_17, revs, max_extra=1) == []

    # 3) 中间页整图已在桌面上 -> 不补
    cur_with_mid = cur + [_page_img("sha_18", doc, 18, "ev_p18")]
    assert section_sandwich_extra_pages(ctxs, cur_with_mid, revs, max_extra=1) == []

    # 4) 标题不同 -> 不补
    rows_diff = [dict(r) for r in rows]
    rows_diff[1]["title_path"] = ["Unrelated Other Topic Section"]
    ctxs_diff = [{"evidence": rows_diff}]
    assert section_sandwich_extra_pages(ctxs_diff, cur, revs, max_extra=1) == []

    # 5) max_extra=0 -> 空
    assert section_sandwich_extra_pages(ctxs, cur, revs, max_extra=0) == []


def test_m2_sandwich_is_purely_append_only_in_delivery(monkeypatch):
    doc, rows, ctxs, cur, revs = _sandwich_fixture()
    # 正常补图会给两页其他实体页；把 fake build 做成按 eid 找页返回整页图
    extra_rows = [
        _row("ev_other20", doc, 20, text="Quarterly report alpha beta gamma content"),
        _row("ev_other21", doc, 21, text="Quarterly report alpha beta gamma content"),
    ]
    ctxs_all = [{"evidence": [*rows, *extra_rows]}]
    view = {"evidence": [*rows, *extra_rows]}
    all_p = {r["evidence_id"]: r["page_numbers"][0] for r in [*rows, *extra_rows]}

    def fake_build(_contexts, ids, **_kw):
        eid = ids[0]
        p = all_p.get(eid)
        if p is None:
            return [], {"image_count": 0}
        return [_page_img(f"sha_{p}", doc, p, eid)], {"image_count": 1}

    monkeypatch.setattr(vision_module, "build_final_open_images", fake_build)
    merged, trace, _prompt = apply_answer_context_delivery(
        mode="conservative_append", question="How many blogs mentioned the incident?",
        contexts=ctxs_all, evidence_view=view, reviews=revs, current_images=cur,
        service=object(), asset_root="managed", page_root=None, max_crops=4, max_pages=2,
        selection_mode="candidate_pages",
    )
    pages_in_order = [im["audit"]["page_number"] for im in merged if im["audit"]["source_type"] == "page"]
    # 原有两页 [17, 19] 排最前不被替换；正常补图页仍在；夹心页 18 作为纯追加排在原有补图之后
    assert pages_in_order[:2] == [17, 19]
    assert 18 in pages_in_order
    assert pages_in_order.index(18) >= 2
    assert "section_sandwich_extra_pages" in trace


# ---------------------------------------------------------------- M3
def _m3_fixture(n_charts: int = 4):
    refs = [{"block_id": f"b{i}", "kind": "chart", "file": {"path": f"a{i}.png"}} for i in range(n_charts)]
    r = _row("ev_chart1", "docC", 20, text="chart summary row", asset_refs=refs)
    ctxs = [{"evidence": [r]}]
    view = {"evidence": [r]}
    review = {"status": "ready", "answer_evidence_ids": ["ev_chart1"], "open_evidence_ids": []}
    return ctxs, view, review


def test_m3_multichart_fullpage_append_rules(monkeypatch):
    calls = []

    def fake_direct(_contexts, doc, pn, anchor_eid, **_kw):
        calls.append((doc, pn, anchor_eid))
        return _page_img(f"full_{pn}", doc, pn, anchor_eid), None

    monkeypatch.setattr(vision_module, "build_direct_page_image", fake_direct)
    ctxs, view, review = _m3_fixture(n_charts=4)

    # 默认关闭：与旧行为完全一致（max_extra_crops=0 时不产出任何图）
    out_def, tr_def = append_answer_evidence_crops(
        contexts=ctxs, answer_evidence_ids=["ev_chart1"], evidence_view=view,
        service=object(), asset_root="managed", existing_images=[],
        latest_review=review, max_extra_crops=0,
    )
    assert out_def == [] and tr_def.get("added_full_pages", 0) == 0 and calls == []

    # 开启后：4 个视觉碎片块触发补 1 张整页图，anchor evidence_id 是视图内可见的 ev_chart1
    out_on, tr_on = append_answer_evidence_crops(
        contexts=ctxs, answer_evidence_ids=["ev_chart1"], evidence_view=view,
        service=object(), asset_root="managed", existing_images=[],
        latest_review=review, max_extra_crops=0,
        append_multichart_full_pages=True, page_root="managed_pages",
    )
    assert tr_on["added_full_pages"] == 1 and len(out_on) == 1
    assert out_on[0]["audit"]["page_number"] == 20
    assert out_on[0]["audit"]["evidence_id"] == "ev_chart1"

    # 桌面已有该页整页图时不重复补
    calls.clear()
    existing = [_page_img("full_20", "docC", 20, "ev_chart1")]
    _out2, tr2 = append_answer_evidence_crops(
        contexts=ctxs, answer_evidence_ids=["ev_chart1"], evidence_view=view,
        service=object(), asset_root="managed", existing_images=existing,
        latest_review=review, max_extra_crops=0,
        append_multichart_full_pages=True, page_root="managed_pages",
    )
    assert tr2["added_full_pages"] == 0 and calls == []

    # 不足 4 个碎片块（仅 3 块）不触发
    ctxs3, _view3, _rev3 = _m3_fixture(n_charts=3)
    calls.clear()
    _out3, tr3 = append_answer_evidence_crops(
        contexts=ctxs3, answer_evidence_ids=["ev_chart1"], evidence_view=view,
        service=object(), asset_root="managed", existing_images=[],
        latest_review=review, max_extra_crops=0,
        append_multichart_full_pages=True, page_root="managed_pages",
    )
    assert tr3["added_full_pages"] == 0 and calls == []


# ---------------------------------------------------------------- M4
def test_m4_contract_c2_clause_and_no_gold_literals():
    v3 = EVAL_ANSWER_CONTRACT_V3_EXTRA
    assert "C2）题面格式示例优先于原标签粒度" in v3
    for forbidden in ("1981", "1982", "1981-82", "strengths", "Appendix E", "000377"):
        assert forbidden.lower() not in v3.lower()
