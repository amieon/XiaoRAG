"""Final Open 点图 ID 最小补漏排序（order_open_ids_for_image_delivery）单元与引擎集成测试（全部 0 API）。"""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from online.model_client import ModelCallBudget  # noqa: E402
from online.vision import order_open_ids_for_image_delivery  # noqa: E402
from test_online_chat import (  # noqa: E402
    FakeSession, StubAnswerer, StubPlanner, StubReviewer, make_engine, make_plan, review, text_unit,
)


def test_no_swallowed_ids_keeps_exact_legacy_order():
    # 全部被 visible_ids 覆盖时：输出与旧逻辑 [x for x in final_open_ids if x in visible_ids] 完全一致
    final_ids = ["ev_a", "ev_b", "ev_c"]
    reviews = [{"open_evidence_ids": ["ev_b", "ev_a"]}, {"open_evidence_ids": ["ev_c"]}]
    ordered, trace = order_open_ids_for_image_delivery(
        final_ids, reviews, visible_ids={"ev_a", "ev_b", "ev_c"}, authorized_ids={"ev_a", "ev_b", "ev_c"},
    )
    assert ordered == ["ev_a", "ev_b", "ev_c"]
    assert trace == {"restored_latest_open_ids": [], "restored_older_open_ids": []}


def test_latest_swallowed_restored_first_and_older_appended_after_base():
    # base = [ev_vis1, ev_vis2]；最后一轮点名了 ev_late1（被吞）与未授权 ev_bad；更早第一轮点名了 ev_old1（被吞）
    final_ids = ["ev_old1", "ev_vis1", "ev_vis2"]
    reviews = [
        {"open_evidence_ids": ["ev_old1"]},
        {"open_evidence_ids": ["ev_late1", "ev_vis2", "ev_bad_unauth"]},
    ]
    ordered, trace = order_open_ids_for_image_delivery(
        final_ids, reviews,
        visible_ids={"ev_vis1", "ev_vis2"},
        authorized_ids={"ev_old1", "ev_vis1", "ev_vis2", "ev_late1"},
    )
    # 最新轮被吞 ID 置顶；原 base 顺序不变；更早轮被吞 ID 垫后；未授权 ev_bad_unauth 绝不出现
    assert ordered == ["ev_late1", "ev_vis1", "ev_vis2", "ev_old1"]
    assert trace["restored_latest_open_ids"] == ["ev_late1"]
    assert trace["restored_older_open_ids"] == ["ev_old1"]
    assert "ev_bad_unauth" not in ordered


def test_dedup_across_latest_and_older_and_input_immutability():
    final_ids = ["ev_vis", "ev_x"]
    reviews = [
        {"open_evidence_ids": ["ev_x", "ev_y"]},
        {"open_evidence_ids": ["ev_x"]},  # ev_x 在最新轮也出现 → 只按最新轮补一次且在最前
    ]
    snap_f = json.dumps(final_ids)
    snap_r = json.dumps(reviews)
    ordered, trace = order_open_ids_for_image_delivery(
        final_ids, reviews,
        visible_ids={"ev_vis"}, authorized_ids={"ev_vis", "ev_x", "ev_y"},
    )
    assert ordered == ["ev_x", "ev_vis", "ev_y"]
    assert trace["restored_latest_open_ids"] == ["ev_x"]
    assert trace["restored_older_open_ids"] == ["ev_y"]
    assert json.dumps(final_ids) == snap_f and json.dumps(reviews) == snap_r


def test_empty_or_non_mapping_reviews_fall_back_to_base():
    ordered, trace = order_open_ids_for_image_delivery(
        ["ev_a", "ev_b", "ev_a"], [None, "bad", {}],  # type: ignore[list-item]
        visible_ids={"ev_a"}, authorized_ids={"ev_a", "ev_b"},
    )
    assert ordered == ["ev_a"]
    assert trace == {"restored_latest_open_ids": [], "restored_older_open_ids": []}


def test_unauthorized_ids_in_final_open_not_passed_when_not_authorized():
    # base_requested 只按 visible_ids 过滤（与旧行为一致），补回项严格受 authorized_ids 约束
    ordered, _ = order_open_ids_for_image_delivery(
        ["ev_vis"], [{"open_evidence_ids": ["ev_secret"]}],
        visible_ids={"ev_vis"}, authorized_ids={"ev_vis"},
    )
    assert ordered == ["ev_vis"]


def test_engine_integration_restores_open_ids_without_changing_text_view(monkeypatch, tmp_path):
    u1 = text_unit("u1", "Page 4 text about presentation.", document_id="doc1")
    u2 = dict(text_unit("u2", "ebay buffalo listing text", document_id="doc1"), page_numbers=[4])
    u3 = text_unit("u3", "Older guessed page 18 text", document_id="doc1")
    session = FakeSession([u1, u2, u3])

    # 先拿到真实 evidence_id 映射
    probe_eng = make_engine(
        FakeSession([u1, u2, u3]), StubPlanner(make_plan("Q")), StubReviewer(review("ready")),
        StubAnswerer(),
    )
    probe_res = probe_eng.run_turn("Q", {}, budget=ModelCallBudget())
    u1_eid = u2_eid = u3_eid = None
    for ctx in probe_res["task_contexts"]:
        for row in ctx.get("evidence") or []:
            txt = str(row.get("text") or row.get("body_text") or "")
            if "Page 4 text" in txt:
                u1_eid = row["evidence_id"]
            elif "ebay buffalo" in txt:
                u2_eid = row["evidence_id"]
            elif "Older guessed" in txt:
                u3_eid = row["evidence_id"]
    assert u1_eid and u2_eid and u3_eid

    # 审稿两轮：第 1 轮点名 u3（猜测页），第 2 轮 ready 点名 u1 与 u2（其中 u2 被文本视图裁剪掉）
    r1 = review(
        "need_more", query="第二轮补检", groups=[{"group_id": "n2", "query": "第二轮补检"}],
        answer_ids=[u1_eid], open_ids=[u3_eid],
    )
    r2 = review("ready", answer_ids=[u1_eid], open_ids=[u1_eid, u2_eid])

    # 构造一个多轮 reviewer stub（按调用次数返回 r1 / r2）
    class TwoRoundReviewer:
        def __init__(self):
            self.n = 0

        def review(self, *args, **kwargs):
            self.n += 1
            return dict(r1 if self.n == 1 else r2)

    captured: dict[str, list[str]] = {}

    def fake_build_final_open_images(contexts, open_ids, **kwargs):
        captured["open_ids"] = list(open_ids)
        return [], {
            "schema_version": "vision-final-open.v1",
            "requested_evidence_ids": list(open_ids),
            "images": [], "rejected": [], "image_count": 0,
        }

    def fake_build_view(ctxs, **kwargs):
        # 模拟文本视图只保留 u1（u2、u3 被视图过滤器挤掉）
        return {"evidence": [{"evidence_id": u1_eid, "text": "Page 4 text about presentation."}]}, None, 20000, {}, {}

    monkeypatch.setattr("online.chat.build_reviewer_answer_view", fake_build_view)
    monkeypatch.setattr("online.vision.build_final_open_images", fake_build_final_open_images)
    monkeypatch.setattr(
        "online.answer_context_delivery.apply_answer_context_delivery",
        lambda **kw: (kw["current_images"], {"status": "not_applicable"}, None),
    )

    engine = make_engine(
        session, StubPlanner(make_plan("Q")), TwoRoundReviewer(), StubAnswerer(),
        vision_asset_root=str(tmp_path), max_replan_rounds=1,
    )
    res = engine.run_turn("Q", {}, budget=ModelCallBudget())

    # 期望传给 build_final_open_images 的顺序：最新轮被吞 u2 在前，base(u1) 居中，早期轮被吞 u3 垫后
    assert captured["open_ids"] == [u2_eid, u1_eid, u3_eid]
    assert res["vision_final_open"]["open_id_filter_restore"] == {
        "restored_latest_open_ids": [u2_eid],
        "restored_older_open_ids": [u3_eid],
    }
    # 文本视图完全未改动：仍只含 u1
    assert res["answer_view_evidence_ids"] == [u1_eid]
