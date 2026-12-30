"""审稿答案证据视觉补交付（只追加 answer_evidence_ids 行的视觉 crop，文本视图零改动）单测（0 API）。"""
from __future__ import annotations

import base64
from copy import deepcopy
import hashlib
import io
from pathlib import Path
import sys

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from online import EvidenceTaskService, build_query_plan
from online.chat import AdaptiveChatEngine
from online.planner import PlanGuardrails
from online.vision import validate_vision_images
from online.visual_answer_delivery import append_answer_evidence_crops

SECURITY = {"classification": "public", "allowed_principals": ["group:dev"]}


def _write_asset(asset_root: Path, seed: int) -> tuple[dict, bytes]:
    im = Image.new("RGB", (320, 200))
    px = im.load()
    for y in range(200):
        for x in range(320):
            px[x, y] = ((x * 11 + seed) % 250, (y * 7 + seed) % 250, (x * y + seed) % 256)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    raw = buf.getvalue()
    sha = hashlib.sha256(raw).hexdigest()
    rel = f"assets/{sha[:2]}/{sha}.png"
    p = asset_root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(raw)
    return {
        "schema_version": "asset-file.v1", "path": rel, "sha256": sha,
        "size_bytes": len(raw), "mime_type": "image/png",
    }, raw


def _unit(uid: str, page: int, text: str, asset_refs: list[dict]) -> dict:
    return {
        "schema_version": "retrieval-unit.v1", "unit_id": uid, "document_id": "doc1",
        "parent_id": f"{uid}_p", "embedding_text": text, "body_text": text,
        "context_prefix": "", "title_path": ["Results"], "clause_path": [],
        "source_refs": [{"block_id": f"{uid}_b", "page_number": page, "page_image_ref": f"pages/{page:04d}.png"}],
        "page_numbers": [page], "security": deepcopy(SECURITY),
        "quality_status": "pass", "asset_refs": asset_refs, "kind": "section",
        "content_hash": f"h_{uid}",
    }


class _FakeSession:
    def __init__(self, units):
        self.units_by_id = {u["unit_id"]: u for u in units}
        self.parents_by_id = {}
        self.local_manifest = {"page_number_offsets": {}}

    def search(self, query, **options):
        allowed = set(options["allowed_unit_ids"])
        return [{"unit_id": uid, "mode": "hybrid_rrf", "rank": r, "score": 1.0 / r}
                for r, uid in enumerate(sorted(self.units_by_id)[:options["top_k"]], 1)]


def _svc_with(units) -> EvidenceTaskService:
    return EvidenceTaskService(
        _FakeSession(units), index_id="idx", accepted_quality_statuses=("pass",),
        routing={"enum_page_boost": False, "parent_expansion": "off"},
    )


def test_collector_only_appends_unsent_visual_crops_from_visible_answer_rows(tmp_path):
    f1, raw1 = _write_asset(tmp_path, 1)
    f2, raw2 = _write_asset(tmp_path, 2)
    f3, raw3 = _write_asset(tmp_path, 3)
    u1 = _unit("u1", 2, "chart one", [
        {"block_id": "b_c1", "kind": "chart", "file": f1},
        {"block_id": "b_txt", "kind": "text", "file": f2},  # 非视觉 kind 不应入选
    ])
    u2 = _unit("u2", 5, "figure two", [{"block_id": "b_f2", "kind": "figure", "file": f3}])
    svc = _svc_with([u1, u2])

    ctxs = [{"evidence": [
        {"evidence_id": "ev1", "unit_id": "u1", "document_id": "doc1", "page_numbers": [2], "asset_refs": u1["asset_refs"], "source_refs": u1["source_refs"]},
        {"evidence_id": "ev2", "unit_id": "u2", "document_id": "doc1", "page_numbers": [5], "asset_refs": u2["asset_refs"], "source_refs": u2["source_refs"]},
    ]}]
    # ev2 故意不在 evidence_view 里：补图绝不能把它偷偷塞进视图（保证文本视图零变化与引用合法）
    view = {"evidence": [ctxs[0]["evidence"][0]], "used_chars": 50, "limit_chars": 20000}

    base_img, _ = _encoded_from_raw(raw3, "ev_old", "b_old", 9)
    base = [base_img]
    out, trace = append_answer_evidence_crops(
        contexts=ctxs, answer_evidence_ids=["ev1", "ev2"], evidence_view=view,
        service=svc, asset_root=tmp_path, existing_images=base, latest_review={"status": "ready"},
    )
    assert trace["added_crops"] == 1  # 只有 ev1 的 b_c1（b_txt 非视觉块跳过；ev2 不在视图里跳过）
    assert trace["added"][0]["block_id"] == "b_c1"
    assert out[0] == base[0]  # 原有图片位置与内容完全不动
    assert out[1]["audit"]["evidence_id"] == "ev1"
    assert out[1]["audit"]["block_id"] == "b_c1"
    assert out[1]["audit"]["source_type"] == "crop"
    assert len(out) == 2
    validate_vision_images(out)


def _encoded_from_raw(raw: bytes, eid: str, bid: str, page: int):
    image = {
        "mime_type": "image/png", "data_base64": base64.b64encode(raw).decode("ascii"),
        "audit": {"evidence_id": eid, "unit_id": "u_old", "document_id": "doc1", "block_id": bid, "page_number": page,
                  "source_type": "crop", "sha256": hashlib.sha256(raw).hexdigest(), "token_estimate": 1024},
    }
    return image, image["audit"]


def test_collector_dedup_cap_and_impossible_guard(tmp_path):
    f1, raw1 = _write_asset(tmp_path, 1)
    f2, raw2 = _write_asset(tmp_path, 2)
    u1 = _unit("u1", 2, "charts", [
        {"block_id": "b_c1", "kind": "chart", "file": f1},
        {"block_id": "b_c2", "kind": "chart", "file": f2},
    ])
    svc = _svc_with([u1])
    row = {"evidence_id": "ev1", "unit_id": "u1", "document_id": "doc1", "page_numbers": [2], "asset_refs": u1["asset_refs"], "source_refs": u1["source_refs"]}
    ctxs = [{"evidence": [row]}]
    view = {"evidence": [row], "used_chars": 50, "limit_chars": 20000}

    # impossible 审稿保护：即使传了 answer_evidence_ids 也不发
    out_imp, tr_imp = append_answer_evidence_crops(
        contexts=ctxs, answer_evidence_ids=["ev1"], evidence_view=view,
        service=svc, asset_root=tmp_path, existing_images=[], latest_review={"status": "impossible"},
    )
    assert out_imp == [] and tr_imp["applied"] is False

    # 已有同块 crop 去重
    already_img, _ = _encoded_from_raw(raw1, "ev_old", "b_c1", 2)
    out_dedup, _ = append_answer_evidence_crops(
        contexts=ctxs, answer_evidence_ids=["ev1"], evidence_view=view,
        service=svc, asset_root=tmp_path, existing_images=[already_img], latest_review={"status": "ready"},
    )
    assert len(out_dedup) == 2  # 只追加了 b_c2，没重复追加 b_c1
    assert out_dedup[1]["audit"]["block_id"] == "b_c2"

    # max_extra_crops 上限与总图数上限
    out_cap1, _ = append_answer_evidence_crops(
        contexts=ctxs, answer_evidence_ids=["ev1"], evidence_view=view,
        service=svc, asset_root=tmp_path, existing_images=[], latest_review={"status": "ready"}, max_extra_crops=1,
    )
    assert len(out_cap1) == 1
    out_total1, _ = append_answer_evidence_crops(
        contexts=ctxs, answer_evidence_ids=["ev1"], evidence_view=view,
        service=svc, asset_root=tmp_path, existing_images=[], latest_review={"status": "ready"}, max_total_images=1,
    )
    assert len(out_total1) == 1

    # 资产文件被篡改（内容哈希不匹配）时拒绝发图
    p1 = tmp_path / f1["path"]
    p1.write_bytes(b"tampered bytes")
    out_tamp, _ = append_answer_evidence_crops(
        contexts=ctxs, answer_evidence_ids=["ev1"], evidence_view=view,
        service=svc, asset_root=tmp_path, existing_images=[], latest_review={"status": "ready"}, max_extra_crops=1,
    )
    assert len(out_tamp) == 1 and out_tamp[0]["audit"]["block_id"] == "b_c2"  # 被篡改的 b_c1 拒绝发图，跳过取到合法的 b_c2


def test_chat_engine_delivers_answer_evidence_chart_when_open_ids_empty(tmp_path, monkeypatch):
    (tmp_path / "parsed_pages").mkdir(exist_ok=True)
    f_chart, raw_chart = _write_asset(tmp_path, 42)
    u1 = _unit("u1", 2, "Chart shows Q3 revenue reached 86.4 million.", [
        {"block_id": "b_chart", "kind": "chart", "file": f_chart},
    ])
    svc = _svc_with([u1])

    class _Planner:
        def plan(self, question, history, *, budget):
            return build_query_plan("items", task_type="semantic", document_ids=["doc1"],
                                    limits={"top_k": 5, "candidate_k": 10, "context_budget_chars": 20000})

    class _Answerer:
        max_tokens = 500

        def __init__(self):
            self.views = []
            self.images = []

        def answer(self, question, evidence_view, *, answer_mode, gaps, budget, images=(), extra_instruction=None):
            self.views.append(deepcopy(evidence_view))
            self.images.append(list(images))
            ids = [r["evidence_id"] for r in evidence_view["evidence"][:1]]
            return {
                "schema_version": "chat-answer.v1", "status": "answered",
                "answer": f"86.4 {ids}", "evidence_ids": ids,
            }

    class _ReadyRev:
        def review(self, question, contexts, evidence_view, previous_reviews, *, budget, **kwargs):
            eids = [r["evidence_id"] for r in evidence_view["evidence"]]
            return {
                "schema_version": "evidence-review.v1", "status": "ready",
                "reason": "text looks enough", "clarification": "", "query": "",
                "task_type": "semantic", "document_ids": [], "limits": {},
                "answer_evidence_ids": eids, "open_evidence_ids": [],  # 审稿器没点 open，但 answer_evidence_ids 有图
            }

    def make_engine():
        return AdaptiveChatEngine(
            service=svc, principals={"group:dev"},
            planner=_Planner(), reviewer=_ReadyRev(), answerer=_Answerer(),
            guardrails=PlanGuardrails(), max_replan_rounds=1,
            evidence_view_chars=20000, answer_view_filter_mode="strict",
            candidate_ledger="off", answer_context_page_delivery="off",
            vision_asset_root=str(tmp_path), vision_page_root=str(tmp_path / "parsed_pages"),
            vision_cascade_mode="off",
        )

    q = "What is the Q3 revenue value?"

    # 对照组：临时替换为新模块的“空操作”版本（只作用于对照组这一次 run_turn）
    eng_off = make_engine()
    import online.chat as chat_mod
    real_fn = chat_mod.append_answer_evidence_crops

    def _noop(**kwargs):
        return list(kwargs["existing_images"] or []), {"applied": False, "added_crops": 0, "checked_answer_rows": 0}

    chat_mod.append_answer_evidence_crops = _noop
    try:
        res_off = eng_off.run_turn(q, {})
    finally:
        chat_mod.append_answer_evidence_crops = real_fn

    eng_on = make_engine()
    res_on = eng_on.run_turn(q, {})

    ans_off = eng_off.answerer
    ans_on = eng_on.answerer

    # 基线：open_evidence_ids 为空时回答器一张图都没收到
    assert len(ans_off.images[0]) == 0

    # 新机制：自动补上 answer_evidence_ids 行里的 chart crop
    assert len(ans_on.images[0]) == 1
    im = ans_on.images[0][0]
    assert im["audit"]["source_type"] == "crop" and im["audit"]["block_id"] == "b_chart"
    assert validate_vision_images(ans_on.images[0])[0]["audit"]["evidence_id"] == im["audit"]["evidence_id"]

    # 单变量保证：文本视图行集合与顺序完全一致、answer_view_evidence_ids 一致、审稿结果一致
    assert ans_on.views[0]["evidence"] == ans_off.views[0]["evidence"]
    assert res_on["answer_view_evidence_ids"] == res_off["answer_view_evidence_ids"]
    assert res_on["reviews"] == res_off["reviews"]
    assert im["audit"]["evidence_id"] in set(res_on["answer_view_evidence_ids"])
    assert res_on["answer_view_filter"]["answer_visual_crops"]["applied"] is True
