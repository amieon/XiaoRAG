"""v6.2 排雷修复回归测试（全部 0 API / 0 网络）：

覆盖五处经真实落盘数据与官方金标页核实的通用机制缺陷：
1. 页码解析：答案格式示例里的 Page 2/Page 4 不再误识别为页码；pages 16 and 18 不再展开成 16-18 连续区间。
2. soft_union 页码直取：不再借用索引里其他文档的 offset 算 h-off（防 page 17 算出别人第 5 页）；
   多目标页按页轮转分配直取名额，避免低页码独占配额。
3. full_scan：先被 hybrid 命中的资产清单行仍属于全量枚举，统一打上 full_scan / full_scan_kind 标记且不重复成行，
   避免审稿误判“该页只有 hybrid 记录、清单不全”。
4. 回答器最终视图：extra_priority_ids（题面显式页范围资产卡片）豁免非点名卡片文本去重与配额，
   同时绝不越过 only_ids 白名单。
5. candidate_pages 交付：题面页已在 Final Open 整页覆盖时不拿 h-off 或其他页凑满 4 页配额；
   同一 hint 原页与偏移兜底页最多交付一张；显式页锚点优先用页内已在视图的资产卡片。
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from online import build_query_plan
from online.answer_context_delivery import plan_candidate_delivery_pages
from online.chat import AdaptiveChatEngine
from online.context_views import build_reviewer_answer_view
from online.page_hints import parse_page_hints, parse_page_hints_extended
from online.planner import PlanGuardrails
from online.service import EvidenceTaskService


# ---------------------------------------------------------------------------
# 1. 页码解析清洗
# ---------------------------------------------------------------------------

def test_page_hints_strip_answer_format_examples_and_keep_real_page():
    q1 = (
        "List all pages on which the logo of CQC locates. "
        "The answer should be formatted as a list like ['Page 2', 'Page 4']."
    )
    assert parse_page_hints(q1) is None
    assert parse_page_hints_extended(q1, include_ordinals=True) is None

    q2 = (
        'Tell me all the pages introducing how to reinstall the software. '
        'Your answer should be formatted as a list about "Page X", for example, ["Page 17", "Page 25"]'
    )
    assert parse_page_hints(q2) is None
    assert parse_page_hints_extended(q2, include_ordinals=True) is None

    # 句首 Format 指令后的真实页码必须保留
    q3 = "Format the date mentioned on page 14 as YYYY-MM-DD."
    assert parse_page_hints(q3) == [14]

    # 真实页码 + 后置格式示例：保留真实页码、剔除示例页码
    q4 = "What is on page 7? The answer should be formatted like ['Page 2', 'Page 4']"
    assert parse_page_hints(q4) == [7]


def test_page_hints_and_pair_is_discrete_not_continuous_range():
    assert parse_page_hints("How many times does mobile phone appear on pages 16 and 18?") == [16, 18]
    assert parse_page_hints("Compare pages 10 and 13") == [10, 13]
    assert parse_page_hints("see pages 47-49") == [47, 48, 49]
    assert parse_page_hints("compare pages 2 to 5") == [2, 3, 4, 5]
    q = "Compare page 3 and Page 4 with the 1st page"
    assert parse_page_hints(q) == [3, 4]
    assert parse_page_hints_extended(q, include_ordinals=True) == [1, 3, 4]


# ---------------------------------------------------------------------------
# 本地检索夹具
# ---------------------------------------------------------------------------

def _text_unit(uid: str, text: str, page: int, *, doc: str = "doc1") -> dict:
    return {
        "schema_version": "retrieval-unit.v1",
        "unit_id": uid,
        "document_id": doc,
        "parent_id": f"p:{uid}",
        "kind": "section",
        "embedding_text": text,
        "body_text": text,
        "search_text": text,
        "context_prefix": "",
        "title_path": ["Sec"],
        "clause_path": [],
        "content_kinds": ["text"],
        "source_refs": [{"block_id": f"blk_{uid}", "page_number": page}],
        "page_numbers": [page],
        "security": {"classification": "internal", "allowed_principals": ["group:dev"]},
        "quality_status": "unknown",
        "content_hash": hashlib.sha256(f"{uid}:{text}".encode("utf-8")).hexdigest(),
        "asset_refs": [],
    }


def _inventory_unit(uid: str, page: int, block_id: str) -> dict:
    text = f"asset inventory: page {page}; type image; caption: none"
    return {
        "schema_version": "retrieval-asset-search.v1",
        "unit_id": uid,
        "asset_unit_id": f"{uid}:asset",
        "source_unit_id": f"src:{uid}",
        "document_id": "doc1",
        "parent_id": f"parent:{uid}",
        "kind": "section",
        "embedding_text": text,
        "body_text": "",
        "search_text": text,
        "search_text_origin": "asset_inventory",
        "context_prefix": "",
        "title_path": ["Sec"],
        "clause_path": [],
        "content_kinds": ["image"],
        "inventory_asset_kind": "image",
        "inventory_block_id": block_id,
        "inventory_page_number": page,
        "source_refs": [{"block_id": block_id, "page_number": page}],
        "page_numbers": [page],
        "security": {"classification": "internal", "allowed_principals": ["group:dev"]},
        "quality_status": "unknown",
        "content_hash": hashlib.sha256(uid.encode("utf-8")).hexdigest(),
        "asset_refs": [{
            "block_id": block_id, "kind": "image",
            "path": f"assets/{block_id}.png",
            "file": {
                "schema_version": "asset-file.v1", "path": f"assets/{block_id}.png",
                "sha256": "0" * 64, "size_bytes": 10, "mime_type": "image/png",
            },
        }],
    }


class _FakeSession:
    index_id = "sha256:v62"

    def __init__(self, units: list[dict], hit_unit_ids: list[str], offsets: dict[str, int] | None = None):
        self.units_by_id = {u["unit_id"]: u for u in units}
        self.hit_unit_ids = list(hit_unit_ids)
        self.local_manifest = {"page_number_offsets": dict(offsets or {})}

    def search(self, query, **options):
        allowed = set(options["allowed_unit_ids"])
        ids = [u for u in self.hit_unit_ids if u in allowed]
        return [
            {"unit_id": uid, "mode": "fake", "rank": rank, "score": 1.0 / rank}
            for rank, uid in enumerate(ids, 1)
        ]


# ---------------------------------------------------------------------------
# 2. full_scan 标记一致性（先被 hybrid 命中的清单行不能丢 full_scan 身份）
# ---------------------------------------------------------------------------

def test_full_scan_retags_hybrid_hit_inventory_rows_without_duplicates():
    records = [
        _inventory_unit(f"inv_{i}", 25 + i, f"b{i}") for i in range(4)
    ]
    # hybrid 检索只命中第 0、3 条，其余由 full_scan 补全
    session = _FakeSession(records, hit_unit_ids=["inv_0", "inv_3"])
    service = EvidenceTaskService(
        session, index_id="sha256:v62", accepted_quality_statuses=("unknown",),
    )
    result = service.build_task_context(
        build_query_plan("how many pictures are shown in this document"),
        principals=["group:dev"],
    )
    rows = result["evidence"]
    inv_rows = [r for r in rows if r.get("unit_id", "").startswith("inv_")]
    assert len(inv_rows) == 4  # 不多不少，绝不重复
    assert {r["unit_id"] for r in inv_rows} == {"inv_0", "inv_1", "inv_2", "inv_3"}
    # 全部 4 条（含被 hybrid 先命中的 inv_0 / inv_3）都必须带完整 full_scan 身份
    assert all((r.get("retrieval") or {}).get("mode") == "full_scan" for r in inv_rows)
    assert all((r.get("retrieval") or {}).get("full_scan_kind") == "asset_inventory" for r in inv_rows)
    attempts = result["evidence_groups"][0]["search_attempts"]
    assert attempts[0]["full_scan"]["applied"] is True


# ---------------------------------------------------------------------------
# 3. soft_union 页码直取：只用本单元文档自己的偏移 + 按页轮转分名额
# ---------------------------------------------------------------------------

def test_soft_union_direct_pages_use_own_doc_offset_and_round_robin():
    # doc1 偏移 -3：page 9（印刷）对应物理页 12；doc2 偏移 +12（若乱借会算出 9-12=-3 或 17-12=5 等错页）
    units = []
    # doc1 物理页 9 放 30 条正文（旧逻辑按页码升序会把 24 个名额全被页 9 吃光）
    for i in range(30):
        units.append(_text_unit(f"d1_p9_{i:02d}", f"page nine paragraph {i}", 9, doc="doc1"))
    # doc1 物理页 12 放 4 条关键正文
    for i in range(4):
        units.append(_text_unit(f"d1_p12_{i}", f"target diagram caption {i}", 12, doc="doc1"))
    # doc2 物理页 6（若误用 doc2 的 offset -3 之类会混入）及无关页
    units.append(_text_unit("d2_p3_0", "other doc printed page content", 3, doc="doc2"))

    # 给 doc1 偏移 -3，doc2 偏移 +2（题面 page 9 若乱借 doc2 的 +2 会多算物理页 7）
    extra_p7 = [_text_unit(f"d1_p7_{i}", f"unrelated page seven {i}", 7, doc="doc1") for i in range(5)]
    units.extend(extra_p7)
    all_hits = [u["unit_id"] for u in units]
    # 混合检索本身只返回少量无关单元，把主力交给 page_direct 验证
    session = _FakeSession(units, hit_unit_ids=[units[0]["unit_id"]], offsets={"doc1": -3, "doc2": 2})
    service = EvidenceTaskService(
        session, index_id="sha256:v62", accepted_quality_statuses=("unknown",),
        routing={"page_hint_mode": "soft_union", "page_direct_max_units": 12},
    )
    q = "What is the title of the diagram on page 9?"
    result = service.build_task_context(
        build_query_plan(q, document_ids=["doc1", "doc2"]),
        principals=["group:dev"], question=q,
    )
    direct_rows = [
        r for r in result["evidence"]
        if (r.get("retrieval") or {}).get("mode") == "page_direct"
    ]
    direct_pages = {p for r in direct_rows for p in (r.get("page_numbers") or [])}
    # 允许集合只有 {9（原页）, 12（doc1 自身 -3 偏移换算页）}，绝不能混入借 doc2 偏移算的 7 页或其他偏移页
    assert direct_pages <= {9, 12}, f"unexpected direct pages: {sorted(direct_pages)}"
    p12_direct = [r for r in direct_rows if 12 in (r.get("page_numbers") or [])]
    # 轮转分配下页 12 的 4 条单元全部拿到直取名额（旧按页码升序逻辑这里会是 0 条）
    assert len(p12_direct) == 4


# ---------------------------------------------------------------------------
# 4. 回答器最终视图 extra_priority_ids 豁免文本去重与配额且不越过白名单
# ---------------------------------------------------------------------------

def _card(eid: str, page: int) -> dict:
    return {
        "evidence_id": eid, "unit_id": f"u_{eid}", "document_id": "doc1",
        "record_type": "asset", "evidence_origin": "derived_asset_inventory_text",
        "body_text": "", "search_text": f"asset inventory: page {page}; type image; caption: none",
        "context_prefix": "", "page_numbers": [page], "title_path": ["Sec"],
        "source_refs": [{"block_id": f"blk_{eid}", "page_number": page}],
        "retrieval": {"mode": "hybrid_rrf"},
    }


def _ctx(rows: list[dict]) -> dict:
    return {
        "status": "sufficient", "evidence_source": "knowledge_units", "evidence": rows,
        "evidence_groups": [{
            "group_id": "g1", "required": True,
            "evidence_ids": [r["evidence_id"] for r in rows], "search_attempts": [],
        }],
        "gaps": [], "conflicts": [],
    }


def _page_card_rows() -> tuple[list[dict], list[str]]:
    # 25-28 页共 4+2+3+4=13 张同页文本完全相同的图片卡片，前面再放 30 张其他页同文本卡片抢配额
    other_cards = [_card(f"ev_other_{i}", 2 + (i % 10)) for i in range(30)]
    target_cards = (
        [_card(f"ev_p25_{i}", 25) for i in range(4)]
        + [_card(f"ev_p26_{i}", 26) for i in range(2)]
        + [_card(f"ev_p27_{i}", 27) for i in range(3)]
        + [_card(f"ev_p28_{i}", 28) for i in range(4)]
    )
    ids = [c["evidence_id"] for c in target_cards]
    return [*other_cards, *target_cards], ids


def test_reviewer_answer_view_extra_priority_keeps_all_hint_cards():
    cards, hint_ids = _page_card_rows()
    texts = [
        {
            "evidence_id": f"ev_t{i}", "unit_id": f"ut_{i}", "document_id": "doc1",
            "record_type": "text", "body_text": f"paragraph {i} " + "word " * 40,
            "page_numbers": [i + 1], "source_refs": [], "title_path": [],
        }
        for i in range(30)
    ]
    rows = [*texts, *cards]
    review = {"status": "need_more", "answer_evidence_ids": [], "open_evidence_ids": []}

    base_view, *_ = build_reviewer_answer_view(
        [_ctx(rows)], view_chars=20000, latest_review=review,
        final_open_ids=[], has_vision_assets=True, filter_mode="conservative_append",
        pool_mode="content_first", asset_card_max_items=20, asset_card_char_ratio=0.25,
    )
    base_ids = {r["evidence_id"] for r in base_view["evidence"]}
    assert len(set(hint_ids) & base_ids) < len(hint_ids)  # 旧默认会被去重/配额裁掉

    view, *_ = build_reviewer_answer_view(
        [_ctx(rows)], view_chars=20000, latest_review=review,
        final_open_ids=[], has_vision_assets=True, filter_mode="conservative_append",
        pool_mode="content_first", asset_card_max_items=20, asset_card_char_ratio=0.25,
        extra_priority_ids=hint_ids,
    )
    got = {r["evidence_id"] for r in view["evidence"]}
    assert set(hint_ids) <= got
    assert view["used_chars"] <= 20000

    # 白名单约束：ready + strict 点名白名单下，extra_priority_ids 不能偷偷塞进白名单外卡片
    strict_review = {
        "status": "ready", "answer_evidence_ids": ["ev_t1"], "open_evidence_ids": [],
    }
    strict_view, only_ids, *_ = build_reviewer_answer_view(
        [_ctx(rows)], view_chars=20000, latest_review=strict_review,
        final_open_ids=[], has_vision_assets=True, filter_mode="strict",
        pool_mode="content_first", extra_priority_ids=hint_ids,
    )
    assert only_ids == ["ev_t1"]
    strict_got = {r["evidence_id"] for r in strict_view["evidence"]}
    assert strict_got == {"ev_t1"}


# ---------------------------------------------------------------------------
# 5. chat.py 端到端接线：显式页资产卡片进入回答器实际看到的 evidence_view
# ---------------------------------------------------------------------------

class _Planner:
    def plan(self, question, history, *, budget):
        return build_query_plan(
            question, task_type="semantic", document_ids=["doc1"],
            limits={"top_k": 5, "candidate_k": 10, "context_budget_chars": 20000, "max_refill_rounds": 0},
        )


class _Reviewer:
    def review(self, question, contexts, evidence_view, previous_reviews, *, budget):
        return {
            "schema_version": "evidence-review.v1", "status": "need_more",
            "reason": "page 28 inventory retrieval_mode looks mixed", "clarification": "",
            "query": "", "task_type": "semantic", "document_ids": [],
            "new_evidence_groups": [], "limits": {},
            "answer_evidence_ids": [], "open_evidence_ids": [],
        }


class _Answerer:
    max_tokens = 1000
    response_format = True

    def __init__(self):
        self.last_raw_candidate = None
        self.views: list[dict] = []

    def answer(self, question, evidence_view, *, answer_mode, gaps, budget, images=(), **kw):
        self.views.append(deepcopy(evidence_view))
        first_id = evidence_view["evidence"][0]["evidence_id"] if evidence_view.get("evidence") else ""
        return {
            "schema_version": "chat-answer.v1", "status": "partial",
            "answer": "部分证据 [ev_tmp]" if not first_id else f"部分证据 [{first_id}]",
            "evidence_ids": [first_id] if first_id else [],
        }


class _ServiceStub:
    index_id = "sha256:v62"
    page_number_offsets = {"knowledge_units": {}}

    def __init__(self, rows):
        self.rows = rows

    def build_task_context(self, plan, principals, open_evidence=()):
        return _ctx(deepcopy(self.rows))


def test_chat_engine_passes_hint_card_priority_to_answerer_view():
    cards, hint_ids = _page_card_rows()
    ans = _Answerer()
    engine = AdaptiveChatEngine(
        service=_ServiceStub(cards), principals={"group:dev"},
        planner=_Planner(), reviewer=_Reviewer(), answerer=ans,
        guardrails=PlanGuardrails(max_groups=4), max_replan_rounds=0,
        delivery_page_mode="candidate_pages", answer_context_page_delivery="off",
        answer_view_filter_mode="conservative_append", evidence_pool_mode="content_first",
        vision_asset_root=None,
    )
    q = "How many pictures are shown in Pages 25-28?"
    result = engine.run_turn(q, {})
    assert ans.views, "answerer should be called"
    final_view_ids = {r["evidence_id"] for r in ans.views[-1].get("evidence") or []}
    assert set(hint_ids) <= final_view_ids
    assert set(hint_ids) <= set(result["answer_view_evidence_ids"])


# ---------------------------------------------------------------------------
# 6. candidate_pages 交付：已满足线索不补 h-off / 不凑无关页，同 hint 只交付一张，锚点优先卡片
# ---------------------------------------------------------------------------

def _delivery_row(eid: str, page: int, *, asset: bool = False, text: str | None = None) -> dict:
    r = _card(eid, page) if asset else {
        "evidence_id": eid, "unit_id": f"u_{eid}", "document_id": "doc1",
        "record_type": "text", "body_text": text or f"body text {eid}",
        "search_text": "", "context_prefix": "", "page_numbers": [page], "title_path": [],
        "source_refs": [{"block_id": f"b_{eid}", "page_number": page, "page_image_ref": f"pages/{page:04d}.png"}],
        "retrieval": {"mode": "hybrid_rrf"},
    }
    return r


def test_delivery_does_not_stuff_pages_when_range_already_on_desk(monkeypatch):
    from online.answer_context_delivery import _apply_conservative_append

    rows = []
    for p in (8, 9, 18, 19, 20, 21, 23):
        rows.append(_delivery_row(f"ev_txt_{p}", p, text=f"figure people page {p}"))
        rows.append(_delivery_row(f"ev_card_{p}", p, asset=True))
    contexts = [_ctx(rows)]
    review = [{"status": "need_more", "open_evidence_ids": [], "answer_evidence_ids": []}]
    # Final Open 已经把物理页 18、19 整页图放桌面上了
    current_images = [
        {"audit": {"document_id": "doc1", "page_number": 18, "source_type": "page", "evidence_id": "ev_card_18", "sha256": "a"}},
        {"audit": {"document_id": "doc1", "page_number": 19, "source_type": "page", "evidence_id": "ev_card_19", "sha256": "b"}},
    ]
    plan = plan_candidate_delivery_pages(
        contexts, {"evidence": rows}, review,
        "How many people can be found in the figures in Pages 18-19?",
        current_images, page_offsets={"doc1": -2},
    )
    assert plan == []  # 旧逻辑会先推 [20, 21]（h-off），改松后又会推 [8, 9] 凑满配额

    # 若 18、19 尚未上桌面：计划里原页排在最前，偏移页只做后备
    plan_fresh = plan_candidate_delivery_pages(
        contexts, {"evidence": rows}, review,
        "How many people can be found in the figures in Pages 18-19?",
        [], page_offsets={"doc1": -2},
    )
    assert [it["key"][1] for it in plan_fresh[:2]] == [18, 19]
    assert [it["hint_group"] for it in plan_fresh[:2]] == [18, 19]

    class _Svc:
        page_number_offsets = {"knowledge_units": {"doc1": -2}}

    def fake_direct(ctxs, doc, page_number, eid, **kw):
        return {
            "audit": {
                "document_id": doc, "page_number": page_number, "source_type": "page",
                "evidence_id": eid, "sha256": f"sha_{page_number}",
            }
        }, None

    import online.vision as vision_mod
    monkeypatch.setattr(vision_mod, "build_direct_page_image", fake_direct)

    merged, trace, prompt = _apply_conservative_append(
        contexts=contexts, evidence_view={"evidence": rows}, reviews=review,
        current_images=[], service=_Svc(), asset_root="unused", page_root=None,
        max_pages=2, trace={}, question="How many people can be found in the figures in Pages 18-19?",
        selection_mode="candidate_pages",
    )
    # 真实执行交付：只给 18、19 两张原页，绝不把后备 20、21 也一起塞进模型手里
    assert trace.get("attached_delivery_pages") == [18, 19], trace

    # 原页文件缺失时，偏移兜底页仍然能顶上（每条线索各补一张，不会超额）
    def fake_direct_missing_18(ctxs, doc, page_number, eid, **kw):
        if page_number == 18:
            return None, "missing"
        return fake_direct(ctxs, doc, page_number, eid, **kw)

    monkeypatch.setattr(vision_mod, "build_direct_page_image", fake_direct_missing_18)
    merged2, trace2, _ = _apply_conservative_append(
        contexts=contexts, evidence_view={"evidence": rows}, reviews=review,
        current_images=[], service=_Svc(), asset_root="unused", page_root=None,
        max_pages=2, trace={}, question="How many people can be found in the figures in Pages 18-19?",
        selection_mode="candidate_pages",
    )
    assert set(trace2.get("attached_delivery_pages") or []) == {20, 19}, trace2


def test_delivery_prefers_visible_card_anchor_and_groups_hint_fallback():
    rows = [
        _delivery_row("ev_garbage_txt", 25, text="YU MABLE IN THE ZAINE JINGLE"),
        _delivery_row("ev_c25_a", 25, asset=True),
        _delivery_row("ev_c25_b", 25, asset=True),
        _delivery_row("ev_p27_txt", 27, text="paragraph on 27"),
        _delivery_row("ev_p27_off", 23, text="paragraph on 23"),
    ]
    view = {"evidence": [rows[0], rows[1], rows[2], rows[3]]}  # ev_c25_a 在视图里
    plan = plan_candidate_delivery_pages(
        [_ctx(rows)], view, [{"status": "need_more", "open_evidence_ids": []}],
        "How many pictures on Page 25?", [], page_offsets={"doc1": -2},
    )
    item25 = next(it for it in plan if it["key"][1] == 25)
    assert item25["anchor_eid"] == "ev_c25_a"  # 用视图内真实图片卡片给整页图当标签，不拿乱码文本行
    assert item25["hint_group"] == 25
    # 原页 25 与兜底偏移页 23 都带同一个 hint_group=25，供执行端保证同线索最多交付一张
    item23 = next((it for it in plan if it["key"][1] == 23), None)
    if item23 is not None:
        assert item23.get("hint_group") == 25
