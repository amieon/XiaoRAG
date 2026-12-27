from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "eval"))

from online import build_query_plan
from online.answering import (
    ANSWER_SYSTEM_PROMPT,
    CONDITION_FIDELITY_ANSWERER_EXTRA,
    CONDITION_FIDELITY_ANSWERER_EXTRA_V2,
    EVAL_ANSWER_CONTRACT_V2_EXTRA,
)
from online.answer_context_delivery import plan_candidate_delivery_pages
from online.chat import AdaptiveChatEngine
from online.context_views import evidence_prompt_view, model_evidence_view
from online.page_hints import cover_intent, parse_page_hints, parse_page_hints_extended
from online.planner import PlanGuardrails, REVIEWER_REFILL_QUERY_V2_EXTRA
from online.service import EvidenceTaskService
from online.vision import build_direct_page_image
from evaluation.runner import _answer_output_instruction


# ---------------------------------------------------------------------------
# 本地夹具（0 API / 0 网络）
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
        "context_prefix": "",
        "title_path": ["Sec"],
        "clause_path": [],
        "content_kinds": ["text"],
        "source_refs": [{"block_id": f"blk_{uid}", "page_number": page, "page_image_ref": f"pages/{page:04d}.png"}],
        "page_numbers": [page],
        "security": {"classification": "internal", "allowed_principals": ["group:engineering"]},
        "quality_status": "unknown",
        "content_hash": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "asset_refs": [],
    }


class _FakeSession:
    def __init__(self, units: list[dict], pool_order: list[str], offsets: dict[str, int] | None = None):
        self.units_by_id = {u["unit_id"]: u for u in units}
        self._pool_order = list(pool_order)
        self.local_manifest = {"page_number_offsets": dict(offsets or {})}
        self.index_dir = Path("var/fake-index")

    def search(self, query, *, allowed_unit_ids, top_k=10, **kwargs):
        allowed = set(allowed_unit_ids)
        uids = [u for u in self._pool_order if u in allowed][:top_k]
        return [
            {"unit_id": uid, "mode": "fake_hybrid", "rank": i, "score": 1.0 / i}
            for i, uid in enumerate(uids, 1)
        ]


def _plan(question: str, *, top_k: int = 3) -> dict:
    return build_query_plan(
        question, task_type="semantic", document_ids=["doc1"],
        limits={"top_k": top_k, "candidate_k": 50, "max_refill_rounds": 0, "context_budget_chars": 20000},
    )


# ---------------------------------------------------------------------------
# 1. 页码线索扩展与封面意图识别
# ---------------------------------------------------------------------------

def test_page_hints_extended_and_cover_intent():
    q = "What date is mentioned on the second page? Format the date as YYYY-MM"
    assert parse_page_hints(q) is None
    assert parse_page_hints_extended(q) is None
    assert parse_page_hints_extended(q, include_ordinals=True) == [2]

    q2 = "Compare page 3 and Page 4 with the 1st page"
    assert parse_page_hints(q2) == [3, 4]
    assert parse_page_hints_extended(q2, include_ordinals=True) == [1, 3, 4]

    assert cover_intent("What is the title on the cover page?") is True
    assert cover_intent("What color is the car on the cover?") is True
    assert cover_intent("What is the front cover slogan?") is True
    assert cover_intent("封面上写了什么？") is True
    assert cover_intent("Which topics does the paper cover?") is False
    assert cover_intent("Does the warranty cover battery damage?") is False


# ---------------------------------------------------------------------------
# 2. service soft_union：前置页直取与跨页不硬封杀
# ---------------------------------------------------------------------------

def _make_service(mode: str) -> EvidenceTaskService:
    units = [
        _text_unit("u_p1_cover", "Report cover title Hamilton municipal study", 1),
        _text_unit("u_p2_copy", "Copyright and publisher catalog number ISBN 0-123", 2),
        _text_unit("u_p3_date", "Correspondence combshj@unk.edu\n\nJuly 2009", 3),
        _text_unit("u_p10_ship", "Maritime shipping regulations appendix schedule", 10),
        _text_unit("u_p17_pop", "Census population of Hamilton in 1890 was 1,862 persons", 17),
    ]
    session = _FakeSession(
        units,
        pool_order=["u_p17_pop", "u_p10_ship", "u_p2_copy", "u_p1_cover", "u_p3_date"],
        offsets={"doc1": -8},
    )
    return EvidenceTaskService(
        session, index_id="sha256:optA-test", accepted_quality_statuses=("unknown",),
        routing={
            "page_hint_mode": mode, "context_pool_mode": "content_first",
            "full_scan_mode": "off",
        },
    )


def test_soft_union_recovers_front_pages_and_cross_page_evidence():
    q_second = "What date is mentioned on the second page? Format the date as YYYY-MM"

    # 序数 "second page" 在 legacy hard 模式下根本不解析页码（parse_page_hints 只认数字）
    hard_ctx = _make_service("hard").build_task_context(
        _plan(q_second), principals={"group:engineering"}, question=q_second,
    )
    assert hard_ctx["evidence_groups"][0]["page_hints"] is None
    assert hard_ctx["evidence_groups"][0]["page_filter"]["applied"] is False
    assert not any("July 2009" in (r.get("body_text") or "") for r in hard_ctx["evidence"])
    assert not any(
        (r.get("retrieval") or {}).get("mode") == "page_direct" for r in hard_ctx["evidence"]
    )

    soft_svc = _make_service("soft_union")
    soft_ctx = soft_svc.build_task_context(
        _plan(q_second), principals={"group:engineering"}, question=q_second,
    )
    grp = soft_ctx["evidence_groups"][0]
    assert grp["page_filter"]["applied"] is False
    assert grp["page_filter"]["mode"] == "soft_union"
    assert grp["page_hints"] == [2]
    # soft_union 识别序数页并触发前置窗口 page_direct 直取（页 3 日期单元被直接注入）
    assert any(
        (r.get("retrieval") or {}).get("mode") == "page_direct" and "July 2009" in (r.get("body_text") or "")
        for r in soft_ctx["evidence"]
    )

    # 题面里的 "map on Page 3" 只是地图位置，人口表在物理页 17：hard 会把页 17 排除，soft_union 放行跨页检索。
    q_map = "What was the population of the city with the largest font on the map on Page 3 in 1890?"
    hard_map = _make_service("hard").build_task_context(
        _plan(q_map), principals={"group:engineering"}, question=q_map,
    )
    soft_map = soft_svc.build_task_context(
        _plan(q_map), principals={"group:engineering"}, question=q_map,
    )
    assert not any("1,862" in (r.get("body_text") or "") for r in hard_map["evidence"])
    assert any("1,862" in (r.get("body_text") or "") for r in soft_map["evidence"])
    # 默认 legacy/hard 下 context 不带多余 mode 键，保证旧配置逐字节复现
    assert "mode" not in hard_map["evidence_groups"][0]["page_filter"]


# ---------------------------------------------------------------------------
# 3. build_direct_page_image：封面 0 单元也能按同文档锚点附物理页 1 原图
# ---------------------------------------------------------------------------

def test_build_direct_page_image_for_cover_page(tmp_path):
    pages_root = tmp_path / "parsed" / "documents"
    doc_dir = pages_root / "doc_folder"
    (doc_dir / "pages").mkdir(parents=True)
    (doc_dir / "source.json").write_text(json.dumps({"document_id": "doc1"}), encoding="utf-8")
    Image.new("RGB", (64, 64), (200, 30, 30)).save(doc_dir / "pages" / "0001.png")
    Image.new("RGB", (64, 64), (30, 30, 200)).save(doc_dir / "pages" / "0005.png")

    row_p5 = _text_unit("u5", "body on page 5", 5)
    row_p5["evidence_id"] = "ev_p5"
    contexts = [{
        "status": "sufficient", "evidence_source": "knowledge_units",
        "evidence": [row_p5], "evidence_groups": [], "gaps": [], "conflicts": [],
    }]

    img, err = build_direct_page_image(
        contexts, "doc1", 1, "ev_p5",
        service=object(), asset_root=tmp_path, page_root=pages_root,
    )
    assert err is None and img is not None
    assert img["audit"]["evidence_id"] == "ev_p5"
    assert img["audit"]["page_number"] == 1
    assert img["audit"]["source_type"] == "page"
    assert img["audit"]["document_id"] == "doc1"
    assert img["audit"]["sha256"] != ""

    # 锚点不在已授权 contexts 中则拒绝
    _, err_bad = build_direct_page_image(
        contexts, "doc1", 1, "ev_foreign",
        service=object(), asset_root=tmp_path, page_root=pages_root,
    )
    assert err_bad == "direct_page_anchor_not_in_context"


# ---------------------------------------------------------------------------
# 4. plan_candidate_delivery_pages：按真实候选页选页而非被截断视图瞎补
# ---------------------------------------------------------------------------

def _ctx_rows(rows):
    return {
        "status": "sufficient", "evidence_source": "knowledge_units",
        "evidence": rows, "evidence_groups": [], "gaps": [], "conflicts": [],
    }


def _card_row(eid: str, page: int) -> dict:
    r = _text_unit(f"u_{eid}", f"asset inventory: page {page}; type image; caption: none", page)
    r["evidence_id"] = eid
    r["record_type"] = "asset"
    r["evidence_origin"] = "derived_asset_inventory_text"
    r["retrieval"] = {"mode": "full_scan", "full_scan_kind": "asset_inventory"}
    return r


def test_plan_candidate_delivery_pages_covers_target_entity_page_and_cover():
    cards = [_card_row(f"ev_c{i}", 12 + (i % 3)) for i in range(12)]
    r22 = _text_unit("u22", "Photo provided by BRYAN VOON showing engine bay details", 22)
    r22["evidence_id"] = "ev_r22"
    r13b = _text_unit("u13b", "Unrelated paragraph on page 13 about tax forms", 13)
    r13b["evidence_id"] = "ev_r13b"
    rows = cards + [r22, r13b]
    # 模拟 answer_view 被卡片塞满、只剩页 12/13/14 卡片与页 13 一行正文
    view = evidence_prompt_view([_ctx_rows(cards + [r13b])], max_chars=20000, pool_mode="legacy")
    reviews = [{"status": "need_more", "open_evidence_ids": [], "answer_evidence_ids": []}]

    plan = plan_candidate_delivery_pages(
        [_ctx_rows(rows)], view, reviews,
        "In the photo provided by BRYAN VOON, what is shown?", [],
    )
    planned_pages = [item["key"][1] for item in plan]
    assert 22 in planned_pages
    item22 = next(item for item in plan if item["key"][1] == 22)
    assert item22["anchor_eid"] == "ev_r22"
    # 问题不含 Page 1 相关文字时不应盲补页 1（若 open/正文不含页 1）
    assert 1 not in planned_pages[:1]

    cover_plan = plan_candidate_delivery_pages(
        [_ctx_rows(rows)], view, reviews,
        "What is the title on the cover page?", [],
    )
    assert cover_plan[0]["key"] == ("doc1", 1)
    assert cover_plan[0]["direct"] is True
    assert cover_plan[0]["anchor_eid"] in {r["evidence_id"] for r in view["evidence"]}


# ---------------------------------------------------------------------------
# 5. chat.py candidate_pages：补图锚点同步进入最终视图且图片不被裁掉
# ---------------------------------------------------------------------------

class _SP:
    def plan(self, question, history, *, budget):
        return _plan(question)


class _SR:
    def __init__(self, item):
        self.item = item

    def review(self, question, contexts, evidence_view, previous_reviews, *, budget):
        return deepcopy(self.item)


class _SS:
    index_id = "sha256:stub"
    page_number_offsets = {"knowledge_units": {"doc1": -8}}

    def __init__(self, rows):
        self.rows = rows

    def build_task_context(self, plan, principals, open_evidence=()):
        return _ctx_rows(self.rows)


class _RA:
    max_tokens = 1000

    def __init__(self):
        self.last_raw_candidate = None
        self.views = []
        self.images = []

    def answer(self, question, evidence_view, *, answer_mode, gaps, budget, images=(), **kw):
        self.views.append(deepcopy(evidence_view))
        self.images.append(list(images))
        return {
            "schema_version": "chat-answer.v1", "status": "answered",
            "answer": "44% [ev_hidden_anchor]", "evidence_ids": ["ev_hidden_anchor"],
        }


def test_candidate_pages_delivery_syncs_anchor_into_answer_view(monkeypatch):
    # 长文本卡片塞满窄视图，把锚点正文行挤出基础视图
    cards = []
    for i in range(40):
        c = _card_row(f"ev_card{i}", 4)
        c["body_text"] = f"asset inventory page 4 image block caption filler text number {i} " + "x" * 120
        cards.append(c)
    anchor = _text_unit("u_anchor", "Hidden body paragraph on page 9 with the real figure 44%", 9)
    anchor["evidence_id"] = "ev_hidden_anchor"
    rows = cards + [anchor]

    engine = AdaptiveChatEngine(
        service=_SS(rows), principals={"group:engineering"},
        planner=_SP(), reviewer=_SR({
            "schema_version": "evidence-review.v1", "status": "need_more", "reason": "r",
            "clarification": "", "query": "", "task_type": "semantic", "document_ids": [],
            "new_evidence_groups": [], "limits": {}, "answer_evidence_ids": [], "open_evidence_ids": [],
        }),
        answerer=_RA(), guardrails=PlanGuardrails(max_groups=4),
        max_replan_rounds=0, vision_asset_root="unused_asset_root",
        answer_context_page_delivery="conservative_append",
        answer_view_filter_mode="strict", evidence_view_chars=3000,
        delivery_page_mode="candidate_pages",
    )
    # 先确认在未补锚点时，窄字符预算下 anchor 不在基础视图里
    base_view = evidence_prompt_view([_ctx_rows(rows)], max_chars=3000)
    assert "ev_hidden_anchor" not in {r["evidence_id"] for r in base_view["evidence"]}

    fake_img = {
        "mime_type": "image/png", "data_base64": "AAAA",
        "audit": {
            "evidence_id": "ev_hidden_anchor", "document_id": "doc1",
            "page_number": 9, "source_type": "page", "sha256": "cd" * 32,
        },
    }

    def fake_apply(**kw):
        return [fake_img], {
            "status": "applied", "reason": None, "schema_version": "answer-context-page-delivery.v1",
            "attached_delivery_evidence_ids": ["ev_hidden_anchor"],
            "attached_delivery_pages": [9],
        }, {
            "attached_delivery_evidence_ids": ["ev_hidden_anchor"],
            "note": "请结合附图作答",
        }

    monkeypatch.setattr("online.answer_context_delivery.apply_answer_context_delivery", fake_apply)
    res = engine.run_turn("In the photo provided by BRYAN VOON what is shown?", {})

    ans = engine.answerer
    assert len(ans.views) == 1
    final_ids = {r["evidence_id"] for r in ans.views[0]["evidence"]}
    assert "ev_hidden_anchor" in final_ids
    assert res["answer_view_evidence_ids"] and "ev_hidden_anchor" in res["answer_view_evidence_ids"]
    assert len(ans.images[0]) == 1
    assert ans.images[0][0]["audit"]["evidence_id"] == "ev_hidden_anchor"
    assert ans.views[0]["answer_context_page_delivery"]["attached_delivery_evidence_ids"] == ["ev_hidden_anchor"]


# ---------------------------------------------------------------------------
# 6. printed_page_numbers 透传与页码偏移
# ---------------------------------------------------------------------------

def test_printed_page_numbers_only_present_with_nonzero_offset():
    row = _text_unit("u12", "Hamilton population table row", 12)
    row["evidence_id"] = "ev_12"

    v_legacy = evidence_prompt_view([_ctx_rows([row])], max_chars=20000)
    assert "printed_page_numbers" not in v_legacy["evidence"][0]
    assert "printed_page_numbers" not in model_evidence_view(v_legacy)["evidence"][0]

    v_off = evidence_prompt_view([_ctx_rows([row])], max_chars=20000, page_offsets={"doc1": -8})
    assert v_off["evidence"][0]["printed_page_numbers"] == [4]
    assert model_evidence_view(v_off)["evidence"][0]["printed_page_numbers"] == [4]


# ---------------------------------------------------------------------------
# 7. 评测契约 v2：去人数换算、默认值不影响旧 prompt、日常 prompt 红线
# ---------------------------------------------------------------------------

def test_eval_contract_v2_and_prompt_red_lines():
    default_inst = _answer_output_instruction({}, condition_fidelity=False, eval_contract_v2=False)
    assert _answer_output_instruction({}) == default_inst
    assert EVAL_ANSWER_CONTRACT_V2_EXTRA not in default_inst

    v2_inst = _answer_output_instruction({}, condition_fidelity=True, eval_contract_v2=True)
    assert EVAL_ANSWER_CONTRACT_V2_EXTRA in v2_inst
    assert "percentage points" in v2_inst
    assert "JSON 字符串数组" in v2_inst
    assert "样本基数" in EVAL_ANSWER_CONTRACT_V2_EXTRA
    assert "不要自行寻找样本基数换算成人数" in EVAL_ANSWER_CONTRACT_V2_EXTRA

    # 旧的 V1 强制人数换算误伤规则仍保留原样（供旧开关复现），V2 必须去掉并明确禁止自行换算
    assert "四舍五入" in CONDITION_FIDELITY_ANSWERER_EXTRA
    assert "四舍五入" not in CONDITION_FIDELITY_ANSWERER_EXTRA_V2
    assert "不要自行寻找样本基数换算成人数" in CONDITION_FIDELITY_ANSWERER_EXTRA_V2
    assert "页码" in REVIEWER_REFILL_QUERY_V2_EXTRA

    # 日常对话系统提示词红线
    assert "JSON 字符串数组" not in ANSWER_SYSTEM_PROMPT
    assert "基准评测" not in ANSWER_SYSTEM_PROMPT


# ---------------------------------------------------------------------------
# 8. CLI / runner 接线与 frozen 可复现
# ---------------------------------------------------------------------------

def test_optionA_cli_and_runner_plumbing(tmp_path):
    import run_xiaorag as rx

    argv = [
        "--tasks", str(tmp_path / "t.jsonl"), "--task-manifest", str(tmp_path / "m.json"),
        "--index", str(tmp_path / "idx"), "--output-dir", str(tmp_path / "out"),
        "--principal", "group:engineering",
        "--page-hint-mode", "soft_union", "--page-direct-max-units", "16",
        "--delivery-page-mode", "candidate_pages", "--eval-contract-v2",
        "--evidence-pool-mode", "content_first", "--condition-fidelity-prompt",
        "--concise-answers",
    ]
    parser = rx.build_parser() if hasattr(rx, "build_parser") else None
    if parser is None:
        for fname in ("_build_parser", "make_parser", "create_parser"):
            if hasattr(rx, fname):
                parser = getattr(rx, fname)()
                break
    ns = parser.parse_args(argv)
    cfg = rx._config(ns)
    assert cfg["page_hint_mode"] == "soft_union"
    assert cfg["page_direct_max_units"] == 16
    assert cfg["delivery_page_mode"] == "candidate_pages"
    assert cfg["eval_contract_v2"] is True

    # 默认解析必须保持 legacy/hard/off
    ns_def = parser.parse_args(argv[:10])
    cfg_def = rx._config(ns_def)
    assert cfg_def["page_hint_mode"] == "hard"
    assert cfg_def["page_direct_max_units"] == 24
    assert cfg_def["delivery_page_mode"] == "legacy"
    assert cfg_def["eval_contract_v2"] is False

    service = type("S", (), {"session": type("Se", (), {"index_dir": tmp_path})()})()
    task = {"documents": [{"document_id": "doc1"}]}
    from evaluation.runner import _engine_for_task
    engine = _engine_for_task(service=service, client=object(), task=task, config=cfg)
    assert engine.delivery_page_mode == "candidate_pages"
    assert CONDITION_FIDELITY_ANSWERER_EXTRA_V2 in engine.answerer.system_prompt_extra
    assert REVIEWER_REFILL_QUERY_V2_EXTRA in engine.reviewer.extra_system_rules
    assert EVAL_ANSWER_CONTRACT_V2_EXTRA in engine.answerer.output_instruction


# ---------------------------------------------------------------------------
# 9. 选页优先级修正：预算外溢恢复 + 跨页表合并 + 空卡片页不抢占实体页
# ---------------------------------------------------------------------------

def _table_row(eid: str, uid: str, page: int, cells_texts: list[str], prefix: str) -> dict:
    r = _text_unit(uid, "", page)
    r["evidence_id"] = eid
    r["record_type"] = "table_row"
    r["evidence_origin"] = "derived_table_row_not_original_body"
    r["derivation"] = "derived_table_row_not_original_body"
    r["search_text_origin"] = "table_row_cells"
    r["body_text"] = ""
    r["search_text"] = " ".join(cells_texts)
    r["context_prefix"] = prefix
    r["table_row"] = {
        "row_index": 1, "table_row_count": 10,
        "cells": [
            {"col_index": i, "col_span": 1, "row_span": 1, "origin_row_index": 1, "text": t}
            for i, t in enumerate(cells_texts)
        ],
    }
    return r


def test_plan_open_card_pages_do_not_beat_entity_and_table_spans():
    # 审稿 open_evidence_ids 全指向页 12/13/14/16 的 caption:none 卡片，Final Open 已附页 12/13 整页与裁剪
    cards = [_card_row(f"ev_oc{i}", p) for i, p in enumerate((12, 13, 14, 16))]
    open_ids = [c["evidence_id"] for c in cards]
    current_images = [
        {"audit": {"evidence_id": "ev_oc0", "document_id": "doc1", "page_number": 12, "source_type": "page"}},
        {"audit": {"evidence_id": "ev_oc0", "document_id": "doc1", "page_number": 12, "source_type": "crop"}},
        {"audit": {"evidence_id": "ev_oc1", "document_id": "doc1", "page_number": 13, "source_type": "page"}},
        {"audit": {"evidence_id": "ev_oc1", "document_id": "doc1", "page_number": 13, "source_type": "crop"}},
    ]
    reviews = [{"status": "need_more", "open_evidence_ids": open_ids, "answer_evidence_ids": []}]

    # 用例 A：BRYAN VOON 实体正文在页 22（不在 answer_view 里，但在上下文候选里）
    r22 = _text_unit("u22v", "BRYAN VOON, Year 4 Business Student who went for NOC Norway", 22)
    r22["evidence_id"] = "ev_bryan22"
    toc = _text_unit("u_toc", "Appendix A Technical Specification ........................ 31", 2)
    toc["evidence_id"] = "ev_toc2"
    ctx = _ctx_rows(cards + [r22, toc])
    view = {"evidence": [cards[0]]}
    plan = plan_candidate_delivery_pages(
        [ctx], view, reviews, "In the photo provided by BRYAN VOON, how many people wear glasses?", current_images,
    )
    pages = [item["key"][1] for item in plan]
    assert 22 in pages[:2]
    # 已附整页的 12/13 不重复；纯卡片页 14/16 排在页 22 之后
    assert 12 not in pages and 13 not in pages
    assert pages.index(22) < pages.index(14)

    # 用例 B：跨页表 family 在页 31/32（table_row body_text 为空、文本在 cells/context_prefix）
    t31 = _table_row("ev_t31", "u_tbl31:row1", 31, ["Color Profiles", "3D LUT"], "Appendix A: Technical Specification\nMonitor")
    t32 = _table_row("ev_t32", "u_tbl31:row2", 32, ["Dimensions", "179 mm"], "Appendix A: Technical Specification\nMonitor")
    toc2 = _text_unit("u_toc2", "Appendix A Technical Specification ........................ 31", 2)
    toc2["evidence_id"] = "ev_toc_b"
    ctx2 = _ctx_rows(cards + [t31, t32, toc2])
    tplan = plan_candidate_delivery_pages(
        [ctx2], {"evidence": [cards[0]]}, reviews,
        "Among the tables in Appendix, how many columns does table has the largest layout contain?", current_images,
    )
    tpages = [item["key"][1] for item in tplan]
    # 同一跨页表的 31 和 32 绑定相邻出现，并排在目录点线页与卡片页之前
    assert tpages[:2] == [31, 32]
    assert tpages.index(31) < tpages.index(2)


def test_service_last_accepted_cache_and_contexts_merge_does_not_mutate_original():
    units = [
        _text_unit(f"u_c{i}", f"unique filler paragraph {i} " * 25, i + 1) for i in range(8)
    ]
    session = _FakeSession(units, pool_order=[u["unit_id"] for u in units], offsets={})
    svc = EvidenceTaskService(
        session, index_id="sha256:cache-test", accepted_quality_statuses=("unknown",),
        routing={"context_pool_mode": "content_first"},
    )
    # 极小 context_budget_chars 强制制造预算外溢已接受行
    plan = build_query_plan(
        "unique filler paragraph", task_type="semantic", document_ids=["doc1"],
        limits={"top_k": 8, "candidate_k": 20, "max_refill_rounds": 0, "context_budget_chars": 900},
    )
    ctx = svc.build_task_context(plan, principals={"group:engineering"}, question="unique filler paragraph")
    grp = ctx["evidence_groups"][0]
    assert grp["accepted_evidence_count"] > len(ctx["evidence"])
    assert len(svc._last_accepted_evidence) == grp["accepted_evidence_count"]
    missing = set(grp["evidence_ids"]) - {r["evidence_id"] for r in ctx["evidence"]}
    assert missing and all(e in svc._last_accepted_evidence for e in missing)

    before_count = len(ctx["evidence"])
    orig_ctx_list = [ctx]
    merged = AdaptiveChatEngine._contexts_with_budget_extras(orig_ctx_list, svc)
    assert len(ctx["evidence"]) == before_count  # 原对象未被修改
    assert len(merged[-1]["evidence"]) == grp["accepted_evidence_count"]
    assert missing <= {r["evidence_id"] for r in merged[-1]["evidence"]}


def test_end_to_end_candidate_pages_recovers_budget_excluded_anchor_into_view_and_images(tmp_path):
    # 页根目录：pages/0004.png 与 pages/0009.png 都是真 PNG
    pages_root = tmp_path / "pages_root"
    doc_dir = pages_root / "doc_a"
    (doc_dir / "pages").mkdir(parents=True)
    (doc_dir / "manifest.json").write_text(json.dumps({"document_id": "doc1"}), encoding="utf-8")
    for pg in (4, 9):
        Image.new("RGB", (80, 80), (40 * pg, 20, 200)).save(doc_dir / "pages" / f"{pg:04d}.png")

    # 初始 task_contexts.evidence 只有 2 张页 4 卡片（模拟被卡片占满）
    c0 = _card_row("ev_card_a", 4)
    c1 = _card_row("ev_card_b", 4)
    ctx_rows_only_cards = [c0, c1]

    # 预算外溢但已接受集合中的行：页 9 含 BRYAN VOON 正文，evidence_id 必须在 group.evidence_ids 中才会被合并
    extra_row = _text_unit("u_extra9", "BRYAN VOON photo caption: three people wearing glasses at table", 9)
    extra_row["evidence_id"] = "ev_extra_p9"

    class _SvcExtra:
        index_id = "sha256:stub-extra"
        _last_accepted_evidence = {
            "ev_card_a": c0, "ev_card_b": c1, "ev_extra_p9": extra_row,
        }

        def __init__(self):
            pass

        def build_task_context(self, plan, principals, open_evidence=()):
            c = _ctx_rows(ctx_rows_only_cards)
            c["evidence_groups"] = [{
                "group_id": "g1", "required": True,
                "evidence_ids": ["ev_card_a", "ev_card_b", "ev_extra_p9"],
                "context_evidence_ids": ["ev_card_a", "ev_card_b"],
                "search_attempts": [],
            }]
            return c

    ans = _RA()
    ans.result_answer = None
    engine = AdaptiveChatEngine(
        service=_SvcExtra(), principals={"group:engineering"},
        planner=_SP(), reviewer=_SR({
            "schema_version": "evidence-review.v1", "status": "need_more", "reason": "r",
            "clarification": "", "query": "", "task_type": "semantic", "document_ids": [],
            "new_evidence_groups": [], "limits": {}, "answer_evidence_ids": [],
            "open_evidence_ids": ["ev_card_a"],
        }),
        answerer=ans, guardrails=PlanGuardrails(max_groups=4),
        max_replan_rounds=0, vision_asset_root=str(tmp_path / "idx_assets"),
        vision_page_root=str(pages_root), vision_max_pages=2,
        answer_context_page_delivery="conservative_append",
        delivery_page_mode="candidate_pages",
    )
    res = engine.run_turn("In the photo provided by BRYAN VOON how many people are wearing glasses?", {})
    assert res.get("answer") is not None
    # 页 9 原图被真实附给回答器，且 audit.evidence_id 为预算外溢行 ev_extra_p9
    page9_imgs = [
        im for im in ans.images[-1]
        if (im.get("audit") or {}).get("page_number") == 9
        and (im.get("audit") or {}).get("source_type") == "page"
    ]
    assert page9_imgs, f"expected page 9 image, got audits={[(i['audit']['page_number'], i['audit']['source_type']) for i in ans.images[-1]]}"
    assert page9_imgs[0]["audit"]["evidence_id"] == "ev_extra_p9"
    # 该锚点证据 ID 已进入模型实际可见的 evidence_view 与合法引用集合
    final_view_ids = {r["evidence_id"] for r in ans.views[-1]["evidence"]}
    assert "ev_extra_p9" in final_view_ids
    assert "ev_extra_p9" in res["answer_view_evidence_ids"]
    # 且不会真的去读 answer_spec / 预算外溢行未授权 ID 时不合并
    assert "ev_foreign_not_accepted" not in final_view_ids
