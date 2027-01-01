"""v7 集大成配置与两个新开关（search_scope_boost / visual_answer_crop_delivery）单测（0 API）。"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/eval"))

from online import EvidenceTaskService, build_query_plan  # noqa: E402
from online.chat import AdaptiveChatEngine  # noqa: E402
import run_xiaorag as rx  # noqa: E402
import run_v7_exp116 as v7  # noqa: E402

SECURITY = {"classification": "public", "allowed_principals": ["group:dev"]}


def _base_argv() -> list[str]:
    return [
        "--tasks", "t.jsonl", "--task-manifest", "m.json", "--index", "idx",
        "--output-dir", "out", "--principal", "group:dev", "--base-url", "http://localhost:9/v1",
        "--model", "m",
    ]


def _unit(uid: str, page: int, text: str) -> dict:
    return {
        "schema_version": "retrieval-unit.v1", "unit_id": uid, "document_id": "doc1",
        "parent_id": f"{uid}_p", "embedding_text": text, "body_text": text,
        "context_prefix": "", "title_path": ["Results"], "clause_path": [],
        "source_refs": [{"block_id": f"{uid}_b", "page_number": page}],
        "page_numbers": [page], "security": dict(SECURITY),
        "quality_status": "pass", "asset_refs": [], "kind": "section",
        "content_hash": f"h_{uid}",
    }


class _FakeSession:
    def __init__(self, units):
        self.units_by_id = {u["unit_id"]: u for u in units}
        self.parents_by_id = {}
        self.local_manifest = {"page_number_offsets": {}}

    def search(self, query, **options):
        allowed = set(options["allowed_unit_ids"])
        pool = sorted(uid for uid in self.units_by_id if uid in allowed)
        return [{"unit_id": uid, "mode": "hybrid_rrf", "rank": r, "score": 1.0 / r}
                for r, uid in enumerate(pool[:options["top_k"]], 1)]


def test_default_cli_config_omits_all_new_keys():
    ns = rx.build_parser().parse_args(_base_argv())
    cfg = rx._config(ns)
    assert "search_scope_boost" not in cfg
    assert "visual_answer_crop_delivery" not in cfg
    assert "context_view_content_page_cap" not in cfg


def test_nondefault_cli_flags_written_to_config():
    ns = rx.build_parser().parse_args(_base_argv() + [
        "--search-scope-boost", "off",
        "--visual-answer-crop-delivery", "off",
        "--context-view-content-page-cap", "1",
    ])
    cfg = rx._config(ns)
    assert cfg["search_scope_boost"] is False
    assert cfg["visual_answer_crop_delivery"] is False
    assert cfg["context_view_content_page_cap"] == 1


def test_v7_cmd_matches_7051_frozen_plus_expected_deltas():
    p = v7.preset_116_paths()
    cmd = v7.build_v7_run_cmd(
        tasks=p["tasks"], task_manifest=p["manifest"], index_dir=p["index"],
        run_dir=ROOT / "outputs/eval/_test_v7_run", vision_page_root=p["vision_page_root"],
        base_url="https://api.deepseek.com/v1", model="deepseek-flash",
        api_key_env="XIAORAG_LLM_API_KEY",
    )
    parser = rx.build_parser()
    ns = parser.parse_args(cmd[2:])
    rx.validate_vision_cascade_args(ns, parser)
    cfg = rx._config(ns)

    ref = json.loads(
        (ROOT / "outputs/eval/mmlong-holdout-v68view-scope-run/run-manifest.json").read_text(encoding="utf-8")
    )["frozen"]
    behavior_keys = [
        "candidate_ledger", "retrieval_enumeration_boost", "enum_page_boost",
        "enum_page_view_chars", "enum_page_max_pages",
        "v68_scope_page_lock", "v68_footer_page_labels", "v68_aligned_page_images",
        "v68_ledger_discipline", "v68_image_max_pages",
        "protect_full_scan_inventory", "evidence_pool_mode", "page_hint_mode",
        "delivery_page_mode", "citation_repair", "promotion_gate",
        "review_handoff", "review_self_consistency_gate", "ready_list_count_delivery",
        "eval_contract_v2", "eval_contract_v3", "answer_view_filter_mode",
        "answer_context_page_delivery", "neighbor_expansion", "vision_cascade_mode",
    ]
    for k in behavior_keys:
        assert cfg[k] == ref[k], f"{k}: {cfg[k]!r} != ref {ref[k]!r}"

    # v7 相对 best_scope 的三个显式增量 + 保持默认开启的视觉补交付
    assert cfg["retrieval_fusion_kernel"] == "quantile_linear"
    assert cfg["context_view_content_page_cap"] == 1
    assert cfg["search_scope_boost"] is False
    assert cfg.get("visual_answer_crop_delivery", True) is True


def test_service_search_scope_boost_off_skips_scope_trace_and_keeps_baseline():
    units = [
        _unit("u1", 1, "revenue 10 million on page 1"),
        _unit("u2", 2, "revenue 20 million on page 2"),
    ]
    routing_on = {"enum_page_boost": True, "parent_expansion": "off"}
    routing_off = {"enum_page_boost": True, "parent_expansion": "off", "search_scope_boost": False}

    svc_on = EvidenceTaskService(_FakeSession(units), index_id="idx", accepted_quality_statuses=("pass",), routing=routing_on)
    svc_off = EvidenceTaskService(_FakeSession(units), index_id="idx", accepted_quality_statuses=("pass",), routing=routing_off)
    assert svc_on.search_scope_boost is True
    assert svc_off.search_scope_boost is False

    plan = build_query_plan(
        "q", task_type="semantic", document_ids=["doc1"],
        limits={"top_k": 5, "candidate_k": 20, "context_budget_chars": 20000},
    )
    for q in (
        "How many people are in the photo?",
        "List all topics in this document.",
        "What is the revenue on page 1?",
    ):
        c_on = svc_on.build_task_context(plan, principals={"group:dev"}, question=q)
        c_off = svc_off.build_task_context(plan, principals={"group:dev"}, question=q)
        assert "search_scope" not in c_off["expansion"]
        # 对非 search_scope 改写证据集的题型（local/global），off 与 on 的证据列表完全一致
        if c_on["expansion"].get("search_scope", {}).get("action") in ("keep_baseline", None):
            assert c_off["evidence"] == c_on["evidence"]
            assert c_off["expansion"] == {
                k: v for k, v in c_on["expansion"].items() if k != "search_scope"
            }


def test_service_invalid_search_scope_boost_rejected():
    with pytest.raises(ValueError, match="search_scope_boost"):
        EvidenceTaskService(
            _FakeSession([_unit("u1", 1, "x")]), index_id="idx",
            routing={"search_scope_boost": "off"},
        )


def test_chat_engine_visual_crop_delivery_flag_validation_and_default():
    from online.planner import PlanGuardrails
    gr = PlanGuardrails(
        max_groups=8, max_top_k=10, max_candidate_k=50, max_context_budget_chars=20000,
        allowed_document_ids=("doc1",),
    )
    common = dict(
        service=object(), principals={"group:dev"}, planner=object(), reviewer=object(), answerer=object(),
        guardrails=gr,
    )
    e_def = AdaptiveChatEngine(**common)
    assert e_def.visual_answer_crop_delivery is True
    e_off = AdaptiveChatEngine(**common, visual_answer_crop_delivery=False)
    assert e_off.visual_answer_crop_delivery is False
    with pytest.raises(ValueError, match="visual_answer_crop_delivery"):
        AdaptiveChatEngine(**common, visual_answer_crop_delivery="off")  # type: ignore[arg-type]
