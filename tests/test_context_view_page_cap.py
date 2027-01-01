"""验证上下文视图两轮页级多样性装填参数 content_page_cap：默认零变化、预算安全、全链路传参正确。"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from online.chat import AdaptiveChatEngine
from online.context_views import build_reviewer_answer_view, evidence_prompt_view


def make_row(eid: str, pages: list[int], text_len: int, *, card: bool = False) -> dict:
    return {
        "evidence_id": eid,
        "document_id": "doc1",
        "unit_id": f"u_{eid}",
        "parent_id": f"p_{pages[0]}",
        "record_type": "asset" if card else "text",
        "evidence_origin": "derived_asset_inventory_text" if card else "original_document_text",
        "context_prefix": "",
        "body_text": ("x" * text_len),
        "search_text": ("x" * text_len),
        "title_path": ["章节"],
        "page_numbers": pages,
        "source_refs": [],
        "quality_status": "pass",
        "evidence_source": "knowledge_units",
    }


def make_contexts() -> list[dict]:
    # 页 1 连续 3 个大正文块（按行号轮转时排在前面）；页 2、页 3 各有 1 个较小正文块排在后面
    rows_c1 = [
        make_row("e_p1_a", [1], 9000),
        make_row("e_p1_b", [1], 9000),
        make_row("e_p2_a", [2], 3000),
    ]
    rows_c2 = [
        make_row("e_p1_c", [1], 6000),
        make_row("e_p3_a", [3], 3000),
    ]
    return [
        {"task_id": "t1", "evidence_source": "knowledge_units", "evidence": rows_c1},
        {"task_id": "t2", "evidence_source": "knowledge_units", "evidence": rows_c2},
    ]


POOL = dict(pool_mode="content_first", asset_card_max_items=20, asset_card_char_ratio=0.25, protect_full_scan_inventory=True)


def load_run_xiaorag_module():
    spec = importlib.util.spec_from_file_location("run_xiaorag_cli", ROOT / "scripts/eval/run_xiaorag.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestContentPageCap(unittest.TestCase):
    def test_default_zero_matches_legacy_everywhere(self):
        ctxs = make_contexts()
        for pool in (
            dict(pool_mode="baseline"),
            dict(POOL, protect_full_scan_inventory=False),
            POOL,
        ):
            for only in (None, ["e_p1_b", "e_p2_a", "e_p3_a"]):
                a = evidence_prompt_view(ctxs, max_chars=20000, only_ids=only, **pool)
                b = evidence_prompt_view(ctxs, max_chars=20000, only_ids=only, content_page_cap=0, **pool)
                self.assertEqual(a, b)
                self.assertLessEqual(b["used_chars"], 20000)

    def test_cap1_prioritizes_distinct_pages_under_tight_budget(self):
        ctxs = make_contexts()
        # 预算 19,000：页1两块(9000+9000≈18600)先装满，页2小块进不来（原版顺序）；cap=1 让页2/页3代表块先进
        view0 = evidence_prompt_view(ctxs, max_chars=19000, content_page_cap=0, **POOL)
        view1 = evidence_prompt_view(ctxs, max_chars=19000, content_page_cap=1, **POOL)
        ids0 = {r["evidence_id"] for r in view0["evidence"]}
        ids1 = {r["evidence_id"] for r in view1["evidence"]}
        pages0 = {p for r in view0["evidence"] for p in r["page_numbers"]}
        pages1 = {p for r in view1["evidence"] for p in r["page_numbers"]}
        self.assertLessEqual(view0["used_chars"], 19000)
        self.assertLessEqual(view1["used_chars"], 19000)
        self.assertGreater(len(pages1), len(pages0))
        # cap=1 只是重排顺序，非点名候选总量不变：只要预算足够大，两者选中的集合必须完全一致
        full0 = evidence_prompt_view(ctxs, max_chars=100000, content_page_cap=0, **POOL)
        full1 = evidence_prompt_view(ctxs, max_chars=100000, content_page_cap=1, **POOL)
        self.assertEqual(
            {r["evidence_id"] for r in full0["evidence"]},
            {r["evidence_id"] for r in full1["evidence"]},
        )
        self.assertEqual(full0["used_chars"], full1["used_chars"])
        self.assertIsNotNone(ids0 | ids1)

    def test_priority_ids_not_restricted_by_page_cap(self):
        ctxs = make_contexts()
        prio = ["e_p1_a", "e_p1_b", "e_p1_c"]
        # 充足预算下，同一页的多个点名单元不应被 page_cap 限制，全部装入
        v_full = evidence_prompt_view(ctxs, max_chars=40000, priority_ids=prio, content_page_cap=1, **POOL)
        ids_full = [r["evidence_id"] for r in v_full["evidence"]]
        for p in prio:
            self.assertIn(p, ids_full)
        # 紧张预算下，点名队列本身完全不受 cap 重排影响：cap=0 与 cap=1 装出的点名前缀完全一致
        a = evidence_prompt_view(ctxs, max_chars=19500, priority_ids=prio, content_page_cap=0, **POOL)
        b = evidence_prompt_view(ctxs, max_chars=19500, priority_ids=prio, content_page_cap=1, **POOL)
        a_prio = [r["evidence_id"] for r in a["evidence"] if r["evidence_id"] in prio]
        b_prio = [r["evidence_id"] for r in b["evidence"] if r["evidence_id"] in prio]
        self.assertEqual(a_prio, b_prio)

    def test_build_reviewer_answer_view_passthrough_and_budget(self):
        ctxs = make_contexts()
        review = {"status": "ready", "answer_evidence_ids": ["e_p2_a", "e_p3_a"]}
        a = build_reviewer_answer_view(
            ctxs, view_chars=20000, latest_review=review, has_vision_assets=False,
            filter_mode="conservative_append", max_extra_items=8, **POOL,
        )
        b = build_reviewer_answer_view(
            ctxs, view_chars=20000, latest_review=review, has_vision_assets=False,
            filter_mode="conservative_append", max_extra_items=8, content_page_cap=0, **POOL,
        )
        self.assertEqual(a[0], b[0])
        c = build_reviewer_answer_view(
            ctxs, view_chars=20000, latest_review=review, has_vision_assets=False,
            filter_mode="conservative_append", max_extra_items=8, content_page_cap=1, **POOL,
        )
        self.assertLessEqual(c[0]["used_chars"], 20000)
        c_ids = {r["evidence_id"] for r in c[0]["evidence"]}
        self.assertTrue({"e_p2_a", "e_p3_a"} <= c_ids)

    def test_invalid_cap_rejected(self):
        for bad in (-1, True, 1.5, "1", 51):
            with self.assertRaises(ValueError):
                evidence_prompt_view(make_contexts(), max_chars=20000, content_page_cap=bad, **POOL)
            with self.assertRaises(ValueError):
                build_reviewer_answer_view(
                    make_contexts(), view_chars=20000, latest_review=None,
                    has_vision_assets=False, content_page_cap=bad, **POOL,
                )

    def test_chat_engine_pool_kwargs_integration(self):
        base_kw = dict(
            service=object(), principals={"group:engineering"},
            planner=object(), reviewer=object(), answerer=object(),
            guardrails=object(), evidence_pool_mode="content_first",
        )
        eng0 = AdaptiveChatEngine(**base_kw)
        self.assertEqual(eng0._pool_kwargs()["content_page_cap"], 0)
        eng1 = AdaptiveChatEngine(**base_kw, context_view_content_page_cap=1)
        self.assertEqual(eng1._pool_kwargs()["content_page_cap"], 1)

    def test_run_xiaorag_cli_config_and_engine_wiring(self):
        mod = load_run_xiaorag_module()
        base_argv = [
            "--tasks", "t.jsonl", "--task-manifest", "m.json", "--index", "idx",
            "--output-dir", "out", "--principal", "group:engineering",
        ]
        args0 = mod.build_parser().parse_args(base_argv)
        cfg0 = mod._config(args0)
        self.assertNotIn("context_view_content_page_cap", cfg0)

        args1 = mod.build_parser().parse_args(base_argv + ["--context-view-content-page-cap", "1"])
        cfg1 = mod._config(args1)
        self.assertEqual(cfg1["context_view_content_page_cap"], 1)

        from evaluation.runner import _engine_for_task
        import types
        from online import EvidenceTaskService  # noqa: F401 确认模块可导入

        service = types.SimpleNamespace(index_dir=Path("idx"), page_number_offsets={})
        for cfg, expected in ((cfg0, 0), (cfg1, 1)):
            eng = _engine_for_task(
                service=service, client=None,
                task={"documents": [{"document_id": "d1"}]}, config=cfg,
            )
            self.assertEqual(eng.context_view_content_page_cap, expected)
            self.assertEqual(eng._pool_kwargs()["content_page_cap"], expected)

    def test_qlinear_wrapper_dry_run_passthrough(self):
        import contextlib
        import io
        import runpy
        import types
        from unittest import mock

        script = ROOT / "scripts/eval/run_qlinear_main.py"

        def run_dry(extra):
            buf = io.StringIO()
            argv = ["run_qlinear_main.py", "--preset", "new100", "--dry-run", *extra]
            with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(buf):
                try:
                    runpy.run_path(str(script), run_name="__main__")
                except SystemExit as exc:
                    self.assertEqual(exc.code, 0)
            return buf.getvalue()

        out0 = run_dry([])
        self.assertIn("--dry-run 预检全部通过（0 API 调用）", out0)
        self.assertNotIn("--context-view-content-page-cap", out0)

        out1 = run_dry(["--content-page-cap", "1"])
        self.assertIn("--dry-run 预检全部通过（0 API 调用）", out1)
        self.assertIn("--context-view-content-page-cap 1", out1)
        self.assertIn("qlinear-main-new100-best-scope-cpc1", out1)

    def test_base_config_best_scope_matches_70pct_frozen_and_v63_unchanged(self):
        import sys as _sys
        _sys.path.insert(0, str(ROOT / "scripts/eval"))
        import importlib.util as iu
        spec = iu.spec_from_file_location("rqm", ROOT / "scripts/eval/run_qlinear_main.py")
        rqm = iu.module_from_spec(spec)
        spec.loader.exec_module(rqm)

        spec2 = iu.spec_from_file_location("rx", ROOT / "scripts/eval/run_xiaorag.py")
        rx = iu.module_from_spec(spec2)
        spec2.loader.exec_module(rx)

        best_f = json.loads(
            (ROOT / "outputs/eval/mmlong-holdout-v68view-scope-run/run-manifest.json").read_text(encoding="utf-8")
        )["frozen"]
        defs = rqm.preset_defaults("new100")
        cmd = rqm.build_arm_run_cmd(
            base_config="best_scope", tasks=defs["tasks"], task_manifest=defs["manifest"],
            index_dir=defs["index"], run_dir=Path("var/debug/_test_bs_run"),
            vision_page_root=defs["vision_page_root"], base_url="https://api.deepseek.com/v1",
            model="deepseek-flash", api_key_env="XIAORAG_LLM_API_KEY", fusion_kernel="quantile_linear",
        )
        args = rx.build_parser().parse_args(cmd[2:])
        cfg = rx._config(args)
        ignore = {"embedding_model", "vision_page_root", "embedding_batch_size", "embedding_device",
                  "retrieval_device", "retrieval_embed_batch_size", "retrieval_exp_tau_bm25",
                  "retrieval_exp_tau_dense", "retrieval_fusion_kernel", "retrieval_quantile_lo", "retrieval_quantile_hi"}
        for k, v in best_f.items():
            if k in ignore or k in ("task_set_sha256", "index_id"):
                continue
            self.assertEqual(cfg.get(k), v, f"best_scope 键 {k} 与 70.51% 配置不一致: {cfg.get(k)} != {v}")

        cmd_v63 = rqm.build_arm_run_cmd(
            base_config="v63", tasks=defs["tasks"], task_manifest=defs["manifest"],
            index_dir=defs["index"], run_dir=Path("var/debug/_test_v63_run"),
            vision_page_root=defs["vision_page_root"], base_url="https://api.deepseek.com/v1",
            model="deepseek-flash", api_key_env="XIAORAG_LLM_API_KEY", fusion_kernel="rrf",
        )
        args_v63 = rx.build_parser().parse_args(cmd_v63[2:])
        cfg_v63 = rx._config(args_v63)
        self.assertEqual(cfg_v63["candidate_ledger"], "off")
        self.assertEqual(cfg_v63["retrieval_enumeration_boost"], False)


if __name__ == "__main__":
    unittest.main()
