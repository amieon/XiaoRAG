from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_module():
    path = ROOT / "scripts" / "eval" / "run_v4_full116.py"
    spec = importlib.util.spec_from_file_location("run_v4_full116", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_build_run_args_uses_hfix_index_and_filter_mode_and_frozen_v3_budgets():
    mod = _load_module()
    args = mod.build_run_args(
        tasks=Path("t.jsonl"), task_manifest=Path("m.json"),
        index_dir=Path("var/new-index"), run_dir=Path("out/run"),
        vision_page_root=Path("var/parsed"),
        answer_view_filter_mode="conservative_append", answer_view_filter_max_extra=8,
        resume=True,
    )
    def val(flag: str) -> str:
        return args[args.index(flag) + 1]
    assert val("--index") == "var\\new-index" or val("--index") == "var/new-index"
    assert val("--answer-view-filter-mode") == "conservative_append"
    assert val("--answer-view-filter-max-extra") == "8"
    assert val("--max-model-calls") == "24"
    assert val("--evidence-view-chars") == "20000"
    assert val("--evidence-synthesis") == "off"
    assert "--direct-plan" in args and "--concise-answers" in args and "--resume" in args


def test_is_main_run_completed_checks_status_and_count(tmp_path):
    mod = _load_module()
    assert mod.is_main_run_completed(tmp_path, 116) is False
    (tmp_path / "run-manifest.json").write_text(
        json.dumps({"status": "completed", "completed_tasks": 116}), encoding="utf-8",
    )
    assert mod.is_main_run_completed(tmp_path, 116) is True
    (tmp_path / "run-manifest.json").write_text(
        json.dumps({"status": "running", "completed_tasks": 40}), encoding="utf-8",
    )
    assert mod.is_main_run_completed(tmp_path, 116) is False
