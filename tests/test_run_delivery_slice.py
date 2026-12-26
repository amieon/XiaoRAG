from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_module(name: str, rel: str):
    path = ROOT / rel
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_select_slice_takes_all_ans_partial_and_hashed_una_control():
    mod = _load_module("run_delivery_slice", "scripts/eval/run_delivery_slice.py")
    tasks = [
        {"task_id": f"t_ans_p{i}", "should_reject": False} for i in range(3)
    ] + [
        {"task_id": f"t_una_r{i}", "should_reject": True} for i in range(15)
    ] + [
        {"task_id": "t_ans_ok", "should_reject": False},
        {"task_id": "t_una_ready", "should_reject": True},
    ]
    turns = {}
    for t in tasks:
        tid = t["task_id"]
        if tid.startswith("t_ans_p"):
            turns[tid] = {"status": "partial", "reviews": [{"status": "need_more"}]}
        elif tid == "t_ans_ok":
            turns[tid] = {"status": "answered", "reviews": [{"status": "ready"}]}
        elif tid == "t_una_ready":
            turns[tid] = {"status": "answered", "reviews": [{"status": "ready"}]}
        else:
            turns[tid] = {"status": "partial", "reviews": [{"status": "need_more"}]}

    assigned = mod.select_slice(tasks, turns)
    assert sum(1 for v in assigned.values() if v == "ans_partial_v4") == 3
    assert sum(1 for v in assigned.values() if v == "una_nonready_control") == 10
    assert "t_ans_ok" not in assigned and "t_una_ready" not in assigned
    # 幂等与顺序无关
    tasks_rev = list(reversed(tasks))
    assert mod.select_slice(tasks_rev, turns) == assigned


def test_build_subset_writes_consistent_frozen_manifest(tmp_path):
    mod = _load_module("run_delivery_slice_build", "scripts/eval/run_delivery_slice.py")
    from evaluation.io import jsonl_bytes, write_jsonl, write_json

    task_dir = tmp_path / "tasks"
    task_dir.mkdir()
    # 构造最小合法任务太繁琐，直接借用真实 116 题中的 24 题做离线构建测试（若存在）
    real_tasks_p = ROOT / "outputs" / "eval" / "mmlong-exp-116" / "tasks.jsonl"
    real_man_p = ROOT / "outputs" / "eval" / "mmlong-exp-116" / "manifest.json"
    real_turns = ROOT / "outputs" / "eval" / "mmlong-v4-full116-hfix-v1-run" / "turns"
    if not (real_tasks_p.is_file() and real_man_p.is_file() and real_turns.is_dir()):
        return  # 干净克隆无本地数据产物时跳过本集成检查
    import shutil
    shutil.copy2(real_tasks_p, task_dir / "tasks.jsonl")
    shutil.copy2(real_man_p, task_dir / "manifest.json")

    chosen, assigned = mod.build_subset(
        task_dir=task_dir, v4_turns_dir=real_turns, output_dir=tmp_path / "subset",
    )
    assert len(chosen) == 24
    assert len(assigned) == 24
    man = json.loads((tmp_path / "subset" / "manifest.json").read_text(encoding="utf-8"))
    import hashlib
    assert hashlib.sha256((tmp_path / "subset" / "tasks.jsonl").read_bytes()).hexdigest() == man["task_set_sha256"]
