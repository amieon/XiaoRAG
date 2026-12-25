from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "eval"))

from build_clean_contract36_subset import select_strata
from compare_official_subsets import build_comparison


def _synthetic_pools():
    tasks, runs, det, judges, official = [], {}, {}, {}, {}
    # 12 道 A 误拒可回答
    for i in range(12):
        tid = f"task:A{i:02d}"
        tasks.append({"task_id": tid, "answer_spec": {"type": "integer"}})
        official[tid] = {"pred": "Not answerable", "prediction": "证据不足，无法确定", "score": 0.0}
        det[tid] = {"answer": {"correct": False}}
        runs[tid] = {}
    # 22 + 14 = 36 道 UNA
    for i in range(36):
        tid = f"task:U{i:02d}"
        tasks.append({"task_id": tid, "answer_spec": {"type": "unanswerable"}})
        p = "证据不足，无法确定" if i < 22 else "The document does not mention X"
        pred = "Not answerable" if i < 22 else ("Not answerable" if i % 2 == 0 else "42")
        official[tid] = {"pred": pred, "prediction": p, "score": 1.0 if pred == "Not answerable" else 0.0}
        det[tid] = {"answer": {"correct": pred == "Not answerable"}}
        runs[tid] = {}
    # 12 道 C 本地判对但官方未满分的可回答题
    for i in range(12):
        tid = f"task:C{i:02d}"
        tasks.append({"task_id": tid, "answer_spec": {"type": "list"}})
        official[tid] = {"pred": "partial", "prediction": "partial", "score": 0.5}
        det[tid] = {"answer": {"correct": False}}
        judges[tid] = {"correct": True}
        runs[tid] = {}
    return tasks, runs, det, judges, official


def test_select_strata_gives_exact_disjoint_12_12_12_deterministically():
    tasks, runs, det, judges, official = _synthetic_pools()
    first = select_strata(tasks, runs, det, judges, official)
    second = select_strata(tasks, runs, det, judges, official)
    assert first == second
    assert sum(1 for v in first.values() if v == "false_refusal") == 12
    assert sum(1 for v in first.values() if v == "una_calibration") == 12
    assert sum(1 for v in first.values() if v == "format_loss") == 12
    assert all(tid.startswith("task:A") for tid, v in first.items() if v == "false_refusal")
    assert all(tid.startswith("task:U") for tid, v in first.items() if v == "una_calibration")
    assert all(tid.startswith("task:C") for tid, v in first.items() if v == "format_loss")


def test_build_comparison_computes_deltas_and_strata_counts():
    tasks = [{"task_id": "t1", "question": "q1"}, {"task_id": "t2", "question": "q2"}]
    strata = {"t1": "false_refusal", "t2": "una_calibration"}
    baseline = {
        "t1": {"score": 0.0, "pred": "Not answerable"},
        "t2": {"score": 1.0, "pred": "Not answerable"},
    }
    new = {
        "t1": {"score": 1.0, "pred": "12"},
        "t2": {"score": 0.0, "pred": "5"},
    }
    cmp = build_comparison(tasks, strata, baseline, new)
    assert cmp["groups"]["false_refusal"]["score_wins"] == 1
    assert cmp["groups"]["false_refusal"]["baseline"]["pred_not_answerable"] == 1
    assert cmp["groups"]["false_refusal"]["new"]["pred_not_answerable"] == 0
    assert cmp["groups"]["una_calibration"]["score_losses"] == 1
    assert cmp["groups"]["__all__"]["score_mean_delta"] == 0.0
