#!/usr/bin/env python3
"""用生产 apply_answer_context_delivery 离线验证 conservative_append，并与策略模拟对齐。

全程不调用模型、不联网。校验两件事：
1. 生产函数在 113 个基线正常轮次上的换图数、金标页覆盖与只增不减性质与离线模拟完全一致；
2. 在当前 bge-m3 最新可达轨迹上交叉比较 conservative 与 conservative_append。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from evaluation.io import prepare_empty_output_directory, read_json, read_jsonl, write_json
from online.answer_context_delivery import apply_answer_context_delivery
from online.context_views import evidence_prompt_view
from online.vision import DEEPSEEK_IMAGE_TOKEN_ESTIMATE, build_final_open_images


def _refs_from_groups(score):
    matched, missing = set(), set()
    for group in score["page"].get("groups") or []:
        matched.update(tuple(p) for p in (group.get("matched_pages") or []))
        missing.update(tuple(p) for p in (group.get("missing_pages") or []))
    return matched | missing


def _reconstruct_final_view(turn, *, evidence_view_chars):
    contexts = turn.get("task_contexts") or []
    reviews = turn.get("reviews") or []
    view_chars = int(evidence_view_chars)
    if turn.get("reviewer_retry_count"):
        view_chars = max(1, view_chars // 2)
    known_ids = {
        r["evidence_id"] for c in contexts for r in (c.get("evidence") or [])
        if isinstance(r, dict) and isinstance(r.get("evidence_id"), str)
    }
    final_open_ids, seen = [], set()
    for review in reviews:
        for eid in review.get("open_evidence_ids") or []:
            if isinstance(eid, str) and eid in known_ids and eid not in seen:
                seen.add(eid)
                final_open_ids.append(eid)
    evidence_view = evidence_prompt_view(contexts, max_chars=view_chars)
    answer_only_ids = None
    latest = reviews[-1] if reviews else None
    if latest is not None and latest.get("status") == "ready":
        visible = {r["evidence_id"] for r in evidence_view["evidence"]}
        sel = [x for x in (latest.get("answer_evidence_ids") or []) if x in visible]
        sel += [x for x in final_open_ids if x in visible]
        sel = list(dict.fromkeys(sel))
        if sel:
            answer_only_ids = sel
            evidence_view = evidence_prompt_view(contexts, max_chars=view_chars, only_ids=answer_only_ids)
    if final_open_ids:
        view_chars = max(1, view_chars // 2)
        evidence_view = evidence_prompt_view(
            contexts, max_chars=view_chars, only_ids=answer_only_ids, priority_ids=final_open_ids,
        )
    return evidence_view, final_open_ids


def _load_builder(asset_root: Path, page_root: Path):
    rows = []
    for name in ("units.jsonl", "asset-search.jsonl", "table-rows.jsonl"):
        p = asset_root / name
        if p.is_file():
            rows += read_jsonl(p)
    ub = {r["unit_id"]: r for r in rows if r.get("unit_id")}
    svc = SimpleNamespace(sessions={"knowledge_units": SimpleNamespace(units_by_id=ub)})

    def build(contexts, ids):
        return build_final_open_images(
            contexts, list(ids), service=svc, asset_root=asset_root, page_root=page_root,
            max_crops=4, max_pages=2,
        )
    return build, svc


def _summary_from_rows(rows):
    def part(items):
        n = len(items)
        return {
            "tasks": n,
            "gate_triggers": sum(r["gate_trigger"] for r in items),
            "applied_image_changed": sum(r["status"] == "applied" for r in items),
            "no_op": sum(r["status"] == "no_op" for r in items),
            "dropped_any_off_image_tasks": sum(r["dropped_img_count"] > 0 for r in items),
            "gained_gold_page_tasks": sum(r["gained_gold"] > 0 for r in items),
            "lost_gold_page_tasks": sum(r["gained_gold"] < 0 for r in items),
            "off_gold_covered_sum": sum(r["off_gold_covered"] for r in items),
            "on_gold_covered_sum": sum(r["on_gold_covered"] for r in items),
            "gold_total_sum": sum(r["gold_count"] for r in items),
            "extra_image_tokens_total": sum(r["added_img_count"] * DEEPSEEK_IMAGE_TOKEN_ESTIMATE for r in items),
        }
    correct = [r for r in rows if r["baseline_correct"]]
    wrong = [r for r in rows if not r["baseline_correct"]]
    return {"all": part(rows), "baseline_correct": part(correct), "baseline_wrong": part(wrong)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--page-root", type=Path, default=ROOT / "var/mmlong-exp-116-v2/parsed/documents")
    args = parser.parse_args()

    tasks = {t["task_id"]: t for t in read_jsonl(ROOT / "outputs/eval/mmlong-exp-116/tasks.jsonl")}

    # 1) 113 个基线正常轮次（bge-small 历史上下文，asset_root 对应该索引）
    base_asset = ROOT / "var/mmlong-exp-116-v2/unit-index"
    build_b, svc_b = _load_builder(base_asset, args.page_root)
    manifest = read_json(ROOT / "outputs/eval/mmlong-exp-116-v2-run/run-manifest.json")
    view_default = int(manifest["frozen"]["chat"]["evidence_view_chars"])
    scores = {r["task_id"]: r for r in read_jsonl(ROOT / "outputs/eval/mmlong-exp-116-v2-score/scores.jsonl")}
    judges = {r["task_id"]: r for r in read_jsonl(ROOT / "outputs/eval/mmlong-exp-116-v2-judge/judge.jsonl")}

    base_items = []
    for path in sorted((ROOT / "outputs/eval/mmlong-exp-116-v2-run/turns").glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        turn, tid = data.get("result"), data.get("task_id")
        if not isinstance(turn, dict) or tid not in tasks or not (turn.get("task_contexts") or []):
            continue
        ev, fids = _reconstruct_final_view(turn, evidence_view_chars=view_default)
        vis = {r["evidence_id"] for r in ev["evidence"]}
        cur, _ = build_b(turn["task_contexts"], [x for x in fids if x in vis])
        sc, jd = scores[tid], judges.get(tid) or {}
        det = sc["answer"]["correct"] is True
        sem = jd["correct"] if isinstance(jd.get("correct"), bool) else det
        base_items.append((tid, turn, ev, cur, _refs_from_groups(sc), sem, svc_b, str(base_asset)))

    def eval_mode(items, mode):
        rows = []
        for tid, turn, ev, cur, gold, sem, svc, asset_root in items:
            on, tr, prompt = apply_answer_context_delivery(
                mode=mode, question=tasks[tid]["question"], contexts=turn["task_contexts"],
                evidence_view=ev, reviews=turn.get("reviews") or [], current_images=cur,
                service=svc, asset_root=asset_root, page_root=str(args.page_root),
                max_crops=4, max_pages=2,
            )
            off_sha = {(i.get("audit") or {}).get("sha256") for i in cur}
            on_sha = {(i.get("audit") or {}).get("sha256") for i in on}
            off_pairs = {(i["audit"].get("document_id"), i["audit"].get("page_number")) for i in cur}
            on_pairs = {(i["audit"].get("document_id"), i["audit"].get("page_number")) for i in on}
            prompt_ok = (prompt is not None) if tr["status"] == "applied" else (prompt is None)
            rows.append({
                "task_id": tid, "short_id": tid.split(":")[-1], "baseline_correct": sem,
                "gate_trigger": bool((tr.get("gate") or {}).get("trigger")),
                "status": tr.get("status"), "reason": tr.get("reason"),
                "added_img_count": len(on_sha - off_sha), "dropped_img_count": len(off_sha - on_sha),
                "gained_gold": len(on_pairs & gold) - len(off_pairs & gold),
                "off_gold_covered": len(off_pairs & gold), "on_gold_covered": len(on_pairs & gold),
                "gold_count": len(gold), "prompt_consistent_with_status": prompt_ok,
                "attached_pages": tr.get("attached_delivery_pages") or [],
            })
        return rows

    base_cons = eval_mode(base_items, "conservative")
    base_append = eval_mode(base_items, "conservative_append")

    # 与模拟 v2 / cap4 结果对齐断言（固定开发样本离线校验值）
    s_app = _summary_from_rows(base_append)["baseline_wrong"]
    s_c66 = _summary_from_rows(base_append)["baseline_correct"]
    assert s_c66["applied_image_changed"] == 0 and s_c66["gate_triggers"] == 0, s_c66
    assert s_app["applied_image_changed"] == 7, s_app
    assert s_app["gained_gold_page_tasks"] == 5, s_app
    assert s_app["off_gold_covered_sum"] == 8 and s_app["on_gold_covered_sum"] == 16, s_app
    assert s_app["dropped_any_off_image_tasks"] == 0 and s_app["lost_gold_page_tasks"] == 0, s_app
    assert s_app["extra_image_tokens_total"] == 20 * DEEPSEEK_IMAGE_TOKEN_ESTIMATE, s_app
    assert all(r["prompt_consistent_with_status"] for r in base_append + base_cons)

    # 2) bge-m3 最新可达轨迹交叉检查
    cand = json.loads((ROOT / "outputs/eval/answer-context-delivery-latest-candidates-v2/candidates.json").read_text(encoding="utf-8"))
    m3_asset = ROOT / "var/mmlong-exp-116-bgem3/unit-index"
    build_m, svc_m = _load_builder(m3_asset, args.page_root)
    run_cache = {}

    def load_run(run_name):
        if run_name not in run_cache:
            run_dir = ROOT / "outputs/eval" / run_name
            m = read_json(run_dir / "run-manifest.json")
            vc = int((m.get("frozen", {}).get("chat") or {}).get("evidence_view_chars") or 20000)
            turns = {}
            for p in (run_dir / "turns").glob("*.json"):
                d = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(d.get("result"), dict):
                    turns[d["task_id"]] = d["result"]
            sc_dir_name = {
                "mmlong-lite20-combined-run-v1": "mmlong-lite20-combined-score-v2-rescored",
                "mmlong-vision-count-mix-10-b-run-v2": "mmlong-vision-count-mix-10-b-score-v2-rescored",
                "mmlong-sliders-fresh7-run-v1": "mmlong-sliders-fresh7-score-v1",
                "mmlong-sliders-scope-2-run-v2": "mmlong-sliders-scope-2-score-v2",
            }[run_name]
            sc = {r["task_id"]: r for r in read_jsonl(ROOT / "outputs/eval" / sc_dir_name / "scores.jsonl")}
            run_cache[run_name] = (turns, vc, sc)
        return run_cache[run_name]

    m3_items = []
    for entry in cand["all_reachable_evaluated"]:
        tid, run_name = entry["task_id"], entry["source_run"]
        turns, vc, sc = load_run(run_name)
        turn = turns[tid]
        ev, fids = _reconstruct_final_view(turn, evidence_view_chars=vc)
        vis = {r["evidence_id"] for r in ev["evidence"]}
        cur, _ = build_m(turn["task_contexts"], [x for x in fids if x in vis])
        m3_items.append((tid, turn, ev, cur, _refs_from_groups(sc[tid]), bool(entry["source_reference_correct"]), svc_m, str(m3_asset)))

    m3_cons = eval_mode(m3_items, "conservative")
    m3_append = eval_mode(m3_items, "conservative_append")

    out = prepare_empty_output_directory(args.output_dir)
    report = {
        "schema_version": "conservative-append-offline-validation.v1", "network_calls": 0,
        "baseline113_parity_assertions_passed": True,
        "baseline113": {
            "conservative": _summary_from_rows(base_cons),
            "conservative_append": _summary_from_rows(base_append),
        },
        "bge_m3_reachable29_cross_check_note": "bge-m3 样本正确标签来自各来源运行自身的评分/裁判参考，非统一大基线，仅看相对触发与覆盖行为。",
        "bge_m3": {
            "conservative": _summary_from_rows(m3_cons),
            "conservative_append": _summary_from_rows(m3_append),
        },
        "conservative_append_changed_tasks_baseline113": [
            r for r in base_append if r["status"] == "applied"
        ],
        "baseline113_append_rows": base_append,
        "bge_m3_cons_rows": m3_cons,
        "bge_m3_append_rows": m3_append,
    }
    write_json(out / "validation.json", report)
    print(json.dumps({
        "parity": "PASS",
        "baseline113_conservative_wrong": report["baseline113"]["conservative"]["baseline_wrong"],
        "baseline113_append_correct66": report["baseline113"]["conservative_append"]["baseline_correct"],
        "baseline113_append_wrong": report["baseline113"]["conservative_append"]["baseline_wrong"],
        "bge_m3_conservative": report["bge_m3"]["conservative"]["all"],
        "bge_m3_append": report["bge_m3"]["conservative_append"]["all"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
