#!/usr/bin/env python3
"""纯离线比较整页交付候选策略（门槛 × 选页 × 合并），不调用模型、不重跑检索。

主样本：旧 116 基线 mmlong-exp-116-v2-run 的 113 个正常轮次（基线合并语义对错只用于事后分层）。
off 臂图片按当前管线的 Final Open 规则（reviewer open_evidence_ids → max_crops=4, max_pages=2）
在这些历史上下文上重建；on 臂比较不同候选策略。
注意：在同一组历史错题上做策略网格对比属于开发集内的策略选择，结果用于挑选简单原则性方案，
最终增益仍需独立子集或 paired off/on 在线验证。
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from evaluation.io import prepare_empty_output_directory, read_json, read_jsonl, write_json
from online.answer_context_delivery import (
    apply_answer_context_delivery, candidate_evidence_ids, merge_delivery_images, visual_or_table_question,
)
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


class ImageBuilder:
    def __init__(self, asset_root, page_root):
        self.asset_root = str(asset_root)
        self.page_root = str(page_root)
        rows = []
        for name in ("units.jsonl", "asset-search.jsonl", "table-rows.jsonl"):
            p = Path(asset_root) / name
            if p.is_file():
                rows += read_jsonl(p)
        ub = {r["unit_id"]: r for r in rows if r.get("unit_id")}
        self.service = SimpleNamespace(sessions={"knowledge_units": SimpleNamespace(units_by_id=ub)})
        self.cache = {}

    def build(self, contexts, ids, *, max_crops, max_pages):
        key = (tuple(ids), max_crops, max_pages)
        if key not in self.cache:
            self.cache[key] = build_final_open_images(
                contexts, list(ids), service=self.service, asset_root=self.asset_root,
                page_root=self.page_root, max_crops=max_crops, max_pages=max_pages,
            )
        return self.cache[key]

    def pages_for_eid(self, item, eid):
        """缓存单个 eid 的所有整页图（页码 → image），避免多方案重复读取文件。"""
        per_item = item.setdefault("_eid_pages_cache", {})
        if eid not in per_item:
            imgs, _ = self.build(item["contexts"], [eid], max_crops=0, max_pages=16)
            by_page = {}
            for img in imgs:
                if (img.get("audit") or {}).get("source_type") == "page":
                    p = img["audit"].get("page_number")
                    if p not in by_page:
                        by_page[p] = img
            per_item[eid] = by_page
        return per_item[eid]


def merge_append_only(delivery_images, current_images, *, max_crops, max_pages):
    """M2 只增不减：完整保留 current_images，仅用剩余页预算追加尚未整页附上的新页。"""
    result = [dict(i) for i in current_images]
    seen_sha = {(i.get("audit") or {}).get("sha256") for i in result}
    have_pages = {
        (i.get("audit") or {}).get("page_number")
        for i in result if (i.get("audit") or {}).get("source_type") == "page"
    }
    pages = sum((i.get("audit") or {}).get("source_type") == "page" for i in result)
    crops = sum((i.get("audit") or {}).get("source_type") == "crop" for i in result)
    for image in delivery_images:
        audit = image.get("audit") or {}
        digest, kind, page = audit.get("sha256"), audit.get("source_type"), audit.get("page_number")
        if not isinstance(digest, str) or not digest or digest in seen_sha:
            continue
        if kind == "page":
            if pages >= max_pages or page in have_pages:
                continue
            pages += 1
            have_pages.add(page)
        elif kind == "crop":
            if crops >= max_crops:
                continue
            crops += 1
        seen_sha.add(digest)
        result.append(dict(image))
    return result


def _rows_page_map(contexts, visible_ids):
    id_pages: dict[str, list[int]] = {}
    page_ids: dict[int, list[str]] = {}
    seen_rows: set[str] = set()
    for context in contexts:
        for row in context.get("evidence") or []:
            if not isinstance(row, dict):
                continue
            eid = row.get("evidence_id")
            if not isinstance(eid, str) or eid not in visible_ids or eid in seen_rows:
                continue
            seen_rows.add(eid)
            pages: list[int] = []
            for ref in row.get("source_refs") or []:
                if not isinstance(ref, dict):
                    continue
                page = ref.get("page_number")
                if type(page) is int and isinstance(ref.get("page_image_ref"), str) and ref["page_image_ref"]:
                    if page not in pages:
                        pages.append(page)
            id_pages[eid] = pages
            for p in pages:
                page_ids.setdefault(p, []).append(eid)
    return id_pages, page_ids


def _unique_ordered(values):
    out = []
    for v in values:
        if v not in out:
            out.append(v)
    return out


def select_target_pages(*, strategy, evidence_view, reviews, current_images, id_pages, page_ids):
    have_full_pages = {
        (i.get("audit") or {}).get("page_number")
        for i in current_images if (i.get("audit") or {}).get("source_type") == "page"
    }
    open_ids = _unique_ordered(e for r in reviews for e in (r.get("open_evidence_ids") or []) if isinstance(e, str))
    ans_ids = _unique_ordered(e for r in reviews for e in (r.get("answer_evidence_ids") or []) if isinstance(e, str))
    open_pages = _unique_ordered(p for eid in open_ids for p in id_pages.get(eid, []))
    ans_pages = _unique_ordered(p for eid in ans_ids for p in id_pages.get(eid, []))
    adjacent_pages = _unique_ordered(
        cand for op in open_pages for cand in (op - 1, op + 1) if cand in page_ids
    )
    all_visible_pages = list(page_ids.keys())

    if strategy == "S_new_ans_open":
        tiers = [ans_pages, open_pages, all_visible_pages]
    elif strategy == "S_new_ans_open_adj":
        tiers = [ans_pages, open_pages, adjacent_pages, all_visible_pages]
    elif strategy == "S_new_open_ans_adj":
        tiers = [open_pages, ans_pages, adjacent_pages, all_visible_pages]
    elif strategy == "S_new_ans_adj_open":
        tiers = [ans_pages, adjacent_pages, open_pages, all_visible_pages]
    else:
        raise ValueError(f"unknown strategy:{strategy}")

    result = []
    for tier in tiers:
        for p in tier:
            if p in have_full_pages or p not in page_ids or p in result:
                continue
            result.append(p)
    return result


def run_variant(rows_cache, *, gate_name, cand_strategy, merge_name, max_pages=2, max_crops=4):
    out_rows = []
    for item in rows_cache:
        question, contexts, evidence_view, reviews, current_images = (
            item["question"], item["contexts"], item["evidence_view"],
            item["reviews"], item["current_images"],
        )
        latest_status = reviews[-1].get("status") if reviews else "missing"
        any_open = any(r.get("open_evidence_ids") for r in reviews)
        vis_q = visual_or_table_question(question)
        nonready = latest_status != "ready"
        if gate_name == "G_cons":
            trigger = nonready and vis_q
        elif gate_name == "G_open_only_nm":
            trigger = (latest_status == "need_more") and any_open
        elif gate_name == "G_nm_vis_or_open":
            trigger = (latest_status == "need_more") and (any_open or vis_q)
        elif gate_name == "G_nm_all":
            trigger = latest_status == "need_more"
        else:
            raise ValueError(f"unknown gate:{gate_name}")

        delivery_images: list[dict] = []
        if not trigger:
            on_images = list(current_images)
            status = "not_applicable"
        else:
            if cand_strategy == "S_existing":
                cand_ids = candidate_evidence_ids(
                    reviews,
                    fallback_ids=[r["evidence_id"] for r in evidence_view["evidence"]],
                    visible_ids={r["evidence_id"] for r in evidence_view["evidence"]},
                )
                delivery_images, _ = item["builder"].build(contexts, cand_ids, max_crops=0, max_pages=max_pages)
            else:
                visible_ids = {r["evidence_id"] for r in evidence_view["evidence"]}
                id_pages, page_ids = _rows_page_map(contexts, visible_ids)
                target_pages = select_target_pages(
                    strategy=cand_strategy, evidence_view=evidence_view, reviews=reviews,
                    current_images=current_images, id_pages=id_pages, page_ids=page_ids,
                )
                # 按目标页顺序，每页最多取一张整页图；取够能填满剩余页预算的数量即可
                picked = []
                used_pages = set()
                for p in target_pages:
                    if p in used_pages:
                        continue
                    found = None
                    for eid in page_ids.get(p, []):
                        imgs_by_page = item["builder"].pages_for_eid(item, eid)
                        if p in imgs_by_page:
                            found = imgs_by_page[p]
                            break
                    if found is not None:
                        picked.append(found)
                        used_pages.add(p)
                delivery_images = picked

            if merge_name == "M1_deliver_first":
                on_images, _ = merge_delivery_images(
                    delivery_images, current_images, max_crops=max_crops, max_pages=max_pages,
                )
            elif merge_name == "M2_append_only":
                on_images = merge_append_only(
                    delivery_images, current_images, max_crops=max_crops, max_pages=max_pages,
                )
            else:
                raise ValueError(f"unknown merge:{merge_name}")
            before = {(i.get("audit") or {}).get("sha256") for i in current_images}
            after = {(i.get("audit") or {}).get("sha256") for i in on_images}
            status = "applied" if before != after else "no_op"

        off_sha = {(i.get("audit") or {}).get("sha256") for i in current_images}
        on_sha = {(i.get("audit") or {}).get("sha256") for i in on_images}
        off_pairs = {(i["audit"].get("document_id"), i["audit"].get("page_number")) for i in current_images}
        on_pairs = {(i["audit"].get("document_id"), i["audit"].get("page_number")) for i in on_images}
        gold = item["gold"]
        out_rows.append({
            "task_id": item["task_id"], "baseline_correct": item["baseline_correct"],
            "trigger": trigger, "status": status,
            "off_img_count": len(current_images), "on_img_count": len(on_images),
            "added_img_count": len(on_sha - off_sha), "dropped_img_count": len(off_sha - on_sha),
            "gained_gold": len(on_pairs & gold) - len(off_pairs & gold),
            "off_gold_covered": len(off_pairs & gold), "on_gold_covered": len(on_pairs & gold),
            "gold_count": len(gold),
        })
    return out_rows


def summarize(rows):
    def part(items):
        n = len(items)
        return {
            "tasks": n,
            "gate_triggers": sum(r["trigger"] for r in items),
            "applied_image_changed": sum(r["status"] == "applied" for r in items),
            "dropped_any_off_image_tasks": sum(r["dropped_img_count"] > 0 for r in items),
            "gained_gold_page_tasks": sum(r["gained_gold"] > 0 for r in items),
            "lost_gold_page_tasks": sum(r["gained_gold"] < 0 for r in items),
            "off_gold_covered_sum": sum(r["off_gold_covered"] for r in items),
            "on_gold_covered_sum": sum(r["on_gold_covered"] for r in items),
            "gold_total_sum": sum(r["gold_count"] for r in items),
            "mean_on_images": round(sum(r["on_img_count"] for r in items) / n, 3) if n else 0,
            "extra_image_tokens_total": sum((r["on_img_count"] - r["off_img_count"]) * DEEPSEEK_IMAGE_TOKEN_ESTIMATE for r in items),
        }
    correct = [r for r in rows if r["baseline_correct"]]
    wrong = [r for r in rows if not r["baseline_correct"]]
    return {"all": part(rows), "baseline_correct": part(correct), "baseline_wrong": part(wrong)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-dir", type=Path, default=ROOT / "outputs/eval/mmlong-exp-116")
    parser.add_argument("--baseline-run-dir", type=Path, default=ROOT / "outputs/eval/mmlong-exp-116-v2-run")
    parser.add_argument("--baseline-score-dir", type=Path, default=ROOT / "outputs/eval/mmlong-exp-116-v2-score")
    parser.add_argument("--baseline-judge-dir", type=Path, default=ROOT / "outputs/eval/mmlong-exp-116-v2-judge")
    parser.add_argument("--asset-root", type=Path, default=ROOT / "var/mmlong-exp-116-v2/unit-index")
    parser.add_argument("--page-root", type=Path, default=ROOT / "var/mmlong-exp-116-v2/parsed/documents")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    tasks = {t["task_id"]: t for t in read_jsonl(args.task_dir / "tasks.jsonl")}
    manifest = read_json(args.baseline_run_dir / "run-manifest.json")
    view_default = int((manifest.get("frozen", {}).get("chat") or {}).get("evidence_view_chars") or 20000)
    scores = {r["task_id"]: r for r in read_jsonl(args.baseline_score_dir / "scores.jsonl")}
    judges = {r["task_id"]: r for r in read_jsonl(args.baseline_judge_dir / "judge.jsonl")}
    builder = ImageBuilder(args.asset_root, args.page_root)

    rows_cache = []
    for path in sorted((args.baseline_run_dir / "turns").glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        turn = data.get("result")
        tid = data.get("task_id")
        if not isinstance(turn, dict) or tid not in tasks or not (turn.get("task_contexts") or []):
            continue
        contexts = turn["task_contexts"]
        reviews = turn.get("reviews") or []
        evidence_view, final_open_ids = _reconstruct_final_view(turn, evidence_view_chars=view_default)
        visible_ids = {r["evidence_id"] for r in evidence_view["evidence"]}
        current_images, _ = builder.build(
            contexts, [x for x in final_open_ids if x in visible_ids], max_crops=4, max_pages=2,
        )
        score = scores[tid]
        judge = judges.get(tid) or {}
        det = score["answer"]["correct"] is True
        base_sem = judge["correct"] if isinstance(judge.get("correct"), bool) else det
        rows_cache.append({
            "task_id": tid, "question": tasks[tid]["question"], "contexts": contexts,
            "reviews": reviews, "evidence_view": evidence_view, "current_images": current_images,
            "builder": builder, "gold": _refs_from_groups(score), "baseline_correct": base_sem,
        })

    gates = ["G_cons", "G_open_only_nm", "G_nm_vis_or_open", "G_nm_all"]
    cands = ["S_existing", "S_new_ans_open", "S_new_ans_open_adj", "S_new_open_ans_adj"]
    merges = ["M1_deliver_first", "M2_append_only"]

    variants = {}
    for gate in gates:
        for cand in cands:
            for merge in merges:
                name = f"{gate}__{cand}__{merge}"
                rows = run_variant(rows_cache, gate_name=gate, cand_strategy=cand, merge_name=merge)
                variants[name] = {"summary": summarize(rows), "rows": rows}

    # 打印排序：优先基线答对题中换图少，其次错题金标页覆盖净增量高（仅用于展示，不回写进策略）。
    lines = []
    for name, data in variants.items():
        s = data["summary"]
        c, w = s["baseline_correct"], s["baseline_wrong"]
        cov_gain = w["on_gold_covered_sum"] - w["off_gold_covered_sum"]
        lines.append({
            "name": name,
            "corr66_trig": c["gate_triggers"], "corr66_applied": c["applied_image_changed"],
            "corr66_lost_gold": c["lost_gold_page_tasks"], "corr66_lost_any_img": c["dropped_any_off_image_tasks"],
            "wrong_trig": w["gate_triggers"], "wrong_applied": w["applied_image_changed"],
            "wrong_gain_gold_tasks": w["gained_gold_page_tasks"], "wrong_lost_gold_tasks": w["lost_gold_page_tasks"],
            "wrong_gold_cov_gain": cov_gain,
            "wrong_gold_cov": f"{w['off_gold_covered_sum']}->{w['on_gold_covered_sum']}/{w['gold_total_sum']}",
            "wrong_extra_img_tokens": w["extra_image_tokens_total"],
        })
    lines.sort(key=lambda r: (-r["wrong_gold_cov_gain"], r["corr66_applied"], r["name"]))

    out = prepare_empty_output_directory(args.output_dir)
    write_json(out / "simulation.json", {
        "schema_version": "open-followup-variant-simulation.v2", "network_calls": 0,
        "sample_note": (
            "off 臂按当前 Final Open 规则在 116 基线 113 个正常轮次的上下文上重建；基线对错来自原 v2 合并语义，"
            "仅用于事后分层统计，不进入策略。开发集内网格比较存在选择偏差，选出的方案仍需独立验证。"
        ),
        "variants": variants,
        "ranking_order_by_wrong_cov_gain": [row["name"] for row in lines],
    })
    for r in lines[:20]:
        print(json.dumps(r, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
