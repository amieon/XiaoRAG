#!/usr/bin/env python3
"""v6fix 完整包（批次 1 + 选项 A）的 0 API 离线实证验证脚本。

不调用任何 LLM API、不花一分钱，验证三件事并落盘 outputs/eval/v6fix-optionA-offline-0api/summary.json：
1. 真实本地混合索引（bge-m3 CPU）上 soft_union vs hard 首轮检索对页码/前置页/跨页证据的影响；
2. 用 Holdout-100 Arm B 落盘 task_contexts / reviews / Final Open 图片记录回放 candidate_pages 选页交付，
   对比模型最终桌面整页集合与金标页覆盖率（金标页只做事后统计，绝不传入选页函数）；
3. 直接调用官方 datasets/MMLongBench-Doc/eval/eval_score.py 对官方 samples.json 金标做静态格式得分验算。

用法：./.venv/Scripts/python.exe scripts/eval/verify_v6fix_optionA_offline.py
"""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from evaluation.runner import LocalHybridTaskSession
from online.answer_context_delivery import (
    missing_page_candidates,
    plan_candidate_delivery_pages,
)
from online.context_views import evidence_prompt_view
from online.service import EvidenceTaskService
from online import build_query_plan


def main() -> None:
    t0 = time.time()
    out_dir = ROOT / "outputs/eval/v6fix-optionA-offline-0api"
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks = [
        json.loads(l)
        for l in (ROOT / "outputs/eval/mmlong-holdout100/tasks.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    tasks_by_short = {t["task_id"].split(":")[-1]: t for t in tasks}

    def gold_pages(task: dict) -> list[int]:
        pages: list[int] = []
        for g in (task.get("evidence") or {}).get("groups") or []:
            for alt in g.get("alternatives") or []:
                for p in alt.get("pages") or []:
                    if isinstance(p, int) and p not in pages:
                        pages.append(p)
        return sorted(pages)

    # ------------------------------------------------------------------
    # Part 1: 真实本地索引 soft_union vs hard 首轮检索（0 LLM API）
    # ------------------------------------------------------------------
    print("加载本地混合索引会话（bge-m3 CPU，约 10-20 秒）...", flush=True)
    session = LocalHybridTaskSession(str(ROOT / "var/mmlong-holdout100/unit-index"), device="cpu")
    print(f"会话加载完成，耗时 {time.time() - t0:.1f}s", flush=True)

    def make_service(hint_mode: str, pool_mode: str) -> EvidenceTaskService:
        return EvidenceTaskService(
            session,
            index_id="sha256:offline-verify",
            accepted_quality_statuses=("unknown",),
            evidence_source="knowledge_units",
            routing={
                "neighbor_expansion": "auto",
                "context_pool_mode": pool_mode,
                "page_hint_mode": hint_mode,
                "page_direct_max_units": 24,
            },
        )

    svc_hard = make_service("hard", "baseline")
    svc_soft = make_service("soft_union", "content_first")

    # 纯本地目录字符串扫描，确认目标文本在索引中的真实物理页分布（避免凭印象猜页码）
    catalog_scan: dict[str, list[dict]] = {}
    target_doc = "doc_6628da44e7798396"
    for marker in ("July 2009", "combshj@unk.edu", "1,862", "1862"):
        hits = []
        for uid, unit in session.units_by_id.items():
            if unit.get("document_id") != target_doc:
                continue
            txt = unit.get("body_text") or unit.get("search_text") or ""
            if marker.lower() in txt.lower():
                hits.append({
                    "unit_id": uid,
                    "schema_version": unit.get("schema_version"),
                    "pages": unit.get("page_numbers"),
                    "snippet": txt[:120].replace("\n", " "),
                })
        catalog_scan[marker] = hits[:12]

    q_cases = [
        ("000237", "July 2009"),
        ("000238", "combshj@unk.edu"),
        ("000240", None),  # 用 gold pages 与 1,862/1862 双口径看
    ]
    retrieval_results: dict[str, object] = {
        "note": "首轮 DirectQueryPlanner 等价参数（top_k=10, candidate_k=50, max_refill_rounds=0），0 LLM API；hard 臂对应 baseline 池，soft 臂对应 content_first 池。",
        "catalog_marker_pages": catalog_scan,
        "cases": {},
    }

    for short, marker in q_cases:
        task = tasks_by_short[short]
        q = task["question"]
        doc_ids = [d["document_id"] for d in task["documents"]]
        plan = build_query_plan(
            q, task_type="semantic", document_ids=doc_ids,
            limits={"top_k": 10, "candidate_k": 50, "max_refill_rounds": 0, "context_budget_chars": 20000},
        )
        case_out: dict[str, object] = {
            "question": q, "gold_pages": gold_pages(task), "answer_value": task["answer_spec"]["value"],
        }
        for label, svc, pool_mode in (("hard_baseline", svc_hard, "baseline"), ("soft_union_content_first", svc_soft, "content_first")):
            ctx = svc.build_task_context(plan, principals={"group:engineering"}, question=q)
            ev = ctx.get("evidence") or []
            view = evidence_prompt_view([ctx], max_chars=20000, pool_mode=pool_mode)
            view_ids = {r["evidence_id"] for r in view.get("evidence") or []}

            def summarize(rows):
                texts = [(r.get("body_text") or r.get("search_text") or "") for r in rows]
                res = {
                    "row_count": len(rows),
                    "pages_union": sorted({p for r in rows for p in (r.get("page_numbers") or [])}),
                    "gold_pages_in_rows": sorted({
                        p for r in rows for p in (r.get("page_numbers") or []) if p in gold_pages(task)
                    }),
                }
                if marker:
                    mrows = [r for r, t in zip(rows, texts) if marker.lower() in t.lower()]
                else:
                    mrows = [r for r, t in zip(rows, texts) if ("1,862" in t or "1862" in t)]
                res["marker_rows"] = [
                    {
                        "evidence_id": r.get("evidence_id"),
                        "pages": r.get("page_numbers"),
                        "mode": (r.get("retrieval") or {}).get("mode"),
                        "in_prompt_view": r.get("evidence_id") in view_ids,
                        "snippet": (r.get("body_text") or r.get("search_text") or "")[:140].replace("\n", " "),
                    }
                    for r in mrows[:6]
                ]
                return res

            grp0 = (ctx.get("evidence_groups") or [{}])[0]
            case_out[label] = {
                "page_hints": grp0.get("page_hints"),
                "page_filter": grp0.get("page_filter"),
                "ctx": summarize(ev),
                "view_evidence_count": len(view.get("evidence") or []),
                "view_gold_pages": sorted({
                    p for r in (view.get("evidence") or []) for p in (r.get("page_numbers") or []) if p in gold_pages(task)
                }),
                "direct_mode_count": sum(
                    1 for r in ev if (r.get("retrieval") or {}).get("mode") == "page_direct"
                ),
            }
        retrieval_results["cases"][short] = case_out
        print(f"[{short}] 检索对比完成 ({time.time() - t0:.1f}s)", flush=True)

    # 保留下层 session 供下面按真实 index_id 重建预算外溢已接受行（0 LLM API）

    # ------------------------------------------------------------------
    # Part 2: 页图交付 candidate_pages vs baseline 选页回放（0 API，不编码图片）
    # ------------------------------------------------------------------
    page_root = ROOT / "var/mmlong-holdout100/parsed/documents"
    from online.vision import _page_roots
    doc_dir_by_id: dict[str, Path] = _page_roots(page_root)

    def page_png_exists(doc_id: str | None, page: int | None) -> bool:
        if not doc_id or type(page) is not int or doc_id not in doc_dir_by_id:
            return False
        return (doc_dir_by_id[doc_id] / "pages" / f"{page:04d}.png").is_file()

    # 真实 index_id（与 Holdout B manifest 一致）+ _accept 复原预算外溢已接受行
    b_manifest = json.loads(
        (ROOT / "outputs/eval/mmlong-holdout100-armB-improved-run/run-manifest.json").read_text(encoding="utf-8")
    )
    real_index_id = b_manifest["frozen"]["index_id"]
    svc_catalog = EvidenceTaskService(
        session, index_id=real_index_id, accepted_quality_statuses=("unknown",),
        evidence_source="knowledge_units",
    )
    doc_ev_cache: dict[str, dict[str, dict]] = {}

    def ev_cache_for_doc(doc_id: str) -> dict[str, dict]:
        if doc_id not in doc_ev_cache:
            cache: dict[str, dict] = {}
            for uid, u in session.units_by_id.items():
                if u.get("document_id") != doc_id:
                    continue
                ev, _rej = svc_catalog._accept({"unit_id": uid}, {uid}, "knowledge_units")
                if ev is not None:
                    cache[ev["evidence_id"]] = ev
            doc_ev_cache[doc_id] = cache
        return doc_ev_cache[doc_id]

    from online.chat import AdaptiveChatEngine

    scores = [
        json.loads(l)
        for l in (ROOT / "outputs/eval/mmlong-holdout100-armB-improved-official-flash/official_scores.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    score_by_taskid = {s["task_id"]: s for s in scores}

    turns_by_taskid = {}
    for p in (ROOT / "outputs/eval/mmlong-holdout100-armB-improved-run/turns").glob("*.json"):
        t = json.loads(p.read_text(encoding="utf-8"))
        turns_by_taskid[t["task_id"]] = t

    delivery_summary = {
        "note": (
            "对 Holdout100 Arm B 首轮运行落盘的 task_contexts / reviews / answer_view_evidence_ids 做纯函数重放；"
            "current_images 用 vision_final_open 真实记录重建；needed = max(4, max_pages) - 已附整页数。"
            "同时给出原始计划页与磁盘 PNG 存在时真实可构建页两种口径。金标页码只用于事后统计覆盖率，绝不传入选页函数。"
        ),
        "non_full_ans": {},
        "all_ans_with_gold": {},
        "spot_cases": {},
    }

    def empty_agg():
        return {
            "tasks": 0, "gold_pages_total": 0,
            "b_actual_desk_gold_hits": 0, "cand_desk_gold_hits": 0,
            "b_actual_full_cover_tasks": 0, "cand_desk_full_cover_tasks": 0,
            "cand_desk_added_gold_page_tasks_vs_b_actual": 0,
            "cand_desk_lost_gold_page_tasks_vs_b_actual": 0,
            "baseline_plan_gold_hits": 0, "cand_plan_gold_hits": 0,
            "baseline_buildable_gold_hits": 0, "cand_buildable_gold_hits": 0,
            "baseline_plan_full_cover_tasks": 0, "cand_plan_full_cover_tasks": 0,
            "baseline_buildable_full_cover_tasks": 0, "cand_buildable_full_cover_tasks": 0,
        }

    agg_nf = empty_agg()
    agg_all = empty_agg()
    spot_details: dict[str, object] = {}

    for task in tasks:
        tid = task["task_id"]
        short = tid.split(":")[-1]
        sc = score_by_taskid.get(tid)
        turn = turns_by_taskid.get(tid)
        gp = gold_pages(task)
        if sc is None or turn is None or not gp or task.get("should_reject"):
            continue
        s = sc.get("score") or 0.0
        res = turn["result"]
        tcs = res.get("task_contexts") or []
        reviews = res.get("reviews") or []
        q = task["question"]
        view_ids = set(res.get("answer_view_evidence_ids") or [])

        # 从 tcs 还原视图行（保留 source_refs 供页键解析）
        rows_by_eid: dict[str, dict] = {}
        for c in tcs:
            for r in c.get("evidence") or []:
                if r.get("evidence_id") in view_ids and r["evidence_id"] not in rows_by_eid:
                    rows_by_eid[r["evidence_id"]] = r
        view_ev = [{"evidence_id": eid, **r} for eid, r in rows_by_eid.items()]

        vf = res.get("vision_final_open") or {}
        current_images = [{"audit": im} for im in (vf.get("images") or []) if isinstance(im, dict)]
        current_page_count = sum(1 for im in current_images if im["audit"].get("source_type") == "page")
        page_cap = max(int(vf.get("max_pages") or 2), 4)
        needed = max(0, page_cap - current_page_count)

        # baseline 选页（纯函数 missing_page_candidates）
        baseline_keys, _ = missing_page_candidates(tcs, {"evidence": view_ev}, reviews, current_images)
        baseline_sel = baseline_keys[:needed]
        baseline_pages = sorted({p for _, p in baseline_sel})
        baseline_buildable = []
        for k in baseline_keys:
            if len(baseline_buildable) >= needed:
                break
            if page_png_exists(k[0], k[1]):
                baseline_buildable.append(k[1])
        baseline_buildable = sorted(set(baseline_buildable))

        # candidate_pages：先按生产逻辑并入“已接受但预算外溢”行，再跑纯函数选页
        doc_ids_t = {r["document_id"] for c in tcs for r in (c.get("evidence") or [])}
        merged_cache: dict[str, dict] = {}
        for d_id in doc_ids_t:
            merged_cache.update(ev_cache_for_doc(d_id))
        allowed_last_eids: set[str] = set()
        for g in (tcs[-1].get("evidence_groups") if tcs else []) or []:
            allowed_last_eids.update(g.get("evidence_ids") or [])
        cache_for_ctx = {e: merged_cache[e] for e in allowed_last_eids if e in merged_cache}
        shim_service = type("ShimService", (), {"_last_accepted_evidence": cache_for_ctx})()
        delivery_contexts = AdaptiveChatEngine._contexts_with_budget_extras(list(tcs), shim_service)

        plan_items = plan_candidate_delivery_pages(
            delivery_contexts, {"evidence": view_ev}, reviews, q, current_images,
        )
        cand_sel = plan_items[:needed]
        cand_pages = sorted({item["key"][1] for item in cand_sel})
        cand_buildable = []
        for item in plan_items:
            if len(cand_buildable) >= needed:
                break
            if page_png_exists(item["key"][0], item["key"][1]):
                cand_buildable.append(item["key"][1])
        cand_buildable = sorted(set(cand_buildable))

        # 最终桌上整页集合对比（只加不减）：
        # B 实际 = Final Open 整页 + baseline 交付补页；candidate_pages 下 = Final Open 整页 + 新选页（补满到同一 page_cap）
        final_open_pages = {
            im["audit"]["page_number"] for im in current_images
            if im["audit"].get("source_type") == "page" and type(im["audit"].get("page_number")) is int
        }
        b_actual_pages = sorted(set(final_open_pages) | set((res.get("answer_context_page_delivery") or {}).get("attached_delivery_pages") or []))
        cand_desk_pages = sorted(set(final_open_pages) | set(cand_buildable))

        def accumulate(agg):
            agg["tasks"] += 1
            agg["gold_pages_total"] += len(gp)
            agg["b_actual_desk_gold_hits"] += len(set(b_actual_pages) & set(gp))
            agg["cand_desk_gold_hits"] += len(set(cand_desk_pages) & set(gp))
            agg["b_actual_full_cover_tasks"] += int(set(gp) <= set(b_actual_pages))
            agg["cand_desk_full_cover_tasks"] += int(set(gp) <= set(cand_desk_pages))
            agg["cand_desk_added_gold_page_tasks_vs_b_actual"] += int(
                bool((set(gp) & set(cand_desk_pages)) - (set(gp) & set(b_actual_pages)))
            )
            agg["cand_desk_lost_gold_page_tasks_vs_b_actual"] += int(
                bool((set(gp) & set(b_actual_pages)) - (set(gp) & set(cand_desk_pages)))
            )
            agg["baseline_plan_gold_hits"] += len(set(baseline_pages) & set(gp))
            agg["cand_plan_gold_hits"] += len(set(cand_pages) & set(gp))
            agg["baseline_buildable_gold_hits"] += len(set(baseline_buildable) & set(gp))
            agg["cand_buildable_gold_hits"] += len(set(cand_buildable) & set(gp))
            agg["baseline_plan_full_cover_tasks"] += int(set(gp) <= set(baseline_pages))
            agg["cand_plan_full_cover_tasks"] += int(set(gp) <= set(cand_pages))
            agg["baseline_buildable_full_cover_tasks"] += int(set(gp) <= set(baseline_buildable))
            agg["cand_buildable_full_cover_tasks"] += int(set(gp) <= set(cand_buildable))

        accumulate(agg_all)
        info = {
            "score": s, "gold_pages": gp,
            "b_actual_full_pages": b_actual_pages, "cand_desk_full_pages": cand_desk_pages,
            "needed_new_slots": needed,
            "baseline_plan_pages": baseline_pages, "cand_plan_pages": cand_pages,
            "baseline_buildable_pages": baseline_buildable, "cand_buildable_pages": cand_buildable,
            "cand_top_plan_detail": plan_items[:max(needed, 4)],
        }
        if s < 1.0 - 1e-9:
            accumulate(agg_nf)
        if short in {"000994", "000480", "000312", "000483"}:
            spot_details[short] = info

    # 派生汇总比率
    def finalize(agg):
        t = max(agg["tasks"], 1)
        g = max(agg["gold_pages_total"], 1)
        out = dict(agg)
        out["b_actual_desk_page_recall"] = round(agg["b_actual_desk_gold_hits"] / g, 4)
        out["cand_desk_page_recall"] = round(agg["cand_desk_gold_hits"] / g, 4)
        out["b_actual_full_cover_rate"] = round(agg["b_actual_full_cover_tasks"] / t, 4)
        out["cand_desk_full_cover_rate"] = round(agg["cand_desk_full_cover_tasks"] / t, 4)
        out["baseline_plan_page_recall"] = round(agg["baseline_plan_gold_hits"] / g, 4)
        out["cand_plan_page_recall"] = round(agg["cand_plan_gold_hits"] / g, 4)
        out["baseline_buildable_page_recall"] = round(agg["baseline_buildable_gold_hits"] / g, 4)
        out["cand_buildable_page_recall"] = round(agg["cand_buildable_gold_hits"] / g, 4)
        out["baseline_plan_full_cover_rate"] = round(agg["baseline_plan_full_cover_tasks"] / t, 4)
        out["cand_plan_full_cover_rate"] = round(agg["cand_plan_full_cover_tasks"] / t, 4)
        out["baseline_buildable_full_cover_rate"] = round(agg["baseline_buildable_full_cover_tasks"] / t, 4)
        out["cand_buildable_full_cover_rate"] = round(agg["cand_buildable_full_cover_tasks"] / t, 4)
        return out

    delivery_summary["non_full_ans"] = finalize(agg_nf)
    delivery_summary["all_ans_with_gold"] = finalize(agg_all)
    delivery_summary["spot_cases"] = spot_details

    # ------------------------------------------------------------------
    # Part 3: 官方评分静态格式验算（0 API，用官方 eval_score 函数直接算字符串对）
    # ------------------------------------------------------------------
    sys.path.insert(0, str(ROOT / "datasets/MMLongBench-Doc/eval"))
    static_score_checks = {}
    try:
        import contextlib
        import io
        import eval_score as official_es
        # (gt, pred, answer_format)；answer_format 取官方 MMLongBench-Doc 口径 Int/Float/Str/List
        pairs = [
            ("35%", "35", "Float"),
            ("35%", "35%", "Float"),
            ("35%", "35 percentage points", "Float"),
            ("35%", "35 个百分点", "Float"),
            ("5%", "5", "Float"),
            ("35%", "35%", "Int"),
            ("35", "35", "Int"),
            ("4G", "4G", "Str"),
            ("4G", "4G connectivity", "Str"),
            ("2015", "Just after 2015", "Str"),
            ("2015", "2015", "Str"),
            ("2009-07", "2009-07", "Str"),
            ("combshj@unk.edu", "combshj@unk.edu", "Str"),
            ("['combshj@unk.edu']", "combshj@unk.edu", "Str"),
            ('["p4", "p7"]', '["p4", "p7"]', "List"),
            ('["p4", "p7"]', "p4 and p7", "List"),
        ]
        for gt, pred, fmt in pairs:
            try:
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    val = official_es.eval_score(gt, pred, fmt)
            except Exception as exc:  # noqa: BLE001
                val = f"ERROR:{type(exc).__name__}"
            static_score_checks[f"{gt!r} vs {pred!r} ({fmt})"] = val
    except Exception as exc:  # noqa: BLE001
        static_score_checks["import_error"] = str(exc)

    official_samples_checks = {}
    try:
        samples = json.loads(
            (ROOT / "datasets/MMLongBench-Doc/data/samples.json").read_text(encoding="utf-8")
        )
        cases = [
            ("000360", ["35", "35%", "35 percentage points", "35 个百分点"]),
            ("000363", ["29", "29%", "29 percentage points", "14"]),
            ("000353", ["19", "19%"]),
            ("000483", ["4G", "4G connectivity"]),
            ("000776", ["150k", "about 150k", "approximately 150k"]),
            ("000237", ["2009-07", "July 2009"]),
            ("000238", ["combshj@unk.edu", "['combshj@unk.edu']"]),
        ]
        for short, preds in cases:
            s = samples[int(short)]
            gt, fmt = s["answer"], s["answer_format"]
            for pred in preds:
                with contextlib.redirect_stdout(io.StringIO()):
                    val = official_es.eval_score(gt, pred, fmt)
                official_samples_checks[f"{short} gt={gt!r}({fmt}) vs pred={pred!r}"] = round(val, 4)
    except Exception as exc:  # noqa: BLE001
        official_samples_checks["error"] = str(exc)

    result = {
        "elapsed_seconds": round(time.time() - t0, 2),
        "retrieval_soft_union": retrieval_results,
        "delivery_page_selection": delivery_summary,
        "official_eval_score_static_checks": static_score_checks,
        "official_samples_verified_static_checks": {
            "source": "datasets/MMLongBench-Doc/data/samples.json (answer, answer_format) + 官方 eval/eval_score.py 直接函数调用（0 API）",
            "scores": official_samples_checks,
        },
    }
    out_path = out_dir / "summary.json"
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "elapsed_seconds": result["elapsed_seconds"],
        "retrieval_cases": retrieval_results["cases"],
        "delivery_non_full_ans": delivery_summary["non_full_ans"],
        "delivery_all_ans": delivery_summary["all_ans_with_gold"],
        "spot_brief": {
            k: {kk: v[kk] for kk in ("gold_pages", "b_actual_full_pages", "cand_desk_full_pages", "baseline_plan_pages", "cand_plan_pages")}
            for k, v in spot_details.items()
        },
        "static_score_checks": static_score_checks,
    }, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
