#!/usr/bin/env python3
"""离线分析指定基线语义错误题的证据漏斗；不调用模型、不重跑检索或 OCR。

默认分析项目 v2 基线（语义正确 66/116，因此 50 题错误）。输出互斥主类、多标签信号、
模型可见证据视图重建、原 PDF 解析文本与整页图可用性。
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from evaluation.io import canonical_json, jsonl_bytes, prepare_empty_output_directory, read_json, read_jsonl, write_json, write_jsonl
from evaluation.tasks import validate_eval_tasks
from online.context_views import evidence_prompt_view
from online.visual_count import visual_count_intent

MAIN_CATEGORIES = [
    "model_visible_evidence_missing", "cross_page_binding",
    "visual_or_table_reading", "model_reasoning_or_format",
]
LABELS = {
    "model_visible_evidence_missing": "所需页／目标值未进入最终模型可见证据（检索或选证据）",
    "cross_page_binding": "跨页证据已见，但跨页组织／对象绑定失败",
    "visual_or_table_reading": "页已见，但图／表／颜色版面信息未读出或读错",
    "model_reasoning_or_format": "目标内容看似已在文本证据中，偏推理／拒答／格式",
    "execution_error": "工程／运行错误（不进入技术瓶颈占比）",
    "unanswerable_refusal_calibration": "gold 为 unanswerable：拒答校准问题（单列）",
    "special_annotation_or_empty_pages": "非 unanswerable 但无页级 gold（单列复核）",
}
PARENT = {key: ("技术可诊断主类" if key in MAIN_CATEGORIES else "单列复核") for key in LABELS}


def _norm(value) -> str:
    return " ".join(str(value or "").split()).casefold()


def _compact(value) -> str:
    return re.sub(r"[^\w]+", "", _norm(value), flags=re.UNICODE)


def _row_text(row) -> str:
    parts = [str(row.get("text") or ""), str(row.get("context_prefix") or "")]
    table = row.get("table_row") or {}
    for cell in table.get("cells") or []:
        if isinstance(cell, dict):
            parts.append(str(cell.get("text") or ""))
    return "\n".join(part for part in parts if part)


def _row_body_chars(row) -> int:
    text = str(row.get("text") or "")
    table = row.get("table_row") or {}
    text += " ".join(str(c.get("text") or "") for c in (table.get("cells") or []) if isinstance(c, dict))
    return len(text.strip())


def _numeric_tokens(text: str) -> set[Decimal]:
    values = set()
    for token in re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text):
        try:
            value = Decimal(token.replace(",", ""))
            if value.is_finite():
                values.add(value)
        except InvalidOperation:
            continue
    return values


def _gold_literal_in_text(spec: dict, text: str):
    kind = spec.get("type")
    if kind in {"integer", "number"} and isinstance(spec.get("value"), (int, float)):
        target = Decimal(str(spec["value"]))
        return any(abs(value - target) <= Decimal("0.0000001") for value in _numeric_tokens(text))
    if kind == "text":
        target = _compact(spec.get("value"))
        return bool(target) and target in _compact(text)
    if kind == "list" and isinstance(spec.get("value"), list):
        items = [_compact(x) for x in spec["value"]]
        items = [x for x in items if x]
        return bool(items) and sum(x in _compact(text) for x in items) >= max(1, len(items) - 1)
    return None


def _pair(row_doc, page):
    return (str(row_doc or ""), int(page))


def _page_refs(pairs) -> list[dict]:
    return [{"document_id": doc, "page_number": page} for doc, page in sorted(set(pairs))]


def _refs_pages(refs):
    return {ref["page_number"] for ref in refs}


def _visible_pairs(rows):
    return {(str(row.get("document_id") or ""), int(page)) for row in rows for page in (row.get("page_numbers") or []) if isinstance(page, int)}


def _load_page_data(page_root: Path):
    doc_dirs = {}
    for child in page_root.iterdir():
        if not child.is_dir():
            continue
        manifest_path = child / "results/manifest.json"
        if not manifest_path.is_file():
            continue
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        doc_id = manifest.get("document_id")
        if doc_id:
            doc_dirs[doc_id] = child

    cache = {}

    def page_info(doc_id, page):
        key = (doc_id, page)
        if key in cache:
            return cache[key]
        child = doc_dirs.get(doc_id)
        md_path = child / "results/pages" / f"{page:04d}/page.md" if child else None
        md = md_path.read_text(encoding="utf-8", errors="replace") if md_path and md_path.is_file() else ""
        png = child / "pages" / f"{page:04d}.png" if child else None
        info = {
            "markdown_text": md,
            "markdown_chars": len(md),
            "page_image_available": bool(png and png.is_file()),
            "page_image_path": str(png) if png and png.is_file() else None,
        }
        cache[key] = info
        return info

    return doc_dirs, page_info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-dir", type=Path, default=ROOT / "outputs/eval/mmlong-exp-116")
    parser.add_argument("--baseline-run-dir", type=Path, default=ROOT / "outputs/eval/mmlong-exp-116-v2-run")
    parser.add_argument("--baseline-score-dir", type=Path, default=ROOT / "outputs/eval/mmlong-exp-116-v2-score")
    parser.add_argument("--baseline-judge-dir", type=Path, default=ROOT / "outputs/eval/mmlong-exp-116-v2-judge")
    parser.add_argument("--page-root", type=Path, default=ROOT / "var/mmlong-exp-116-v2/parsed/documents")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    tasks = validate_eval_tasks(read_jsonl(args.task_dir / "tasks.jsonl"))
    manifest = read_json(args.baseline_run_dir / "run-manifest.json")
    view_chars_default = int((manifest.get("frozen", {}).get("chat") or {}).get("evidence_view_chars") or 20000)
    scores = {row["task_id"]: row for row in read_jsonl(args.baseline_score_dir / "scores.jsonl")}
    runs = {row["task_id"]: row for row in read_jsonl(args.baseline_run_dir / "runs.jsonl")}
    judges = {
        row["task_id"]: row for row in read_jsonl(args.baseline_judge_dir / "judge.jsonl")
    } if args.baseline_judge_dir and args.baseline_judge_dir.is_dir() else {}

    turns = {}
    turn_files_without_result = []
    for path in (args.baseline_run_dir / "turns").glob("*.json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data.get("result"), dict):
            turns[data.get("task_id") or path.stem] = data["result"]
        else:
            turn_files_without_result.append(path.name)

    _, page_info = _load_page_data(args.page_root)
    error_ids = []
    for task in tasks:
        tid = task["task_id"]
        score = scores[tid]
        judge = judges.get(tid) or {}
        semantic = judge["correct"] if isinstance(judge.get("correct"), bool) else score["answer"]["correct"] is True
        if not semantic:
            error_ids.append(tid)

    rows = []
    for tid in error_ids:
        task_index = [i for i, task in enumerate(tasks) if task["task_id"] == tid][0]
        task = tasks[task_index]
        run = runs[tid]
        score = scores[tid]
        turn = turns.get(tid) or {}
        spec = task["answer_spec"]
        page_score = score.get("page") or {}
        groups = page_score.get("groups") or []

        top10_matched = {tuple(pair) for group in groups for pair in (group.get("matched_pages") or [])}
        top10_missing = {tuple(pair) for group in groups for pair in (group.get("missing_pages") or [])}
        gold_pairs = top10_matched | top10_missing
        gold_pages = _refs_pages(_page_refs(gold_pairs))

        contexts = turn.get("task_contexts") or []
        pool_rows = [row for context in contexts for row in (context.get("evidence") or [])]
        pool_pairs = _visible_pairs(pool_rows)

        # 基线无 vision_final_open（run-manifest 中无该项）；按当前 context_views 规则近似重建最终文本视图。
        view_chars = max(1, int(view_chars_default) // (2 if turn.get("reviewer_retry_count") else 1))
        model_view = evidence_prompt_view(contexts, max_chars=view_chars) if contexts else {"evidence": []}
        visible_rows = model_view.get("evidence") or []
        reviews = turn.get("reviews") or []
        latest_review = reviews[-1] if reviews else {}
        if latest_review.get("status") == "ready":
            initial_visible = {row["evidence_id"] for row in visible_rows}
            selected_ids = [
                item for item in (latest_review.get("answer_evidence_ids") or [])
                if isinstance(item, str) and item in initial_visible
            ]
            if selected_ids:
                visible_rows = evidence_prompt_view(
                    contexts, max_chars=view_chars, only_ids=selected_ids,
                ).get("evidence") or []

        visible_pairs = _visible_pairs(visible_rows)
        visible_missing_gold = gold_pairs - visible_pairs
        visible_gold_rows = [row for row in visible_rows if _visible_pairs([row]) & gold_pairs]
        visible_gold_text = "\n".join(_row_text(row) for row in visible_gold_rows)
        visible_gold_body_chars = sum(_row_body_chars(row) for row in visible_gold_rows)

        page_md_texts = []
        page_images_available = 0
        page_md_chars = 0
        for doc, page in sorted(gold_pairs):
            info = page_info(doc, page)
            page_md_texts.append(info["markdown_text"])
            page_md_chars += info["markdown_chars"]
            page_images_available += int(info["page_image_available"])
        gold_md_text = "\n".join(page_md_texts)
        all_gold_images_available = bool(gold_pairs) and page_images_available == len(gold_pairs)

        cited_ids = set(turn.get("evidence_ids") or [])
        cited_rows = [row for row in visible_rows if row.get("evidence_id") in cited_ids]
        cited_pairs = _visible_pairs(cited_rows)

        ev_sources = set(score.get("evidence_sources") or [])
        visual_question = bool(visual_count_intent(task["question"]).get("supported"))
        visual_source = bool(ev_sources & {"Figure", "Chart"}) or visual_question
        table_source = "Table" in ev_sources or "table" in task["question"].casefold()
        visual_semantic_question = bool(re.search(
            r"\b(?:red|color|colour|font|logo|orange|rectangle|bounding|bbox|images?|pictures?|visualization)\b",
            task["question"], re.IGNORECASE,
        )) or visual_count_intent(task["question"]).get("supported")
        visual_refusal_text = (run.get("status") in {"partial", "impossible", "clarify"} or "证据不足" in str(run.get("prediction") or "")) and bool(re.search(
            r"image|图片|图像|字体|颜色|colour|color|图题|视觉|caption", str(run.get("prediction") or ""), re.IGNORECASE,
        ))
        visual_or_table_source = visual_source or table_source or visual_semantic_question or visual_refusal_text
        cross_page_signal = (
            len(gold_pairs) > 1 or len(groups) > 1 or "cross_page" in (task.get("complexity_tags") or [])
        )
        explicit_question_pages = sorted({
            int(x) for x in re.findall(r"\bpages?\s+(\d+)", task["question"], re.IGNORECASE)
        })
        explicit_pages_outside_gold = [p for p in explicit_question_pages if p not in gold_pages]

        methods = Counter(str(row.get("record_type")) for row in visible_gold_rows)
        has_non_asset_gold_evidence = any(row.get("record_type") != "asset" for row in visible_gold_rows)
        gold_literal_visible = _gold_literal_in_text(spec, visible_gold_text)
        gold_literal_page_md = _gold_literal_in_text(spec, gold_md_text)
        prediction_gold_literal = _gold_literal_in_text(spec, str(run.get("prediction") or ""))
        parse_failed = "parse_failed" in str(score["answer"].get("method"))
        partial_or_refusal = run.get("status") in {"partial", "impossible", "clarify"} or "证据不足" in str(run.get("prediction"))

        signals = {
            "top10_missing_gold_page": bool(top10_missing),
            "context_pool_missing_gold_page": bool(gold_pairs - pool_pairs),
            "final_model_view_missing_gold_page": bool(visible_missing_gold),
            "some_gold_page_only_in_pool_not_final_view": bool((gold_pairs - pool_pairs) != (gold_pairs - visible_pairs) and visible_missing_gold),
            "cross_page_gold_or_group": cross_page_signal,
            "visual_source_tag_or_question": visual_source,
            "table_source_tag_or_question": table_source,
            "only_asset_inventory_on_gold_pages": bool(visible_gold_rows) and not has_non_asset_gold_evidence,
            "sparse_visible_gold_text": visible_gold_body_chars < 80 and page_md_chars > 500,
            "gold_literal_in_final_view_text": gold_literal_visible,
            "gold_literal_in_page_markdown": gold_literal_page_md,
            "prediction_contains_gold_value_or_literal": prediction_gold_literal,
            "deterministic_parse_failed": parse_failed,
            "partial_or_refusal_status": partial_or_refusal,
            "all_gold_page_images_available_locally": all_gold_images_available,
            "question_explicit_page_outside_selected_gold": bool(explicit_pages_outside_gold),
        }

        run_error = run.get("status") == "error" or not turn
        if run_error:
            category = "execution_error"
            subreason = "run_error_or_missing_turn"
        elif spec.get("type") == "unanswerable":
            category = "unanswerable_refusal_calibration"
            if run.get("status") == "answered" and not partial_or_refusal:
                subreason = "should_reject_but_answered_content"
            elif run.get("status") == "clarify":
                subreason = "should_reject_but_requested_clarification"
            else:
                subreason = "unanswerable_scoring_or_refusal_phrase_mismatch"
        elif not gold_pairs:
            category = "special_annotation_or_empty_pages"
            subreason = "non_unanswerable_without_selected_page_gold"
        elif visible_missing_gold:
            category = "model_visible_evidence_missing"
            if visible_missing_gold & top10_missing:
                subreason = "top10_retrieval_miss_persists_to_model_view"
            else:
                subreason = "top10_had_pages_but_final_selection_or_pool_lost_them"
        elif cross_page_signal:
            category = "cross_page_binding"
            subreason = "multi_page_evidence_visible_but_binding_or_assembly_failed"
        elif visual_or_table_source:
            category = "visual_or_table_reading"
            if signals["only_asset_inventory_on_gold_pages"]:
                subreason = "only_asset_inventory_without_visual_content"
            elif signals["sparse_visible_gold_text"]:
                subreason = "visible_text_sparse_ocr_or_presentation_gap"
            elif gold_literal_visible is True and (parse_failed or prediction_gold_literal):
                subreason = "value_visible_but_format_color_or_scope_semantics_failed"
            elif gold_literal_visible is True:
                subreason = "value_visible_but_answer_wrong_or_refused"
            else:
                subreason = "visual_content_missing_or_requires_derived_reading"
        elif partial_or_refusal and gold_literal_visible is not True:
            category = "model_visible_evidence_missing"
            subreason = "gold_page_visible_but_target_evidence_value_missing_and_refused"
        else:
            category = "model_reasoning_or_format"
            if parse_failed:
                subreason = "answer_format_or_list_parse"
            elif partial_or_refusal:
                subreason = "over_conservative_refusal_despite_target_literal_in_view"
            else:
                subreason = "answered_wrong_despite_target_evidence_in_view"

        rows.append({
            "task_id": tid, "short_id": tid[-6:], "question": task["question"],
            "answer_type": spec.get("type"), "gold": spec.get("value"), "gold_unit": spec.get("unit"),
            "category": category, "category_label": LABELS[category], "parent_group": PARENT[category], "is_main_technical_category": category in MAIN_CATEGORIES, "subreason": subreason,
            "run_status": run.get("status"), "turn_present": bool(turn),
            "prediction": run.get("prediction"), "deterministic_method": score["answer"].get("method"),
            "page_recall_top10": page_score.get("page_recall"), "complete_page_recall_top10": page_score.get("complete_page_recall"),
            "top10_matched_pages": _page_refs(top10_matched), "top10_missing_pages": _page_refs(top10_missing),
            "gold_pages_for_selected_alternative": _page_refs(gold_pairs),
            "context_pool_pages": sorted(_refs_pages(_page_refs(pool_pairs))),
            "final_model_view_pages": sorted(_refs_pages(_page_refs(visible_pairs))),
            "cited_pages": sorted(_refs_pages(_page_refs(cited_pairs))),
            "visible_missing_gold_pages": _page_refs(visible_missing_gold),
            "gold_selected_page_count": len(gold_pairs), "question_explicit_pages": explicit_question_pages,
            "explicit_question_pages_outside_gold": explicit_pages_outside_gold,
            "visible_gold_row_count": len(visible_gold_rows), "visible_gold_row_types": dict(methods),
            "visible_gold_body_chars": visible_gold_body_chars, "gold_page_markdown_chars": page_md_chars,
            "gold_page_images_available_count": page_images_available,
            "reviews_statuses": [review.get("status") for review in reviews],
            "stop_reason": turn.get("stop_reason"), "evidence_sources": sorted(ev_sources), "signals": signals,
        })

    # 不变量自检：只分析 50 道错误，每个恰好一个互斥主类。
    assert len(rows) == len(error_ids)
    assert len({row["task_id"] for row in rows}) == len(rows)
    assert all(row["category"] in LABELS for row in rows)

    category_counts = Counter(row["category"] for row in rows)
    main_technical_count = sum(category_counts[key] for key in MAIN_CATEGORIES)
    ordered_categories = MAIN_CATEGORIES + [key for key in LABELS if key not in MAIN_CATEGORIES]
    category_summary = []
    for key in ordered_categories:
        subset = [row for row in rows if row["category"] == key]
        category_summary.append({
            "category": key, "label": LABELS[key], "is_main_technical_category": key in MAIN_CATEGORIES,
            "count": len(subset), "share_of_50": round(len(subset) / max(1, len(rows)), 4),
            "share_of_main_technical": round(len(subset) / max(1, main_technical_count), 4) if key in MAIN_CATEGORIES else None,
            "task_ids": [row["task_id"] for row in subset], "short_ids": [row["short_id"] for row in subset],
            "all_gold_images_available_count": sum(row["signals"]["all_gold_page_images_available_locally"] for row in subset),
            "gold_literal_visible_count": sum(row["signals"]["gold_literal_in_final_view_text"] is True for row in subset),
            "top10_complete_page_recall_count": sum(row["complete_page_recall_top10"] is True for row in subset),
            "subreason_counts": dict(Counter(row["subreason"] for row in subset)),
        })

    signal_counts = {
        key: sum(row["signals"][key] is True for row in rows) for key in next(iter(rows))["signals"]
    }
    main_category_counts = {key: category_counts[key] for key in MAIN_CATEGORIES}
    other_category_counts = {key: category_counts[key] for key in ordered_categories if key not in MAIN_CATEGORIES}

    def ids_where(predicate):
        return [row["task_id"] for row in rows if predicate(row)]

    candidate_sets = {
        "direct_page_visual_cross_max2_pages": {
            "description": "跨页／视觉图表主类、金标页都在模型可见上下文，且本地整页图齐全、总金标页不超过2页；只是整页图交付实验的候选池，不承诺全部答对。",
            "task_ids": ids_where(
                lambda r: r["category"] in {"cross_page_binding", "visual_or_table_reading"}
                and r["signals"]["all_gold_page_images_available_locally"] and r["gold_selected_page_count"] <= 2
            ),
        },
        "visual_cross_needs_over_2_gold_pages": {
            "description": "跨页／视觉主类中超过2个金标页，整页交付受 max_pages 或图片 token 预算约束。",
            "task_ids": ids_where(
                lambda r: r["category"] in {"cross_page_binding", "visual_or_table_reading"} and r["gold_selected_page_count"] > 2
            ),
        },
        "context_selection_loss_after_top10_hit": {
            "description": "top-10 已含金标页，但最终模型可见证据或目标行缺失；适合上下文选择／邻页证据组织改进。",
            "task_ids": ids_where(lambda r: r["subreason"] == "top10_had_pages_but_final_selection_or_pool_lost_them"),
        },
        "top10_retrieval_miss_persists": {
            "description": "top-10 检索缺金标页且该缺口一直保留到模型可见证据；适合邻页／局部节点扩展。",
            "task_ids": ids_where(lambda r: r["subreason"] == "top10_retrieval_miss_persists_to_model_view"),
        },
        "unanswerable_refusal_calibration": {
            "description": "gold 为 unanswerable 但模型输出内容或澄清；适合独立的拒答阈值与审稿门禁，不是检索模块。",
            "task_ids": ids_where(lambda r: r["category"] == "unanswerable_refusal_calibration"),
        },
        "question_page_vs_gold_annotation_review": {
            "description": "问题明确写的 page 编号不在评分选中的 alternative 金标页内；人工核对 gold 备选页／页码偏移，不直接当模块收益。",
            "task_ids": ids_where(lambda r: r["signals"]["question_explicit_page_outside_selected_gold"]),
        },
    }
    summary = {
        "schema_version": "baseline-error-offline-analysis.v2", "network_calls": 0,
        "baseline": {
            "run_dir": str(args.baseline_run_dir), "score_dir": str(args.baseline_score_dir),
            "embedding_model": (manifest.get("frozen") or {}).get("embedding_model"),
            "index_id": (manifest.get("frozen") or {}).get("index_id"),
            "vision_final_open_in_frozen": (manifest.get("frozen") or {}).get("vision_final_open", False),
            "note": "这是 66/116 合并语义的 v2 基线（bge-small-zh、未开启 Final Open 视觉输入），不是最新 BGE-M3＋视觉配置。页漏斗按 top-10 与当前 context_views 近似重建。",
        },
        "baseline_task_count": len(tasks), "baseline_semantic_correct_count": len(tasks) - len(error_ids),
        "baseline_semantic_error_count": len(rows), "main_technical_task_count": main_technical_count,
        "turn_files_without_result_count": len(turn_files_without_result),
        "main_category_counts": main_category_counts, "other_category_counts": other_category_counts,
        "category_counts": dict(category_counts), "categories": category_summary,
        "actionable_candidate_sets": {key: {**value, "count": len(value["task_ids"])} for key, value in candidate_sets.items()},
        "signal_counts_nonexclusive": signal_counts,
    }

    prepare_empty_output_directory(args.output_dir)
    write_json(args.output_dir / "analysis.json", {"summary": summary, "tasks": rows})
    csv_fields = [
        "task_id", "category", "subreason", "answer_type", "gold", "prediction", "page_recall_top10",
        "gold_pages", "final_model_view_pages", "visible_gold_body_chars", "gold_page_images_available_count",
        "question",
    ]
    with (args.output_dir / "tasks.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=csv_fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                "task_id": row["task_id"], "category": row["category"], "subreason": row["subreason"],
                "answer_type": row["answer_type"], "gold": json.dumps(row["gold"], ensure_ascii=False),
                "prediction": row["prediction"], "page_recall_top10": row["page_recall_top10"],
                "gold_pages": json.dumps(row["gold_pages_for_selected_alternative"], ensure_ascii=False),
                "final_model_view_pages": json.dumps(row["final_model_view_pages"], ensure_ascii=False),
                "visible_gold_body_chars": row["visible_gold_body_chars"],
                "gold_page_images_available_count": row["gold_page_images_available_count"],
                "question": row["question"].replace("\n", " "),
            })

    lines = [
        "# 基线 50 道语义错误题的离线证据漏斗分析", "",
        f"- 分析基线：`{summary['baseline']['run_dir']}`；语义正确 {summary['baseline_semantic_correct_count']}/{summary['baseline_task_count']}，错误 {len(rows)} 题。",
        f"- 基线配置边界：嵌入模型 `{summary['baseline']['embedding_model']}`，`vision_final_open` 配置为 `{summary['baseline']['vision_final_open_in_frozen']}`，索引 `{summary['baseline']['index_id']}`。它是较早的 66/116 基线，不是最新 BGE-M3＋视觉配置。",
        f"- 全程 `network_calls=0`；页漏斗按评分器选定的 alternative_index 和当前 context_views 规则近似重建，并非逐 token 提示录制。",
        "- 50 题先拆成工程错误、应拒答校准、特殊标注，剩余题才进入四个互斥技术主类。四类合计占全部 50 题的比例与占技术归因题的比例分开报告；多标签信号不能相加。", "",
        "## 1. 四个互斥技术主类（主报告口径）", "",
        f"技术可诊断主类合计 **{main_technical_count}/{len(rows)}**；其余 {len(rows) - main_technical_count} 题见下一节，不参与下面的主类归一比例。", "",
        "| 技术主类 | 题数 | 占技术归因题 | 占全部 50 题 | 本地整页图全齐 | 金标字面在最终文本视图 | 题号 |", "|---|---:|---:|---:|---:|---:|---|",
    ]
    for item in [x for x in category_summary if x["is_main_technical_category"]]:
        lines.append(
            f"| {item['label']} | {item['count']} | {item['count'] / main_technical_count:.1%} | {item['share_of_50']:.1%} | "
            f"{item['all_gold_images_available_count']} | {item['gold_literal_visible_count']} | {'、'.join(item['short_ids'])} |"
        )
    lines += ["", "## 2. 单列复核的工程与特殊金标（不混入技术主类占比）", "", "| 类别 | 题数 | 子类分布 | 题号 |", "|---|---:|---|---|"]
    for item in [x for x in category_summary if not x["is_main_technical_category"]]:
        sub = "；".join(f"{k}={v}" for k, v in item["subreason_counts"].items())
        lines.append(f"| {item['label']} | {item['count']} | {sub} | {'、'.join(item['short_ids'])} |")
    lines += ["", "## 2.1 各主类内部子类分布", "", "| 类别 | 子类计数 |", "|---|---|"]
    for item in category_summary:
        sub = "；".join(f"{k}={v}" for k, v in item["subreason_counts"].items())
        lines.append(f"| {item['label']} | {sub} |")
    lines += ["", "## 3. 多标签诊断信号（非互斥，不可相加）", "", "| 信号 | 题数 |", "|---|---:|"]
    signal_labels = {
        "top10_missing_gold_page": "top-10 有金标页缺失",
        "context_pool_missing_gold_page": "上下文池缺金标页",
        "final_model_view_missing_gold_page": "最终模型可见证据缺金标页",
        "cross_page_gold_or_group": "跨页金标／多证据组信号",
        "visual_source_tag_or_question": "视觉来源标签或视觉问题",
        "table_source_tag_or_question": "表格来源标签或表格问题",
        "only_asset_inventory_on_gold_pages": "金标页可见内容只有资产清单",
        "sparse_visible_gold_text": "金标页可见文本稀疏但页面 Markdown 丰富",
        "gold_literal_in_final_view_text": "金标值直接出现在最终文本视图",
        "gold_literal_in_page_markdown": "金标值直接出现在整页解析 Markdown",
        "prediction_contains_gold_value_or_literal": "预测中包含 gold 字面值",
        "deterministic_parse_failed": "确定性评分解析失败",
        "partial_or_refusal_status": "partial／拒答类状态",
        "all_gold_page_images_available_locally": "全部金标页本地整页图可用",
        "question_explicit_page_outside_selected_gold": "问题页码不在评分选中的 alternative 金标页（歧义复核）",
    }
    for key, label in signal_labels.items():
        lines.append(f"| {label} | {signal_counts[key]} |")
    lines += ["", "## 4. 可直接用于后续离线设计／小规模验证的候选集", "", "| 候选集 | 题数 | 说明 | 题号 |", "|---|---:|---|---|"]
    for key, value in summary["actionable_candidate_sets"].items():
        ids = "、".join(tid[-6:] for tid in value["task_ids"])
        lines.append(f"| {key} | {value['count']} | {value['description']} | {ids} |")
    lines += ["", "## 5. 各主类代表题（按分类顺序抽样，供人工复核分类质量）", ""]
    for item in category_summary:
        if not item["count"]:
            continue
        lines += [f"### {item['label']}（{item['count']} 题）", ""]
        subset = [row for row in rows if row["category"] == item["category"]][:5]
        for row in subset:
            gold_pages = [x["page_number"] for x in row["gold_pages_for_selected_alternative"]]
            lines.append(
                f"- **{row['short_id']}**（子类 `{row['subreason']}`，gold 页 {gold_pages}，top-10 页召回 {row['page_recall_top10']}，gold={row['gold']!r}）：{row['question']}  \n"
                f"  预测：{str(row['prediction'])[:180]}"
            )
        lines.append("")
    (args.output_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({
        "output_dir": str(args.output_dir), "network_calls": 0,
        "baseline_semantic_correct": summary["baseline_semantic_correct_count"],
        "error_tasks": len(rows), "main_technical_task_count": summary["main_technical_task_count"],
        "main_category_counts": summary["main_category_counts"], "other_category_counts": summary["other_category_counts"],
        "category_counts": summary["category_counts"], "signal_counts_nonexclusive": signal_counts,
        "actionable_candidate_set_counts": {key: value["count"] for key, value in summary["actionable_candidate_sets"].items()},
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
