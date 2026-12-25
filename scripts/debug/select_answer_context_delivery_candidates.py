#!/usr/bin/env python3
"""离线筛选 Answer-Context Page Delivery 的最新可达“输入确实变化”子集并生成配对命令。

不调用任何模型、不重跑检索、不做在线实验。只使用本地历史轮次轨迹重建最终回答前的
evidence_view 与 Final Open 图片，再调用生产 apply_answer_context_delivery(mode="conservative")。
选子集规则只看来源优先级与 task_id 确定性排序，不看 gold、不看基线对错；基线对错仅作分层标签。
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from evaluation.io import (
    canonical_json, jsonl_bytes, prepare_empty_output_directory, read_json, read_jsonl,
    write_json, write_jsonl,
)
from evaluation.tasks import validate_eval_tasks
from online.answer_context_delivery import apply_answer_context_delivery
from online.context_views import evidence_prompt_view
from online.vision import build_final_open_images

# 同一任务若出现在多个 bge-m3 运行中，按此顺序取第一条“到达最终回答器”的轨迹。
# 全部来自当前 bge-m3 索引（index_id sha256:8ccfb521...），避免混入旧 bge-small 检索上下文。
DEFAULT_SOURCE_SPECS = [
    ("mmlong-lite20-combined-run-v1", "mmlong-lite20-combined-score-v2-rescored", "mmlong-lite20-combined-judge-v1"),
    ("mmlong-vision-count-mix-10-b-run-v2", "mmlong-vision-count-mix-10-b-score-v2-rescored", None),
    ("mmlong-sliders-fresh7-run-v1", "mmlong-sliders-fresh7-score-v1", "mmlong-sliders-fresh7-judge-v1"),
    ("mmlong-sliders-scope-2-run-v2", "mmlong-sliders-scope-2-score-v2", "mmlong-sliders-scope-2-judge-v1"),
]


def _load_jsonl_if_file(path: Path) -> list[dict]:
    return read_jsonl(path) if path.is_file() else []


def _load_turns(run_dir: Path) -> dict[str, dict]:
    turns: dict[str, dict] = {}
    for path in sorted((run_dir / "turns").glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        result = data.get("result")
        task_id = data.get("task_id")
        if isinstance(task_id, str) and isinstance(result, dict):
            turns[task_id] = result
    return turns


def _reaches_delivery_site(turn: dict, evidence_view: dict) -> tuple[bool, str]:
    """对照 chat.py 控制流，判断该历史轮次是否会执行到 delivery 调用点。"""
    stop_reason = turn.get("stop_reason")
    status = turn.get("status")
    if status not in {"answered", "partial"}:
        return False, f"early_return_status:{status}"
    if stop_reason in {"vision_cascade_answered", "clarification_required", "forbidden"}:
        return False, f"early_return_stop_reason:{stop_reason}"
    cascade = turn.get("vision_cascade") or {}
    if cascade.get("decision") == "answered" and cascade.get("applied") and cascade.get("final_answer_source") != "original_answerer":
        return False, "early_return_cascade_answered"
    if not evidence_view.get("evidence"):
        return False, "empty_final_evidence_view"
    return True, "reaches_delivery_site"


def _reconstruct_final_view(turn: dict, *, evidence_view_chars: int) -> tuple[dict, list[str], int]:
    """复刻 chat.py 最终 evidence_view（含 Final Open 优先与视图字符减半规则）。"""
    contexts = turn.get("task_contexts") or []
    reviews = turn.get("reviews") or []
    view_chars = int(evidence_view_chars)
    if turn.get("reviewer_retry_count"):
        view_chars = max(1, view_chars // 2)

    known_ids = {
        row["evidence_id"] for context in contexts for row in (context.get("evidence") or [])
        if isinstance(row, dict) and isinstance(row.get("evidence_id"), str)
    }
    final_open_ids: list[str] = []
    seen_open: set[str] = set()
    for review in reviews:
        for eid in review.get("open_evidence_ids") or []:
            if isinstance(eid, str) and eid in known_ids and eid not in seen_open:
                seen_open.add(eid)
                final_open_ids.append(eid)

    evidence_view = evidence_prompt_view(contexts, max_chars=view_chars)
    answer_only_ids: list[str] | None = None
    latest_review = reviews[-1] if reviews else None
    if latest_review is not None and latest_review.get("status") == "ready":
        visible_ids = {row["evidence_id"] for row in evidence_view["evidence"]}
        selected_ids = [
            item for item in (latest_review.get("answer_evidence_ids") or [])
            if isinstance(item, str) and item in visible_ids
        ]
        selected_ids.extend(item for item in final_open_ids if item in visible_ids)
        selected_ids = list(dict.fromkeys(selected_ids))
        if selected_ids:
            answer_only_ids = selected_ids
            evidence_view = evidence_prompt_view(
                contexts, max_chars=view_chars, only_ids=answer_only_ids,
            )
    if final_open_ids:
        view_chars = max(1, view_chars // 2)
        evidence_view = evidence_prompt_view(
            contexts, max_chars=view_chars, only_ids=answer_only_ids,
            priority_ids=final_open_ids,
        )
    return evidence_view, final_open_ids, view_chars


def _build_ps1_lines(*, subset_dir: Path, off_run: str, off_score: str, on_run: str, on_score: str) -> list[str]:
    tasks = str(subset_dir / "tasks.jsonl")
    manifest = str(subset_dir / "manifest.json")
    common = [
        "--index", r"var\mmlong-exp-116-bgem3\unit-index",
        "--principal", "group:engineering", "--accept-quality", "unknown",
        "--base-url", "https://api.deepseek.com/v1", "--model", "deepseek-flash",
        "--retrieval-backend", "local_hybrid",
        "--max-replan-rounds", "1", "--max-refill-rounds", "2",
        "--max-top-k", "10", "--max-candidate-k", "50", "--max-context-budget-chars", "20000",
        "--max-model-calls", "24", "--max-model-tokens", "200000", "--max-search-calls", "24",
        "--evidence-view-chars", "20000",
        "--planner-max-tokens", "2400", "--reviewer-max-tokens", "16384",
        "--answer-max-tokens", "8192", "--timeout", "180",
        "--direct-plan", "--concise-answers",
        "--vision-final-open", "--vision-page-root", r"var\mmlong-exp-116-v2\parsed\documents",
        "--vision-max-crops", "4", "--vision-max-pages", "2",
        "--vision-cascade-mode", "b", "--vision-cascade-max-images", "10",
        "--vision-cascade-max-calls", "24", "--vision-cascade-max-verifier-calls", "2",
        "--vision-cascade-max-tokens", "1600", "--vision-cascade-unresolved", "keep_original",
        "--neighbor-expansion", "auto",
        "--evidence-synthesis", "off", "--evidence-synthesis-max-tokens", "1600",
    ]

    def run_block(mode: str, run_dir: str, score_dir: str) -> list[str]:
        # 转成 PowerShell 数组参数展开，避免单行过长且保留含反斜杠路径。
        argv = [
            "--tasks", tasks, "--task-manifest", manifest, *common,
            "--answer-context-page-delivery", mode, "--output-dir", run_dir,
        ]
        array_items = ",\n    ".join(f'"{item}"' for item in argv)
        return [
            f"# ---- delivery={mode}：运行 {run_dir} ----",
            f"$runArgs = @(\n    {array_items}\n)",
            ".\\.venv\\Scripts\\python.exe scripts\\eval\\run_xiaorag.py @runArgs",
            f'if ($LASTEXITCODE -ne 0) {{ throw "run failed ({mode}), exit=$LASTEXITCODE" }}',
            (
                ".\\.venv\\Scripts\\python.exe scripts\\eval\\score_run.py "
                f'--tasks "{tasks}" --task-manifest "{manifest}" '
                f'--runs "{run_dir}\\runs.jsonl" --output-dir "{score_dir}" --top-k 10'
            ),
            f'if ($LASTEXITCODE -ne 0) {{ throw "score failed ({mode}), exit=$LASTEXITCODE" }}',
            "",
        ]

    off_judge_dir = off_run.replace("-run-", "-judge-")
    on_judge_dir = on_run.replace("-run-", "-judge-")
    lines = [
        "[CmdletBinding()] param([switch]$WithJudge)",
        "",
        "# Answer-Context Page Delivery 配对 off/on 最小实验（主流程 6×2=12 题次，会产生模型 API 费用）。",
        "# 默认只跑 off/on 两臂 run、score 和免费离线对比；只有显式加 -WithJudge 才额外调用 LLM 裁判。",
        "# 两臂除 --answer-context-page-delivery 外配置完全一致；evidence_synthesis=off，SLIDERS 不参与。",
        f"# 主流程任务执行次数：{len(read_jsonl(subset_dir / 'tasks.jsonl'))} × 2 = {len(read_jsonl(subset_dir / 'tasks.jsonl')) * 2} 题次。",
        "",
    ]
    lines.extend(run_block("off", off_run, off_score))
    lines.extend(run_block("conservative", on_run, on_score))
    lines.extend([
        "$compareBase = @(",
        "    \"scripts\\eval\\compare_delivery_off_on.py\",",
        f'    "--subset-dir", "{subset_dir}",',
        f'    "--off-run", "{off_run}", "--off-score", "{off_score}",',
        f'    "--on-run", "{on_run}", "--on-score", "{on_score}"',
        ")",
        "if ($WithJudge) {",
        "    # ---- 可选：两臂 LLM 裁判（仅 -WithJudge 时执行） ----",
        (
            "    .\\.venv\\Scripts\\python.exe scripts\\eval\\judge_answers.py "
            f'--tasks "{tasks}" --task-manifest "{manifest}" '
            f'--runs "{off_run}\\runs.jsonl" --output-dir "{off_judge_dir}" '
            "--base-url https://api.deepseek.com/v1 --model deepseek-flash"
        ),
        '    if ($LASTEXITCODE -ne 0) { throw "off judge failed, exit=$LASTEXITCODE" }',
        (
            "    .\\.venv\\Scripts\\python.exe scripts\\eval\\judge_answers.py "
            f'--tasks "{tasks}" --task-manifest "{manifest}" '
            f'--runs "{on_run}\\runs.jsonl" --output-dir "{on_judge_dir}" '
            "--base-url https://api.deepseek.com/v1 --model deepseek-flash"
        ),
        '    if ($LASTEXITCODE -ne 0) { throw "on judge failed, exit=$LASTEXITCODE" }',
        f'    $compareBase += @("--off-judge", "{off_judge_dir}", "--on-judge", "{on_judge_dir}")',
        '    $cmpDir = "outputs\\eval\\mmlong-answer-context-delivery-comparison-judged-v2"',
        "} else {",
        '    $cmpDir = "outputs\\eval\\mmlong-answer-context-delivery-comparison-v2"',
        "}",
        "$compareBase += @(\"--output-dir\", $cmpDir)",
        "# ---- 免费离线对比（不调用任何模型） ----",
        ".\\.venv\\Scripts\\python.exe @compareBase",
        'if ($LASTEXITCODE -ne 0) { throw "offline compare failed, exit=$LASTEXITCODE" }',
        "",
    ])
    return lines


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-dir", type=Path, default=ROOT / "outputs/eval/mmlong-exp-116")
    parser.add_argument("--asset-root", type=Path, default=ROOT / "var/mmlong-exp-116-bgem3/unit-index")
    parser.add_argument("--page-root", type=Path, default=ROOT / "var/mmlong-exp-116-v2/parsed/documents")
    parser.add_argument("--max-tasks", type=int, default=10)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--subset-dir", type=Path, required=True)
    parser.add_argument("--off-run", default=r"outputs\eval\mmlong-answer-context-delivery-off-run-v2")
    parser.add_argument("--off-score", default=r"outputs\eval\mmlong-answer-context-delivery-off-score-v2")
    parser.add_argument("--on-run", default=r"outputs\eval\mmlong-answer-context-delivery-on-run-v2")
    parser.add_argument("--on-score", default=r"outputs\eval\mmlong-answer-context-delivery-on-score-v2")
    args = parser.parse_args()

    tasks = validate_eval_tasks(read_jsonl(args.task_dir / "tasks.jsonl"))
    task_by_id = {task["task_id"]: task for task in tasks}
    task_manifest = read_json(args.task_dir / "manifest.json")

    # 与 runner 中 build_final_open_images 的 catalog 来源一致。
    units = _load_jsonl_if_file(args.asset_root / "units.jsonl")
    asset_search = _load_jsonl_if_file(args.asset_root / "asset-search.jsonl")
    table_rows = _load_jsonl_if_file(args.asset_root / "table-rows.jsonl")
    units_by_id = {row["unit_id"]: row for row in [*units, *asset_search, *table_rows] if row.get("unit_id")}
    offline_service = SimpleNamespace(sessions={"knowledge_units": SimpleNamespace(units_by_id=units_by_id)})

    sources = []
    for run_name, score_name, judge_name in DEFAULT_SOURCE_SPECS:
        run_dir = ROOT / "outputs/eval" / run_name
        manifest = read_json(run_dir / "run-manifest.json")
        frozen = manifest["frozen"]
        view_chars = int((frozen.get("chat") or {}).get("evidence_view_chars") or 20000)
        scores = {
            row["task_id"]: row
            for row in _load_jsonl_if_file(ROOT / "outputs/eval" / score_name / "scores.jsonl")
        }
        judges = (
            {row["task_id"]: row for row in read_jsonl(ROOT / "outputs/eval" / judge_name / "judge.jsonl")}
            if judge_name and (ROOT / "outputs/eval" / judge_name / "judge.jsonl").is_file() else {}
        )
        sources.append({
            "run_name": run_name, "run_dir": run_dir, "index_id": frozen.get("index_id"),
            "vision_asset_root": str(args.asset_root) if frozen.get("vision_final_open") else None,
            "view_chars": view_chars, "turns": _load_turns(run_dir),
            "scores": scores, "judges": judges,
        })

    seen_task_sources: dict[str, list[dict]] = {}
    all_rows: list[dict] = []
    image_trace_checked = 0
    image_trace_mismatches = 0

    for task in tasks:
        tid = task["task_id"]
        skipped = []
        chosen_row = None
        for priority, source in enumerate(sources):
            turn = source["turns"].get(tid)
            if turn is None:
                continue
            evidence_view, final_open_ids, final_view_chars = _reconstruct_final_view(
                turn, evidence_view_chars=source["view_chars"],
            )
            reaches, reach_reason = _reaches_delivery_site(turn, evidence_view)
            if not reaches:
                skipped.append({"run": source["run_name"], "reason": reach_reason, "stop_reason": turn.get("stop_reason")})
                continue
            contexts = turn.get("task_contexts") or []
            reviews = turn.get("reviews") or []
            visible_ids = {row["evidence_id"] for row in evidence_view["evidence"]}
            current_images, _open_trace = build_final_open_images(
                contexts, [item for item in final_open_ids if item in visible_ids],
                service=offline_service, asset_root=args.asset_root, page_root=args.page_root,
                max_crops=4, max_pages=2,
            )
            recorded_open = turn.get("vision_final_open")
            if isinstance(recorded_open, dict) and recorded_open.get("images") is not None:
                image_trace_checked += 1
                rec_sha = {row.get("sha256") for row in recorded_open["images"]}
                now_sha = {(img.get("audit") or {}).get("sha256") for img in current_images}
                if rec_sha != now_sha:
                    image_trace_mismatches += 1

            on_images, delivery_trace, delivery_prompt = apply_answer_context_delivery(
                mode="conservative", question=task["question"], contexts=contexts,
                evidence_view=evidence_view, reviews=reviews, current_images=current_images,
                service=offline_service, asset_root=str(args.asset_root), page_root=str(args.page_root),
                max_crops=4, max_pages=2,
            )
            score = source["scores"].get(tid) or {}
            det_correct = (score.get("answer") or {}).get("correct") is True
            judge = source["judges"].get(tid) or {}
            ref_correct = judge["correct"] if isinstance(judge.get("correct"), bool) else det_correct
            gate = delivery_trace.get("gate") or {}
            row = {
                "task_id": tid, "short_id": tid.split(":")[-1], "question": task["question"],
                "source_run": source["run_name"], "source_priority": priority,
                "source_index_id": source["index_id"],
                "reaches_delivery_site": True, "stop_reason": turn.get("stop_reason"),
                "review_statuses": [r.get("status") for r in reviews],
                "reviewer_open_id_total": sum(len(r.get("open_evidence_ids") or []) for r in reviews),
                "gate_trigger": bool(gate.get("trigger")), "gate_reason": gate.get("reason"),
                "delivery_status": delivery_trace.get("status"),
                "delivery_reason": delivery_trace.get("reason"),
                "image_set_changed": bool(delivery_trace.get("image_set_changed")),
                "off_image_count": len(current_images), "on_image_count": len(on_images),
                "delivery_pages": (
                    delivery_trace.get("attached_delivery_pages")
                    or delivery_trace.get("delivery_candidate_pages")
                    or []
                ),
                "attached_delivery_evidence_ids": delivery_trace.get("attached_delivery_evidence_ids") or [],
                "delivery_prompt_attached": delivery_prompt is not None,
                "final_open_id_count": len(final_open_ids), "final_view_chars": final_view_chars,
                "source_det_correct": det_correct, "source_reference_correct": ref_correct,
                "skipped_higher_priority": skipped,
            }
            all_rows.append(row)
            chosen_row = row
            break
        if chosen_row is not None:
            seen_task_sources[tid] = [chosen_row]

    pool = sorted(
        [row for row in all_rows if row["image_set_changed"]],
        key=lambda row: (row["source_priority"], row["task_id"]),
    )
    # 声明式分组规则（不使用 gold、不使用离线对错、也不按离线 image_set_changed 预先删题）：
    # A 组：最新可达轨迹上 conservative 门槛触发的全部题目（离线换没换图都保留，线上看真实 trace）。
    group_a = sorted([row for row in all_rows if row["gate_trigger"]], key=lambda row: row["task_id"])
    # B 组：末轮非 ready 且 reviewer 明确要开图，但因 question_not_visual_or_table 未触发门槛的全部边界对照。
    group_b = sorted([
        row for row in all_rows
        if not row["gate_trigger"]
        and row["gate_reason"] == "question_not_visual_or_table"
        and row["review_statuses"]
        and row["review_statuses"][-1] != "ready"
        and row["reviewer_open_id_total"] > 0
    ], key=lambda row: row["task_id"])
    selected = (group_a + group_b)[:args.max_tasks]
    selected_ids = {row["task_id"] for row in selected}
    group_by_tid = {row["task_id"]: "A" for row in group_a}
    group_by_tid.update({row["task_id"]: "B" for row in group_b})
    chosen_tasks = validate_eval_tasks([task for task in tasks if task["task_id"] in selected_ids])
    if len(chosen_tasks) != len(selected_ids):
        raise ValueError("selected_tasks_missing_from_parent_task_set")

    prepare_empty_output_directory(args.output_dir)
    write_json(args.output_dir / "candidates.json", {
        "schema_version": "answer-context-delivery-latest-candidates.v1",
        "network_calls": 0,
        "selection_rule": (
            "per task pick latest-priority reachable bge-m3 trace; Group A = all tasks where conservative "
            "gate triggers on that trace; Group B = all tasks with non-ready final review, non-visual/table "
            "question gate rejection, and reviewer open_evidence_ids > 0; gold, baseline correctness and "
            "offline image_set_changed are never used to include or exclude a task"
        ),
        "max_tasks": args.max_tasks,
        "source_order": [s["run_name"] for s in sources],
        "off_open_trace_checked": image_trace_checked,
        "off_open_trace_sha_mismatches": image_trace_mismatches,
        "summary": {
            "parent_tasks": len(tasks),
            "evaluated_reachable_unique_tasks": len(all_rows),
            "gate_triggered_unique_tasks": len(group_a),
            "group_b_boundary_controls": len(group_b),
            "image_set_changed_pool_size_for_reference": len(pool),
            "selected_tasks": len(selected),
            "selected_group_a": len([t for t in selected if group_by_tid[t["task_id"]] == "A"]),
            "selected_group_b": len([t for t in selected if group_by_tid[t["task_id"]] == "B"]),
            "selected_source_reference_correct": sum(r["source_reference_correct"] for r in selected),
            "selected_source_reference_wrong": sum(not r["source_reference_correct"] for r in selected),
            "selected_task_ids": [r["task_id"] for r in selected],
        },
        "selected": selected,
        "group_a_all": group_a,
        "group_b_all": group_b,
        "all_reachable_evaluated": all_rows,
    })

    subset_dir = args.subset_dir
    prepare_empty_output_directory(subset_dir)
    doc_ids = {doc["document_id"] for task in chosen_tasks for doc in task["documents"]}
    documents = [doc for doc in task_manifest["documents"] if doc["document_id"] in doc_ids]
    write_jsonl(subset_dir / "tasks.jsonl", chosen_tasks)
    task_hash = hashlib.sha256(jsonl_bytes(chosen_tasks)).hexdigest()
    subset_manifest = {
        key: value for key, value in task_manifest.items()
        if key not in {
            "task_count", "task_set_sha256", "documents", "documents_sha256", "document_count",
            "parent_task_set_sha256", "selection_reason", "answer_format_annotations_normalized",
            "answerable_without_evidence_pages",
        }
    }
    subset_manifest.update({
        "task_count": len(chosen_tasks), "task_set_sha256": task_hash, "documents": documents,
        "document_count": len(documents),
        "documents_sha256": hashlib.sha256(canonical_json(documents).encode("utf-8")).hexdigest(),
        "parent_task_set_sha256": task_manifest["task_set_sha256"],
        "selection_reason": "answer_context_delivery_latest_reachable_image_set_changed_paired_off_on",
        "answer_format_annotations_normalized": sum(bool(t["source_metadata"].get("answer_format_normalized")) for t in chosen_tasks),
        "answerable_without_evidence_pages": sum(t["should_reject"] for t in chosen_tasks),
    })
    write_json(subset_dir / "manifest.json", subset_manifest)
    write_json(subset_dir / "selection.json", {
        "schema_version": "answer-context-delivery-selection.v2",
        "selection_rule": (
            "Group A = all conservative-gate-triggered tasks on latest reachable bge-m3 traces; "
            "Group B = non-ready, reviewer-opened-images, but question-keyword-rejected boundary controls; "
            "no gold used; paired off/on runs use identical config except --answer-context-page-delivery"
        ),
        "tasks": [
            {
                "task_id": row["task_id"],
                "group": group_by_tid[row["task_id"]],
                "stratum": (
                    "gate_trigger_offline_image_change" if group_by_tid[row["task_id"]] == "A" and row["image_set_changed"]
                    else "gate_trigger_offline_image_unchanged" if group_by_tid[row["task_id"]] == "A"
                    else "nonready_open_images_gate_not_triggered_control"
                ),
                "source_run": row["source_run"], "source_stop_reason": row["stop_reason"],
                "review_statuses": row["review_statuses"],
                "source_reference_correct": row["source_reference_correct"],
                "off_image_count": row["off_image_count"], "on_image_count": row["on_image_count"],
                "delivery_pages": row["delivery_pages"], "question": row["question"],
            }
            for row in selected
        ],
    })

    # 验证任务哈希与磁盘文件字节完全一致，并用生产 CLI 解析器核对 off/on 只差一个开关。
    assert hashlib.sha256((subset_dir / "tasks.jsonl").read_bytes()).hexdigest() == task_hash
    cli = runpy.run_path(str(ROOT / "scripts/eval/run_xiaorag.py"))
    parser_cli = cli["build_parser"]()
    for run_dir in (args.off_run, args.on_run):
        if Path(run_dir).exists():
            raise ValueError(f"paired_run_output_dir_already_exists:{run_dir}")

    def parse_cfg(mode: str, run_dir: str):
        argv = [
            "--tasks", str(subset_dir / "tasks.jsonl"), "--task-manifest", str(subset_dir / "manifest.json"),
            "--index", r"var\mmlong-exp-116-bgem3\unit-index", "--output-dir", run_dir,
            "--principal", "group:engineering", "--accept-quality", "unknown",
            "--base-url", "https://api.deepseek.com/v1", "--model", "deepseek-flash",
            "--retrieval-backend", "local_hybrid",
            "--max-replan-rounds", "1", "--max-refill-rounds", "2",
            "--max-top-k", "10", "--max-candidate-k", "50", "--max-context-budget-chars", "20000",
            "--max-model-calls", "24", "--max-model-tokens", "200000", "--max-search-calls", "24",
            "--evidence-view-chars", "20000",
            "--planner-max-tokens", "2400", "--reviewer-max-tokens", "16384",
            "--answer-max-tokens", "8192", "--timeout", "180",
            "--direct-plan", "--concise-answers",
            "--vision-final-open", "--vision-page-root", r"var\mmlong-exp-116-v2\parsed\documents",
            "--vision-max-crops", "4", "--vision-max-pages", "2",
            "--vision-cascade-mode", "b", "--vision-cascade-max-images", "10",
            "--vision-cascade-max-calls", "24", "--vision-cascade-max-verifier-calls", "2",
            "--vision-cascade-max-tokens", "1600", "--vision-cascade-unresolved", "keep_original",
            "--neighbor-expansion", "auto",
            "--evidence-synthesis", "off", "--evidence-synthesis-max-tokens", "1600",
            "--answer-context-page-delivery", mode,
        ]
        ns = parser_cli.parse_args(argv)
        cli["validate_vision_cascade_args"](ns, parser_cli)
        return cli["_config"](ns)

    cfg_off = parse_cfg("off", args.off_run)
    cfg_on = parse_cfg("conservative", args.on_run)
    diff_keys = sorted(key for key in set(cfg_off) | set(cfg_on) if cfg_off.get(key) != cfg_on.get(key))
    if diff_keys != ["answer_context_page_delivery"]:
        raise ValueError(f"paired_config_diff_unexpected:{diff_keys}")
    if cfg_off["evidence_synthesis"] != "off":
        raise ValueError("sliders_must_be_off_in_paired_experiment")

    ps1_subset_dir = Path("outputs/eval") / subset_dir.name if not subset_dir.is_absolute() else subset_dir
    ps1_lines = _build_ps1_lines(
        subset_dir=ps1_subset_dir,
        off_run=args.off_run, off_score=args.off_score, on_run=args.on_run, on_score=args.on_score,
    )
    (subset_dir / "run-paired-off-on.ps1").write_text("\n".join(ps1_lines), encoding="utf-8")

    print(json.dumps({
        "subset_dir": str(subset_dir),
        "tasks": len(chosen_tasks),
        "pool_size": len(pool),
        "off_open_trace_checked": image_trace_checked,
        "off_open_trace_sha_mismatches": image_trace_mismatches,
        "selected": [
            {
                "short_id": row["short_id"], "source_run": row["source_run"],
                "reviews": row["review_statuses"], "source_ref_correct": row["source_reference_correct"],
                "off_imgs": row["off_image_count"], "on_imgs": row["on_image_count"],
                "delivery_pages": row["delivery_pages"],
            }
            for row in selected
        ],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
