#!/usr/bin/env python3
"""离线回放 reviewer 点名过滤策略对 Context 保留率的影响（0 模型 API）。

直接读取历史 run 目录 turns/*.json 中保存的 task_contexts、reviews 与 answer_view，
调用生产 online.context_views.build_reviewer_answer_view 重建不同开关下的回答器视图，
对照任务书口径的 Context 必要证据组保留率（目标 ≥95%）与金标页全齐率。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from evaluation.evidence import score_page_evidence  # noqa: E402
from evaluation.io import prepare_empty_output_directory, read_jsonl, write_json, write_jsonl  # noqa: E402
from online.context_views import build_reviewer_answer_view  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-extra", type=int, nargs="+", default=[4, 8, 16])
    return parser


def _final_open_ids(res: dict[str, Any]) -> list[str]:
    contexts = res.get("task_contexts") or []
    known = {
        row["evidence_id"] for c in contexts for row in (c.get("evidence") or [])
        if row.get("evidence_id")
    }
    out: list[str] = []
    for review in res.get("reviews") or []:
        for item in review.get("open_evidence_ids") or []:
            if isinstance(item, str) and item in known and item not in out:
                out.append(item)
    return out


def _eval_variant(
    view: dict[str, Any],
    task: dict[str, Any], ret_top10: set[tuple[str, int]], contexts: list[dict[str, Any]],
    res: dict[str, Any], extra_ids: list[str],
) -> dict[str, Any]:
    vids = {row["evidence_id"] for row in view["evidence"]}
    cited_outside = sum(1 for cid in (res.get("evidence_ids") or []) if cid not in vids)
    eid_pages = {
        row["evidence_id"]: {(row["document_id"], p) for p in row.get("page_numbers") or []}
        for c in contexts for row in (c.get("evidence") or [])
    }
    vpages: set[tuple[str, int]] = set()
    for item in vids:
        vpages |= eid_pages.get(item, set())

    grp_den = grp_kept = 0
    for grp in task["evidence"]["groups"]:
        if not grp.get("required"):
            continue
        full_alts = [
            {(alt["document_id"], p) for p in alt["pages"]}
            for alt in grp["alternatives"]
            if alt.get("pages") and {(alt["document_id"], p) for p in alt["pages"]}.issubset(ret_top10)
        ]
        if not full_alts:
            continue
        grp_den += 1
        if any(pages.issubset(vpages) for pages in full_alts):
            grp_kept += 1

    fake_run = {"retrieved": [{"document_id": d, "page_number": p, "rank": 1, "unit_id": "x"} for d, p in vpages]}
    csc = score_page_evidence(task, fake_run, top_k=1)

    # 仅作离线信号密度分析（绝不进入模型输入）：补入证据中有多少落在金标页 / 含精确金标值字符串。
    gold_pages: set[tuple[str, int]] = set()
    for grp in task["evidence"]["groups"]:
        if grp.get("required"):
            for alt in grp["alternatives"]:
                gold_pages |= {(alt["document_id"], p) for p in alt.get("pages") or []}
    spec = task.get("answer_spec") or {}
    gold_str = "" if spec.get("type") == "unanswerable" or spec.get("value") is None else str(spec.get("value"))
    extra_rows = [row for row in view["evidence"] if row["evidence_id"] in set(extra_ids)]
    extra_on_gold_page = sum(
        1 for row in extra_rows if {(row["document_id"], p) for p in (row.get("page_numbers") or [])} & gold_pages
    )
    extra_with_gold_str = (
        sum(1 for row in extra_rows if gold_str and gold_str in (row.get("text") or ""))
        if gold_str else None
    )

    return {
        "evidence_count": len(vids),
        "used_chars": view["used_chars"],
        "cited_outside_view": cited_outside,
        "grp_den": grp_den, "grp_kept": grp_kept,
        "ctx_full": csc["complete_page_recall"] is True,
        "extra_count": len(extra_ids),
        "extra_on_gold_page": extra_on_gold_page,
        "extra_with_gold_str": extra_with_gold_str,
    }


def main() -> int:
    args = build_parser().parse_args()
    output = Path(args.output_dir)
    prepare_empty_output_directory(output)
    manifest = json.loads((args.run_dir / "run-manifest.json").read_text(encoding="utf-8"))
    frozen = manifest["frozen"]
    view_chars_cfg = int(frozen["chat"]["evidence_view_chars"])
    has_vision = bool(frozen.get("vision_final_open"))
    tasks = {t["task_id"]: t for t in read_jsonl(args.tasks)}
    turns = {}
    for path in sorted((args.run_dir / "turns").glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload.get("result"), dict):
            turns[payload["task_id"]] = payload["result"]

    variant_names = ["strict", *(f"append_{n}" for n in args.max_extra)]
    runs = {
        json.loads(line)["task_id"]: json.loads(line)
        for line in (args.run_dir / "runs.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    }

    summary_rows: dict[str, list[dict[str, Any]]] = {name: [] for name in variant_names}
    task_detail: list[dict[str, Any]] = []
    for tid, task in tasks.items():
        if not task["evaluation_capabilities"].get("page_recall"):
            continue
        res = turns.get(tid) or {}
        contexts = res.get("task_contexts") or []
        if not contexts:
            continue
        ret_top10 = {
            (x["document_id"], x["page_number"])
            for x in runs[tid]["retrieved"] if x["rank"] <= 10
        }
        open_ids = _final_open_ids(res)
        latest_review = (res.get("reviews") or [None])[-1]
        detail: dict[str, Any] = {"task_id": tid}

        for name in variant_names:
            max_extra = 8 if name == "strict" else int(name.split("_")[1])
            mode = "strict" if name == "strict" else "conservative_append"
            view, _only, _vc, _vt, ftrace = build_reviewer_answer_view(
                contexts, view_chars=view_chars_cfg, latest_review=latest_review,
                final_open_ids=open_ids, has_vision_assets=has_vision,
                filter_mode=mode, max_extra_items=max_extra,
            )
            info = _eval_variant(
                view, task, ret_top10, contexts, res,
                ftrace["extra_included_ids"],
            )
            summary_rows[name].append(info)
            detail[name] = info
        task_detail.append(detail)

    summary = {"schema_version": "answer-view-filter-replay.v1", "source_run_dir": str(args.run_dir), "variants": {}}
    for name, items in summary_rows.items():
        n = len(items)
        den = sum(i["grp_den"] for i in items)
        kept = sum(i["grp_kept"] for i in items)
        eligible_extra = sum(i["extra_count"] for i in items if i["extra_with_gold_str"] is not None)
        hit_extra = sum(i["extra_with_gold_str"] or 0 for i in items)
        extra_total = sum(i["extra_count"] for i in items)
        summary["variants"][name] = {
            "tasks": n,
            "avg_evidence_items": round(sum(i["evidence_count"] for i in items) / n, 2),
            "cited_outside_view": sum(i["cited_outside_view"] for i in items),
            "context_group_retention": f"{kept}/{den} = {kept / den:.4%}" if den else None,
            "context_group_kept": kept, "context_group_den": den,
            "context_full_gold_pages": f"{sum(i['ctx_full'] for i in items)}/{n}",
            "avg_extra_items": round(sum(i["extra_count"] for i in items) / n, 2),
            "extra_items_on_gold_page_total": sum(i["extra_on_gold_page"] for i in items),
            "extra_items_total": extra_total,
            "extra_on_gold_page_ratio": round(sum(i["extra_on_gold_page"] for i in items) / extra_total, 4) if extra_total else 0.0,
            "extra_with_gold_str_ratio_on_answerable": round(hit_extra / eligible_extra, 4) if eligible_extra else 0.0,
        }
    summary["online_model_calls"] = 0
    write_json(output / "summary.json", summary)
    write_jsonl(output / "task-details.jsonl", task_detail)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
