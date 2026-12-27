#!/usr/bin/env python3
"""离线回放证据视图构造（0 API）：对比 baseline 与 content_first 两种池模式。

只读取已落盘的 turns/*.json、official_scores.jsonl 与 tasks.jsonl，不调用任何模型。
注意：离线回放使用的是旧运行落盘的 task_contexts（上游 service 截留已按旧规则执行过），
因此这里量出的是“仅改模型视图层”的保守下界收益；线上同时开启 service context_pool_mode 时，
上游截留也会优先保留正文，真实收益只会不低于（或接近）该下界方向。
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from collections.abc import Mapping as MappingLike
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from online.context_views import build_reviewer_answer_view, is_asset_card_row  # noqa: E402


def short_id(value: Any) -> str:
    return str(value).split(":")[-1]


def load_turns(run_dir: Path) -> dict[str, dict[str, Any]]:
    out = {}
    for f in (run_dir / "turns").glob("*.json"):
        d = json.loads(f.read_text(encoding="utf-8"))
        out[short_id(d["task_id"])] = d["result"]
    return out


def load_scores(path: Path) -> dict[str, dict[str, Any]]:
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            out[short_id(r["task_id"])] = r
    return out


def gold_pages(task: MappingLike) -> list[int]:
    pages: set[int] = set()
    for g in (task.get("evidence", {}).get("groups") or []):
        for alt in g.get("alternatives") or []:
            for p in alt.get("pages") or []:
                if isinstance(p, int):
                    pages.add(p)
    return sorted(pages)




def reconstruct_final_view(
    result: dict[str, Any], *, pool_mode: str, view_chars: int,
    filter_mode: str, max_extra: int, asset_max_items: int, asset_char_ratio: float,
):
    reviews = result.get("reviews") or []
    latest_review = reviews[-1] if reviews else None
    known_ids = {
        row["evidence_id"]
        for tc in result.get("task_contexts") or []
        for row in (tc.get("evidence") or [])
        if isinstance(row, dict) and row.get("evidence_id")
    }
    final_open_ids: list[str] = []
    for rv in reviews:
        for eid in rv.get("open_evidence_ids") or []:
            if eid in known_ids and eid not in final_open_ids:
                final_open_ids.append(eid)
    view, _, _, vtrace, ftrace = build_reviewer_answer_view(
        result.get("task_contexts") or [], view_chars=view_chars, latest_review=latest_review,
        final_open_ids=final_open_ids, has_vision_assets=True,
        filter_mode=filter_mode, max_extra_items=max_extra,
        pool_mode=pool_mode, asset_card_max_items=asset_max_items,
        asset_card_char_ratio=asset_char_ratio,
    )
    return view, vtrace


def norm_text(s: Any) -> str:
    return " ".join(str(s or "").split()).lower()


def view_row_text(row: dict[str, Any]) -> str:
    parts = [row.get("text") or "", row.get("context_prefix") or ""]
    return norm_text(" ".join(parts))


def summarize_subset(ids: list[str], stats: dict[str, dict[str, Any]], pages_map: dict[str, list[int]], scores: dict[str, dict[str, Any]]) -> dict[str, Any]:
    if not ids:
        return {}
    text_counts = [stats[s]["text_n"] for s in ids]
    card_counts = [stats[s]["card_n"] for s in ids]
    card_ratios = [stats[s]["card_ratio"] for s in ids]
    p_recall = [stats[s]["gold_text_page_recall"] for s in ids if stats[s]["gold_text_page_recall"] is not None]
    p_complete = [stats[s]["gold_all_pages_text"] for s in ids if stats[s]["gold_all_pages_text"] is not None]
    zero_text_ids = [s for s in ids if stats[s]["text_n"] == 0]
    return {
        "tasks": len(ids),
        "mean_text_rows_in_view": round(sum(text_counts) / len(ids), 2),
        "mean_card_rows_in_view": round(sum(card_counts) / len(ids), 2),
        "mean_card_share": round(sum(card_ratios) / len(ids), 4),
        "views_with_zero_text_rows": len(zero_text_ids),
        "zero_text_row_task_ids": zero_text_ids,
        "gold_text_page_recall_mean": round(sum(p_recall) / len(p_recall), 4) if p_recall else None,
        "gold_all_pages_with_text_rate": round(sum(1 for x in p_complete if x) / len(p_complete), 4) if p_complete else None,
    }


def item_hits_in_view(gold_str: str, fmt: str, view_text: str) -> tuple[int | None, int | None]:
    items = None
    if fmt == "List":
        try:
            val = ast.literal_eval(gold_str)
            if isinstance(val, list):
                items = [norm_text(x) for x in val]
        except Exception:
            items = None
    if items:
        hits = sum(1 for it in items if it and it in view_text)
        return hits, len(items)
    if fmt in ("Str", "Float", "Int") and gold_str and gold_str != "Not answerable":
        # 数值类 % 等价去 % 检查；字符串去首尾引号
        cand = gold_str.strip().strip("'\"")
        variants = {norm_text(cand)}
        if fmt in ("Float", "Int"):
            variants.add(norm_text(cand).replace("%", ""))
            variants.add(norm_text(cand).replace(",", ""))
        hit = 1 if any(v and v in view_text for v in variants) else 0
        return hit, 1
    return None, None


def run_replay(run_dir: Path, tasks_path: Path, scores_path: Path, *, view_chars: int, filter_mode: str, max_extra: int, asset_max_items: int, asset_char_ratio: float) -> dict[str, Any]:
    tasks = {}
    for line in tasks_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            t = json.loads(line)
            tasks[short_id(t["task_id"])] = t
    turns = load_turns(run_dir)
    scores = load_scores(scores_path)

    per_mode: dict[str, dict[str, dict[str, Any]]] = {"baseline": {}, "content_first": {}}
    baseline_exact_match = 0
    baseline_comparable = 0

    for sid, result in sorted(turns.items()):
        for mode in ("baseline", "content_first"):
            view, _ = reconstruct_final_view(
                result, pool_mode=mode, view_chars=view_chars, filter_mode=filter_mode,
                max_extra=max_extra, asset_max_items=asset_max_items, asset_char_ratio=asset_char_ratio,
            )
            rows = view["evidence"]
            text_rows = [r for r in rows if not is_asset_card_row(r)]
            card_rows = [r for r in rows if is_asset_card_row(r)]
            ctx_text_p = {
                p for tc in result.get("task_contexts") or []
                for r in (tc.get("evidence") or []) if not is_asset_card_row(r)
                for p in (r.get("page_numbers") or [])
            }
            view_text_p = {
                p for r in text_rows for p in (r.get("page_numbers") or [])
            }
            gp = gold_pages(tasks[sid]) if sid in tasks else []
            gp_cov = len([p for p in gp if p in view_text_p]) / len(gp) if gp else None
            gp_all = (all(p in view_text_p for p in gp) and bool(gp)) if gp else None
            view_full_text = " ".join(view_row_text(r) for r in text_rows)
            hits, total_items = item_hits_in_view(str(scores[sid]["answer"]), scores[sid]["answer_format"], view_full_text) if sid in scores else (None, None)
            per_mode[mode][sid] = {
                "total_n": len(rows), "text_n": len(text_rows), "card_n": len(card_rows),
                "card_ratio": len(card_rows) / len(rows) if rows else 0.0,
                "ctx_text_page_coverage": len([p for p in gp if p in ctx_text_p]) / len(gp) if gp else None,
                "gold_text_page_recall": gp_cov, "gold_all_pages_text": gp_all,
                "gold_item_hits": hits, "gold_item_total": total_items,
                "view_ids": [r["evidence_id"] for r in rows],
            }
        # 校验 baseline 重放是否复现原运行的 answer_view_evidence_ids（排除发生 answer retry 改写过视图的样本）
        if not result.get("answer_retry_count") and result.get("answer_view_evidence_ids") is not None:
            baseline_comparable += 1
            if per_mode["baseline"][sid]["view_ids"] == list(result["answer_view_evidence_ids"]):
                baseline_exact_match += 1

    nonfull_b = [s for s, r in scores.items() if r["score"] < 1.0] if scores else []
    all_ids = sorted(turns)
    ans_ids = [s for s in all_ids if scores.get(s, {}).get("answer") != "Not answerable" and scores.get(s, {}).get("answer_format") != "None"]

    summary = {
        "run_dir": str(run_dir),
        "params": {
            "view_chars": view_chars, "filter_mode": filter_mode, "max_extra": max_extra,
            "asset_card_max_items": asset_max_items, "asset_card_char_ratio": asset_char_ratio,
        },
        "baseline_replay_fidelity": {
            "comparable_non_retry_tasks": baseline_comparable,
            "exact_id_list_match": baseline_exact_match,
            "match_rate": round(baseline_exact_match / baseline_comparable, 4) if baseline_comparable else None,
        },
        "all_tasks": {
            "baseline": summarize_subset(all_ids, per_mode["baseline"], {}, scores),
            "content_first": summarize_subset(all_ids, per_mode["content_first"], {}, scores),
        },
        "ans_tasks": {
            "baseline": summarize_subset(ans_ids, per_mode["baseline"], {}, scores),
            "content_first": summarize_subset(ans_ids, per_mode["content_first"], {}, scores),
        },
        "nonfull_baseline_run_tasks": {
            "baseline": summarize_subset(nonfull_b, per_mode["baseline"], {}, scores),
            "content_first": summarize_subset(nonfull_b, per_mode["content_first"], {}, scores),
        },
        "notable_tasks": {},
    }

    # 重点关注题的前后对比（含金标条目在视图正文中的命中数）
    watch = [
        "000312", "000994", "000121", "000122", "000690", "000692", "000773", "000772",
        "000119", "000241", "000238", "000240", "000769", "000828", "000857",
    ]
    for sid in watch:
        if sid not in per_mode["baseline"]:
            continue
        entry = {}
        for mode in ("baseline", "content_first"):
            st = per_mode[mode][sid]
            entry[mode] = {
                "text_n": st["text_n"], "card_n": st["card_n"],
                "ctx_gold_text_page_cov": round(st["ctx_text_page_coverage"], 3) if st["ctx_text_page_coverage"] is not None else None,
                "av_gold_text_page_cov": round(st["gold_text_page_recall"], 3) if st["gold_text_page_recall"] is not None else None,
                "gold_items_in_view": f"{st['gold_item_hits']}/{st['gold_item_total']}" if st["gold_item_total"] else None,
            }
        summary["notable_tasks"][sid] = entry
    return summary, per_mode


def main() -> None:
    ap = argparse.ArgumentParser(description="0 API 离线回放证据视图：baseline vs content_first")
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--tasks", type=Path, required=True)
    ap.add_argument("--scores", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--view-chars", type=int, default=20000)
    ap.add_argument("--filter-mode", default="conservative_append")
    ap.add_argument("--max-extra", type=int, default=8)
    ap.add_argument("--asset-card-max-items", type=int, default=20)
    ap.add_argument("--asset-card-char-ratio", type=float, default=0.25)
    args = ap.parse_args()

    summary, per_mode = run_replay(
        args.run_dir, args.tasks, args.scores, view_chars=args.view_chars,
        filter_mode=args.filter_mode, max_extra=args.max_extra,
        asset_max_items=args.asset_card_max_items, asset_char_ratio=args.asset_card_char_ratio,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
