#!/usr/bin/env python3
"""离线测量回答器证据载荷紧凑化的真实字符/token 变化与金标覆盖影响（0 API、纯本地）。

对比三种方案在 v3 历史轨迹上的最终回答器视图：
1. old_rich：旧代码选择规则（只按 text 长度记账）+ 旧代码富 JSON 直接发送（含 source_refs/unit_id 等）；
2. new_strict_compact：新真实预算记账 + 紧凑序列化，strict reviewer 过滤（默认行为）；
3. new_append8_compact：新真实预算记账 + 紧凑序列化，conservative_append(max_extra=8)。

token 数用本地 tokenizer（默认 models/bge-m3，local_files_only=True，绝不联网）计算 evidence 数组 JSON 的 token 数。
"""
from __future__ import annotations

import argparse
from collections.abc import Iterable, Mapping
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from evaluation.evidence import score_page_evidence  # noqa: E402
from evaluation.io import prepare_empty_output_directory, read_jsonl, write_json  # noqa: E402
from online.context_views import (  # noqa: E402
    build_reviewer_answer_view, evidence_prompt_view, model_evidence_view,
)


def _old_evidence_prompt_view(
    contexts: Iterable[Mapping[str, Any]], *, max_chars: int,
    only_ids: Iterable[str] | None = None, priority_ids: Iterable[str] | None = None,
) -> list[dict[str, Any]]:
    """逐行复刻改动前的旧选择与旧富载荷构造，用于离线对照旧实际发送内容。"""
    wanted = None if only_ids is None else set(only_ids)
    priority = list(dict.fromkeys(priority_ids or []))
    rows_by_context = [list(c.get("evidence") or []) for c in contexts]
    max_rows = max((len(r) for r in rows_by_context), default=0)
    round_robin = []
    for i in range(max_rows):
        for rows in rows_by_context:
            if i < len(rows):
                round_robin.append(rows[i])
    rows_by_id = {}
    for row in round_robin:
        eid = row.get("evidence_id")
        if isinstance(eid, str) and eid:
            rows_by_id.setdefault(eid, row)
    ordered = [rows_by_id[x] for x in priority if x in rows_by_id] + round_robin
    selected: dict[str, dict[str, Any]] = {}
    used = 0
    for row in ordered:
        eid = row.get("evidence_id")
        if not eid or eid in selected or (wanted is not None and eid not in wanted):
            continue
        text = row.get("body_text") or row.get("search_text") or ""
        prefix = row.get("context_prefix") or ""
        cost = len(prefix) + len(text)
        if used + cost > max_chars:
            continue
        item = {
            "evidence_id": eid, "document_id": row.get("document_id"), "unit_id": row.get("unit_id"),
            "record_type": row.get("record_type"), "evidence_origin": row.get("evidence_origin"),
            "context_prefix": prefix, "text": text, "title_path": row.get("title_path") or [],
            "page_numbers": row.get("page_numbers") or [],
        }
        if row.get("record_type") == "table_row":
            item["table_row"] = row.get("table_row") or {}
        selected[eid] = item
        used += cost
    return list(selected.values())


def _final_open_ids(res: Mapping[str, Any]) -> list[str]:
    contexts = res.get("task_contexts") or []
    known = {r["evidence_id"] for c in contexts for r in (c.get("evidence") or []) if r.get("evidence_id")}
    out: list[str] = []
    for review in res.get("reviews") or []:
        for eid in review.get("open_evidence_ids") or []:
            if isinstance(eid, str) and eid in known and eid not in out:
                out.append(eid)
    return out


def _old_final_ids(contexts, view_chars, reviews, has_vision, open_ids):
    view_chars_eff = view_chars
    full = _old_evidence_prompt_view(contexts, max_chars=view_chars_eff)
    vis = {r["evidence_id"] for r in full}
    only = None
    lr = reviews[-1] if reviews else None
    if lr and lr.get("status") == "ready":
        sel = [x for x in (lr.get("answer_evidence_ids") or []) if x in vis]
        if has_vision:
            sel += [x for x in open_ids if x in vis]
        sel = list(dict.fromkeys(sel))
        if sel:
            only = sel
    if has_vision and open_ids:
        return _old_evidence_prompt_view(
            contexts, max_chars=max(1, view_chars_eff // 2), only_ids=only, priority_ids=open_ids,
        )
    return _old_evidence_prompt_view(
        contexts, max_chars=view_chars_eff, only_ids=only,
    )


def _stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    chars = [r["chars"] for r in rows]
    toks = [r["tokens"] for r in rows]
    scored = [r for r in rows if r.get("scored")]
    den = sum(r["grp_den"] for r in scored)
    kept = sum(r["grp_kept"] for r in scored)
    full = sum(r["ctx_full"] for r in scored)
    return {
        "tasks": n,
        "avg_evidence_items": round(sum(r["items"] for r in rows) / n, 2),
        "avg_evidence_json_chars": round(sum(chars) / n, 1),
        "median_evidence_json_chars": sorted(chars)[n // 2],
        "tasks_over_20k_chars": sum(1 for c in chars if c > 20000),
        "avg_evidence_json_tokens_bgem3": round(sum(toks) / n, 1),
        "total_evidence_json_tokens_bgem3": sum(toks),
        "avg_table_rows_in_view": round(sum(r["table_rows"] for r in rows) / n, 2),
        "empty_text_table_rows_in_model_payload": sum(r["empty_table_text"] for r in rows),
        "context_group_retention_on_scored": f"{kept}/{den} = {kept / den:.2%}" if den else None,
        "context_full_gold_pages_on_scored": f"{full}/{len(scored)}" if scored else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tokenizer-model", default="models/bge-m3")
    args = parser.parse_args()

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_model, local_files_only=True)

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
    runs = {
        json.loads(line)["task_id"]: json.loads(line)
        for line in (args.run_dir / "runs.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    prepare_empty_output_directory(args.output_dir)

    configs = [("old_rich", "old", 0), ("new_strict_compact", "strict", 0), ("new_append8_compact", "conservative_append", 8)]
    buckets = {name: [] for name, _, _ in configs}

    for tid, task in tasks.items():
        res = turns.get(tid) or {}
        contexts = res.get("task_contexts") or []
        if not contexts:
            continue
        reviews = res.get("reviews") or []
        open_ids = _final_open_ids(res)
        ret_top10 = {(x["document_id"], x["page_number"]) for x in runs[tid]["retrieved"] if x["rank"] <= 10}
        eid_pages = {
            r["evidence_id"]: {(r["document_id"], p) for p in r.get("page_numbers") or []}
            for c in contexts for r in (c.get("evidence") or [])
        }

        for name, mode, extra in configs:
            if mode == "old":
                raw_rows = _old_final_ids(contexts, view_chars_cfg, reviews, has_vision, open_ids)
                sent_list = raw_rows
            else:
                view, _only, _vc, _vt, _ft = build_reviewer_answer_view(
                    contexts, view_chars=view_chars_cfg,
                    latest_review=reviews[-1] if reviews else None,
                    final_open_ids=open_ids, has_vision_assets=has_vision,
                    filter_mode=mode, max_extra_items=extra,
                )
                sent_list = model_evidence_view(view)["evidence"]
            serialized = json.dumps(sent_list, ensure_ascii=False)
            vids = {r["evidence_id"] for r in sent_list}
            vpages: set[tuple[str, int]] = set()
            for i in vids:
                vpages |= eid_pages.get(i, set())

            entry: dict[str, Any] = {
                "chars": len(serialized),
                "tokens": len(tokenizer.encode(serialized, add_special_tokens=False)),
                "items": len(vids),
                "table_rows": sum(1 for r in sent_list if r.get("record_type") == "table_row"),
                "empty_table_text": sum(
                    1 for r in sent_list if r.get("record_type") == "table_row" and not (r.get("text") or "").strip()
                ),
            }
            if task["evaluation_capabilities"].get("page_recall"):
                grp_den = grp_kept = 0
                for grp in task["evidence"]["groups"]:
                    if not grp.get("required"):
                        continue
                    full_alts = [
                        {(alt["document_id"], p) for p in alt["pages"]}
                        for alt in grp["alternatives"]
                        if alt.get("pages") and {(alt["document_id"], p) for p in alt["pages"]}.issubset(ret_top10)
                    ]
                    if full_alts:
                        grp_den += 1
                        if any(pages.issubset(vpages) for pages in full_alts):
                            grp_kept += 1
                fake = {"retrieved": [{"document_id": d, "page_number": p, "rank": 1, "unit_id": "x"} for d, p in vpages]}
                entry.update({
                    "scored": True, "grp_den": grp_den, "grp_kept": grp_kept,
                    "ctx_full": score_page_evidence(task, fake, top_k=1)["complete_page_recall"] is True,
                })
            buckets[name].append(entry)

    summary = {
        "schema_version": "view-compaction-measurement.v1",
        "source_run_dir": str(args.run_dir),
        "tokenizer": args.tokenizer_model,
        "note": "统计的是发给模型的 evidence 数组 JSON（不含 system prompt、问题与附带图片），token 为 bge-m3 tokenizer 实测值；0 模型 API。",
        "variants": {name: _stats(buckets[name]) for name in buckets},
        "online_model_calls": 0,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
