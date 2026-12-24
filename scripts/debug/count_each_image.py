#!/usr/bin/env python3
"""逐图独立询问 VLM 的人数；用于诊断多图混发、整页缩略图与局部裁块差异。

默认跳过纯色／空白装饰块，但保留 Logo，让模型自己报告它是 0 人还是有其他内容。
每张学图使用独立模型请求，不做逐图结果之间的自动语义合并。
"""
from __future__ import annotations

import argparse
import base64
import json
import os
from pathlib import Path
import sys
from typing import Any, Mapping


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from hybrid_retrieval.assets import resolve_asset_file, resolve_verified_asset_file
from hybrid_retrieval.search_corpus import visual_asset_entries
from online.model_client import ModelCallBudget, OpenAICompatibleChatClient, complete_json
from online.vision import _is_blank_or_flat_crop, _page_roots


SYSTEM_PROMPT = (
    "你是单图人数统计调试器。每次只输入一张图片，也只统计这张图片中的人物。"
    "必须计入部分可见但仍可辨认的人，不要把图片外的人物、文档其他位置的人物或动物算进去。"
    "只输出 JSON 对象，严格包含两个字段：count（非负整数）和 notes（一句简短中文，说明各个人物大约在哪里，"
    "以便发现漏数）。不要输出 Markdown 代码围栏、引用编号或其他字段。"
)

DEFAULT_QUESTION = (
    "这张单独的图中一共有多少个真实人物？包括部分可见但可以辨认的人。"
)


def _validate_count(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping) or set(value) != {"count", "notes"}:
        raise ValueError("count_debug_requires_count_and_notes_only")
    count = value["count"]
    if type(count) is not int or count < 0:
        raise ValueError("count_debug_count_must_be_nonnegative_integer")
    notes = value.get("notes")
    if not isinstance(notes, str) or not notes.strip():
        raise ValueError("count_debug_notes_must_be_nonempty_string")
    return {"count": count, "notes": notes.strip()}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]


def collect_page_items(
    index_dir: Path, document_id: str, page_number: int, *,
    page_root: Path | None = None, include_page: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """从本地索引收集指定页的独立视觉资产；返回待问图片与被跳过的纯色块。"""
    asset_rows = [
        row for row in _read_jsonl(index_dir / "assets.jsonl")
        if row.get("document_id") == document_id
    ]
    if not asset_rows:
        raise ValueError(f"document_assets_not_found:{document_id}")
    refs_by_block: dict[str, dict[str, Any]] = {}
    entries_by_block: dict[str, dict[str, Any]] = {}
    for row in asset_rows:
        refs = row.get("asset_refs") or []
        local_refs = {
            ref.get("block_id"): ref for ref in refs
            if isinstance(ref, Mapping) and isinstance(ref.get("block_id"), str)
        }
        for entry in visual_asset_entries(row):
            block_id = entry["block_id"]
            if entry.get("page_number") != page_number or block_id in refs_by_block:
                continue
            if block_id in local_refs:
                refs_by_block[block_id] = local_refs[block_id]
                entries_by_block[block_id] = entry

    items: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for block_id in sorted(refs_by_block):
        ref = refs_by_block[block_id]
        try:
            path = resolve_verified_asset_file(index_dir, ref.get("file"))
        except (OSError, ValueError) as exc:
            skipped.append({"block_id": block_id, "reason": str(exc)})
            continue
        if _is_blank_or_flat_crop(path):
            skipped.append({"block_id": block_id, "reason": "vision_crop_blank_or_flat"})
            continue
        items.append({
            "label": block_id,
            "source_type": "crop",
            "page_number": page_number,
            "path": path,
            "mime_type": (ref.get("file") or {}).get("mime_type", "image/png"),
            "sha256": (ref.get("file") or {}).get("sha256", ""),
        })

    if include_page:
        page_roots = _page_roots(page_root)
        if page_root is not None and document_id not in page_roots:
            raise ValueError(f"page_document_root_missing:{document_id}")
        page_refs = {
            ref.get("page_image_ref")
            for row in asset_rows
            for ref in (row.get("source_refs") or [])
            if isinstance(ref, Mapping) and ref.get("page_number") == page_number
            and isinstance(ref.get("page_image_ref"), str) and ref.get("page_image_ref")
        }
        if not page_refs:
            raise ValueError(f"page_image_ref_not_found:{page_number}")
        relative = sorted(page_refs)[0]
        resolved_root = page_roots[document_id] if page_root is not None else index_dir
        path = resolve_asset_file(resolved_root, relative)
        items.append({
            "label": f"full_page_{page_number:04d}",
            "source_type": "page",
            "page_number": page_number,
            "path": path,
            "mime_type": "image/png",
            "sha256": "",
        })
    return items, skipped


def encode_item(item: Mapping[str, Any]) -> dict[str, Any]:
    path = Path(item["path"])
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return {
        "mime_type": item["mime_type"],
        "data_base64": encoded,
        "audit": {
            "evidence_id": str(item["label"]),
            "block_id": None if item["source_type"] == "page" else item["label"],
            "page_number": item["page_number"],
            "source_type": item["source_type"],
        },
    }


def count_one(
    client: OpenAICompatibleChatClient, item: Mapping[str, Any], question: str, *,
    max_tokens: int,
) -> dict[str, Any]:
    budget = ModelCallBudget(max_calls=2, max_tokens=20000)
    result = complete_json(
        client,
        system_prompt=SYSTEM_PROMPT,
        payload={"question": question, "image_label": item["label"]},
        validator=_validate_count,
        budget=budget,
        max_tokens=max_tokens,
        images=[encode_item(item)],
        max_corrections=1,
    )
    return {
        "label": item["label"],
        "source_type": item["source_type"],
        "page_number": item["page_number"],
        "sha256": item.get("sha256", ""),
        **result,
        "model_usage": budget.snapshot(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True, help="unit-index 目录")
    parser.add_argument("--page-root", type=Path, help="解析批次的 documents 根目录")
    parser.add_argument("--document-id", required=True, help="内部 document_id，如 doc_xxx")
    parser.add_argument("--page-number", type=int, required=True)
    parser.add_argument("--include-page", action="store_true", help="最后额外单独询问一次整页图")
    parser.add_argument("--question", default=DEFAULT_QUESTION)
    parser.add_argument("--base-url", default=os.environ.get("XIAORAG_LLM_BASE_URL"))
    parser.add_argument("--model", default=os.environ.get("XIAORAG_LLM_MODEL"))
    parser.add_argument("--api-key-env", default="XIAORAG_LLM_API_KEY")
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--max-tokens", type=int, default=2048, help="每张图的模型输出上限")
    parser.add_argument("--output", type=Path, help="输出目录；不能已存在。dry-run 时可只给一个未使用的路径")
    parser.add_argument("--dry-run", action="store_true", help="只检查选图，不调用模型、不写输出")
    args = parser.parse_args()
    if args.page_number < 1:
        parser.error("page-number 必须为正整数")
    if args.max_tokens < 128:
        parser.error("max-tokens 必须至少为 128")

    items, skipped = collect_page_items(
        args.index, args.document_id, args.page_number,
        page_root=args.page_root, include_page=args.include_page,
    )
    plan_view = [
        {
            "order": index + 1, "label": item["label"],
            "source_type": item["source_type"], "page_number": item["page_number"],
        }
        for index, item in enumerate(items)
    ]
    if args.dry_run:
        print(json.dumps({
            "dry_run": True, "call_count": len(items), "items": plan_view,
            "skipped": skipped,
        }, ensure_ascii=False, indent=2))
        return 0
    if args.output is None:
        parser.error("非 dry-run 必须提供 --output")
    if not args.base_url or not args.model:
        parser.error("--base-url 和 --model 或对应环境变量必须提供")

    args.output.mkdir(parents=True, exist_ok=False)
    client = OpenAICompatibleChatClient(
        base_url=args.base_url, model=args.model, api_key_env=args.api_key_env,
        timeout=args.timeout, require_api_key=True,
    )
    report: dict[str, Any] = {
        "schema_version": "count-each-image-debug.v1",
        "question": args.question,
        "document_id": args.document_id,
        "page_number": args.page_number,
        "plan": plan_view,
        "skipped": skipped,
        "results": [],
    }

    def save() -> None:
        (args.output / "results.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
        )

    save()
    for item in items:
        try:
            row = count_one(client, item, args.question, max_tokens=args.max_tokens)
        except Exception as exc:
            row = {
                "label": item["label"], "source_type": item["source_type"],
                "page_number": item["page_number"], "error": str(exc),
            }
        report["results"].append(row)
        save()
        print(json.dumps(row, ensure_ascii=False), flush=True)

    crop_rows = [row for row in report["results"] if row["source_type"] == "crop" and "count" in row]
    page_rows = [row for row in report["results"] if row["source_type"] == "page" and "count" in row]
    summary = {
        "crop_count_sum_reference_only": sum(row["count"] for row in crop_rows),
        "crop_success_count": len(crop_rows),
        "full_page_count": page_rows[0]["count"] if len(page_rows) == 1 else None,
        "note": "裁块求和仅为参考；若裁块重叠或对应同一对象，不能当作独立总数。",
    }
    report["summary"] = summary
    save()
    print(json.dumps({"summary": summary, "output": str(args.output / "results.json")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
