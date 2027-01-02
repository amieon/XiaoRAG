"""审稿答案证据视觉补交付（内建、无开关、只追加局部 crop、0 额外 LLM）。

背景：最终回答阶段的图片交付（vision_final_open）只按审稿器 open_evidence_ids（审稿器认为
“还需要打开查看”的证据）打开图片。纯文本审稿器在觉得文字已经足够（status=ready）时，常常把
open_evidence_ids 留空或只点其中几行，而它用来支撑答案的 answer_evidence_ids 行所携带的图表
裁剪图因此完全没有发给回答器，导致回答器只能看着 OCR 文字猜数值/读图结论。

本模块在审稿结束、最终回答开始前补齐这一缺口：
- 遍历审稿最后一轮 answer_evidence_ids 点名的证据行（必须在 contexts 内且其 evidence_id 已在
  最终文本视图 evidence_view 内），只取这些行里真正的视觉资产块（figure/image/chart/table 等，
  复用 visual_asset_entries 过滤掉文本/标题/图注代理块）的已物化局部裁剪图；
- 只追加尚未交付过的 crop（按 block_id 页码与内容 sha256 去重），原有 vision_images 一张不动、
  顺序不变；不追加纯文本行的整页 page_image_ref 截图，避免干扰纯文本题；
- 文件逐一经内容寻址哈希、大小、MIME 与空白过滤校验（与 vision.build_final_open_images 同一管线）。

单变量约束：所有追加图片的 evidence_id 均已存在于 evidence_view 内，因此文本 evidence_view、
检索上下文、审稿器输入与引用合法性检查全部保持不变，只有回答器多看到了审稿引用证据的原图。
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

from .vision import (
    DEFAULT_MAX_IMAGE_BYTES,
    _catalog_row,
    _encoded_image,
    _is_blank_or_flat_crop,
)

DEFAULT_MAX_EXTRA_CROPS = 4
DEFAULT_MAX_TOTAL_IMAGES = 12


def append_answer_evidence_crops(
    *,
    contexts: Sequence[Mapping[str, Any]],
    answer_evidence_ids: Sequence[Any] | None,
    evidence_view: Mapping[str, Any],
    service: Any,
    asset_root: Any,
    existing_images: Sequence[Mapping[str, Any]] | None,
    latest_review: Mapping[str, Any] | None = None,
    max_extra_crops: int = DEFAULT_MAX_EXTRA_CROPS,
    max_total_images: int = DEFAULT_MAX_TOTAL_IMAGES,
    append_multichart_full_pages: bool = False,
    page_root: Any = None,
    max_extra_pages: int = 2,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """把审稿 answer_evidence_ids 行中漏发的视觉 crop 追加到图片列表末尾。"""
    base_images: list[dict[str, Any]] = [dict(im) for im in (existing_images or [])]
    trace: dict[str, Any] = {
        "applied": False, "checked_answer_rows": 0, "added_crops": 0,
        "added": [], "skipped_reason": "",
        "added_full_pages": 0, "full_page_details": [],
    }
    if asset_root is None or not isinstance(latest_review, Mapping):
        trace["skipped_reason"] = "no_asset_root_or_review"
        return base_images, trace
    if latest_review.get("status") == "impossible":
        trace["skipped_reason"] = "review_impossible_guard"
        return base_images, trace

    ordered_eids: list[str] = []
    seen_eid: set[str] = set()
    for eid in answer_evidence_ids or ():
        if isinstance(eid, str) and eid and eid not in seen_eid:
            seen_eid.add(eid)
            ordered_eids.append(eid)
    if not ordered_eids:
        trace["skipped_reason"] = "empty_answer_evidence_ids"
        return base_images, trace

    visible_ids = {
        row.get("evidence_id")
        for row in (evidence_view.get("evidence") or [])
        if isinstance(row, Mapping) and isinstance(row.get("evidence_id"), str)
    }
    rows_by_eid: dict[str, Mapping[str, Any]] = {}
    for ctx in contexts or ():
        if not isinstance(ctx, Mapping):
            continue
        for row in (ctx.get("evidence") or []):
            if isinstance(row, Mapping) and isinstance(row.get("evidence_id"), str):
                rows_by_eid.setdefault(row["evidence_id"], row)

    from hybrid_retrieval.assets import resolve_verified_asset_file
    from hybrid_retrieval.search_corpus import visual_asset_entries

    exist_block_keys = {
        ((im.get("audit") or {}).get("page_number"), (im.get("audit") or {}).get("block_id"))
        for im in base_images
        if isinstance(im, Mapping) and (im.get("audit") or {}).get("source_type") == "crop"
        and (im.get("audit") or {}).get("block_id")
    }
    exist_shas = {
        (im.get("audit") or {}).get("sha256")
        for im in base_images
        if isinstance(im, Mapping) and (im.get("audit") or {}).get("sha256")
    }

    added_images: list[dict[str, Any]] = []
    for eid in ordered_eids:
        if len(added_images) >= max_extra_crops or len(base_images) + len(added_images) >= max_total_images:
            break
        row = rows_by_eid.get(eid)
        if row is None or eid not in visible_ids:
            continue  # 不在授权上下文或不在最终文本视图内：不补，保证文本视图零改动与引用合法
        trace["checked_answer_rows"] += 1

        catalog = _catalog_row(service, row)
        merged = {**catalog, **row}
        if "block_metadata" not in merged and isinstance(catalog, Mapping):
            merged["block_metadata"] = catalog.get("block_metadata", [])
        ref_by_block = {
            ref.get("block_id"): ref
            for ref in (row.get("asset_refs") or (catalog.get("asset_refs") if isinstance(catalog, Mapping) else None) or [])
            if isinstance(ref, Mapping) and isinstance(ref.get("block_id"), str)
        }

        for entry in visual_asset_entries(merged):
            if len(added_images) >= max_extra_crops or len(base_images) + len(added_images) >= max_total_images:
                break
            bid = entry.get("block_id")
            if not isinstance(bid, str) or not bid:
                continue
            bkey = (entry.get("page_number"), bid)
            if bkey in exist_block_keys:
                continue
            ref = ref_by_block.get(bid, {})
            try:
                path = resolve_verified_asset_file(asset_root, ref.get("file"))
                if _is_blank_or_flat_crop(path):
                    continue
                image, audit = _encoded_image(
                    path, row, block_id=bid, page_number=entry.get("page_number"),
                    source_type="crop", max_file_bytes=DEFAULT_MAX_IMAGE_BYTES,
                )
            except (OSError, ValueError):
                continue
            sha = audit.get("sha256")
            if not sha or sha in exist_shas:
                continue
            exist_shas.add(sha)
            exist_block_keys.add(bkey)
            added_images.append(image)
            trace["added"].append({
                "evidence_id": eid, "block_id": bid,
                "page_number": audit.get("page_number"), "kind": entry.get("kind"),
            })

    trace["added_crops"] = len(added_images)
    extra_page_imgs: list[dict[str, Any]] = []
    if append_multichart_full_pages and page_root is not None and max_extra_pages > 0:
        # 碎片裁块保不全「数值-标签」空间归属时（单页 ≥4 个视觉碎片块），在保留裁块基础上补整页原图。
        images_so_far = [*base_images, *added_images]
        have_page_keys = {
            ((im.get("audit") or {}).get("document_id"), (im.get("audit") or {}).get("page_number"))
            for im in images_so_far
            if isinstance(im, Mapping) and (im.get("audit") or {}).get("source_type") == "page"
        }
        blocks_by_page: dict[tuple[Any, int], set[str]] = {}
        anchor_by_page: dict[tuple[Any, int], str] = {}
        page_order: list[tuple[Any, int]] = []
        for eid in ordered_eids:
            if eid not in visible_ids:
                continue
            row = rows_by_eid.get(eid)
            if row is None or not isinstance(row.get("document_id"), str):
                continue
            catalog = _catalog_row(service, row)
            merged_row = {**catalog, **row} if isinstance(catalog, Mapping) else dict(row)
            entries = visual_asset_entries(merged_row)
            for entry in entries:
                bid = entry.get("block_id")
                pn = entry.get("page_number")
                if pn is None and isinstance(row.get("page_numbers"), list) and row["page_numbers"] and type(row["page_numbers"][0]) is int:
                    pn = row["page_numbers"][0]
                if not isinstance(bid, str) or type(pn) is not int:
                    continue
                key = (row["document_id"], pn)
                if key not in blocks_by_page:
                    blocks_by_page[key] = set()
                    page_order.append(key)
                    anchor_by_page[key] = eid  # eid 已在 visible_ids 内，视图零改动
                blocks_by_page[key].add(bid)

        from .vision import build_direct_page_image
        for key in page_order:
            if len(extra_page_imgs) >= max_extra_pages or len(images_so_far) + len(extra_page_imgs) >= max_total_images:
                break
            if key in have_page_keys or len(blocks_by_page.get(key) or ()) < 4:
                continue
            doc_id, pn = key
            img, _err = build_direct_page_image(
                list(contexts), doc_id, pn, anchor_by_page[key],
                service=service, asset_root=asset_root, page_root=page_root,
            )
            if img is not None:
                extra_page_imgs.append(img)
                have_page_keys.add(key)
                trace["full_page_details"].append({
                    "document_id": doc_id, "page_number": pn,
                    "evidence_id": anchor_by_page[key],
                    "visual_block_count": len(blocks_by_page[key]),
                })
    trace["added_full_pages"] = len(extra_page_imgs)
    trace["applied"] = (trace["added_crops"] + len(extra_page_imgs)) > 0
    return [*base_images, *added_images, *extra_page_imgs], trace
