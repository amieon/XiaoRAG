"""Final Open 的真实图片解析；只消费已授权证据中的受管资产。"""
from __future__ import annotations

import base64
import json
import mimetypes
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

from hybrid_retrieval.assets import resolve_asset_file, resolve_verified_asset_file, sha256_file
from hybrid_retrieval.search_corpus import visual_asset_entries


DEEPSEEK_IMAGE_TOKEN_ESTIMATE = 1024
DEFAULT_MAX_IMAGE_BYTES = 8 * 1024 * 1024


def _positive_int(value: Any, name: str, *, allow_zero: bool = False) -> int:
    minimum = 0 if allow_zero else 1
    if type(value) is not int or value < minimum:
        raise ValueError(f"vision_{name}_must_be_{'nonnegative' if allow_zero else 'positive'}_integer")
    return value


def _audit(
    row: Mapping[str, Any], *, block_id: str | None, page_number: int | None,
    source_type: str, sha256: str = "", token_estimate: int = 0,
) -> dict[str, Any]:
    return {
        "evidence_id": row.get("evidence_id"),
        "document_id": row.get("document_id"),
        "unit_id": row.get("unit_id"),
        "block_id": block_id,
        "page_number": page_number,
        "source_type": source_type,
        "sha256": sha256,
        "token_estimate": token_estimate,
    }


def _encoded_image(
    path: Path, row: Mapping[str, Any], *, block_id: str | None,
    page_number: int | None, source_type: str, max_file_bytes: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    size = path.stat().st_size
    if size > max_file_bytes:
        raise ValueError("vision_image_file_too_large")
    mime_type = mimetypes.guess_type(path.name, strict=False)[0]
    if mime_type not in {"image/png", "image/jpeg", "image/webp"}:
        raise ValueError("vision_image_mime_type_unsupported")
    digest = sha256_file(path)
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    audit = _audit(
        row, block_id=block_id, page_number=page_number, source_type=source_type,
        sha256=digest, token_estimate=DEEPSEEK_IMAGE_TOKEN_ESTIMATE,
    )
    image = {
        "mime_type": mime_type,
        "data_base64": encoded,
        "audit": audit,
    }
    return image, audit


def _is_blank_or_flat_crop(path: Path) -> bool:
    """识别空白或纯色装饰块；忽略细白边，低对比度小图案不因色差小而误删。

    图片无法解码时返回 False，保持原有的编码与错误处理路径。
    """
    try:
        from PIL import Image, ImageStat
        with Image.open(path) as opened:
            image = opened.convert("RGB")
    except (OSError, ValueError):
        return False
    width, height = image.size
    margin_x = max(1, int(width * 0.1))
    margin_y = max(1, int(height * 0.1))
    if width - 2 * margin_x >= 1 and height - 2 * margin_y >= 1:
        interior = image.crop((margin_x, margin_y, width - margin_x, height - margin_y))
    else:
        interior = image
    gray_extrema = interior.convert("L").getextrema()
    gray_range = gray_extrema[1] - gray_extrema[0]
    max_channel_stddev = max(ImageStat.Stat(interior).stddev)
    return gray_range <= 10 and max_channel_stddev <= 4.0


def _catalog_row(service: Any, row: Mapping[str, Any]) -> Mapping[str, Any]:
    source = row.get("evidence_source", "knowledge_units")
    session = getattr(service, "sessions", {}).get(source)
    catalog = getattr(session, "units_by_id", {})
    return catalog.get(row.get("unit_id"), {})


def _page_roots(page_root: str | Path | None) -> dict[str, Path]:
    """从解析批次的 source/manifest 建立 document_id → 受管页面目录映射。"""
    if page_root is None:
        return {}
    root = Path(page_root).resolve()
    result: dict[str, Path] = {}
    if not root.is_dir():
        raise ValueError("vision_page_root_missing")
    for child in root.iterdir():
        if not child.is_dir():
            continue
        metadata = None
        for name in ("source.json", "results/manifest.json", "manifest.json"):
            candidate = child / name
            if candidate.is_file():
                try:
                    metadata = json.loads(candidate.read_text(encoding="utf-8-sig"))
                except (OSError, json.JSONDecodeError) as exc:
                    raise ValueError("vision_page_root_manifest_invalid") from exc
                break
        if not isinstance(metadata, Mapping):
            continue
        document_id = metadata.get("document_id")
        if isinstance(document_id, str) and document_id:
            if document_id in result and result[document_id] != child.resolve():
                raise ValueError("vision_page_root_duplicate_document_id")
            result[document_id] = child.resolve()
    return result


def order_open_ids_for_image_delivery(
    final_open_ids: Sequence[str],
    reviews: Sequence[Mapping[str, Any]],
    *,
    visible_ids: set[str] | frozenset[str],
    authorized_ids: set[str] | frozenset[str],
) -> tuple[list[str], dict[str, list[str]]]:
    """为 Final Open 图片解析排列 open IDs：保留可见证据主体顺序，补回被文本视图误吞的合法点图 ID。

    背景：审稿器点名的 open_evidence_ids 常指向文本行，若该行在最终回答文本视图（受字符预算/过滤器裁剪）中
    不可见，旧逻辑 ``item in visible_ids`` 会把它静默丢弃（且不进 rejected 审计）；但简单取消该过滤又会让
    早期轮次被审稿自己否定的猜测 ID 抢占 max_crops/max_pages 配额。

    折中规则（最小补漏）：
    - base_requested：保持 final_open_ids 中属于 visible_ids 的原相对顺序不变（沿用旧机制过滤早期无关项）；
    - latest_swallowed：最后一轮审稿点名、通过 authorized_ids 授权校验、但未进 base_requested 的 ID 置顶，
      体现最新一轮审稿判断优先；
    - older_swallowed：更早轮次（越近越优先）点名、通过授权校验、但未进 base_requested 的其余 ID 垫后，
      只填补剩余配额空位，不挤占原有图片名额。

    纯函数，不修改传入的 final_open_ids 与 reviews，也不改变文本视图本身。
    """
    base_requested = [
        item for item in dict.fromkeys(final_open_ids or ())
        if isinstance(item, str) and item and item in visible_ids
    ]
    seen_extra: set[str] = set(base_requested)
    rounds_valid: list[list[str]] = []
    for review in reviews or ():
        if not isinstance(review, Mapping):
            continue
        cur: list[str] = []
        seen_cur: set[str] = set()
        for eid in review.get("open_evidence_ids") or []:
            if not isinstance(eid, str) or not eid or eid in seen_cur:
                continue
            if eid not in authorized_ids:
                continue
            seen_cur.add(eid)
            cur.append(eid)
        rounds_valid.append(cur)

    latest_swallowed: list[str] = []
    older_swallowed: list[str] = []
    if rounds_valid:
        for eid in rounds_valid[-1]:
            if eid not in seen_extra:
                seen_extra.add(eid)
                latest_swallowed.append(eid)
        for cur in reversed(rounds_valid[:-1]):
            for eid in cur:
                if eid not in seen_extra:
                    seen_extra.add(eid)
                    older_swallowed.append(eid)

    ordered = latest_swallowed + base_requested + older_swallowed
    return ordered, {
        "restored_latest_open_ids": list(latest_swallowed),
        "restored_older_open_ids": list(older_swallowed),
    }


def build_final_open_images(
    contexts: Sequence[Mapping[str, Any]], open_evidence_ids: Sequence[str], *,
    service: Any, asset_root: str | Path, page_root: str | Path | None = None,
    max_crops: int = 4, max_pages: int = 2,
    max_file_bytes: int = DEFAULT_MAX_IMAGE_BYTES,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """把 reviewer 点名的证据解析成真实图片，并按 SHA-256 去重。

    只读取已进入 TaskContext、通过权限和质量门禁的证据。裁块使用内容寻址元数据
    复核；整页图来自同一证据的 page_image_ref，并重新计算哈希。失败图片不进入提示。
    返回的图片对象含 Base64，审计对象不含 Base64 或本地路径。
    """
    max_crops = _positive_int(max_crops, "max_crops", allow_zero=True)
    max_pages = _positive_int(max_pages, "max_pages", allow_zero=True)
    max_file_bytes = _positive_int(max_file_bytes, "max_file_bytes")
    wanted = list(dict.fromkeys(
        item for item in open_evidence_ids if isinstance(item, str) and item
    ))
    rows = {
        row.get("evidence_id"): row
        for context in contexts
        for row in (context.get("evidence") or [])
        if isinstance(row, Mapping) and row.get("evidence_id") in wanted
    }
    images: list[dict[str, Any]] = []
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    seen_sha: set[str] = set()
    crop_count = 0
    page_count = 0
    cap_blocked_eids: set[str] = set()
    page_roots = _page_roots(page_root)

    def accept(image: dict[str, Any], audit: dict[str, Any], kind: str) -> bool:
        nonlocal crop_count, page_count
        digest = audit["sha256"]
        if digest in seen_sha:
            return False
        if kind == "crop" and crop_count >= max_crops:
            return False
        if kind == "page" and page_count >= max_pages:
            return False
        seen_sha.add(digest)
        images.append(image)
        accepted.append(audit)
        if kind == "crop":
            crop_count += 1
        else:
            page_count += 1
        return True

    for evidence_id in wanted:
        row = rows.get(evidence_id)
        if row is None:
            rejected.append({"evidence_id": evidence_id, "reason": "evidence_not_in_authorized_context"})
            continue
        catalog = _catalog_row(service, row)
        merged = {**catalog, **row}
        # block_metadata 是索引目录字段，不在紧凑 evidence 中；显式补回用于视觉类型筛选。
        if "block_metadata" not in merged and isinstance(catalog, Mapping):
            merged["block_metadata"] = catalog.get("block_metadata", [])
        ref_by_block = {
            ref.get("block_id"): ref
            for ref in (row.get("asset_refs") or catalog.get("asset_refs") or [])
            if isinstance(ref, Mapping) and isinstance(ref.get("block_id"), str)
        }
        for entry in visual_asset_entries(merged):
            if crop_count >= max_crops:
                cap_blocked_eids.add(evidence_id)
                break
            block_id = entry["block_id"]
            ref = ref_by_block.get(block_id, {})
            try:
                path = resolve_verified_asset_file(asset_root, ref.get("file"))
                if _is_blank_or_flat_crop(path):
                    rejected.append({
                        **_audit(
                            row, block_id=block_id, page_number=entry.get("page_number"),
                            source_type="crop",
                        ),
                        "reason": "vision_crop_blank_or_flat",
                    })
                    continue
                image, audit = _encoded_image(
                    path, row, block_id=block_id, page_number=entry.get("page_number"),
                    source_type="crop", max_file_bytes=max_file_bytes,
                )
                accept(image, audit, "crop")
            except (OSError, ValueError) as exc:
                rejected.append({
                    **_audit(row, block_id=block_id, page_number=entry.get("page_number"), source_type="crop"),
                    "reason": str(exc),
                })
        page_refs: dict[tuple[int | None, str], None] = {}
        for ref in row.get("source_refs") or []:
            if not isinstance(ref, Mapping):
                continue
            relative = ref.get("page_image_ref")
            if isinstance(relative, str) and relative:
                page = ref.get("page_number") if type(ref.get("page_number")) is int else None
                page_refs[(page, relative)] = None
        if page_count >= max_pages:
            if page_refs:
                cap_blocked_eids.add(evidence_id)
            continue
        for (page, relative) in page_refs:
            if page_count >= max_pages:
                cap_blocked_eids.add(evidence_id)
                break
            try:
                document_id = row.get("document_id")
                if page_root is not None and document_id not in page_roots:
                    raise ValueError("vision_page_document_root_missing")
                resolved_root = page_roots[document_id] if page_root is not None else asset_root
                path = resolve_asset_file(resolved_root, relative)
                image, audit = _encoded_image(
                    path, row, block_id=None, page_number=page,
                    source_type="page", max_file_bytes=max_file_bytes,
                )
                accept(image, audit, "page")
            except (OSError, ValueError) as exc:
                rejected.append({
                    **_audit(row, block_id=None, page_number=page, source_type="page"),
                    "reason": str(exc),
                })
    # 纯审计补充：审稿器点名但最终一张图都没发出去的证据，原逻辑对配额满/纯文本行/sha 去重均静默跳过。
    # 只写入 trace 新键，绝不改变 images / accepted / rejected 或配额行为。
    delivered_eids = {item.get("evidence_id") for item in accepted}
    rejected_eids = {item.get("evidence_id") for item in rejected}
    unattached = [eid for eid in wanted if eid not in delivered_eids]
    unattached_reasons: dict[str, str] = {}
    for eid in unattached:
        if eid in cap_blocked_eids:
            unattached_reasons[eid] = "quota_cap_reached"
        elif eid in rejected_eids:
            unattached_reasons[eid] = "rejected_candidates_only"
        else:
            unattached_reasons[eid] = "no_unique_image_attached"
    trace = {
        "schema_version": "vision-final-open.v1",
        "requested_evidence_ids": wanted,
        "images": accepted,
        "rejected": rejected,
        "unattached_open_evidence_ids": unattached,
        "unattached_reasons": unattached_reasons,
        "image_count": len(images),
        "crop_count": crop_count,
        "page_count": page_count,
        "estimated_image_tokens": len(images) * DEEPSEEK_IMAGE_TOKEN_ESTIMATE,
        "max_crops": max_crops,
        "max_pages": max_pages,
    }
    return images, trace


def build_direct_page_image(
    contexts: Sequence[Mapping[str, Any]], document_id: str, page_number: int,
    anchor_evidence_id: str, *, service: Any, asset_root: str | Path,
    page_root: str | Path | None = None, max_file_bytes: int = DEFAULT_MAX_IMAGE_BYTES,
) -> tuple[dict[str, Any] | None, str | None]:
    """按 (document_id, page_number) 直接编码整页原图（用于封面等索引 0 单元的页）。

    安全约束：
    - 锚点 evidence_id 必须来自已授权 TaskContext 中同一文档的真实证据行，图片 audit 复用该 evidence_id，
      使回答器可以合法引用（该 ID 仍需由调用方确保在最终 evidence 视图中）；
    - 相对路径只取同文档已有 source_refs 中 page_image_ref 的目录与文件名格式替换页码数字生成，
      再经 resolve_asset_file 做受管目录解析与 _encoded_image 的大小/MIME/SHA-256 校验。
    """
    if type(page_number) is not int or page_number < 1:
        return None, "direct_page_number_invalid"
    anchor_row: Mapping[str, Any] | None = None
    sample_ref: str | None = None
    for context in contexts:
        for row in (context.get("evidence") or []):
            if not isinstance(row, Mapping) or row.get("document_id") != document_id:
                continue
            if sample_ref is None:
                for ref in row.get("source_refs") or []:
                    if isinstance(ref, Mapping) and isinstance(ref.get("page_image_ref"), str) and ref["page_image_ref"]:
                        sample_ref = ref["page_image_ref"]
                        break
            if row.get("evidence_id") == anchor_evidence_id:
                anchor_row = row
    if anchor_row is None:
        return None, "direct_page_anchor_not_in_context"
    if sample_ref is None:
        return None, "direct_page_image_ref_missing"
    match = re.search(r"(\d+)(\.[^./\\]+)$", sample_ref)
    if match:
        digits = match.group(1)
        relative = sample_ref[: match.start(1)] + str(page_number).zfill(len(digits)) + match.group(2)
    else:
        relative = f"pages/{page_number:04d}.png"
    try:
        page_roots = _page_roots(page_root)
        if page_root is not None and document_id not in page_roots:
            return None, "vision_page_document_root_missing"
        resolved_root = page_roots[document_id] if page_root is not None else Path(asset_root)
        path = resolve_asset_file(resolved_root, relative)
        image, _audit_row = _encoded_image(
            path, anchor_row, block_id=None, page_number=page_number,
            source_type="page", max_file_bytes=max_file_bytes,
        )
        return image, None
    except (OSError, ValueError) as exc:
        return None, str(exc)


def validate_vision_images(images: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """模型客户端边界校验，避免把任意内容块或路径交给传输层。"""
    result = []
    for image in images:
        if not isinstance(image, Mapping):
            raise ValueError("vision_image_requires_object")
        mime_type = image.get("mime_type")
        encoded = image.get("data_base64")
        audit = image.get("audit")
        if mime_type not in {"image/png", "image/jpeg", "image/webp"}:
            raise ValueError("vision_image_mime_type_unsupported")
        if not isinstance(encoded, str) or not encoded:
            raise ValueError("vision_image_base64_required")
        # 只验证编码，不保留解码副本；图片字节由受管资产解析器生成。
        try:
            base64.b64decode(encoded, validate=True)
        except (ValueError, TypeError) as exc:
            raise ValueError("vision_image_base64_invalid") from exc
        if not isinstance(audit, Mapping) or not isinstance(audit.get("evidence_id"), str):
            raise ValueError("vision_image_audit_evidence_id_required")
        result.append({"mime_type": mime_type, "data_base64": encoded, "audit": dict(audit)})
    return result
