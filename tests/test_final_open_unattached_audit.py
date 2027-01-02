"""build_final_open_images 未附出证据（unattached）纯审计字段单测（0 API）。

验证新增 trace 字段准确区分配额截断、候选被拒、无新图/重复 sha 三类原因，
同时严格保证原有 images / accepted / rejected 行为逐字节不变。
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from PIL import Image, ImageDraw

from online.vision import build_final_open_images


def _write_png(tmp_path: Path, name: str, *, flat: bool = False, seed: int = 0) -> tuple[str, dict, bytes]:
    if flat:
        image = Image.new("RGB", (80, 60), (7, 149, 155))
    else:
        image = Image.new("RGB", (80, 60), (20, 30, 40))
        draw = ImageDraw.Draw(image)
        for x in range(2, 78, 5):
            shade = (x * 13 + seed * 37) % 220
            draw.line((x, 3, x, 56), fill=(shade, 240 - shade // 2, (shade + 90) % 255), width=3)
    staging = tmp_path / f"_staging_{name}.png"
    image.save(staging)
    payload = staging.read_bytes()
    staging.unlink()
    digest = hashlib.sha256(payload).hexdigest()
    relative = f"assets/{digest[:2]}/{digest}.png"
    target = tmp_path / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(payload)
    return digest, {
        "schema_version": "asset-file.v1", "path": relative,
        "sha256": digest, "size_bytes": len(payload), "mime_type": "image/png",
    }, payload


def _make_visual_row(tmp_path: Path, eid: str, block_id: str, *, flat: bool = False, seed: int = 0):
    _, file_info, payload = _write_png(tmp_path, block_id, flat=flat, seed=seed)
    digest = hashlib.sha256(payload).hexdigest()
    rel = file_info["path"]
    ref = {
        "block_id": block_id, "kind": "image", "path": rel, "file": file_info,
    }
    row = {
        "evidence_id": eid, "unit_id": f"unit_{eid}", "document_id": "doc1",
        "record_type": "visual_asset", "asset_refs": [ref],
        "source_refs": [{"page_number": 1, "page_image_ref": None}],
        "page_numbers": [1], "quality_status": "pass",
    }
    # source_refs 中 page_image_ref=None 不会触发整页图；确保字典干净
    row["source_refs"] = []
    catalog = {
        "unit_id": row["unit_id"], "document_id": "doc1",
        "asset_refs": [ref], "block_metadata": [], "source_refs": [], "page_numbers": [1],
    }
    return row, catalog


def _service_for(catalogs: list[dict]):
    units_by_id = {c["unit_id"]: c for c in catalogs}
    return type("Svc", (), {
        "sessions": {"knowledge_units": type("Session", (), {"units_by_id": units_by_id})()},
    })()


def test_quota_cap_unattached_recorded_without_touching_rejected_or_images(tmp_path):
    r1, c1 = _make_visual_row(tmp_path, "ev_1", "b1", seed=1)
    r2, c2 = _make_visual_row(tmp_path, "ev_2", "b2", seed=2)
    r3, c3 = _make_visual_row(tmp_path, "ev_3", "b3", seed=3)
    svc = _service_for([c1, c2, c3])
    ctx = [{"evidence_id": "ctx", "evidence": [r1, r2, r3]}]

    images, trace = build_final_open_images(
        ctx, ["ev_1", "ev_2", "ev_3"], service=svc, asset_root=tmp_path,
        max_crops=1, max_pages=0,
    )
    assert len(images) == 1
    assert trace["image_count"] == 1 and trace["crop_count"] == 1
    assert [a["evidence_id"] for a in trace["images"]] == ["ev_1"]
    assert trace["rejected"] == []
    assert trace["unattached_open_evidence_ids"] == ["ev_2", "ev_3"]
    assert trace["unattached_reasons"] == {
        "ev_2": "quota_cap_reached",
        "ev_3": "quota_cap_reached",
    }

    # 配额充足时同样的输入全部交付、无 unattached
    images_full, trace_full = build_final_open_images(
        ctx, ["ev_1", "ev_2", "ev_3"], service=svc, asset_root=tmp_path,
        max_crops=4, max_pages=0,
    )
    assert len(images_full) == 3
    assert trace_full["rejected"] == []
    assert trace_full["unattached_open_evidence_ids"] == []
    assert trace_full["unattached_reasons"] == {}


def test_text_only_duplicate_sha_and_rejected_rows_classified(tmp_path):
    r_txt = {
        "evidence_id": "ev_txt", "unit_id": "unit_txt", "document_id": "doc1",
        "record_type": "text", "asset_refs": [], "source_refs": [],
        "page_numbers": [1], "quality_status": "pass", "body_text": "plain text",
    }
    c_txt = {"unit_id": "unit_txt", "document_id": "doc1", "asset_refs": [], "block_metadata": [], "source_refs": []}

    r_a, c_a = _make_visual_row(tmp_path, "ev_dup_a", "b_dup_a", seed=5)
    # 让第二个证据引用完全相同的物理文件 -> sha256 去重
    same_ref = dict(r_a["asset_refs"][0], block_id="b_dup_b")
    r_b = {
        "evidence_id": "ev_dup_b", "unit_id": "unit_ev_dup_b", "document_id": "doc1",
        "record_type": "visual_asset", "asset_refs": [same_ref], "source_refs": [],
        "page_numbers": [1], "quality_status": "pass",
    }
    c_b = {**r_b, "unit_id": "unit_ev_dup_b"}

    r_blank, c_blank = _make_visual_row(tmp_path, "ev_blank", "b_blank", flat=True)

    svc = _service_for([c_txt, c_a, c_b, c_blank])
    ctx = [{"evidence_id": "ctx", "evidence": [r_txt, r_a, r_b, r_blank]}]
    images, trace = build_final_open_images(
        ctx, ["ev_txt", "ev_dup_a", "ev_dup_b", "ev_blank"], service=svc,
        asset_root=tmp_path, max_crops=4, max_pages=0,
    )
    assert len(images) == 1
    assert [a["evidence_id"] for a in trace["images"]] == ["ev_dup_a"]
    # 原有 rejected 行为不变：仍只有 flat 图那一条
    assert [r["evidence_id"] for r in trace["rejected"]] == ["ev_blank"]
    assert trace["rejected"][0]["reason"] == "vision_crop_blank_or_flat"
    assert trace["unattached_open_evidence_ids"] == ["ev_txt", "ev_dup_b", "ev_blank"]
    assert trace["unattached_reasons"] == {
        "ev_txt": "no_unique_image_attached",
        "ev_dup_b": "no_unique_image_attached",
        "ev_blank": "rejected_candidates_only",
    }
