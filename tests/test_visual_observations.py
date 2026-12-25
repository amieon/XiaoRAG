from __future__ import annotations

from io import BytesIO
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pytest
from PIL import Image, ImageDraw

from online.model_client import ModelBudgetExceeded, ModelCallBudget, OpenAICompatibleChatClient
from online.service import EvidenceTaskService
from online.visual_observations import (
    VisualObject,
    VisualObservation,
    VisualScope,
    assess_candidate_coverage,
    build_visual_candidate_pool,
    can_sum_independent_assets,
    evaluate_independent_sum_gate,
    expand_same_page_evidence_rows,
    load_visual_candidate_image,
    observe_objects_on_image,
    validate_visual_object,
    validate_visual_observation,
    validate_visual_scope,
)


def _png_bytes(*, color=(230, 230, 230), mark=None, size=(80, 80)) -> bytes:
    image = Image.new("RGB", size, color)
    if mark is not None:
        draw = ImageDraw.Draw(image)
        draw.rectangle(mark, fill=(20, 40, 200))
    stream = BytesIO()
    image.save(stream, format="PNG")
    return stream.getvalue()


def _asset_ref(asset_root: Path, block_id: str, data: bytes) -> dict:
    digest = hashlib.sha256(data).hexdigest()
    relative = f"assets/{digest[:2]}/{digest}.png"
    path = asset_root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return {
        "block_id": block_id, "kind": "image", "path": relative,
        "file": {
            "schema_version": "asset-file.v1", "path": relative,
            "sha256": digest, "size_bytes": len(data), "mime_type": "image/png",
        },
    }


def _make_fixture(
    tmp_path: Path, blocks: list[dict], *,
    page_width: float = 100.0, page_height: float = 100.0,
    image_size=(100, 100), group_size: int = 2,
):
    asset_root = tmp_path / "index"
    page_root = tmp_path / "documents"
    doc_dir = page_root / "doc-one"
    doc_dir.mkdir(parents=True)
    (doc_dir / "manifest.json").write_text(json.dumps({"document_id": "doc-1"}), encoding="utf-8")
    page_path = doc_dir / "pages" / "0001.png"
    page_path.parent.mkdir(parents=True)
    page_path.write_bytes(_png_bytes(color=(250, 250, 250), mark=(5, 5, 90, 90), size=image_size))
    page_result = doc_dir / "results" / "pages" / "0001" / "page_result.json"
    page_result.parent.mkdir(parents=True)
    page_result.write_text(json.dumps({
        "page": {"page_no": 1, "width": page_width, "height": page_height, "blocks": []},
    }), encoding="utf-8")

    catalog: dict[str, dict] = {}
    units = []
    for start in range(0, len(blocks), group_size):
        group = blocks[start:start + group_size]
        refs = []
        metadata = []
        source_refs = []
        for spec in group:
            block_id = spec["id"]
            page = spec.get("page_number", 1)
            ref = _asset_ref(asset_root, block_id, spec["data"])
            refs.append(ref)
            metadata.append({"block_id": block_id, "kind": "image"})
            source_ref = {
                "block_id": block_id, "page_number": page,
                "page_image_ref": f"pages/{page:04d}.png",
            }
            if "bbox" in spec and spec["bbox"] is not None:
                source_ref["bbox"] = spec["bbox"]
            source_refs.append(source_ref)
        unit_id = f"unit-{len(units) + 1}"
        parent_id = f"parent-{len(units) + 1}"
        unit = {
            "schema_version": "retrieval-unit.v1", "unit_id": unit_id,
            "document_id": "doc-1", "parent_id": parent_id,
            "body_text": f"body for {unit_id}", "context_prefix": "",
            "title_path": [], "clause_path": [],
            "page_numbers": sorted({ref.get("page_number", 1) for ref in source_refs}),
            "source_refs": source_refs, "asset_refs": refs,
            "block_metadata": metadata, "quality_status": "pass",
            "security": {"classification": "internal", "allowed_principals": ["group:engineering"]},
        }
        catalog[unit_id] = unit
        units.append(unit)

    service = EvidenceTaskService.__new__(EvidenceTaskService)
    service.sessions = {"knowledge_units": SimpleNamespace(units_by_id=catalog)}
    service.accepted_quality_statuses = ("pass",)
    service.routing_chapter_scope = False
    service.index_ids = {"knowledge_units": "offline-index"}
    return SimpleNamespace(
        asset_root=asset_root, page_root=page_root, catalog=catalog,
        units=units, service=service,
    )


def _base_evidence(fixture, unit_id: str, *, evidence_id_override: str | None = None) -> dict:
    evidence, reason = fixture.service._accept({"unit_id": unit_id}, {unit_id}, "knowledge_units")
    assert evidence is not None and reason is None
    if evidence_id_override is not None:
        evidence["evidence_id"] = evidence_id_override
    return evidence


def _all_contexts(fixture) -> tuple[list[dict], list[dict]]:
    rows = [_base_evidence(fixture, unit["unit_id"]) for unit in fixture.units]
    return [{"evidence": rows}], rows


def _observation_for(candidate, count: int = 0, status: str = "observed") -> VisualObservation:
    objects = tuple(
        VisualObject(
            label="person", bbox_2d=[100 + i * 80, 100, 150 + i * 80, 250],
            description=f"person {i}",
        )
        for i in range(count)
    )
    return VisualObservation(scope=candidate.scope, status=status, objects=objects)


# T1 -------------------------------------------------------------------------


def test_visual_scope_object_and_observation_contracts_roundtrip():
    scope = VisualScope(
        evidence_id="ev_1", page_number=1, block_id="b1", source_type="crop",
        page_rect=[0, 0, 10, 20], asset_sha256="abc",
    )
    scope_data = scope.to_dict()
    assert validate_visual_scope(scope_data) == scope_data
    assert VisualScope.from_value(scope_data).to_dict() == scope_data

    obj = VisualObject(label=" person ", bbox_2d=[0, 0, 100, 200], description="左边")
    assert obj.to_dict() == {"label": "person", "bbox_2d": [0, 0, 100, 200], "description": "左边"}
    assert validate_visual_object(obj.to_dict()) == obj.to_dict()

    zero = VisualObservation(scope=scope, status="observed", objects=())
    data = zero.to_dict()
    restored = VisualObservation.from_value(data)
    assert restored == zero and data["objects"] == []
    assert validate_visual_observation(data) == data

    uncertain = VisualObservation(scope=scope, status="uncertain", objects=(obj,))
    assert VisualObservation.from_value(uncertain.to_dict()).status == "uncertain"


@pytest.mark.parametrize("bbox", [
    [10, 0, 10, 20], [0, 20, 10, 10], [-1, 0, 10, 10], [0, 0, 1001, 10],
    [0, 0, True, 10], [0, 0, float("nan"), 10], [0, 0, 1],
])
def test_visual_object_rejects_invalid_bbox(bbox):
    with pytest.raises(ValueError):
        validate_visual_object({"label": "person", "bbox_2d": bbox, "description": None})


def test_failure_observation_cannot_masquerade_as_zero_or_unexplained_failure():
    scope = VisualScope(evidence_id="ev_1", page_number=1)
    for status in ("invalid", "error", "not_run"):
        observation = VisualObservation(scope=scope, status=status, objects=(), error="code")
        assert observation.to_dict()["objects"] == []
        bad = observation.to_dict()
        bad["objects"] = [VisualObject("person", [0, 0, 10, 10]).to_dict()]
        with pytest.raises(ValueError):
            validate_visual_observation(bad)
        missing_error = observation.to_dict()
        missing_error["error"] = None
        with pytest.raises(ValueError):
            validate_visual_observation(missing_error)


def test_visual_scope_rejects_unknown_fields_and_bad_page():
    scope = VisualScope(evidence_id="ev_1", page_number=1).to_dict()
    scope["path"] = "secret"
    with pytest.raises(ValueError):
        validate_visual_scope(scope)
    scope = {
        "evidence_id": "ev_1", "document_id": None, "unit_id": None, "block_id": None,
        "page_number": 0, "source_type": "page", "page_rect": None,
        "page_image_sha256": None, "asset_sha256": None,
    }
    with pytest.raises(ValueError):
        validate_visual_scope(scope)


# T2 -------------------------------------------------------------------------


def test_same_page_expansion_uses_service_permissions_and_excludes_base_and_other_pages(tmp_path):
    blocks = [
        {"id": "b0", "bbox": [0, 0, 20, 20], "data": _png_bytes(mark=(2, 2, 15, 15))},
        {"id": "b1", "bbox": [25, 0, 45, 20], "data": _png_bytes(mark=(3, 3, 18, 18))},
        {"id": "b2", "bbox": [50, 0, 70, 20], "data": _png_bytes(mark=(5, 5, 20, 20))},
        {"id": "b3", "bbox": [75, 0, 95, 20], "data": _png_bytes(mark=(7, 7, 22, 22))},
    ]
    fixture = _make_fixture(tmp_path, blocks, group_size=1)
    # 把第三个单元改成第 2 页；第一、二、四个单元仍在第 1 页。
    page_unit = fixture.units[2]
    original_id = page_unit["unit_id"]
    fixture.catalog.pop(original_id)
    page_unit = dict(page_unit, unit_id="unit-page2", page_numbers=[2])
    page_unit["source_refs"] = [dict(ref, page_number=2, page_image_ref="pages/0002.png") for ref in page_unit["source_refs"]]
    fixture.catalog[page_unit["unit_id"]] = page_unit
    fixture.units = [fixture.units[0], fixture.units[1], page_unit, fixture.units[3]]

    # 在第二单元之外再加一个无权限单元来验证 service 门禁。
    forbidden = dict(fixture.units[1], unit_id="unit-forbidden", parent_id="parent-forbidden",
                     body_text="forbidden body",
                     security={"classification": "internal", "allowed_principals": ["group:other"]})
    fixture.catalog["unit-forbidden"] = forbidden

    base = _base_evidence(fixture, fixture.units[0]["unit_id"])
    additional, trace = expand_same_page_evidence_rows(
        [{"evidence": [base]}], allowed_evidence_ids={base["evidence_id"]},
        service=fixture.service, principals={"group:engineering"}, target_page_number=1,
    )
    expected_unit_ids = sorted([fixture.units[1]["unit_id"], fixture.units[3]["unit_id"]])
    assert [row["unit_id"] for row in additional] == expected_unit_ids
    assert trace["requires_inclusion_in_evidence_view"] is True
    assert trace["rejected"]
    assert all(row["unit_id"] != "unit-page2" for row in additional)
    assert all(row["unit_id"] != "unit-forbidden" for row in additional)

    rows = [base] + additional
    contexts = [{"evidence": rows}]
    pool = build_visual_candidate_pool(
        contexts, allowed_evidence_ids={row["evidence_id"] for row in rows},
        service=fixture.service, asset_root=fixture.asset_root, page_root=fixture.page_root,
        target_page_number=1,
    )
    assert len(pool.crop_candidates) == 3
    assert all(candidate.scope.page_number == 1 for candidate in pool.crop_candidates)


def test_candidate_pool_coverage_zero_objects_and_nonoverlap_sum(tmp_path):
    blocks = [
        {"id": f"b{i}", "bbox": [0 if i % 2 == 0 else 50, 0 if i < 2 else 50,
                                40 if i % 2 == 0 else 90, 40 if i < 2 else 90],
         "data": _png_bytes(mark=(2 + i, 3, 20 + i, 20), color=(200, 220 - i, 230))}
        for i in range(4)
    ]
    fixture = _make_fixture(tmp_path, blocks)
    contexts, rows = _all_contexts(fixture)
    pool = build_visual_candidate_pool(
        contexts, allowed_evidence_ids={row["evidence_id"] for row in rows},
        service=fixture.service, asset_root=fixture.asset_root, page_root=fixture.page_root,
        target_page_number=1, max_images=8,
    )
    assert len(pool.crop_candidates) == 4
    assert all(candidate.page_rect_norm is not None for candidate in pool.crop_candidates)
    observations = {
        candidate.key: _observation_for(candidate, count=index % 2)
        for index, candidate in enumerate(pool.crop_candidates)
    }
    # 第一个候选是 0 对象，但它有 observed 状态，不能被视为缺失。
    first = pool.crop_candidates[0].key
    observations[first] = _observation_for(pool.crop_candidates[0], 0)
    coverage = assess_candidate_coverage(pool, observations)
    assert coverage["complete"] is True and coverage["missing_asset_keys"] == []
    assert first in coverage["observed_asset_keys"]
    gate = evaluate_independent_sum_gate(pool, observations)
    assert gate["can_sum"] is True and can_sum_independent_assets(pool, observations)

    partial_observations = dict(observations)
    partial_observations.pop(pool.crop_candidates[-1].key)
    assert not can_sum_independent_assets(pool, partial_observations)

    limited = build_visual_candidate_pool(
        contexts, allowed_evidence_ids={row["evidence_id"] for row in rows},
        service=fixture.service, asset_root=fixture.asset_root, page_root=fixture.page_root,
        target_page_number=1, max_images=2,
    )
    limited_gate = evaluate_independent_sum_gate(limited, observations)
    assert limited_gate["can_sum"] is False
    assert limited_gate["coverage"]["unselected_asset_keys"]
    assert limited_gate["coverage"]["complete"] is False

    serialized = json.dumps(pool.to_dict(), ensure_ascii=False)
    assert "data_base64" not in serialized and str(tmp_path) not in serialized


def test_gate_rejects_overlap_missing_bbox_multipage_and_budget_exhaustion(tmp_path):
    overlap_blocks = [
        {"id": "b0", "bbox": [0, 0, 40, 40], "data": _png_bytes(mark=(1, 1, 20, 20))},
        {"id": "b1", "bbox": [10, 10, 50, 50], "data": _png_bytes(mark=(2, 2, 25, 25), color=(220, 210, 200))},
    ]
    fixture = _make_fixture(tmp_path, overlap_blocks)
    contexts, rows = _all_contexts(fixture)
    pool = build_visual_candidate_pool(
        contexts, allowed_evidence_ids={row["evidence_id"] for row in rows},
        service=fixture.service, asset_root=fixture.asset_root, page_root=fixture.page_root,
        target_page_number=1,
    )
    observations = {item.key: _observation_for(item, 1) for item in pool.crop_candidates}
    gate = evaluate_independent_sum_gate(pool, observations)
    assert gate["independent_pairwise_nonoverlap"] is False
    assert gate["overlap_pairs"] and gate["can_sum"] is False

    missing_bbox_blocks = [
        {"id": "b0", "bbox": [0, 0, 40, 40], "data": _png_bytes(mark=(1, 1, 20, 20))},
        {"id": "b1", "bbox": None, "data": _png_bytes(mark=(2, 2, 25, 25), color=(210, 220, 230))},
    ]
    fixture2 = _make_fixture(tmp_path / "missing", missing_bbox_blocks)
    contexts2, rows2 = _all_contexts(fixture2)
    pool2 = build_visual_candidate_pool(
        contexts2, allowed_evidence_ids={row["evidence_id"] for row in rows2},
        service=fixture2.service, asset_root=fixture2.asset_root, page_root=fixture2.page_root,
        target_page_number=1,
    )
    observations2 = {item.key: _observation_for(item, 1) for item in pool2.crop_candidates}
    assert not can_sum_independent_assets(pool2, observations2, budget_limits_respected=False)
    gate2 = evaluate_independent_sum_gate(pool2, observations2)
    assert gate2["can_sum"] is False and not gate2["independent_pairwise_nonoverlap"]


def test_coverage_rejects_wrong_scope_error_observation_and_multiple_target_pages(tmp_path):
    blocks = [
        {"id": "b0", "bbox": [0, 0, 40, 40], "data": _png_bytes(mark=(1, 1, 20, 20))},
        {"id": "b1", "bbox": [50, 0, 90, 40], "data": _png_bytes(mark=(2, 2, 25, 25), color=(220, 210, 200))},
    ]
    fixture = _make_fixture(tmp_path, blocks)
    contexts, rows = _all_contexts(fixture)
    pool = build_visual_candidate_pool(
        contexts, allowed_evidence_ids={row["evidence_id"] for row in rows},
        service=fixture.service, asset_root=fixture.asset_root, page_root=fixture.page_root,
    )
    first, second = pool.crop_candidates
    wrong_scope = VisualScope(
        evidence_id="ev_wrong", page_number=first.scope.page_number,
        block_id=first.scope.block_id, source_type="crop",
    )
    wrong = VisualObservation(scope=wrong_scope, status="observed", objects=())
    failed = VisualObservation(
        scope=second.scope, status="error", objects=(), error="request_failed",
    )
    observations = {first.key: wrong, second.key: failed}
    coverage = assess_candidate_coverage(pool, observations)
    assert coverage["complete"] is False
    assert set(coverage["missing_asset_keys"]) == {first.key, second.key}


def test_multipage_scope_cannot_be_summed_even_when_all_assets_observed(tmp_path):
    blocks = [
        {"id": "b0", "bbox": [0, 0, 40, 40], "page_number": 1, "data": _png_bytes(mark=(1, 1, 20, 20))},
        {"id": "b1", "bbox": [50, 0, 90, 40], "page_number": 2, "data": _png_bytes(mark=(2, 2, 25, 25), color=(220, 210, 200))},
    ]
    # 第二页只需要目录定位；把 b1 的页引用改为 pages/0002.png，不测试第 2 页图 A。
    fixture = _make_fixture(tmp_path, blocks)
    page2_dir = fixture.page_root / "doc-one" / "pages"
    (page2_dir / "0002.png").write_bytes(blocks[1]["data"])
    # 重造一条只含第二页 source_ref 的干净行，避免页引用指向第 1 页图。
    row = fixture.catalog["unit-1"]
    row["source_refs"] = [
        dict(ref, page_number=2 if ref["block_id"] == "b1" else 1,
             page_image_ref="pages/0002.png" if ref["block_id"] == "b1" else "pages/0001.png")
        for ref in row["source_refs"]
    ]
    base = _base_evidence(fixture, row["unit_id"])
    # 直接把两条资产放到不同 evidence 行，模拟多页被同时检索。
    second_row = dict(base, evidence_id="ev_page2", unit_id="unit-page2", source_refs=[row["source_refs"][1]],
                      asset_refs=[row["asset_refs"][1]])
    fixture.catalog["unit-page2"] = {**row, "unit_id": "unit-page2"}
    first_row = dict(base, source_refs=[row["source_refs"][0]], asset_refs=[row["asset_refs"][0]])
    pool = build_visual_candidate_pool(
        [{"evidence": [first_row, second_row]}],
        allowed_evidence_ids={first_row["evidence_id"], second_row["evidence_id"]},
        service=fixture.service, asset_root=fixture.asset_root, page_root=fixture.page_root,
    )
    observations = {item.key: _observation_for(item, 1) for item in pool.crop_candidates}
    coverage = assess_candidate_coverage(pool, observations)
    assert pool.target_pages == (1, 2)
    assert coverage["complete"] is False
    assert not can_sum_independent_assets(pool, observations)


def test_source_ref_merge_keeps_complete_bbox_when_other_row_omits_fields(tmp_path):
    fixture = _make_fixture(tmp_path, [
        {"id": "b0", "bbox": [10, 20, 40, 50], "data": _png_bytes(mark=(2, 2, 20, 20))},
    ])
    base = _base_evidence(fixture, fixture.units[0]["unit_id"], evidence_id_override="ev_source")
    # context 行不带 bbox 和 page_image_ref，catalog 行仍完整；模拟多个来源行的覆盖顺序。
    incomplete_ref = dict(base["source_refs"][0])
    incomplete_ref.pop("bbox", None)
    incomplete_ref.pop("page_image_ref", None)
    context_row = dict(base, source_refs=[incomplete_ref])
    pool = build_visual_candidate_pool(
        [{"evidence": [context_row]}], allowed_evidence_ids={"ev_source"},
        service=fixture.service, asset_root=fixture.asset_root, page_root=fixture.page_root,
        target_page_number=1,
    )
    candidate = pool.crop_candidates[0]
    assert candidate.scope.page_rect == (10.0, 20.0, 40.0, 50.0)
    assert candidate.page_rect_norm is not None


def test_source_ref_merge_across_rows_when_inventory_row_lacks_block_srefs(tmp_path):
    blocks = [
        {"id": "b0", "bbox": [0, 0, 40, 40], "data": _png_bytes(mark=(2, 2, 20, 20))},
        {"id": "b1", "bbox": [50, 0, 90, 40], "data": _png_bytes(mark=(4, 4, 25, 25), color=(210, 225, 200))},
    ]
    fixture = _make_fixture(tmp_path, blocks, group_size=1)
    unit0, unit1 = fixture.units
    # 排在前面的 b0 清单证据：asset_refs 带整页两张图，但 source_refs 只含 b0。
    inv_b0 = dict(
        unit0, unit_id="unit-inventory-b0", parent_id="parent-inventory-b0",
        asset_refs=list(unit0["asset_refs"]) + list(unit1["asset_refs"]),
        block_metadata=list(unit0["block_metadata"]) + list(unit1["block_metadata"]),
        source_refs=list(unit0["source_refs"]),
    )
    fixture.catalog[inv_b0["unit_id"]] = inv_b0
    row0 = _base_evidence(fixture, inv_b0["unit_id"])
    row1 = _base_evidence(fixture, unit1["unit_id"])
    assert [ref["block_id"] for ref in row0["asset_refs"]] == ["b0", "b1"]
    assert [ref["block_id"] for ref in row0["source_refs"]] == ["b0"]

    pool = build_visual_candidate_pool(
        [{"evidence": [row0, row1]}],
        allowed_evidence_ids={row0["evidence_id"], row1["evidence_id"]},
        service=fixture.service, asset_root=fixture.asset_root, page_root=fixture.page_root,
        target_page_number=1,
    )
    assert len(pool.crop_candidates) == 2
    by_block = {candidate.scope.block_id: candidate for candidate in pool.crop_candidates}
    b1 = by_block["b1"]
    assert b1.scope.page_rect == (50.0, 0.0, 90.0, 40.0)
    assert b1.page_rect_norm is not None
    assert b1.page_image_ref == "pages/0001.png"
    assert b1.scope.page_image_sha256

    observations = {item.key: _observation_for(item, 1) for item in pool.crop_candidates}
    gate = evaluate_independent_sum_gate(pool, observations)
    assert gate["can_sum"] is True and gate["overlap_pairs"] == []


def test_page_rect_norm_uses_verified_page_metadata_and_aspect(tmp_path):
    blocks = [{"id": "b0", "bbox": [50, 40, 100, 80], "data": _png_bytes(mark=(2, 2, 20, 20))}]
    fixture = _make_fixture(
        tmp_path, blocks, page_width=200, page_height=200, image_size=(100, 100),
    )
    contexts, rows = _all_contexts(fixture)
    pool = build_visual_candidate_pool(
        contexts, allowed_evidence_ids={rows[0]["evidence_id"]},
        service=fixture.service, asset_root=fixture.asset_root, page_root=fixture.page_root,
        target_page_number=1,
    )
    candidate = pool.crop_candidates[0]
    assert candidate.page_rect_norm == pytest.approx((0.25, 0.2, 0.5, 0.4))
    assert candidate.coordinate_basis == "page_result.page.width_height"

    # 页面图比例不一致时不能猜测转换。
    mismatch = _make_fixture(
        tmp_path / "mismatch", blocks, page_width=200, page_height=200, image_size=(100, 80),
    )
    contexts_m, rows_m = _all_contexts(mismatch)
    pool_m = build_visual_candidate_pool(
        contexts_m, allowed_evidence_ids={rows_m[0]["evidence_id"]},
        service=mismatch.service, asset_root=mismatch.asset_root, page_root=mismatch.page_root,
        target_page_number=1,
    )
    assert pool_m.crop_candidates[0].page_rect_norm is None


def test_flat_and_sha_duplicates_are_not_counted_logo_like_crop_is_kept(tmp_path):
    logo_like = _png_bytes(color=(255, 255, 255), mark=(2, 2, 20, 20))
    blocks = [
        {"id": "flat", "bbox": [0, 0, 20, 20], "data": _png_bytes(color=(0, 148, 152))},
        {"id": "logo", "bbox": [25, 0, 45, 20], "data": logo_like},
        {"id": "dup", "bbox": [50, 0, 70, 20], "data": logo_like},
    ]
    fixture = _make_fixture(tmp_path, blocks)
    contexts, rows = _all_contexts(fixture)
    pool = build_visual_candidate_pool(
        contexts, allowed_evidence_ids={row["evidence_id"] for row in rows},
        service=fixture.service, asset_root=fixture.asset_root, page_root=fixture.page_root,
        target_page_number=1, max_images=8,
    )
    assert len(pool.crop_candidates) == 1
    assert pool.crop_candidates[0].scope.block_id == "logo"
    reasons = {item["reason"] for item in pool.not_applicable}
    assert reasons == {"vision_crop_blank_or_flat", "duplicate_sha256"}
    observations = {item.key: _observation_for(item, 0) for item in pool.crop_candidates}
    assert can_sum_independent_assets(pool, observations)


def test_missing_materialized_file_stays_in_expected_and_cannot_be_zero(tmp_path):
    blocks = [
        {"id": "b0", "bbox": [0, 0, 20, 20], "data": _png_bytes(mark=(1, 1, 15, 15))},
        {"id": "b1", "bbox": [30, 0, 50, 20], "data": _png_bytes(mark=(3, 3, 25, 20), color=(210, 200, 220))},
    ]
    fixture = _make_fixture(tmp_path, blocks)
    unit_ref = fixture.catalog["unit-1"]["asset_refs"][1]
    (fixture.asset_root / unit_ref["file"]["path"]).unlink()
    contexts, rows = _all_contexts(fixture)
    pool = build_visual_candidate_pool(
        contexts, allowed_evidence_ids={row["evidence_id"] for row in rows},
        service=fixture.service, asset_root=fixture.asset_root, page_root=fixture.page_root,
        target_page_number=1,
    )
    assert len(pool.crop_candidates) == 2
    assert any(item.unavailable_reason for item in pool.crop_candidates)
    assert pool.expected_crop_keys and len(pool.expected_crop_keys) == 2
    assert not can_sum_independent_assets(pool, {})


# T3 -------------------------------------------------------------------------


class _Transport:
    def __init__(self, *items):
        self.items = list(items)
        self.payloads = []

    def __call__(self, payload):
        self.payloads.append(payload)
        item = self.items.pop(0)
        if isinstance(item, BaseException):
            raise item
        content = item if isinstance(item, str) else json.dumps(item, ensure_ascii=False)
        return {
            "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
            "usage": {"total_tokens": 100},
        }


def _client(transport):
    return OpenAICompatibleChatClient(
        base_url="http://offline.invalid", model="fake", api_key_env="TEST_UNUSED_KEY",
        require_api_key=False, transport=transport,
    )


def _model_object(x=10):
    return {"bbox_2d": [x, 10, x + 20, 50], "label": "person", "description": "left"}


def _one_candidate(tmp_path):
    fixture = _make_fixture(tmp_path, [
        {"id": "b0", "bbox": [0, 0, 40, 40], "data": _png_bytes(mark=(1, 1, 20, 20))},
    ])
    contexts, rows = _all_contexts(fixture)
    pool = build_visual_candidate_pool(
        contexts, allowed_evidence_ids={rows[0]["evidence_id"]},
        service=fixture.service, asset_root=fixture.asset_root, page_root=fixture.page_root,
        target_page_number=1,
    )
    candidate = pool.selected_crop_candidates[0]
    return candidate, load_visual_candidate_image(candidate)


def test_observer_counts_from_bbox_list_and_sends_exactly_one_image(tmp_path):
    candidate, image = _one_candidate(tmp_path)
    transport = _Transport({
        "objects": [_model_object(10), _model_object(100)], "uncertain": False, "notes": "two people",
    })
    budget = ModelCallBudget(max_calls=4, max_tokens=10000)
    run = observe_objects_on_image(
        _client(transport), question="How many people?", scope=candidate.scope,
        image=image, budget=budget,
    )
    assert run.observation.status == "observed" and len(run.observation.objects) == 2
    assert run.model_usage["calls"] == 1 and run.model_usage["tokens"] == 100
    content = transport.payloads[0]["messages"][-1]["content"]
    assert sum(item.get("type") == "image_url" for item in content if isinstance(item, dict)) == 1
    serialized = json.dumps(run.to_dict(), ensure_ascii=False)
    assert image["data_base64"] not in serialized and str(tmp_path) not in serialized


def test_observer_zero_and_uncertain_are_explicit(tmp_path):
    candidate, image = _one_candidate(tmp_path)
    zero_transport = _Transport({"objects": [], "uncertain": False, "notes": "no target"})
    zero = observe_objects_on_image(
        _client(zero_transport), question="Count people", scope=candidate.scope,
        image=image, budget=ModelCallBudget(max_tokens=10000),
    ).observation
    assert zero.status == "observed" and zero.objects == ()

    uncertain = observe_objects_on_image(
        _client(_Transport({"objects": [], "uncertain": True, "notes": "too small"})),
        question="Count people", scope=candidate.scope, image=image,
        budget=ModelCallBudget(max_tokens=10000),
    ).observation
    assert uncertain.status == "uncertain" and uncertain.objects == ()


def test_observer_contract_repair_then_failure_and_review_prompt(tmp_path):
    candidate, image = _one_candidate(tmp_path)
    repaired_transport = _Transport("not json", {
        "objects": [], "uncertain": False, "notes": "ok",
    })
    budget = ModelCallBudget(max_calls=4, max_tokens=20000)
    run = observe_objects_on_image(
        _client(repaired_transport), question="Count", scope=candidate.scope,
        image=image, budget=budget, mode="review",
    )
    assert run.observation.status == "observed" and run.model_usage["calls"] == 2
    assert "validation_error" in repaired_transport.payloads[1]["messages"][-1]["content"]
    assert "独立复核" in repaired_transport.payloads[0]["messages"][0]["content"]

    failing = _Transport("bad", "still bad")
    failed = observe_objects_on_image(
        _client(failing), question="Count", scope=candidate.scope, image=image,
        budget=ModelCallBudget(max_calls=4, max_tokens=20000),
    )
    assert failed.observation.status == "invalid" and failed.observation.objects == ()
    assert failed.observation.error == "visual_observation_contract_invalid"


def test_observer_cannot_use_answerer_reserved_tokens(tmp_path):
    candidate, image = _one_candidate(tmp_path)
    budget = ModelCallBudget(max_calls=2, max_tokens=5000)
    budget.reserve_tokens(4000)
    try:
        with pytest.raises(ModelBudgetExceeded):
            observe_objects_on_image(
                _client(_Transport({"objects": [], "uncertain": False, "notes": "ok"})),
                question="Count", scope=candidate.scope, image=image, budget=budget,
            )
        assert budget.reserved_tokens == 4000 and budget.calls == 0
    finally:
        budget.release_tokens(4000)


def test_observer_budget_exceeded_propagates_and_scope_mismatch_never_calls(tmp_path):
    candidate, image = _one_candidate(tmp_path)
    budget = ModelCallBudget(max_calls=2, max_tokens=1000)
    with pytest.raises(ModelBudgetExceeded):
        observe_objects_on_image(
            _client(_Transport({"objects": [], "uncertain": False, "notes": "ok"})),
            question="Count", scope=candidate.scope, image=image, budget=budget,
        )
    assert budget.calls == 0

    transport = _Transport({"objects": [], "uncertain": False, "notes": "ok"})
    wrong_image = dict(image)
    wrong_image["audit"] = dict(image["audit"], evidence_id="ev_other")
    with pytest.raises(ValueError, match="scope_mismatch"):
        observe_objects_on_image(
            _client(transport), question="Count", scope=candidate.scope,
            image=wrong_image, budget=ModelCallBudget(max_tokens=10000),
        )
    assert transport.payloads == []


def test_observer_notes_deferring_to_next_item_triggers_correction(tmp_path):
    candidate, image = _one_candidate(tmp_path)
    transport = _Transport(
        {
            "objects": [_model_object(20)], "uncertain": False,
            "notes": "画面中共有两名儿童，右侧一名在下一项列出。",
        },
        {
            "objects": [_model_object(20), _model_object(600)], "uncertain": False,
            "notes": "画面中共有两名儿童。",
        },
    )
    run = observe_objects_on_image(
        _client(transport), question="How many people?", scope=candidate.scope,
        image=image, budget=ModelCallBudget(max_tokens=10000), max_tokens=1600,
    )
    assert run.observation.status == "observed" and len(run.observation.objects) == 2
    assert len(transport.payloads) == 2  # 第一次校验失败触发一次自动纠错重问
    correction_messages = transport.payloads[1]["messages"]
    last_text = correction_messages[-1]["content"]
    assert "visual_observation_notes_defers_objects_to_next_item" in last_text


def test_observer_persistent_deferral_becomes_invalid_not_zero_or_sum(tmp_path):
    candidate, image = _one_candidate(tmp_path)
    bad = {"objects": [], "uncertain": False, "notes": "另一个人见下一张图。"}
    transport = _Transport(bad, bad)
    run = observe_objects_on_image(
        _client(transport), question="How many people?", scope=candidate.scope,
        image=image, budget=ModelCallBudget(max_tokens=10000), max_tokens=1600,
    )
    assert run.observation.status == "invalid"
    assert run.observation.objects == () and run.observation.error is not None
