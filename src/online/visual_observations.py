"""单图结构化视觉观察、授权候选资产与独立求和门禁。

本模块只提供底座，不改变主对话流程。模型每次只接收一张图片；候选和审计字典中
不保留本地路径或 Base64。只有明确已观察且返回空 objects 才表示零对象。
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

from hybrid_retrieval.assets import (
    resolve_asset_file,
    resolve_verified_asset_file,
    sha256_file,
)
from hybrid_retrieval.search_corpus import visual_asset_entries

from .model_client import (
    ModelBudgetExceeded,
    ModelCallBudget,
    complete_json,
)
from .prompt_guards import UNTRUSTED_INPUT_NOTICE
from .vision import (
    DEFAULT_MAX_IMAGE_BYTES,
    _catalog_row,
    _encoded_image,
    _is_blank_or_flat_crop,
    _page_roots,
)


VISUAL_OBSERVATION_SCHEMA = "visual-observation.v1"
VISUAL_OBSERVATION_STATUSES = {
    "observed", "uncertain", "invalid", "error", "not_run",
}
VISUAL_SOURCE_TYPES = {"page", "crop"}


def _exact_fields(value: Mapping[str, Any], expected: set[str], error: str) -> None:
    if set(value) != expected:
        raise ValueError(error)


def _optional_text(value: Any, error: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(error)
    text = value.strip()
    return text or None


def _required_text(value: Any, error: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(error)
    return value.strip()


def _number(value: Any, error: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(error)
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(error)
    return result


def _rect(value: Any, *, error: str, maximum: float | None = None) -> list[float]:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise ValueError(error)
    rect = [_number(item, error) for item in value]
    x1, y1, x2, y2 = rect
    if x1 < 0 or y1 < 0 or x1 >= x2 or y1 >= y2:
        raise ValueError(error)
    if maximum is not None and max(rect) > maximum:
        raise ValueError(error)
    return rect


def rectangle_intersection_over_smaller(
    left: Sequence[float], right: Sequence[float],
) -> float:
    """交集面积 / 较小矩形面积；适合发现包含与高度重叠，包含项返回 1。"""
    a = _rect(left, error="visual_rect_invalid")
    b = _rect(right, error="visual_rect_invalid")
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return intersection / smaller if smaller > 0 else 0.0


@dataclass(frozen=True)
class VisualScope:
    evidence_id: str
    page_number: int
    unit_id: str | None = None
    block_id: str | None = None
    source_type: str = "crop"
    page_rect: tuple[float, float, float, float] | list[float] | None = None
    page_image_sha256: str | None = None
    asset_sha256: str | None = None
    document_id: str | None = None

    def __post_init__(self) -> None:
        if self.page_rect is not None:
            object.__setattr__(self, "page_rect", tuple(self.page_rect))

    @classmethod
    def from_value(cls, value: VisualScope | Mapping[str, Any]) -> VisualScope:
        data = validate_visual_scope(value)
        rect = data["page_rect"]
        return cls(
            evidence_id=data["evidence_id"],
            page_number=data["page_number"],
            unit_id=data["unit_id"],
            block_id=data["block_id"],
            source_type=data["source_type"],
            page_rect=tuple(rect) if rect is not None else None,
            page_image_sha256=data["page_image_sha256"],
            asset_sha256=data["asset_sha256"],
            document_id=data["document_id"],
        )

    def to_dict(self) -> dict[str, Any]:
        return validate_visual_scope(self)


def validate_visual_scope(value: VisualScope | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(value, VisualScope):
        raw: Mapping[str, Any] = {
            "evidence_id": value.evidence_id,
            "document_id": value.document_id,
            "unit_id": value.unit_id,
            "block_id": value.block_id,
            "page_number": value.page_number,
            "source_type": value.source_type,
            "page_rect": value.page_rect,
            "page_image_sha256": value.page_image_sha256,
            "asset_sha256": value.asset_sha256,
        }
    elif isinstance(value, Mapping):
        raw = value
    else:
        raise ValueError("visual_scope_requires_object")
    _exact_fields(
        raw,
        {
            "evidence_id", "document_id", "unit_id", "block_id", "page_number",
            "source_type", "page_rect", "page_image_sha256", "asset_sha256",
        },
        "visual_scope_unknown_or_missing_fields",
    )
    page_number = raw["page_number"]
    if type(page_number) is not int or page_number < 1:
        raise ValueError("visual_scope_page_number_invalid")
    source_type = raw["source_type"]
    if source_type not in VISUAL_SOURCE_TYPES:
        raise ValueError("visual_scope_source_type_invalid")
    page_rect = raw["page_rect"]
    return {
        "evidence_id": _required_text(raw["evidence_id"], "visual_scope_evidence_id_invalid"),
        "document_id": _optional_text(raw["document_id"], "visual_scope_document_id_invalid"),
        "unit_id": _optional_text(raw["unit_id"], "visual_scope_unit_id_invalid"),
        "block_id": _optional_text(raw["block_id"], "visual_scope_block_id_invalid"),
        "page_number": page_number,
        "source_type": source_type,
        "page_rect": _rect(page_rect, error="visual_scope_page_rect_invalid") if page_rect is not None else None,
        "page_image_sha256": _optional_text(raw["page_image_sha256"], "visual_scope_page_sha_invalid"),
        "asset_sha256": _optional_text(raw["asset_sha256"], "visual_scope_asset_sha_invalid"),
    }


@dataclass(frozen=True)
class VisualObject:
    label: str
    bbox_2d: tuple[float, float, float, float] | list[float]
    description: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "bbox_2d", tuple(self.bbox_2d))

    @classmethod
    def from_value(cls, value: VisualObject | Mapping[str, Any]) -> VisualObject:
        data = validate_visual_object(value)
        return cls(
            label=data["label"],
            bbox_2d=tuple(data["bbox_2d"]),
            description=data["description"],
        )

    def to_dict(self) -> dict[str, Any]:
        return validate_visual_object(self)


def validate_visual_object(value: VisualObject | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(value, VisualObject):
        raw: Mapping[str, Any] = {
            "label": value.label, "bbox_2d": value.bbox_2d,
            "description": value.description,
        }
    elif isinstance(value, Mapping):
        raw = value
    else:
        raise ValueError("visual_object_requires_object")
    _exact_fields(raw, {"label", "bbox_2d", "description"}, "visual_object_unknown_or_missing_fields")
    return {
        "label": _required_text(raw["label"], "visual_object_label_invalid"),
        "bbox_2d": _rect(
            raw["bbox_2d"], error="visual_object_bbox_invalid", maximum=1000.0,
        ),
        "description": _optional_text(raw["description"], "visual_object_description_invalid"),
    }


@dataclass(frozen=True)
class VisualObservation:
    scope: VisualScope
    status: str
    objects: tuple[VisualObject, ...] | list[VisualObject] = ()
    task_kind: str = "count_objects"
    notes: str | None = None
    error: str | None = None
    schema_version: str = VISUAL_OBSERVATION_SCHEMA

    @classmethod
    def from_value(cls, value: VisualObservation | Mapping[str, Any]) -> VisualObservation:
        data = validate_visual_observation(value)
        return cls(
            scope=VisualScope.from_value(data["scope"]),
            status=data["status"],
            objects=tuple(VisualObject.from_value(item) for item in data["objects"]),
            task_kind=data["task_kind"],
            notes=data["notes"],
            error=data["error"],
            schema_version=data["schema_version"],
        )

    def to_dict(self) -> dict[str, Any]:
        return validate_visual_observation(self)


def validate_visual_observation(
    value: VisualObservation | Mapping[str, Any],
) -> dict[str, Any]:
    if isinstance(value, VisualObservation):
        raw: Mapping[str, Any] = {
            "schema_version": value.schema_version,
            "task_kind": value.task_kind,
            "scope": value.scope.to_dict(),
            "status": value.status,
            "objects": [item.to_dict() for item in value.objects],
            "notes": value.notes,
            "error": value.error,
        }
    elif isinstance(value, Mapping):
        raw = value
    else:
        raise ValueError("visual_observation_requires_object")
    _exact_fields(
        raw,
        {
            "schema_version", "task_kind", "scope", "status",
            "objects", "notes", "error",
        },
        "visual_observation_unknown_or_missing_fields",
    )
    if raw["schema_version"] != VISUAL_OBSERVATION_SCHEMA:
        raise ValueError("visual_observation_schema_invalid")
    status = raw["status"]
    if status not in VISUAL_OBSERVATION_STATUSES:
        raise ValueError("visual_observation_status_invalid")
    objects_raw = raw["objects"]
    if not isinstance(objects_raw, (list, tuple)):
        raise ValueError("visual_observation_objects_require_list")
    objects = [validate_visual_object(item) for item in objects_raw]
    error = _optional_text(raw["error"], "visual_observation_error_invalid")
    notes = _optional_text(raw["notes"], "visual_observation_notes_invalid")
    if status in {"observed", "uncertain"}:
        if error is not None:
            raise ValueError("visual_observation_nonfailure_has_error")
    elif objects or error is None:
        raise ValueError("visual_observation_failure_state_invalid")
    return {
        "schema_version": VISUAL_OBSERVATION_SCHEMA,
        "task_kind": _required_text(raw["task_kind"], "visual_observation_task_kind_invalid"),
        "scope": validate_visual_scope(raw["scope"]),
        "status": status,
        "objects": objects,
        "notes": notes,
        "error": error,
    }


@dataclass(frozen=True)
class ObservationRun:
    observation: VisualObservation
    model_usage: Mapping[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        result = self.observation.to_dict()
        result["model_usage"] = {
            "calls": int(self.model_usage.get("calls", 0)),
            "tokens": int(self.model_usage.get("tokens", 0)),
        }
        return result


@dataclass(frozen=True)
class VisualCandidate:
    key: str
    kind: str
    scope: VisualScope
    page_rect_norm: tuple[float, float, float, float] | None = None
    coordinate_basis: str = "unavailable"
    page_image_ref: str | None = None
    unavailable_reason: str | None = None
    _path: Path | None = field(default=None, repr=False, compare=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "kind": self.kind,
            "scope": self.scope.to_dict(),
            "page_rect_norm": list(self.page_rect_norm) if self.page_rect_norm is not None else None,
            "coordinate_basis": self.coordinate_basis,
            "page_image_ref": self.page_image_ref,
            "unavailable_reason": self.unavailable_reason,
        }


@dataclass(frozen=True)
class VisualCandidatePool:
    crop_candidates: tuple[VisualCandidate, ...]
    page_candidates: tuple[VisualCandidate, ...]
    not_applicable: tuple[dict[str, Any], ...]
    invalid_crops: tuple[dict[str, Any], ...]
    selected_crop_keys: tuple[str, ...]
    max_images: int

    @property
    def target_pages(self) -> tuple[int, ...]:
        pages = {item.scope.page_number for item in self.crop_candidates}
        for item in self.invalid_crops:
            page = item.get("page_number")
            if type(page) is int and page >= 1:
                pages.add(page)
        return tuple(sorted(pages))

    @property
    def target_documents(self) -> tuple[str, ...]:
        documents = {
            item.scope.document_id for item in self.crop_candidates
            if isinstance(item.scope.document_id, str) and item.scope.document_id
        }
        for item in self.invalid_crops:
            document_id = item.get("document_id")
            if isinstance(document_id, str) and document_id:
                documents.add(document_id)
        return tuple(sorted(documents))

    @property
    def scope_complete(self) -> bool:
        return all(
            type(item.get("page_number")) is int and item["page_number"] >= 1
            for item in self.invalid_crops
        )

    @property
    def expected_crop_keys(self) -> list[str]:
        return [item.key for item in self.crop_candidates] + [item["key"] for item in self.invalid_crops]

    @property
    def selected_crop_candidates(self) -> list[VisualCandidate]:
        selected = set(self.selected_crop_keys)
        return [item for item in self.crop_candidates if item.key in selected]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "visual-candidate-pool.v1",
            "max_images": self.max_images,
            "target_pages": list(self.target_pages),
            "expected_asset_keys": self.expected_crop_keys,
            "selected_asset_keys": list(self.selected_crop_keys),
            "crop_candidates": [item.to_dict() for item in self.crop_candidates],
            "page_candidates": [item.to_dict() for item in self.page_candidates],
            "skipped_not_applicable": list(self.not_applicable),
            "invalid_crops": list(self.invalid_crops),
        }


def _merged_values(catalog: Mapping[str, Any], row: Mapping[str, Any], field_name: str, key_fn) -> dict[Any, dict[str, Any]]:
    result: dict[Any, dict[str, Any]] = {}
    for source in (catalog.get(field_name), row.get(field_name)):
        if not isinstance(source, list):
            continue
        for item in source:
            if isinstance(item, Mapping):
                key = key_fn(item)
                if key is not None:
                    result[key] = dict(item)
    return result


def _valid_page_rect(value: Any) -> list[float] | None:
    try:
        return _rect(value, error="page_rect_invalid")
    except ValueError:
        return None


def _page_coordinate_metadata(
    page_dir: Path, page_number: int,
) -> tuple[float, float, str] | None:
    page_result = page_dir / "results" / "pages" / f"{page_number:04d}" / "page_result.json"
    try:
        if page_result.is_file():
            data = json.loads(page_result.read_text(encoding="utf-8-sig"))
            page = data.get("page") if isinstance(data, Mapping) else None
            basis = "page_result.page.width_height"
        else:
            document = page_dir / "results" / "document.json"
            if not document.is_file():
                return None
            data = json.loads(document.read_text(encoding="utf-8-sig"))
            pages = data.get("pages") if isinstance(data, Mapping) else None
            page = next(
                (item for item in pages or [] if isinstance(item, Mapping) and item.get("page_no") == page_number),
                None,
            ) if isinstance(pages, list) else None
            basis = "document_ir.page.width_height"
        if not isinstance(page, Mapping):
            return None
        width = _number(page.get("width"), "page_width")
        height = _number(page.get("height"), "page_height")
        if page.get("page_no") != page_number or width <= 0 or height <= 0:
            return None
        return width, height, basis
    except (OSError, ValueError, json.JSONDecodeError):
        return None


def _normalize_page_rect(
    rect: Sequence[float], *, page_width: float, page_height: float,
    image_width: int, image_height: int,
) -> list[float] | None:
    if image_width < 1 or image_height < 1:
        return None
    scale_x = image_width / page_width
    scale_y = image_height / page_height
    if scale_x <= 0 or scale_y <= 0 or abs(scale_x / scale_y - 1.0) > 0.01:
        return None
    x1, y1, x2, y2 = rect
    if x2 > page_width + 1e-6 or y2 > page_height + 1e-6:
        return None
    normalized = [x1 / page_width, y1 / page_height, x2 / page_width, y2 / page_height]
    try:
        return _rect(normalized, error="page_rect_norm_invalid", maximum=1.0)
    except ValueError:
        return None


def expand_same_page_evidence_rows(
    contexts: Sequence[Mapping[str, Any]], *, allowed_evidence_ids: Sequence[str] | set[str],
    service: Any, principals: set[str] | None, target_page_number: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """用服务层权限门禁补齐同页视觉单元，并生成可进入证据视图的标准 evidence 行。

    返回的只是 additional rows；调用方必须把这些行加入后续 contexts／evidence_view，
    否则由它们产生的 evidence_id 不得直接用于回答引用。
    """
    if not isinstance(principals, set) or not principals:
        raise ValueError("visual_sibling_expansion_principals_required")
    if target_page_number is not None and (
        type(target_page_number) is not int or target_page_number < 1
    ):
        raise ValueError("visual_candidate_target_page_invalid")
    wanted = {
        item for item in allowed_evidence_ids if isinstance(item, str) and item
    }
    base_rows: dict[str, Mapping[str, Any]] = {}
    for context in contexts:
        if not isinstance(context, Mapping):
            continue
        for row in context.get("evidence") or []:
            if isinstance(row, Mapping) and row.get("evidence_id") in wanted:
                base_rows.setdefault(row["evidence_id"], row)

    groups: dict[tuple[str, str, int], set[str]] = {}
    base_unit_ids = {
        row["unit_id"] for row in base_rows.values() if isinstance(row.get("unit_id"), str)
    }
    for evidence_id, row in base_rows.items():
        source = row.get("evidence_source", "knowledge_units")
        if source not in getattr(service, "sessions", {}):
            continue
        document_id = row.get("document_id")
        if not isinstance(document_id, str) or not document_id:
            continue
        pages = {
            ref.get("page_number") for ref in (row.get("source_refs") or [])
            if isinstance(ref, Mapping) and type(ref.get("page_number")) is int
        }
        if not pages:
            pages = {item for item in (row.get("page_numbers") or []) if type(item) is int}
        for page in pages:
            if target_page_number is None or page == target_page_number:
                groups.setdefault((source, document_id, page), set()).add(evidence_id)

    added: dict[str, dict[str, Any]] = {}
    rejected: list[dict[str, Any]] = []
    for (source, document_id, page), origin_ids in sorted(groups.items()):
        session = service.sessions[source]
        catalog = getattr(session, "units_by_id", {})
        plan = {"document_ids": [document_id]}
        group = {"document_ids": []}
        for unit_id, unit in sorted(catalog.items(), key=lambda item: str(item[0])):
            if unit_id in base_unit_ids:
                continue
            if not isinstance(unit, Mapping) or unit.get("document_id") != document_id:
                continue
            entries = visual_asset_entries(unit)
            if not any(entry.get("page_number") == page for entry in entries):
                continue
            if not service._record_allowed(plan, group, principals, unit):
                rejected.append({
                    "unit_id": unit_id, "reason": "record_not_allowed",
                    "document_id": document_id, "page_number": page,
                })
                continue
            evidence, reason = service._accept(
                {"unit_id": unit_id, "mode": "same_page_asset_expansion"},
                {unit_id}, source,
            )
            if evidence is None:
                rejected.append({
                    "unit_id": unit_id, "reason": reason or "evidence_accept_failed",
                    "document_id": document_id, "page_number": page,
                })
                continue
            existing = added.get(evidence["evidence_id"])
            if existing is None:
                evidence = dict(evidence)
                evidence["derivation"] = "same_page_visual_asset_expansion"
                evidence["expanded_from"] = sorted(origin_ids)
                added[evidence["evidence_id"]] = evidence
            else:
                merged_origins = set(existing.get("expanded_from") or []) | origin_ids
                existing["expanded_from"] = sorted(merged_origins)

    rows = sorted(
        added.values(), key=lambda row: (str(row.get("document_id")), str(row.get("unit_id")), row["evidence_id"]),
    )
    trace = {
        "base_evidence_ids": sorted(base_rows),
        "added_evidence_ids": [row["evidence_id"] for row in rows],
        "rejected": rejected,
        "requires_inclusion_in_evidence_view": True,
    }
    return rows, trace


def build_visual_candidate_pool(
    contexts: Sequence[Mapping[str, Any]], *, allowed_evidence_ids: Sequence[str] | set[str],
    service: Any, asset_root: str | Path, page_root: str | Path | None = None,
    target_page_number: int | None = None, max_images: int = 8,
) -> VisualCandidatePool:
    """从已授权证据行收集候选；失败资产仍留在 expected 中，不会被静默排除。"""
    if target_page_number is not None and (
        type(target_page_number) is not int or target_page_number < 1
    ):
        raise ValueError("visual_candidate_target_page_invalid")
    if type(max_images) is not int or max_images < 0:
        raise ValueError("visual_candidate_max_images_invalid")
    wanted = {
        item for item in allowed_evidence_ids if isinstance(item, str) and item
    }
    rows: dict[str, Mapping[str, Any]] = {}
    for context in contexts:
        if not isinstance(context, Mapping):
            continue
        for row in context.get("evidence") or []:
            if not isinstance(row, Mapping):
                continue
            evidence_id = row.get("evidence_id")
            if evidence_id in wanted and evidence_id not in rows:
                rows[evidence_id] = row

    page_roots = _page_roots(page_root) if page_root is not None else {}
    geometry_cache: dict[tuple[str, int, str], tuple[dict[str, Any] | None, Path | None]] = {}
    page_sha_cache: dict[tuple[int, str], str] = {}
    crop_candidates: list[VisualCandidate] = []
    page_candidates: list[VisualCandidate] = []
    not_applicable: list[dict[str, Any]] = []
    invalid_crops: list[dict[str, Any]] = []
    seen_crop_sha: dict[tuple[int, str], str] = {}
    seen_page_sha: set[tuple[int, str]] = set()

    def merge_source_ref(target: dict[str, Any], item: Mapping[str, Any]) -> None:
        for field_name, field_value in item.items():
            if target.get(field_name) is None and field_value is not None:
                target[field_name] = field_value

    # 清单类证据可能带整页 asset_refs，但 source_refs 只含自身 block。
    # 先跨所有已授权行汇总 source_refs，避免排在前面的行把缺 bbox 的几何信息固化进候选池。
    shared_source_refs: dict[tuple[Any, str, Any], dict[str, Any]] = {}
    for row in rows.values():
        catalog = _catalog_row(service, row)
        document_id = row.get("document_id") if isinstance(row.get("document_id"), str) else None
        for source in (catalog.get("source_refs"), row.get("source_refs")):
            if not isinstance(source, list):
                continue
            for item in source:
                if not isinstance(item, Mapping) or not isinstance(item.get("block_id"), str):
                    continue
                shared_key = (document_id, item["block_id"], item.get("page_number"))
                merge_source_ref(shared_source_refs.setdefault(shared_key, {}), item)

    for evidence_id, row in rows.items():
        catalog = _catalog_row(service, row)
        asset_refs = _merged_values(
            catalog, row, "asset_refs",
            lambda item: item.get("block_id") if isinstance(item.get("block_id"), str) else None,
        )
        source_refs_map: dict[Any, dict[str, Any]] = {}
        row_document_id = row.get("document_id") if isinstance(row.get("document_id"), str) else None
        for source in (catalog.get("source_refs"), row.get("source_refs")):
            if not isinstance(source, list):
                continue
            for item in source:
                if not isinstance(item, Mapping) or not isinstance(item.get("block_id"), str):
                    continue
                key = (item.get("block_id"), item.get("page_number"))
                merge_source_ref(source_refs_map.setdefault(key, {}), item)
        # 再用同文档跨行汇总的完整 source_ref 补齐当前行缺失的 bbox / page_image_ref 等字段。
        for (shared_doc, shared_block, shared_page), shared_ref in shared_source_refs.items():
            if shared_doc != row_document_id:
                continue
            merge_source_ref(
                source_refs_map.setdefault((shared_block, shared_page), {}), shared_ref,
            )
        source_refs = list(source_refs_map.values())
        source_by_block: dict[str, dict[str, Any]] = {}
        for source_ref in source_refs:
            block_id = source_ref.get("block_id")
            if isinstance(block_id, str):
                source_by_block.setdefault(block_id, source_ref)

        merged: dict[str, Any] = {**dict(catalog), **dict(row)}
        merged["asset_refs"] = list(asset_refs.values())
        merged["source_refs"] = source_refs
        metadata: dict[str, dict[str, Any]] = {}
        for source in (catalog.get("block_metadata"), row.get("block_metadata")):
            if isinstance(source, list):
                for item in source:
                    if isinstance(item, Mapping) and isinstance(item.get("block_id"), str):
                        metadata[item["block_id"]] = dict(item)
        merged["block_metadata"] = list(metadata.values())
        entries = sorted(
            visual_asset_entries(merged),
            key=lambda item: (
                item.get("page_number") if type(item.get("page_number")) is int else 10**9,
                item["block_id"],
            ),
        )
        document_id = row.get("document_id") if isinstance(row.get("document_id"), str) else None
        unit_id = row.get("unit_id") if isinstance(row.get("unit_id"), str) else None

        base: Path | None
        if page_root is not None:
            base = page_roots.get(document_id) if document_id else None
        else:
            base = Path(asset_root).resolve()

        def geometry_for(page: int, relative: str) -> tuple[dict[str, Any] | None, Path | None]:
            cache_key = (document_id or "", page, relative)
            if cache_key in geometry_cache:
                return geometry_cache[cache_key]
            if base is None:
                result = (None, None)
            else:
                try:
                    image_path = resolve_asset_file(base, relative)
                except (OSError, ValueError):
                    result = (None, None)
                else:
                    metadata_result = _page_coordinate_metadata(base, page)
                    if metadata_result is None:
                        result = (None, image_path)
                    else:
                        try:
                            from PIL import Image
                            with Image.open(image_path) as opened:
                                image_width, image_height = opened.size
                        except (OSError, ValueError):
                            result = (None, image_path)
                        else:
                            width, height, basis = metadata_result
                            result = ({
                                "page_width": width, "page_height": height,
                                "image_width": image_width, "image_height": image_height,
                                "basis": basis,
                            }, image_path)
            geometry_cache[cache_key] = result
            return result

        def normalized_for(
            page: int, relative: str | None, rect_value: Any,
        ) -> tuple[list[float] | None, str]:
            rect = _valid_page_rect(rect_value)
            if rect is None or not relative:
                return None, "page_rect_or_page_image_ref_missing"
            geometry, _ = geometry_for(page, relative)
            if geometry is None:
                return None, "page_coordinate_metadata_or_image_invalid"
            normalized = _normalize_page_rect(
                rect,
                page_width=geometry["page_width"], page_height=geometry["page_height"],
                image_width=geometry["image_width"], image_height=geometry["image_height"],
            )
            if normalized is None:
                return None, "page_coordinate_scale_inconsistent"
            return normalized, geometry["basis"]

        # 整页候选只供 A；B 的 expected 从不包含整页图。
        page_refs: dict[tuple[int, str], None] = {}
        for source_ref in source_refs:
            page = source_ref.get("page_number")
            relative = source_ref.get("page_image_ref")
            if (
                type(page) is int and page >= 1 and isinstance(relative, str) and relative
                and (target_page_number is None or page == target_page_number)
            ):
                page_refs[(page, relative)] = None
        for page, relative in sorted(page_refs):
            key = f"page:{document_id or 'unknown'}:{page}:{relative}"
            try:
                if base is None:
                    raise ValueError("vision_page_document_root_missing")
                path = resolve_asset_file(base, relative)
                digest = sha256_file(path)
                page_sha_cache[(page, relative)] = digest
                if (page, digest) in seen_page_sha:
                    continue
                seen_page_sha.add((page, digest))
                scope = VisualScope(
                    evidence_id=evidence_id, page_number=page, unit_id=unit_id,
                    source_type="page", page_image_sha256=digest, asset_sha256=digest,
                    document_id=document_id,
                )
                page_candidates.append(VisualCandidate(
                    key=key, kind="page", scope=scope, _path=path,
                    page_image_ref=relative, coordinate_basis="page_image_file",
                ))
            except (OSError, ValueError) as exc:
                scope = VisualScope(
                    evidence_id=evidence_id, page_number=page, unit_id=unit_id,
                    source_type="page", document_id=document_id,
                )
                page_candidates.append(VisualCandidate(
                    key=key, kind="page", scope=scope, page_image_ref=relative,
                    unavailable_reason=str(exc), coordinate_basis="page_image_unavailable",
                ))

        for entry in entries:
            page = entry.get("page_number")
            block_id = entry["block_id"]
            if type(page) is not int or page < 1:
                # 页码未知就无法证明它属于目标页：即使指定了目标页也必须记为无效候选。
                # 先按目标页过滤会把它静默剔除，门禁随后看到"覆盖完整"而给出 count: 0 的自信答案。
                invalid_crops.append({
                    "key": f"invalid:{evidence_id}:{block_id}",
                    "reason": "visual_candidate_page_number_missing",
                    "page_number": page if type(page) is int else None,
                    "evidence_id": evidence_id, "block_id": block_id,
                    "document_id": document_id,
                })
                continue
            if target_page_number is not None and page != target_page_number:
                continue
            source_ref = next(
                (
                    item for item in source_refs
                    if item.get("block_id") == block_id and item.get("page_number") == page
                ),
                source_by_block.get(block_id, {}),
            )
            raw_rect = source_ref.get("bbox") if isinstance(source_ref, Mapping) else None
            page_rect = _valid_page_rect(raw_rect)
            relative = source_ref.get("page_image_ref") if isinstance(source_ref, Mapping) else None
            page_image_ref = relative if isinstance(relative, str) and relative else None
            page_rect_norm, coordinate_basis = normalized_for(page, page_image_ref, raw_rect)
            page_image_sha = page_sha_cache.get((page, page_image_ref or ""))
            ref = asset_refs.get(block_id, {})
            scope_base = {
                "evidence_id": evidence_id, "page_number": page, "unit_id": unit_id,
                "block_id": block_id, "source_type": "crop",
                "page_rect": page_rect, "page_image_sha256": page_image_sha,
                "document_id": document_id,
            }
            key = f"{document_id or 'unknown'}:{page}:{block_id}"
            path: Path | None = None
            unavailable_reason: str | None = None
            try:
                path = resolve_verified_asset_file(asset_root, ref.get("file"))
            except (OSError, ValueError) as exc:
                unavailable_reason = str(exc)
            if path is not None and _is_blank_or_flat_crop(path):
                scope = VisualScope(**scope_base)
                not_applicable.append({
                    "asset_key": key, "reason": "vision_crop_blank_or_flat",
                    "scope": scope.to_dict(),
                })
                continue
            digest: str | None = None
            if path is not None:
                try:
                    digest = sha256_file(path)
                except OSError as exc:
                    unavailable_reason = str(exc)
                    path = None
            if digest is not None:
                duplicate_of = seen_crop_sha.get((page, digest))
                if duplicate_of is not None:
                    scope = VisualScope(**scope_base, asset_sha256=digest)
                    not_applicable.append({
                        "asset_key": key, "reason": "duplicate_sha256",
                        "duplicate_of": duplicate_of, "scope": scope.to_dict(),
                    })
                    continue
                seen_crop_sha[(page, digest)] = key
            scope = VisualScope(**scope_base, asset_sha256=digest)
            crop_candidates.append(VisualCandidate(
                key=key, kind=entry.get("kind", "image"), scope=scope,
                page_rect_norm=tuple(page_rect_norm) if page_rect_norm is not None else None,
                coordinate_basis=coordinate_basis, page_image_ref=page_image_ref,
                unavailable_reason=unavailable_reason, _path=path,
            ))

    crop_candidates.sort(key=lambda item: (item.scope.page_number, item.scope.block_id or "", item.key))
    page_candidates.sort(key=lambda item: (item.scope.page_number, item.key))
    selected = tuple(
        item.key for item in crop_candidates if item.unavailable_reason is None
    )[:max_images]
    return VisualCandidatePool(
        crop_candidates=tuple(crop_candidates), page_candidates=tuple(page_candidates),
        not_applicable=tuple(not_applicable), invalid_crops=tuple(invalid_crops),
        selected_crop_keys=selected, max_images=max_images,
    )


def load_visual_candidate_image(
    candidate: VisualCandidate, *, max_file_bytes: int = DEFAULT_MAX_IMAGE_BYTES,
) -> dict[str, Any]:
    if candidate._path is None:
        raise ValueError(candidate.unavailable_reason or "visual_candidate_image_unavailable")
    scope = candidate.scope
    row = {
        "evidence_id": scope.evidence_id, "document_id": scope.document_id,
        "unit_id": scope.unit_id,
    }
    image, audit = _encoded_image(
        candidate._path, row, block_id=scope.block_id, page_number=scope.page_number,
        source_type=scope.source_type, max_file_bytes=max_file_bytes,
    )
    if scope.asset_sha256 and audit["sha256"] != scope.asset_sha256:
        raise ValueError("visual_candidate_sha256_changed_after_discovery")
    image["audit"] = audit
    return image


def assess_candidate_coverage(
    pool: VisualCandidatePool,
    observations: Mapping[str, VisualObservation | Mapping[str, Any]],
) -> dict[str, Any]:
    if not isinstance(observations, Mapping):
        raise ValueError("visual_candidate_observations_require_mapping")
    candidates = {item.key: item for item in pool.crop_candidates}
    selected = set(pool.selected_crop_keys)
    observed_keys: list[str] = []
    for key in pool.expected_crop_keys:
        if key not in selected or key not in observations:
            continue
        candidate = candidates.get(key)
        if candidate is None:
            continue
        try:
            observation = VisualObservation.from_value(observations[key])
        except ValueError:
            continue
        expected_scope = candidate.scope
        observed_scope = observation.scope
        if (
            observation.status not in {"observed", "uncertain"}
            or observed_scope.evidence_id != expected_scope.evidence_id
            or observed_scope.block_id != expected_scope.block_id
            or observed_scope.page_number != expected_scope.page_number
            or observed_scope.source_type != expected_scope.source_type
        ):
            continue
        observed_keys.append(key)
    observed_set = set(observed_keys)
    missing = [key for key in pool.expected_crop_keys if key not in observed_set]
    expected = pool.expected_crop_keys
    complete = (
        bool(expected)
        and not missing
        and pool.scope_complete
        and len(pool.target_pages) == 1
        and len(pool.target_documents) == 1
    )
    return {
        "expected_asset_keys": expected,
        "selected_asset_keys": list(pool.selected_crop_keys),
        "observed_asset_keys": observed_keys,
        "unselected_asset_keys": [key for key in expected if key not in selected],
        "skipped_not_applicable": list(pool.not_applicable),
        "missing_asset_keys": missing,
        "complete": complete,
    }


def evaluate_independent_sum_gate(
    pool: VisualCandidatePool,
    observations: Mapping[str, VisualObservation | Mapping[str, Any]],
    *, overlap_threshold: float = 0.01, budget_limits_respected: bool = True,
) -> dict[str, Any]:
    threshold = _number(overlap_threshold, error="visual_overlap_threshold_invalid")
    if not 0 <= threshold <= 1:
        raise ValueError("visual_overlap_threshold_invalid")
    if type(budget_limits_respected) is not bool:
        raise ValueError("visual_budget_limits_respected_must_be_boolean")
    coverage = assess_candidate_coverage(pool, observations)
    independent = bool(pool.crop_candidates)
    overlap_pairs: list[dict[str, Any]] = []
    for item in pool.crop_candidates:
        rect = item.scope.page_rect
        if rect is None:
            try:
                _rect(None, error="visual_candidate_page_rect_missing")
            except ValueError:
                independent = False
    for index, left in enumerate(pool.crop_candidates):
        if left.scope.page_rect is None:
            continue
        for right in pool.crop_candidates[index + 1:]:
            if (
                left.scope.page_number != right.scope.page_number
                or left.scope.document_id != right.scope.document_id
                or right.scope.page_rect is None
            ):
                continue
            overlap = rectangle_intersection_over_smaller(left.scope.page_rect, right.scope.page_rect)
            if overlap > threshold:
                independent = False
                overlap_pairs.append({
                    "left": left.key, "right": right.key, "overlap_ratio": overlap,
                })
    if pool.invalid_crops:
        independent = False
    reasons: list[str] = []
    if len(pool.target_pages) != 1:
        reasons.append("target_page_scope_not_single")
    if len(pool.target_documents) != 1:
        # 不同文档的同页码不是同一页：跨文档求和会把两份材料的数字加在一起。
        reasons.append("target_document_scope_not_single")
    if not coverage["complete"]:
        reasons.append("candidate_coverage_incomplete")
    if not independent:
        reasons.append("candidates_not_proven_independent")
    if not budget_limits_respected:
        reasons.append("local_budget_limits_exceeded")
    can_sum = not reasons
    return {
        "can_sum": can_sum,
        "reasons": reasons,
        "target_page_count": len(pool.target_pages),
        "target_document_count": len(pool.target_documents),
        "independent_pairwise_nonoverlap": independent,
        "overlap_pairs": overlap_pairs,
        "local_budget_limits_respected": budget_limits_respected,
        "coverage": coverage,
    }


def can_sum_independent_assets(
    pool: VisualCandidatePool,
    observations: Mapping[str, VisualObservation | Mapping[str, Any]],
    *, overlap_threshold: float = 0.01, budget_limits_respected: bool = True,
) -> bool:
    return evaluate_independent_sum_gate(
        pool, observations, overlap_threshold=overlap_threshold,
        budget_limits_respected=budget_limits_respected,
    )["can_sum"]


OBSERVATION_SYSTEM_PROMPT = (
    "你是单图结构化视觉观察器。每次输入只有一张图片，只观察这张图片中的内容。"
    "根据用户原问题，逐一列出本图片中符合题目要求的真实视觉对象；每个独立实例给一项，"
    "不要给一组对象只给一个合并框，也不要把图片外或文档其他图片中的对象算进来。"
    "当前输入里只有这一张图片，不存在“下一项”或后续图片；禁止把本图对象留到下一项再列。"
    "objects 的条目数就是本图计数，notes 中的数量表述必须与 objects 条目数一致。"
    "部分可见但能辨认的对象按原问题口径处理。没有目标对象时 objects 必须为空数组，这表示已观察且为 0。"
    "bbox_2d 使用相对于当前输入图片的 0~1000 归一化坐标，格式为 [x1,y1,x2,y2]，满足 0<=x1<x2<=1000、0<=y1<y2<=1000。"
    "若遮挡、分辨率、目标指代或对象边界使计数可能不可靠，将 uncertain 设为 true；否则设为 false。"
    "只输出 JSON 对象，严格包含 objects、uncertain、notes 三个字段。"
    "objects 每项严格为 {\"bbox_2d\":[x1,y1,x2,y2],\"label\":\"简短对象名\",\"description\":\"简短位置或外观描述\"}。"
    "notes 为一句简短说明。不要输出 Markdown 代码围栏或额外字段。\n"
    + UNTRUSTED_INPUT_NOTICE
)


_NOTES_DEFER_PATTERN = re.compile(
    r"下一项|下一条|下一张|下个图|下幅图|next\s+(?:item|image|photo|picture)", re.IGNORECASE,
)


def _validate_model_observation(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError("visual_observation_model_requires_object")
    _exact_fields(value, {"objects", "uncertain", "notes"}, "visual_observation_model_fields_invalid")
    if type(value["uncertain"]) is not bool:
        raise ValueError("visual_observation_uncertain_must_be_boolean")
    if not isinstance(value["notes"], str):
        raise ValueError("visual_observation_notes_must_be_string")
    raw_objects = value["objects"]
    if not isinstance(raw_objects, list):
        raise ValueError("visual_observation_model_objects_must_be_list")
    notes = value["notes"].strip()
    if _NOTES_DEFER_PATTERN.search(notes):
        # 模型承认还有对象未放进 objects（推给下一项），属于契约自相矛盾；交给 complete_json 纠错重问。
        raise ValueError("visual_observation_notes_defers_objects_to_next_item")
    objects = [validate_visual_object(item) for item in raw_objects]
    return {
        "objects": objects, "uncertain": value["uncertain"], "notes": notes,
    }


def observe_objects_on_image(
    client: Any, *, question: str, scope: VisualScope | Mapping[str, Any],
    image: Mapping[str, Any], budget: ModelCallBudget, mode: str = "observe",
    max_tokens: int = 1600, response_format: bool = True, max_corrections: int = 1,
) -> ObservationRun:
    """对一张图片执行结构化 bbox 观察；预算耗尽向上抛出，其他模型失败形成可审计状态。"""
    question = _required_text(question, "visual_observation_question_invalid")
    scope_value = VisualScope.from_value(scope)
    if not isinstance(image, Mapping):
        raise ValueError("visual_observation_image_must_be_object")
    audit = image.get("audit")
    if not isinstance(audit, Mapping) or audit.get("evidence_id") != scope_value.evidence_id:
        raise ValueError("visual_observation_image_evidence_scope_mismatch")
    if audit.get("block_id") != scope_value.block_id or audit.get("page_number") != scope_value.page_number:
        raise ValueError("visual_observation_image_block_scope_mismatch")
    if audit.get("source_type") != scope_value.source_type:
        raise ValueError("visual_observation_image_source_type_mismatch")
    if mode not in {"observe", "review"}:
        raise ValueError("visual_observation_mode_invalid")
    if type(max_tokens) is not int or max_tokens < 128:
        raise ValueError("visual_observation_max_tokens_invalid")

    before = budget.snapshot()
    extra = (
        "本次是独立复核：不要猜测其他观察者的数量，也不要迎合任何候选答案；只根据当前图片重新列出对象。"
        if mode == "review" else "本次是普通单图观察。"
    )
    try:
        raw = complete_json(
            client, system_prompt=OBSERVATION_SYSTEM_PROMPT + "\n" + extra,
            payload={
                "question": question, "mode": mode,
                "scope": scope_value.to_dict(),
                "coordinate_contract": "bbox_2d normalized to 0..1000 relative to this single image",
            },
            validator=_validate_model_observation, budget=budget, max_tokens=max_tokens,
            response_format=response_format, max_corrections=max_corrections,
            images=[image], use_reserved=False,
        )
    except ModelBudgetExceeded:
        raise
    except ValueError:
        observation = VisualObservation(
            scope=scope_value, status="invalid", objects=(),
            error="visual_observation_contract_invalid",
        )
        after = budget.snapshot()
        return ObservationRun(observation, _usage_delta(before, after))
    except (RuntimeError, OSError):
        observation = VisualObservation(
            scope=scope_value, status="error", objects=(),
            error="visual_observation_request_failed",
        )
        after = budget.snapshot()
        return ObservationRun(observation, _usage_delta(before, after))

    observation = VisualObservation(
        scope=scope_value,
        status="uncertain" if raw["uncertain"] else "observed",
        objects=tuple(VisualObject.from_value(item) for item in raw["objects"]),
        notes=raw["notes"] or None,
    )
    after = budget.snapshot()
    return ObservationRun(observation, _usage_delta(before, after))


def _usage_delta(before: Mapping[str, int], after: Mapping[str, int]) -> dict[str, int]:
    return {
        "calls": int(after.get("used_calls", 0)) - int(before.get("used_calls", 0)),
        "tokens": int(after.get("used_tokens", 0)) - int(before.get("used_tokens", 0)),
    }
