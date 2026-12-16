"""eval-task.v1：跨数据集公共任务协议与失败关闭校验。

公共信封严格校验，source_metadata 保留数据集特有字段。证据缺失与证据未命中
不是一回事：前者通过 evaluation_capabilities 显式记为不可评。
"""
from __future__ import annotations

from copy import deepcopy
import json
import math
from pathlib import PurePosixPath
from typing import Any, Mapping

from .io import require_sha256


EVAL_TASK_SCHEMA = "eval-task.v1"
ANSWER_TYPES = {"text", "integer", "number", "list", "claims", "unanswerable"}
EVIDENCE_GRANULARITIES = {"page", "span", "table", "region", "block", "mixed", "unknown"}
TASK_TYPES = {"generic", "simple_fact", "semantic", "exact_field", "table", "comparison", "multi_hop"}
SPLITS = {"train", "dev", "validation", "test", "blind"}
SOURCE_KEYS = {"dataset", "sample_id", "split", "dataset_version"}
DOCUMENT_KEYS = {"document_id", "sha256", "source_name", "source_path"}
ANSWER_KEYS = {
    "type", "value", "aliases", "unit", "absolute_tolerance", "relative_tolerance",
    "ordered", "required_claims",
}
CAPABILITY_KEYS = {"answer_scoring", "page_recall", "unit_recall", "human_review"}
POINTER_KEYS = {"document_id", "pages", "text_spans", "table_refs", "regions", "source_block_ids"}
TASK_KEYS = {
    "schema_version", "task_id", "source", "documents", "question", "history",
    "answer_spec", "evidence", "task_type", "complexity_tags", "should_reject",
    "evaluation_capabilities", "source_metadata",
}


def _object(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name}_requires_object")
    return value


def _fields(value: Mapping[str, Any], allowed: set[str], name: str) -> None:
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise ValueError(f"{name}_unknown_fields:{','.join(unknown)}")


def _text(value: Any, name: str, *, strip: bool = True) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name}_requires_nonempty_string")
    return value.strip() if strip else value


def _bool(value: Any, name: str) -> bool:
    if type(value) is not bool:
        raise ValueError(f"{name}_requires_boolean")
    return value


def _strings(value: Any, name: str, *, unique: bool = True) -> list[str]:
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{name}_requires_string_list")
    rows = [_text(item, f"{name}_item") for item in value]
    if unique and len(set(rows)) != len(rows):
        raise ValueError(f"{name}_must_be_unique")
    return rows


def _number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name}_requires_finite_number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name}_requires_finite_number")
    return result


def _nonnegative(value: Any, name: str) -> float:
    result = _number(value, name)
    if result < 0:
        raise ValueError(f"{name}_must_be_nonnegative")
    return result


def _pages(value: Any, name: str = "pages") -> list[int]:
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{name}_requires_positive_integer_list")
    pages = list(value)
    if any(type(page) is not int or page < 1 for page in pages):
        raise ValueError(f"{name}_requires_positive_integer_list")
    if len(set(pages)) != len(pages):
        raise ValueError(f"{name}_must_be_unique")
    return sorted(pages)


def _relative_path(value: Any, name: str) -> str:
    text = _text(value, name)
    path = PurePosixPath(text.replace("\\", "/"))
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError(f"{name}_requires_safe_relative_path")
    return path.as_posix()


def _source(value: Any) -> dict[str, Any]:
    value = _object(value, "source")
    _fields(value, SOURCE_KEYS, "source")
    missing = sorted(SOURCE_KEYS - set(value))
    if missing:
        raise ValueError(f"source_missing_fields:{','.join(missing)}")
    split = _text(value["split"], "source.split")
    if split not in SPLITS:
        raise ValueError("unsupported_source_split")
    return {
        "dataset": _text(value["dataset"], "source.dataset"),
        "sample_id": _text(value["sample_id"], "source.sample_id"),
        "split": split,
        "dataset_version": _text(value["dataset_version"], "source.dataset_version"),
    }


def _document(value: Any) -> dict[str, Any]:
    value = _object(value, "documents_item")
    _fields(value, DOCUMENT_KEYS, "documents_item")
    missing = sorted(DOCUMENT_KEYS - set(value))
    if missing:
        raise ValueError(f"documents_missing_fields:{','.join(missing)}")
    return {
        "document_id": _text(value["document_id"], "document_id"),
        "sha256": require_sha256(value["sha256"], "document_sha256"),
        "source_name": _text(value["source_name"], "source_name"),
        "source_path": _relative_path(value["source_path"], "source_path"),
    }


def _answer_spec(value: Any) -> dict[str, Any]:
    value = _object(value, "answer_spec")
    _fields(value, ANSWER_KEYS, "answer_spec")
    kind = _text(value.get("type"), "answer_spec.type")
    if kind not in ANSWER_TYPES:
        raise ValueError("unsupported_answer_type")
    raw = value.get("value")
    aliases = _strings(value.get("aliases", []), "answer_aliases")
    unit = value.get("unit", "")
    if not isinstance(unit, str):
        raise ValueError("answer_unit_requires_string")
    absolute = _nonnegative(value.get("absolute_tolerance", 0.0), "absolute_tolerance")
    relative = _nonnegative(value.get("relative_tolerance", 0.0), "relative_tolerance")
    ordered = _bool(value.get("ordered", False), "answer_ordered")
    claims = _strings(value.get("required_claims", []), "required_claims", unique=False)
    if kind == "text":
        raw = _text(raw, "answer_value")
    elif kind == "integer":
        if type(raw) is not int:
            raise ValueError("integer_answer_requires_integer")
    elif kind == "number":
        raw = _number(raw, "answer_value")
    elif kind == "list":
        if not isinstance(raw, list):
            raise ValueError("list_answer_requires_list")
        converted = []
        for item in raw:
            if isinstance(item, str):
                converted.append(_text(item, "answer_list_item"))
            elif type(item) is int:
                converted.append(item)
            else:
                converted.append(_number(item, "answer_list_item"))
        raw = converted
    elif kind == "claims":
        if raw is not None or not claims:
            raise ValueError("claims_answer_requires_null_value_and_required_claims")
    elif kind == "unanswerable":
        if raw is not None:
            raise ValueError("unanswerable_answer_requires_null_value")
    if kind in {"claims", "unanswerable"} and aliases:
        raise ValueError(f"{kind}_answer_forbids_aliases")
    return {
        "type": kind, "value": raw, "aliases": aliases, "unit": unit.strip(),
        "absolute_tolerance": absolute, "relative_tolerance": relative,
        "ordered": ordered, "required_claims": claims,
    }


def _history(value: Any) -> list[dict[str, str]]:
    if not isinstance(value, list):
        raise ValueError("history_requires_list")
    result = []
    for item in value:
        item = _object(item, "history_item")
        _fields(item, {"role", "content"}, "history_item")
        role = _text(item.get("role"), "history_role")
        if role not in {"user", "assistant"}:
            raise ValueError("unsupported_history_role")
        result.append({"role": role, "content": _text(item.get("content"), "history_content", strip=False)})
    return result


def _text_spans(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        raise ValueError("text_spans_requires_list")
    rows = []
    for item in value:
        item = _object(item, "text_span")
        _fields(item, {"start", "end", "text"}, "text_span")
        start, end = item.get("start"), item.get("end")
        if type(start) is not int or type(end) is not int or start < 0 or end <= start:
            raise ValueError("text_span_requires_valid_offsets")
        rows.append({"start": start, "end": end, "text": _text(item.get("text"), "text_span_text", strip=False)})
    return rows


def _regions(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        raise ValueError("regions_requires_list")
    rows = []
    for item in value:
        item = _object(item, "region")
        _fields(item, {"page_number", "bbox"}, "region")
        page = item.get("page_number")
        if type(page) is not int or page < 1:
            raise ValueError("region_requires_positive_page_number")
        bbox = item.get("bbox")
        if not isinstance(bbox, list) or len(bbox) != 4:
            raise ValueError("region_bbox_requires_four_numbers")
        rows.append({"page_number": page, "bbox": [_number(v, "region_bbox") for v in bbox]})
    return rows


def _table_refs(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        raise ValueError("table_refs_requires_list")
    rows = []
    for item in value:
        item = _object(item, "table_ref")
        _fields(item, {"table_id", "cells"}, "table_ref")
        cells = _strings(item.get("cells", []), "table_cells")
        rows.append({"table_id": _text(item.get("table_id"), "table_id"), "cells": cells})
    return rows


def _pointer(value: Any, document_ids: set[str], granularity: str) -> dict[str, Any]:
    value = _object(value, "evidence_alternative")
    _fields(value, POINTER_KEYS, "evidence_alternative")
    document_id = _text(value.get("document_id"), "evidence_document_id")
    if document_id not in document_ids:
        raise ValueError("evidence_document_outside_task_scope")
    pointer = {
        "document_id": document_id,
        "pages": _pages(value.get("pages", [])),
        "text_spans": _text_spans(value.get("text_spans", [])),
        "table_refs": _table_refs(value.get("table_refs", [])),
        "regions": _regions(value.get("regions", [])),
        "source_block_ids": _strings(value.get("source_block_ids", []), "source_block_ids"),
    }
    if not any(pointer[key] for key in POINTER_KEYS - {"document_id"}):
        raise ValueError("evidence_alternative_requires_location")
    if granularity == "page" and not pointer["pages"]:
        raise ValueError("page_evidence_requires_pages")
    if granularity == "block" and not pointer["source_block_ids"]:
        raise ValueError("block_evidence_requires_source_block_ids")
    return pointer


def _evidence(value: Any, document_ids: set[str]) -> dict[str, Any]:
    value = _object(value, "evidence")
    _fields(value, {"granularity", "groups"}, "evidence")
    granularity = _text(value.get("granularity"), "evidence_granularity")
    if granularity not in EVIDENCE_GRANULARITIES:
        raise ValueError("unsupported_evidence_granularity")
    raw_groups = value.get("groups")
    if not isinstance(raw_groups, list):
        raise ValueError("evidence_groups_requires_list")
    groups = []
    ids: set[str] = set()
    for raw in raw_groups:
        raw = _object(raw, "evidence_group")
        _fields(raw, {"group_id", "required", "depends_on", "alternatives"}, "evidence_group")
        group_id = _text(raw.get("group_id"), "evidence_group_id")
        if group_id in ids:
            raise ValueError("duplicate_evidence_group_id")
        ids.add(group_id)
        alternatives = raw.get("alternatives")
        if not isinstance(alternatives, list) or not alternatives:
            raise ValueError("evidence_group_requires_alternatives")
        groups.append({
            "group_id": group_id,
            "required": _bool(raw.get("required", True), "evidence_group_required"),
            "depends_on": _strings(raw.get("depends_on", []), "evidence_depends_on"),
            "alternatives": [_pointer(item, document_ids, granularity) for item in alternatives],
        })
    for group in groups:
        if any(parent not in ids for parent in group["depends_on"]):
            raise ValueError("evidence_group_dependency_unknown")
        if group["group_id"] in group["depends_on"]:
            raise ValueError("evidence_group_self_dependency")
    temporary: set[str] = set()
    permanent: set[str] = set()
    by_id = {group["group_id"]: group for group in groups}

    def visit(group_id: str) -> None:
        if group_id in permanent:
            return
        if group_id in temporary:
            raise ValueError("evidence_group_dependency_cycle")
        temporary.add(group_id)
        for parent in by_id[group_id]["depends_on"]:
            visit(parent)
        temporary.remove(group_id)
        permanent.add(group_id)

    for group_id in ids:
        visit(group_id)
    return {"granularity": granularity, "groups": groups}


def _capabilities(value: Any) -> dict[str, bool]:
    value = _object(value, "evaluation_capabilities")
    _fields(value, CAPABILITY_KEYS, "evaluation_capabilities")
    missing = sorted(CAPABILITY_KEYS - set(value))
    if missing:
        raise ValueError(f"evaluation_capabilities_missing_fields:{','.join(missing)}")
    return {key: _bool(value[key], f"capability_{key}") for key in sorted(CAPABILITY_KEYS)}


def validate_eval_task(value: Mapping[str, Any]) -> dict[str, Any]:
    value = _object(value, "eval_task")
    _fields(value, TASK_KEYS, "eval_task")
    if value.get("schema_version") != EVAL_TASK_SCHEMA:
        raise ValueError("unsupported_eval_task_schema")
    documents = [_document(item) for item in value.get("documents", [])]
    if not documents:
        raise ValueError("eval_task_requires_documents")
    document_ids = [item["document_id"] for item in documents]
    if len(set(document_ids)) != len(document_ids):
        raise ValueError("duplicate_task_document_id")
    answer = _answer_spec(value.get("answer_spec"))
    should_reject = _bool(value.get("should_reject"), "should_reject")
    if should_reject != (answer["type"] == "unanswerable"):
        raise ValueError("should_reject_must_match_unanswerable_answer")
    task_type = _text(value.get("task_type"), "task_type")
    if task_type not in TASK_TYPES:
        raise ValueError("unsupported_eval_task_type")
    evidence = _evidence(value.get("evidence"), set(document_ids))
    if should_reject and evidence["groups"]:
        raise ValueError("unanswerable_task_forbids_evidence_groups")
    capabilities = _capabilities(value.get("evaluation_capabilities"))
    has_pages = any(
        alternative["pages"]
        for group in evidence["groups"] for alternative in group["alternatives"]
    )
    if capabilities["page_recall"] and not has_pages:
        raise ValueError("page_recall_capability_requires_gold_pages")
    if has_pages and not capabilities["page_recall"]:
        raise ValueError("gold_pages_require_page_recall_capability")
    if capabilities["unit_recall"] and evidence["granularity"] not in {"block", "mixed"}:
        raise ValueError("unit_recall_requires_block_granularity")
    metadata = deepcopy(value.get("source_metadata", {}))
    if not isinstance(metadata, dict):
        raise ValueError("source_metadata_requires_object")
    try:
        json.dumps(metadata, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("source_metadata_requires_json_values") from exc
    return {
        "schema_version": EVAL_TASK_SCHEMA,
        "task_id": _text(value.get("task_id"), "task_id"),
        "source": _source(value.get("source")),
        "documents": documents,
        "question": _text(value.get("question"), "question", strip=False),
        "history": _history(value.get("history", [])),
        "answer_spec": answer,
        "evidence": evidence,
        "task_type": task_type,
        "complexity_tags": sorted(_strings(value.get("complexity_tags", []), "complexity_tags")),
        "should_reject": should_reject,
        "evaluation_capabilities": capabilities,
        "source_metadata": metadata,
    }


def validate_eval_tasks(rows: list[Mapping[str, Any]]) -> list[dict[str, Any]]:
    tasks = [validate_eval_task(row) for row in rows]
    ids = [task["task_id"] for task in tasks]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate_eval_task_id")
    return tasks
