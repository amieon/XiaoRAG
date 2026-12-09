"""证据冲突检测。

只报告可核验的显式冲突：结构化事实字段，或原文中的显式"键：值"行。
不从自由文本推断语义矛盾，也不替调用方静默选择其中一个值；冲突值全部保留，
并标记需要核对版本或生效时间。
"""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from typing import Any, Iterable, Mapping


CONFLICT_SCHEMA = "evidence-conflict.v1"
CONFLICT_POLICY = "retain_all_values_no_silent_selection"
CONFLICT_LIMITATIONS = (
    "semantic_contradictions_between_free_text_are_not_inferred;"
    "explicit_key_value_candidates_require_manual_review"
)
DETECTION_FACTS = "structured_fact_fields_and_explicit_key_value_lines"
DETECTION_UNITS = "explicit_key_value_lines_only"

# 整行必须是显式键值行；键不含标点且长度受限，避免把普通句子当成属性行。
_KV_LINE = re.compile(
    r"^\s*([^\s:：=＝,，。；;、()（）\[\]【】]{2,20})\s*[:：]\s*(.{1,60}?)\s*$"
)
_KV_STOP_KEYS = {
    "注", "注1", "注2", "说明", "备注", "例如", "注意", "提示", "包括", "其中",
    "如下", "总结", "小结", "附录", "来源", "引用", "事实类型", "主体", "谓词",
    "客体", "值", "单位", "限定",
}
_TRAILING_PUNCTUATION = "。；;，,、.！!？?：:　 "


def _normalize(value: Any) -> str:
    """比较用的规范化：NFKC、大小写折叠、空白与句末标点归一。"""
    if not isinstance(value, str):
        return ""
    text = unicodedata.normalize("NFKC", value).casefold()
    text = re.sub(r"\s+", " ", text).strip()
    return text.strip(_TRAILING_PUNCTUATION).strip()


def _pages(row: Mapping[str, Any]) -> list[int]:
    return sorted({
        page for page in row.get("page_numbers") or []
        if type(page) is int and page > 0
    })


def _fact_value(row: Mapping[str, Any]) -> str | None:
    for field in ("value_raw", "object_text"):
        value = row.get(field)
        if isinstance(value, str) and value.strip():
            return value.strip()
    normalized = row.get("value_normalized")
    if normalized is not None:
        return json.dumps(normalized, ensure_ascii=False, sort_keys=True, allow_nan=False)
    return None


def _record(
    conflict_type: str, detection: str, subject: str, predicate: str,
    by_value: Mapping[str, list[dict[str, Any]]], confidence: str,
) -> dict[str, Any]:
    values: list[dict[str, Any]] = []
    all_evidence: set[str] = set()
    all_documents: set[str] = set()
    for normalized, entries in sorted(by_value.items()):
        ordered = sorted(entries, key=lambda item: item["row"]["evidence_id"])
        evidence_ids = sorted({item["row"]["evidence_id"] for item in ordered})
        document_ids = sorted({
            item["row"].get("document_id") for item in ordered
            if isinstance(item["row"].get("document_id"), str)
        })
        pages = sorted({page for item in ordered for page in _pages(item["row"])})
        qualities = sorted({
            str(item["row"].get("quality_status", "unknown")) for item in ordered
        })
        values.append({
            "value": ordered[0]["display"],
            "normalized": normalized,
            "occurrence_count": len(ordered),
            "evidence_ids": evidence_ids,
            "document_ids": document_ids,
            "page_numbers": pages,
            "quality_status": qualities,
        })
        all_evidence.update(evidence_ids)
        all_documents.update(document_ids)
    payload = json.dumps({
        "type": conflict_type, "subject": subject, "predicate": predicate,
        "values": [item["normalized"] for item in values],
        "evidence_ids": sorted(all_evidence),
    }, ensure_ascii=False, sort_keys=True)
    return {
        "schema_version": CONFLICT_SCHEMA,
        "conflict_id": "cf_" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24],
        "type": conflict_type,
        "detection": detection,
        "confidence": confidence,
        "subject": subject,
        "predicate": predicate,
        "distinct_value_count": len(values),
        "values": values,
        "evidence_ids": sorted(all_evidence),
        "document_ids": sorted(all_documents),
        "resolution": "not_resolved_retain_all_values",
        "review": "requires_version_or_effective_time_check",
    }


def _fact_conflicts(rows: list[Mapping[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], dict[str, list[dict[str, Any]]]] = {}
    for row in rows:
        if row.get("record_type") != "fact":
            continue
        subject = _normalize(row.get("subject"))
        predicate = _normalize(row.get("predicate"))
        if not subject or not predicate:
            continue
        display = _fact_value(row)
        if display is None:
            continue
        normalized = _normalize(display)
        if not normalized:
            continue
        groups.setdefault((subject, predicate), {}).setdefault(normalized, []).append(
            {"row": row, "display": display}
        )
    conflicts = []
    for (subject, predicate), by_value in sorted(groups.items()):
        if len(by_value) < 2:
            continue
        conflicts.append(_record(
            "fact_value_conflict", "structured_fact_fields", subject, predicate,
            by_value, "deterministic",
        ))
    return conflicts


def _key_value_conflicts(rows: list[Mapping[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for row in rows:
        if row.get("record_type") not in ("text", "asset"):
            continue
        if row.get("evidence_origin", "original_document_text") != "original_document_text":
            continue
        text = row.get("body_text")
        if not isinstance(text, str) or not text.strip():
            continue
        for line in text.splitlines():
            match = _KV_LINE.match(line)
            if not match:
                continue
            key = _normalize(match.group(1))
            if not key or key in _KV_STOP_KEYS or key.isdigit():
                continue
            display = match.group(2).strip()
            normalized = _normalize(display)
            if not normalized:
                continue
            groups.setdefault(key, {}).setdefault(normalized, []).append(
                {"row": row, "display": display}
            )
    conflicts = []
    for key, by_value in sorted(groups.items()):
        if len(by_value) < 2:
            continue
        evidence_ids = {
            item["row"]["evidence_id"] for entries in by_value.values() for item in entries
        }
        # 同一单元内重复出现的键更可能是枚举列表，不当作冲突。
        if len(evidence_ids) < 2:
            continue
        conflicts.append(_record(
            "explicit_key_value_conflict", "explicit_key_value_lines", key, "",
            by_value, "candidate",
        ))
    return conflicts


def detect_conflicts(
    evidence_rows: Iterable[Mapping[str, Any]], *, evidence_source: str = "knowledge_units",
) -> dict[str, Any]:
    """对已保留证据做确定性冲突检测；不修改输入，也不丢弃任何证据。"""
    rows = [
        row for row in evidence_rows
        if isinstance(row, Mapping) and isinstance(row.get("evidence_id"), str)
        and row["evidence_id"]
    ]
    conflicts: list[dict[str, Any]] = []
    # 按证据行自身类型判断来源：routed 模式下两种来源会同时出现。
    conflicts.extend(_fact_conflicts(rows))
    conflicts.extend(_key_value_conflicts(rows))
    conflicts.sort(key=lambda item: (
        item["type"], item["subject"], item["predicate"], item["conflict_id"],
    ))
    has_fact = any(row.get("record_type") == "fact" for row in rows)
    return {
        "conflicts": conflicts,
        "conflict_detection": DETECTION_FACTS if has_fact else DETECTION_UNITS,
        "conflict_policy": CONFLICT_POLICY,
        "conflict_limitations": CONFLICT_LIMITATIONS,
    }
