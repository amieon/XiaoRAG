"""已发布 Fact／Evidence → 可独立实验的派生事实检索记录。

事实文本只用于 facts 模式的检索与回答对照；源知识单元、逐字 Evidence、权限和
质量状态必须同时存在。适配器复核原文区间，缺失或陈旧来源一律失败关闭。
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from typing import Any, Mapping, Sequence


FACT_SCHEMA = "retrieval-fact.v1"
EXTRACTION_SCHEMA = "knowledge-extraction.v1"
EVIDENCE_SOURCE = "facts"


def _required_text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name}_requires_nonempty_string")
    return value.strip()


def _json_value(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def render_fact_text(fact: Mapping[str, Any]) -> str:
    """确定性展开完整 Fact 字段；不调用 LLM，也不补写原事实没有的结论。"""
    fact_type = _required_text(fact.get("fact_type"), "fact_type")
    subject = _required_text(fact.get("subject"), "fact_subject")
    predicate = _required_text(fact.get("predicate"), "fact_predicate")
    lines = [f"事实类型：{fact_type}", f"主体：{subject}", f"谓词：{predicate}"]
    if fact.get("object_text") is not None:
        lines.append(f"客体：{_required_text(fact.get('object_text'), 'fact_object')}")
    elif fact.get("value_raw") is not None:
        lines.append(f"值：{_required_text(fact.get('value_raw'), 'fact_value_raw')}")
    elif fact.get("value_normalized") is not None:
        lines.append(f"值：{_json_value(fact['value_normalized'])}")
    if fact.get("value_unit") is not None:
        lines.append(f"单位：{_required_text(fact.get('value_unit'), 'fact_value_unit')}")
    qualifiers = fact.get("qualifiers", [])
    if not isinstance(qualifiers, list) or any(not isinstance(item, Mapping) for item in qualifiers):
        raise ValueError("fact_qualifiers_require_object_list")
    for qualifier in qualifiers:
        qualifier_type = _required_text(qualifier.get("type"), "qualifier_type")
        qualifier_text = _required_text(qualifier.get("text"), "qualifier_text")
        suffix = ""
        if qualifier.get("value") is not None:
            suffix = f"；值：{_json_value(qualifier['value'])}"
        lines.append(f"限定（{qualifier_type}）：{qualifier_text}{suffix}")
    return "\n".join(lines)


def _source_catalog(
    units: Sequence[Mapping[str, Any]], parents: Sequence[Mapping[str, Any]],
) -> dict[tuple[str, str], Mapping[str, Any]]:
    catalog: dict[tuple[str, str], Mapping[str, Any]] = {}
    entries = [
        *((unit, "source_chunk_id", "retrieval-unit.v1") for unit in units),
        *((parent, "source_parent_id", "retrieval-parent.v1") for parent in parents),
    ]
    for record, source_key, schema in entries:
        if not isinstance(record, Mapping) or record.get("schema_version") != schema:
            raise ValueError(f"fact_source_requires_{schema}")
        source_id = _required_text(record.get(source_key), f"source_{source_key}")
        document_id = _required_text(record.get("document_id"), "source_document_id")
        key = (document_id, source_id)
        if key in catalog:
            raise ValueError("fact_source_unit_ids_must_be_unique")
        body = record.get("body_text")
        if not isinstance(body, str) or not body.strip():
            raise ValueError("fact_source_body_text_must_be_nonempty")
        if not isinstance(record.get("security"), Mapping):
            raise ValueError("fact_source_security_required")
        catalog[key] = record
    return catalog


def _evidence_catalog(rows: Sequence[Mapping[str, Any]]) -> dict[str, Mapping[str, Any]]:
    result = {}
    for row in rows:
        if not isinstance(row, Mapping) or row.get("schema_version") != EXTRACTION_SCHEMA:
            raise ValueError("fact_evidence_requires_knowledge-extraction.v1")
        evidence_id = _required_text(row.get("evidence_id"), "evidence_id")
        if evidence_id in result:
            raise ValueError("fact_evidence_ids_must_be_unique")
        result[evidence_id] = row
    return result


def _validate_evidence(
    evidence: Mapping[str, Any], *, fact: Mapping[str, Any], source_id: str,
    source: Mapping[str, Any], source_body_hash: str,
) -> None:
    if evidence.get("document_id") != fact.get("document_id") or evidence.get("unit_id") != source_id:
        raise ValueError("fact_evidence_source_identity_mismatch")
    if evidence.get("unit_content_hash") != source_body_hash:
        raise ValueError("fact_evidence_source_content_hash_stale")
    quote = _required_text(evidence.get("quote"), "evidence_quote")
    start, end = evidence.get("body_start"), evidence.get("body_end")
    if type(start) is not int or type(end) is not int or start < 0 or end <= start:
        raise ValueError("fact_evidence_body_range_invalid")
    body = source["body_text"]
    if end > len(body) or body[start:end] != quote:
        raise ValueError("fact_evidence_quote_does_not_match_source_unit")
    refs = evidence.get("source_refs")
    if not isinstance(refs, list) or not refs or any(not isinstance(ref, Mapping) for ref in refs):
        raise ValueError("fact_evidence_source_refs_required")


def adapt_facts(
    facts: Sequence[Mapping[str, Any]], evidence_rows: Sequence[Mapping[str, Any]],
    source_units: Sequence[Mapping[str, Any]], source_parents: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """生成 facts 模式索引输入；任何一条事实缺源都拒绝整个导出。"""
    sources = _source_catalog(source_units, source_parents)
    evidence_by_id = _evidence_catalog(evidence_rows)
    result = []
    fact_ids = set()
    for fact in facts:
        if not isinstance(fact, Mapping) or fact.get("schema_version") != EXTRACTION_SCHEMA:
            raise ValueError("fact_requires_knowledge-extraction.v1")
        fact_id = _required_text(fact.get("fact_id"), "fact_id")
        if fact_id in fact_ids:
            raise ValueError("fact_ids_must_be_unique")
        fact_ids.add(fact_id)
        document_id = _required_text(fact.get("document_id"), "fact_document_id")
        if fact.get("status") != "source_verified":
            raise ValueError("fact_retrieval_requires_source_verified_status")
        source_ids = fact.get("source_unit_ids")
        evidence_ids = fact.get("evidence_ids")
        if not isinstance(source_ids, list) or len(source_ids) != 1 or not isinstance(source_ids[0], str):
            raise ValueError("fact_retrieval_requires_exactly_one_source_unit")
        if not isinstance(evidence_ids, list) or not evidence_ids or any(
            not isinstance(item, str) or not item for item in evidence_ids
        ) or len(set(evidence_ids)) != len(evidence_ids):
            raise ValueError("fact_retrieval_requires_unique_evidence_ids")
        source_id = source_ids[0]
        source = sources.get((document_id, source_id))
        if source is None:
            raise ValueError("fact_source_unit_missing_from_retrieval_snapshot")
        source_body = source["body_text"]
        source_body_hash = hashlib.sha256(source_body.encode("utf-8")).hexdigest()
        bound_evidence = []
        refs = []
        ref_keys = set()
        for evidence_id in evidence_ids:
            evidence = evidence_by_id.get(evidence_id)
            if evidence is None:
                raise ValueError("fact_evidence_missing_from_extraction_snapshot")
            _validate_evidence(
                evidence, fact=fact, source_id=source_id, source=source,
                source_body_hash=source_body_hash,
            )
            bound_evidence.append(deepcopy(dict(evidence)))
            for ref in evidence["source_refs"]:
                key = json.dumps(ref, ensure_ascii=False, sort_keys=True, allow_nan=False)
                if key not in ref_keys:
                    refs.append(deepcopy(dict(ref)))
                    ref_keys.add(key)
        fact_text = render_fact_text(fact)
        context = source.get("context_prefix", "")
        if not isinstance(context, str):
            raise ValueError("fact_source_context_prefix_requires_string")
        embedding_text = context + ("\n\n" if context else "") + fact_text
        source_pages = source.get("page_numbers", [])
        evidence_pages = [
            ref.get("page_number") for ref in refs
            if type(ref.get("page_number")) is int and ref.get("page_number") > 0
        ]
        pages = sorted(set(evidence_pages or source_pages))
        if not pages:
            raise ValueError("fact_retrieval_source_page_missing")
        is_parent = source.get("schema_version") == "retrieval-parent.v1"
        source_unit_id = source.get("parent_id") if is_parent else source.get("unit_id")
        parent_id = source.get("parent_id")
        if not isinstance(source_unit_id, str) or not source_unit_id or not isinstance(parent_id, str) or not parent_id:
            raise ValueError("fact_source_parent_identity_missing")
        result.append({
            "schema_version": FACT_SCHEMA,
            "unit_id": fact_id,
            "fact_id": fact_id,
            "document_id": document_id,
            "parent_id": parent_id,
            "source_unit_id": source_unit_id,
            "source_chunk_id": source_id,
            "source_unit_content_hash": source_body_hash,
            "embedding_text": embedding_text,
            "body_text": fact_text,
            "context_prefix": context,
            "title_path": deepcopy(source.get("title_path") or []),
            "clause_path": deepcopy(source.get("clause_path") or []),
            "kind": "fact",
            "fact_type": fact.get("fact_type"),
            "subject": fact.get("subject"),
            "predicate": fact.get("predicate"),
            "object_text": fact.get("object_text"),
            "value_raw": fact.get("value_raw"),
            "value_normalized": deepcopy(fact.get("value_normalized")),
            "value_unit": fact.get("value_unit"),
            "qualifiers": deepcopy(fact.get("qualifiers") or []),
            "extractor_id": _required_text(fact.get("extractor_id"), "fact_extractor_id"),
            "profile_id": _required_text(fact.get("profile_id"), "fact_profile_id"),
            "status": fact.get("status"),
            "derivation": "derived_fact_text_not_original_body",
            "source_evidence_ids": list(evidence_ids),
            "source_evidence": bound_evidence,
            "source_refs": refs,
            "native_refs": deepcopy(source.get("native_refs") or []),
            "page_numbers": pages,
            "security": deepcopy(source["security"]),
            "asset_refs": [],
            "content_kinds": deepcopy(source.get("content_kinds") or []),
            "quality_status": source.get("quality_status", "unknown"),
            "quality": deepcopy(source.get("quality", {"status": source.get("quality_status", "unknown")})),
            "provenance": {
                "source_producer": (source.get("provenance") or {}).get("producer"),
                "extractor_id": fact.get("extractor_id"),
                "profile_id": fact.get("profile_id"),
            },
            "content_hash": hashlib.sha256(embedding_text.encode("utf-8")).hexdigest(),
        })
    result.sort(key=lambda row: row["unit_id"])
    return result
