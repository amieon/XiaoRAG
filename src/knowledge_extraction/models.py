"""文档类型无关的 Fact／Relation／Evidence 数据模型。

事实和语义关系是知识单元上的派生记录，不是新的文本块。模型候选只携带
原文 quote；字符位置、来源块和 Evidence ID 均由程序校验后生成。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
from typing import Any, Mapping


SCHEMA_VERSION = "knowledge-extraction.v1"
OPEN_GENERIC_PROFILE = "open-generic-v1"
FACT_TYPES = {"attribute", "event", "state"}
SOURCE_VERIFIED = "source_verified"
DETERMINISTIC = "deterministic"


def _text(value: Any, *, name: str, allow_empty: bool = False) -> str:
    if not isinstance(value, str) or (not allow_empty and not value.strip()):
        raise ValueError(f"{name}_requires_nonempty_string" if not allow_empty else f"{name}_requires_string")
    return value


def _optional_text(value: Any, *, name: str) -> str | None:
    if value is None:
        return None
    return _text(value, name=name)


def _string_list(value: Any, *, name: str) -> list[str]:
    if not isinstance(value, list):
        raise ValueError(f"{name}_requires_list")
    return [_text(item, name=f"{name}_item") for item in value]


def _mapping_list(value: Any, *, name: str) -> list[dict[str, Any]]:
    if not isinstance(value, list) or any(not isinstance(item, dict) for item in value):
        raise ValueError(f"{name}_requires_object_list")
    return [dict(item) for item in value]


def _normalized_value(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    raise ValueError("value_normalized_requires_finite_scalar")


def _check_keys(value: Mapping[str, Any], allowed: set[str], *, name: str) -> None:
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise ValueError(f"{name}_unknown_fields:{','.join(unknown)}")


def stable_id(prefix: str, value: Mapping[str, Any]) -> str:
    canonical = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return prefix + hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]


@dataclass(slots=True)
class Qualifier:
    """保留条件、时间、范围、例外等限定；type 不绑定任何领域枚举。"""

    type: str
    text: str
    value: Any = None

    def __post_init__(self) -> None:
        self.type = _text(self.type, name="qualifier.type")
        self.text = _text(self.text, name="qualifier.text")
        if self.value is not None:
            json.dumps(self.value, ensure_ascii=False, allow_nan=False)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "Qualifier":
        if not isinstance(value, Mapping):
            raise ValueError("qualifier_requires_object")
        _check_keys(value, {"type", "text", "value"}, name="qualifier")
        return cls(type=value.get("type"), text=value.get("text"), value=value.get("value"))


@dataclass(slots=True)
class FactCandidate:
    fact_type: str
    subject: str
    predicate: str
    object_text: str | None = None
    value_raw: str | None = None
    value_normalized: str | int | float | bool | None = None
    value_unit: str | None = None
    qualifiers: list[Qualifier] = field(default_factory=list)
    evidence_quotes: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.fact_type = _text(self.fact_type, name="fact_type")
        if self.fact_type not in FACT_TYPES:
            raise ValueError(f"unsupported_fact_type:{self.fact_type}")
        self.subject = _text(self.subject, name="subject")
        self.predicate = _text(self.predicate, name="predicate")
        self.object_text = _optional_text(self.object_text, name="object")
        self.value_raw = _optional_text(self.value_raw, name="value_raw")
        self.value_normalized = _normalized_value(self.value_normalized)
        self.value_unit = _optional_text(self.value_unit, name="value_unit")
        if self.fact_type == "attribute" and self.object_text is None and self.value_raw is None and self.value_normalized is None:
            raise ValueError("attribute_fact_requires_object_or_value")
        if not isinstance(self.qualifiers, list) or any(not isinstance(item, Qualifier) for item in self.qualifiers):
            raise ValueError("fact_qualifiers_require_qualifier_list")
        self.evidence_quotes = _string_list(self.evidence_quotes, name="fact_evidence_quotes")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "FactCandidate":
        if not isinstance(value, Mapping):
            raise ValueError("fact_requires_object")
        allowed = {
            "fact_type", "subject", "predicate", "object", "value_raw",
            "value_normalized", "value_unit", "qualifiers", "evidence_quotes",
        }
        _check_keys(value, allowed, name="fact")
        qualifiers = value.get("qualifiers", [])
        if not isinstance(qualifiers, list):
            raise ValueError("fact_qualifiers_require_list")
        return cls(
            fact_type=value.get("fact_type"), subject=value.get("subject"), predicate=value.get("predicate"),
            object_text=value.get("object"), value_raw=value.get("value_raw"),
            value_normalized=value.get("value_normalized"), value_unit=value.get("value_unit"),
            qualifiers=[Qualifier.from_dict(item) for item in qualifiers],
            evidence_quotes=value.get("evidence_quotes", []),
        )


@dataclass(slots=True)
class RelationCandidate:
    relation_type: str
    source_text: str
    target_text: str
    qualifiers: list[Qualifier] = field(default_factory=list)
    evidence_quotes: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.relation_type = _text(self.relation_type, name="relation_type")
        self.source_text = _text(self.source_text, name="relation.source_text")
        self.target_text = _text(self.target_text, name="relation.target_text")
        if not isinstance(self.qualifiers, list) or any(not isinstance(item, Qualifier) for item in self.qualifiers):
            raise ValueError("relation_qualifiers_require_qualifier_list")
        self.evidence_quotes = _string_list(self.evidence_quotes, name="relation_evidence_quotes")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "RelationCandidate":
        if not isinstance(value, Mapping):
            raise ValueError("relation_candidate_requires_object")
        _check_keys(value, {"relation_type", "source_text", "target_text", "qualifiers", "evidence_quotes"}, name="relation_candidate")
        qualifiers = value.get("qualifiers", [])
        if not isinstance(qualifiers, list):
            raise ValueError("relation_qualifiers_require_list")
        return cls(
            relation_type=value.get("relation_type"), source_text=value.get("source_text"),
            target_text=value.get("target_text"),
            qualifiers=[Qualifier.from_dict(item) for item in qualifiers],
            evidence_quotes=value.get("evidence_quotes", []),
        )


CONTEXT_DIRECTIONS = {"next", "prev", "both"}


@dataclass(slots=True)
class ContextRequest:
    """提取器认为当前单元被切断时，向程序申请相邻单元的上下文。"""

    direction: str
    reason: str

    def __post_init__(self) -> None:
        if self.direction not in CONTEXT_DIRECTIONS:
            raise ValueError("context_request_direction_must_be_next_prev_or_both")
        self.reason = _text(self.reason, name="context_request.reason")

    def to_dict(self) -> dict[str, Any]:
        return {"direction": self.direction, "reason": self.reason}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "ContextRequest":
        if not isinstance(value, Mapping):
            raise ValueError("context_request_requires_object")
        _check_keys(value, {"direction", "reason"}, name="context_request")
        return cls(direction=value.get("direction"), reason=value.get("reason"))


@dataclass(slots=True)
class ExtractionCandidates:
    facts: list[FactCandidate] = field(default_factory=list)
    relations: list[RelationCandidate] = field(default_factory=list)
    need_context: ContextRequest | None = None

    def __post_init__(self) -> None:
        if any(not isinstance(item, FactCandidate) for item in self.facts):
            raise ValueError("facts_require_fact_candidate_list")
        if any(not isinstance(item, RelationCandidate) for item in self.relations):
            raise ValueError("relations_require_relation_candidate_list")
        if self.need_context is not None and not isinstance(self.need_context, ContextRequest):
            raise ValueError("need_context_requires_context_request")

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "facts": [item.to_dict() for item in self.facts],
            "relations": [item.to_dict() for item in self.relations],
        }
        if self.need_context is not None:
            payload["need_context"] = self.need_context.to_dict()
        return payload

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "ExtractionCandidates":
        if not isinstance(value, Mapping):
            raise ValueError("model_json_requires_object")
        _check_keys(value, {"facts", "relations", "need_context"}, name="model_json")
        if "facts" not in value or "relations" not in value:
            raise ValueError("model_json_requires_facts_and_relations_arrays")
        facts, relations = value["facts"], value["relations"]
        if not isinstance(facts, list) or not isinstance(relations, list):
            raise ValueError("model_json_requires_facts_and_relations_arrays")
        request = value.get("need_context")
        return cls(
            facts=[FactCandidate.from_dict(item) for item in facts],
            relations=[RelationCandidate.from_dict(item) for item in relations],
            need_context=None if request is None else ContextRequest.from_dict(request),
        )


@dataclass(slots=True)
class Evidence:
    evidence_id: str
    document_id: str
    unit_id: str
    unit_content_hash: str
    quote: str
    body_start: int
    body_end: int
    source_refs: list[dict[str, Any]]
    verification: str = "exact_unit_body_match"
    mapping: str = "unit_source_refs"

    def __post_init__(self) -> None:
        for name in ("evidence_id", "document_id", "unit_id", "unit_content_hash", "quote", "verification", "mapping"):
            _text(getattr(self, name), name=f"evidence.{name}")
        if type(self.body_start) is not int or type(self.body_end) is not int or self.body_start < 0 or self.body_end <= self.body_start:
            raise ValueError("evidence_requires_valid_body_range")
        self.source_refs = _mapping_list(self.source_refs, name="evidence.source_refs")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class Fact:
    fact_id: str
    document_id: str
    candidate: FactCandidate
    source_unit_ids: list[str]
    evidence_ids: list[str]
    extractor_id: str
    profile_id: str
    status: str = SOURCE_VERIFIED

    def __post_init__(self) -> None:
        for name in ("fact_id", "document_id", "extractor_id", "profile_id", "status"):
            _text(getattr(self, name), name=f"fact.{name}")
        if not isinstance(self.candidate, FactCandidate):
            raise ValueError("fact.candidate_requires_fact_candidate")
        self.source_unit_ids = _string_list(self.source_unit_ids, name="fact.source_unit_ids")
        self.evidence_ids = _string_list(self.evidence_ids, name="fact.evidence_ids")
        if not self.source_unit_ids or not self.evidence_ids:
            raise ValueError("published_fact_requires_source_unit_and_evidence")

    def to_dict(self) -> dict[str, Any]:
        return {
            "fact_id": self.fact_id, "document_id": self.document_id,
            **self.candidate.to_dict(), "source_unit_ids": list(self.source_unit_ids),
            "evidence_ids": list(self.evidence_ids), "extractor_id": self.extractor_id,
            "profile_id": self.profile_id, "status": self.status,
        }


@dataclass(slots=True)
class Relation:
    """同时表示语义关系和结构关系；结构端点使用 ID，开放语义端点保留表面文本。"""

    relation_id: str
    document_id: str
    relation_type: str
    source_id: str | None = None
    target_id: str | None = None
    source_text: str | None = None
    target_text: str | None = None
    qualifiers: list[Qualifier] = field(default_factory=list)
    source_unit_ids: list[str] = field(default_factory=list)
    evidence_ids: list[str] = field(default_factory=list)
    origin: str = "model"
    derivation: str | None = None
    status: str = SOURCE_VERIFIED
    extractor_id: str | None = None
    profile_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("relation_id", "document_id", "relation_type", "origin", "status"):
            _text(getattr(self, name), name=f"relation.{name}")
        self.source_id = _optional_text(self.source_id, name="relation.source_id")
        self.target_id = _optional_text(self.target_id, name="relation.target_id")
        self.source_text = _optional_text(self.source_text, name="relation.source_text")
        self.target_text = _optional_text(self.target_text, name="relation.target_text")
        if self.source_id is None and self.source_text is None:
            raise ValueError("relation_requires_source_id_or_text")
        if self.target_id is None and self.target_text is None:
            raise ValueError("relation_requires_target_id_or_text")
        if not isinstance(self.qualifiers, list) or any(not isinstance(item, Qualifier) for item in self.qualifiers):
            raise ValueError("relation_qualifiers_require_qualifier_list")
        self.source_unit_ids = _string_list(self.source_unit_ids, name="relation.source_unit_ids")
        self.evidence_ids = _string_list(self.evidence_ids, name="relation.evidence_ids")
        if self.origin == "model" and not self.evidence_ids:
            raise ValueError("model_relation_requires_evidence")
        if not isinstance(self.metadata, dict):
            raise ValueError("relation.metadata_requires_object")
        json.dumps(self.metadata, ensure_ascii=False, allow_nan=False)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
