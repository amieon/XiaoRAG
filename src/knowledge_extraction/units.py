"""把现有 structural-chunk 或 knowledge-unit 记录适配为提取输入。"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
import hashlib
from typing import Any, Mapping


@dataclass(slots=True)
class ExtractionUnit:
    unit_id: str
    document_id: str
    body_text: str
    context_prefix: str = ""
    parent_id: str | None = None
    child_ids: list[str] = field(default_factory=list)
    kind: str = "body"
    title_path: list[str] = field(default_factory=list)
    clause_path: list[str] = field(default_factory=list)
    source_refs: list[dict[str, Any]] = field(default_factory=list)
    source_content_hash: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    content_hash: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.unit_id, str) or not self.unit_id:
            raise ValueError("extraction_unit_id_required")
        if not isinstance(self.document_id, str) or not self.document_id:
            raise ValueError("extraction_unit_document_id_required")
        if not isinstance(self.body_text, str):
            raise ValueError("extraction_unit_body_text_requires_string")
        if not isinstance(self.context_prefix, str):
            raise ValueError("extraction_unit_context_prefix_requires_string")
        if self.parent_id is not None and (not isinstance(self.parent_id, str) or not self.parent_id):
            raise ValueError("extraction_unit_parent_id_requires_string")
        if not isinstance(self.child_ids, list) or any(not isinstance(item, str) or not item for item in self.child_ids):
            raise ValueError("extraction_unit_child_ids_require_string_list")
        if len(set(self.child_ids)) != len(self.child_ids):
            raise ValueError("extraction_unit_duplicate_child_ids")
        if not isinstance(self.kind, str) or not self.kind:
            raise ValueError("extraction_unit_kind_required")
        for name, value in (("title_path", self.title_path), ("clause_path", self.clause_path)):
            if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
                raise ValueError(f"extraction_unit_{name}_requires_string_list")
        if not isinstance(self.source_refs, list) or any(not isinstance(item, dict) for item in self.source_refs):
            raise ValueError("extraction_unit_source_refs_require_object_list")
        if not isinstance(self.metadata, dict):
            raise ValueError("extraction_unit_metadata_requires_object")
        if self.source_content_hash is not None and (not isinstance(self.source_content_hash, str) or not self.source_content_hash):
            raise ValueError("extraction_unit_source_content_hash_requires_string")
        self.child_ids = list(dict.fromkeys(self.child_ids))
        self.title_path = list(self.title_path)
        self.clause_path = list(self.clause_path)
        self.source_refs = deepcopy(self.source_refs)
        self.metadata = deepcopy(self.metadata)
        # 不信任上游声明的正文哈希；Evidence 永远绑定当前实际 body_text。
        self.content_hash = hashlib.sha256(self.body_text.encode("utf-8")).hexdigest()

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "ExtractionUnit":
        if not isinstance(value, Mapping):
            raise ValueError("extraction_unit_requires_object")
        unit_id = value.get("unit_id", value.get("chunk_id"))
        body = value.get("body_text", value.get("text"))
        metadata = deepcopy(value.get("metadata") or {})
        refs = deepcopy(value.get("source_refs") or [])
        # 旧 knowledge-units.jsonl 只有 block_ids；退化为块指针，不编造页框或字符位置。
        if not refs and isinstance(value.get("block_ids"), list):
            refs = [{"block_id": item} for item in value["block_ids"] if isinstance(item, str) and item]
        return cls(
            unit_id=unit_id, document_id=value.get("document_id"), body_text=body,
            context_prefix=value.get("context_prefix") or "",
            parent_id=value.get("parent_unit_id", value.get("parent_id")),
            child_ids=list(value.get("child_unit_ids", value.get("child_ids")) or []),
            kind=value.get("kind", value.get("unit_type", "body")),
            title_path=list(value.get("title_path", value.get("heading_path")) or []),
            clause_path=list(value.get("clause_path") or []),
            source_refs=refs, source_content_hash=value.get("source_content_hash"), metadata=metadata,
        )

    def extraction_payload(self) -> dict[str, Any]:
        """只给语义提取器必要上下文；source_refs 和完整 metadata 不发给模型。"""
        return {
            "document_id": self.document_id,
            "context_prefix": self.context_prefix,
            "title_path": self.title_path,
            "clause_path": self.clause_path,
            "kind": self.kind,
            "body_text": self.body_text,
        }
