"""由显式指针、顺序和唯一编号引用生成确定性结构关系。

这里不根据相似文本猜跨页延续，也不根据“最近图片”猜题注归属。
"""
from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Iterable

from .evidence import EvidenceBinder
from .models import DETERMINISTIC, Evidence, Relation, SOURCE_VERIFIED, stable_id
from .units import ExtractionUnit


CONTINUATIONS = {"paragraph_continuation", "table_continuation", "cross_page_table"}
EXPLICIT_IR_TYPES = CONTINUATIONS | {"contains", "adjacent", "references", "caption_of"}
ACCEPTED = {"accept", "accepted"}
_CAPTION = re.compile(
    r"^\s*(?P<kind>图|表|Figure|Fig\.|Table)\s*(?P<number>[A-Za-z0-9]+(?:[.\-][A-Za-z0-9]+)*)",
    re.IGNORECASE,
)
_REFERENCE = re.compile(
    r"(?P<kind>图|表|Figure|Fig\.|Table)\s*(?P<number>[A-Za-z0-9]+(?:[.\-][A-Za-z0-9]+)*)",
    re.IGNORECASE,
)


@dataclass(slots=True)
class StructuralResult:
    relations: list[Relation] = field(default_factory=list)
    evidence: list[Evidence] = field(default_factory=list)
    diagnostics: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "relations": [item.to_dict() for item in self.relations],
            "evidence": [item.to_dict() for item in self.evidence],
            "diagnostics": self.diagnostics,
        }


def _label(kind: str, number: str) -> str:
    folded = kind.casefold()
    canonical = "figure" if folded in {"图", "figure", "fig."} else "table"
    return f"{canonical}:{number.casefold()}"


def _is_caption(unit: ExtractionUnit) -> bool:
    kinds = unit.metadata.get("block_kinds", [])
    return unit.kind == "caption" or isinstance(kinds, list) and "caption" in kinds


def _accepted_ir_relation(raw: dict[str, Any], *, continuation: bool) -> bool:
    metadata = raw.get("metadata") if isinstance(raw.get("metadata"), dict) else {}
    flags = [value for value in (raw.get("accepted"), metadata.get("accepted")) if type(value) is bool]
    statuses = [
        str(value).strip().casefold()
        for value in (raw.get("decision"), raw.get("status"), metadata.get("decision"), metadata.get("status"))
        if value is not None
    ]
    if False in flags or any(value not in ACCEPTED for value in statuses):
        return False
    if continuation:
        return True in flags or bool(statuses)
    return True


def _relation(
    document_id: str,
    relation_type: str,
    source_id: str,
    target_id: str,
    *,
    derivation: str,
    source_unit_ids: Iterable[str] = (),
    evidence_ids: Iterable[str] = (),
    origin: str = DETERMINISTIC,
    status: str = DETERMINISTIC,
) -> Relation:
    evidence_ids = list(dict.fromkeys(evidence_ids))
    source_unit_ids = list(dict.fromkeys(source_unit_ids))
    relation_id = stable_id("rel_", {
        "document_id": document_id, "relation_type": relation_type,
        "source_id": source_id, "target_id": target_id, "derivation": derivation,
        "source_unit_ids": source_unit_ids, "evidence_ids": evidence_ids,
    })
    return Relation(
        relation_id=relation_id, document_id=document_id, relation_type=relation_type,
        source_id=source_id, target_id=target_id, source_unit_ids=source_unit_ids,
        evidence_ids=evidence_ids, origin=origin, derivation=derivation, status=status,
    )


def build_structural_relations(
    units: Iterable[ExtractionUnit],
    document_ir: dict[str, Any] | None = None,
    *,
    include_numbered_references: bool = True,
) -> StructuralResult:
    units = list(units)
    result = StructuralResult()
    by_id = {unit.unit_id: unit for unit in units}
    if len(by_id) != len(units):
        raise ValueError("structural_relations_require_unique_unit_ids")
    document_ids = {unit.document_id for unit in units}
    if len(document_ids) > 1:
        raise ValueError("structural_relations_require_one_document")
    document_id = next(iter(document_ids), "")
    seen: set[tuple[str, str, str]] = set()

    def add(relation: Relation) -> None:
        key = (relation.relation_type, relation.source_id or "", relation.target_id or "")
        if key not in seen:
            result.relations.append(relation)
            seen.add(key)

    for unit in units:
        if unit.parent_id is None:
            continue
        parent = by_id.get(unit.parent_id)
        if parent is None:
            result.diagnostics.append({"type": "missing_parent", "unit_id": unit.unit_id, "parent_id": unit.parent_id})
            continue
        if parent.child_ids and unit.unit_id not in parent.child_ids:
            result.diagnostics.append({"type": "parent_child_pointer_mismatch", "unit_id": unit.unit_id, "parent_id": unit.parent_id})
            continue
        add(_relation(
            document_id, "contains", parent.unit_id, unit.unit_id,
            derivation="unit.parent_id", source_unit_ids=[parent.unit_id, unit.unit_id],
        ))

    children_by_parent: dict[str, list[ExtractionUnit]] = {}
    input_position = {unit.unit_id: index for index, unit in enumerate(units)}
    for unit in units:
        if unit.parent_id in by_id:
            children_by_parent.setdefault(unit.parent_id, []).append(unit)
    for parent_id, children in children_by_parent.items():
        if by_id[parent_id].child_ids:
            rank = {child_id: index for index, child_id in enumerate(by_id[parent_id].child_ids)}
            children.sort(key=lambda item: (rank.get(item.unit_id, len(rank)), input_position[item.unit_id]))
        for left, right in zip(children, children[1:]):
            add(_relation(
                document_id, "adjacent", left.unit_id, right.unit_id,
                derivation="same_parent_declared_or_input_order",
                source_unit_ids=[left.unit_id, right.unit_id],
            ))

    # parent 是 child 的聚合视图，与 child 共享 source_refs。块指针必须落到
    # 最具体的叶子单元，否则同一图片会同时映射到 parent/child 而被误判为歧义。
    # 显式 chunk/unit ID 仍可直接引用 parent；这里只规范化原始块 ID 的映射。
    semantic_units = [unit for unit in units if not unit.child_ids]
    block_units: dict[str, set[str]] = {}
    for unit in semantic_units:
        for ref in unit.source_refs:
            block_id = ref.get("block_id")
            if isinstance(block_id, str):
                block_units.setdefault(block_id, set()).add(unit.unit_id)

    def metadata_scopes(unit: ExtractionUnit) -> list[dict[str, Any]]:
        scopes = [unit.metadata]
        entries = unit.metadata.get("block_metadata", [])
        if isinstance(entries, list):
            scopes.extend(
                entry["metadata"] for entry in entries
                if isinstance(entry, dict) and isinstance(entry.get("metadata"), dict)
            )
        return scopes

    def resolve_unit(value: Any) -> str | None:
        if not isinstance(value, str) or not value:
            return None
        if value in by_id:
            return value
        matches = sorted(block_units.get(value, set()))
        return matches[0] if len(matches) == 1 else None

    # 显式 caption_of/target_id 或目标侧 caption_ids 才可建立题注归属。
    # structural-chunk.v1 将这些指针保存在逐块 block_metadata 中；块指针只有在
    # 能唯一定位到一个知识单元时才转换，绝不根据相邻位置猜测。
    for unit in semantic_units:
        scopes = metadata_scopes(unit)
        targets: list[str] = []
        if _is_caption(unit):
            for scope in scopes:
                for key in ("caption_of", "target_id"):
                    value = scope.get(key)
                    if isinstance(value, str) and value:
                        targets.append(value)
        for scope in scopes:
            values = scope.get("caption_ids", [])
            for value in values if isinstance(values, list) else []:
                caption = resolve_unit(value)
                if caption is not None:
                    add(_relation(
                        document_id, "caption_of", caption, unit.unit_id,
                        derivation="target_metadata.caption_ids", source_unit_ids=[caption, unit.unit_id],
                    ))
        for raw_target in dict.fromkeys(targets):
            target = resolve_unit(raw_target)
            if target is not None:
                add(_relation(
                    document_id, "caption_of", unit.unit_id, target,
                    derivation="caption_metadata.explicit_target", source_unit_ids=[unit.unit_id, target],
                ))
            else:
                result.diagnostics.append({
                    "type": "missing_or_ambiguous_caption_target",
                    "unit_id": unit.unit_id, "target_id": raw_target,
                })

    if document_ir is not None:
        ir_document_id = document_ir.get("document_id")
        if document_id and ir_document_id != document_id:
            raise ValueError("document_ir_and_units_document_id_mismatch")
        object_ids: set[str] = set()
        for page in document_ir.get("pages", []) or []:
            if not isinstance(page, dict):
                continue
            if isinstance(page.get("page_id"), str):
                object_ids.add(page["page_id"])
            for block in page.get("blocks", []) or []:
                if isinstance(block, dict) and isinstance(block.get("block_id"), str):
                    object_ids.add(block["block_id"])
        for index, raw in enumerate(document_ir.get("relations", []) or []):
            if not isinstance(raw, dict):
                result.diagnostics.append({"type": "invalid_ir_relation", "index": index})
                continue
            kind = raw.get("relation_type")
            source, target = raw.get("source_id"), raw.get("target_id")
            if kind not in EXPLICIT_IR_TYPES:
                continue
            if not _accepted_ir_relation(raw, continuation=kind in CONTINUATIONS):
                result.diagnostics.append({"type": "unaccepted_ir_relation_skipped", "index": index, "relation_id": raw.get("relation_id")})
                continue
            if source not in object_ids or target not in object_ids:
                result.diagnostics.append({"type": "unknown_ir_relation_endpoint", "index": index, "relation_id": raw.get("relation_id")})
                continue
            provenance = sorted(block_units.get(source, set()) | block_units.get(target, set()))
            add(_relation(
                document_id or ir_document_id, kind, source, target,
                derivation="document_ir.explicit_accepted_relation", source_unit_ids=provenance,
                origin="upstream_explicit",
            ))

    if include_numbered_references:
        _add_numbered_references(semantic_units, by_id, document_id, result, add)
    return result


def _add_numbered_references(units, by_id, document_id, result, add) -> None:
    captions: dict[str, list[ExtractionUnit]] = {}
    for unit in units:
        if not _is_caption(unit):
            continue
        match = _CAPTION.match(unit.body_text)
        if match:
            captions.setdefault(_label(match.group("kind"), match.group("number")), []).append(unit)
    for label, matches in captions.items():
        if len(matches) > 1:
            result.diagnostics.append({
                "type": "ambiguous_caption_label", "label": label,
                "unit_ids": [item.unit_id for item in matches],
            })
    binder = EvidenceBinder()
    grouped: dict[tuple[str, str], dict[str, Any]] = {}
    evidence_by_id: dict[str, Evidence] = {}
    for unit in units:
        if _is_caption(unit):
            continue
        for match in _REFERENCE.finditer(unit.body_text):
            label = _label(match.group("kind"), match.group("number"))
            targets = captions.get(label, [])
            if len(targets) != 1 or targets[0].unit_id == unit.unit_id:
                continue
            target = targets[0]
            quote = match.group(0)
            evidence = binder.bind(unit, quote, body_range=(match.start(), match.end()))
            evidence_by_id[evidence.evidence_id] = evidence
            key = (unit.unit_id, target.unit_id)
            grouped.setdefault(key, {"evidence_ids": set()})["evidence_ids"].add(evidence.evidence_id)
    result.evidence.extend(evidence_by_id.values())
    for (source, target), data in grouped.items():
        add(_relation(
            document_id, "references", source, target,
            derivation="unique_numbered_caption_reference", source_unit_ids=[source],
            evidence_ids=sorted(data["evidence_ids"]), status=SOURCE_VERIFIED,
        ))
