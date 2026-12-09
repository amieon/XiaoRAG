"""版本对象：把六类版本各自变成可标识、可比较、可回放的实体。

需求要求至少区分原文件、解析、知识、索引、模型/规则和任务六类版本。
版本 ID 由该类版本的全部组件内容决定，因此"结果变了"可以归因到"哪一类版本的
哪个组件变了"，而不是只能看到两份产物不同。
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from typing import Any, Iterable, Mapping


VERSION_OBJECT_SCHEMA = "version-object.v1"
VERSION_KINDS = ("source", "parse", "knowledge", "index", "rule", "task")


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def fingerprint(components: Mapping[str, Any]) -> str:
    """组件内容的稳定指纹；同内容必然同 ID，与字段顺序无关。"""
    if not isinstance(components, Mapping):
        raise ValueError("version_components_require_object")
    return "sha256:" + hashlib.sha256(_canonical(dict(components)).encode("utf-8")).hexdigest()


def build_version_object(kind: str, components: Mapping[str, Any], *, label: str = "") -> dict[str, Any]:
    if kind not in VERSION_KINDS:
        raise ValueError(f"version_kind_must_be_one_of:{','.join(VERSION_KINDS)}")
    if not isinstance(components, Mapping) or not components:
        raise ValueError("version_components_require_nonempty_object")
    payload = deepcopy(dict(components))
    _canonical(payload)  # 提前拒绝不可序列化或非有限数值
    return {
        "schema_version": VERSION_OBJECT_SCHEMA,
        "kind": kind,
        "version_id": fingerprint(payload),
        "label": label,
        "components": payload,
    }


def validate_version_object(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError("version_object_requires_object")
    allowed = {"schema_version", "kind", "version_id", "label", "components"}
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise ValueError(f"version_object_unknown_fields:{','.join(unknown)}")
    if value.get("schema_version") != VERSION_OBJECT_SCHEMA:
        raise ValueError("unsupported_version_object_schema")
    kind = value.get("kind")
    if kind not in VERSION_KINDS:
        raise ValueError(f"version_kind_must_be_one_of:{','.join(VERSION_KINDS)}")
    components = value.get("components")
    if not isinstance(components, Mapping) or not components:
        raise ValueError("version_components_require_nonempty_object")
    expected = fingerprint(components)
    if value.get("version_id") != expected:
        raise ValueError("version_object_id_mismatch")
    return {
        "schema_version": VERSION_OBJECT_SCHEMA, "kind": kind,
        "version_id": expected, "label": value.get("label") or "",
        "components": deepcopy(dict(components)),
    }


def collect_versions(objects: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """把若干版本对象汇总成一份 versions.json；同一类只允许一个。"""
    result: dict[str, Any] = {"schema_version": "version-set.v1", "versions": {}}
    for item in objects:
        validated = validate_version_object(item)
        kind = validated["kind"]
        if kind in result["versions"]:
            raise ValueError(f"duplicate_version_kind:{kind}")
        result["versions"][kind] = validated
    return result


def compare_version_sets(old: Mapping[str, Any], new: Mapping[str, Any]) -> list[dict[str, Any]]:
    """逐类比较两份版本集合，报告变化的组件；用于差异归因。"""
    old_versions = old.get("versions") if isinstance(old, Mapping) else {}
    new_versions = new.get("versions") if isinstance(new, Mapping) else {}
    old_versions = old_versions if isinstance(old_versions, Mapping) else {}
    new_versions = new_versions if isinstance(new_versions, Mapping) else {}
    report: list[dict[str, Any]] = []
    for kind in VERSION_KINDS:
        before, after = old_versions.get(kind), new_versions.get(kind)
        if before is None and after is None:
            continue
        if before is None or after is None:
            report.append({
                "kind": kind, "changed": True, "old_version_id": None if before is None else before.get("version_id"),
                "new_version_id": None if after is None else after.get("version_id"),
                "changed_components": ["<absent>"],
            })
            continue
        old_components = before.get("components") or {}
        new_components = after.get("components") or {}
        changed = sorted(
            key for key in set(old_components) | set(new_components)
            if old_components.get(key) != new_components.get(key)
        )
        report.append({
            "kind": kind,
            "changed": bool(changed) or before.get("version_id") != after.get("version_id"),
            "old_version_id": before.get("version_id"),
            "new_version_id": after.get("version_id"),
            "changed_components": changed,
        })
    return report
