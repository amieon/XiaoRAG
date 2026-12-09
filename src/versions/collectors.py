"""从现有产物与配置收集六类版本对象。

只读取产物与配置，不修改任何文件；缺失的产物对应版本缺席，由调用方决定是否接受。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from .objects import build_version_object, collect_versions


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def source_version(document_ir: Mapping[str, Any]) -> dict[str, Any]:
    return build_version_object("source", {
        "source_path": document_ir.get("source_path"),
        "content_hash": document_ir.get("content_hash"),
        "mime_type": document_ir.get("mime_type"),
    })


def parse_version(
    document_ir: Mapping[str, Any], *, parser_config: Mapping[str, Any] | None = None,
    models: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    metadata = document_ir.get("metadata") or {}
    return build_version_object("parse", {
        "pipeline": metadata.get("pipeline"),
        "parser_config": dict(parser_config or {}),
        "models": dict(models or {}),
    })


def knowledge_version(
    decision: Mapping[str, Any] | None, preprocessing: Mapping[str, Any] | None,
    *, extractor: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    decision = decision or {}
    preprocessing = preprocessing or {}
    return build_version_object("knowledge", {
        "structure_strategy": decision.get("structure_strategy"),
        "feature_basis": decision.get("feature_basis"),
        "length_policy": decision.get("length_policy"),
        "cross_page_policy": preprocessing.get("cross_page_policy"),
        "extractor": dict(extractor or {}),
    })


def index_version(manifest: Mapping[str, Any]) -> dict[str, Any]:
    return build_version_object("index", {
        "manifest_schema": manifest.get("schema_version"),
        "embedding_model": manifest.get("embedding_model"),
        "embedding_dimension": manifest.get("embedding_dimension"),
        "evidence_source": manifest.get("evidence_source"),
        "table_row_policy": manifest.get("table_row_policy"),
    })


def rule_version(components: Mapping[str, Any]) -> dict[str, Any]:
    """模型/规则版本：注入模式、路由表、扩展与范围策略等可调规则的指纹。"""
    return build_version_object("rule", dict(components))


def task_version(task: Mapping[str, Any]) -> dict[str, Any]:
    return build_version_object("task", {
        "task_id": task.get("task_id"),
        "index_id": task.get("index_id"),
        "evidence_source": task.get("evidence_source"),
        "query_plan": task.get("query_plan"),
        "routing": task.get("routing"),
    })


def online_rule_components() -> dict[str, Any]:
    """收集在线侧的可调规则：注入模式、路由表、扩展与范围默认值。"""
    from online.planning import EVIDENCE_SOURCE_CHOICES, TITLE_PATH_LIMIT
    from online.query_cleaning import MAX_QUERY_CHARS, _INJECTION_PATTERNS, _TOPICAL_MARKERS
    return {
        "injection_pattern_codes": [code for code, _ in _INJECTION_PATTERNS],
        "injection_pattern_count": len(_INJECTION_PATTERNS),
        "topical_markers": list(_TOPICAL_MARKERS),
        "max_query_chars": MAX_QUERY_CHARS,
        "evidence_source_choices": sorted(EVIDENCE_SOURCE_CHOICES),
        "title_path_limit": TITLE_PATH_LIMIT,
    }


def collect_from_artifacts(
    *, document_ir_path: Path | None = None, chunks_dir: Path | None = None,
    index_dir: Path | None = None, extraction_manifest: Path | None = None,
    parser_config: Mapping[str, Any] | None = None, models: Mapping[str, str] | None = None,
    task: Mapping[str, Any] | None = None, rules: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    objects: list[dict[str, Any]] = []
    document_ir = _read_json(document_ir_path) if document_ir_path else None
    if isinstance(document_ir, Mapping):
        objects.append(source_version(document_ir))
        objects.append(parse_version(document_ir, parser_config=parser_config, models=models))
    decision = preprocessing = None
    if chunks_dir:
        decision_path, preprocessing_path = chunks_dir / "decision.json", chunks_dir / "preprocessing.json"
        decision = _read_json(decision_path) if decision_path.is_file() else None
        preprocessing = _read_json(preprocessing_path) if preprocessing_path.is_file() else None
    extractor = None
    if extraction_manifest and extraction_manifest.is_file():
        manifest = _read_json(extraction_manifest)
        if isinstance(manifest, Mapping):
            extractor = manifest.get("extractor")
    if decision is not None or preprocessing is not None or extractor is not None:
        objects.append(knowledge_version(decision, preprocessing, extractor=extractor))
    if index_dir and (index_dir / "manifest.json").is_file():
        objects.append(index_version(_read_json(index_dir / "manifest.json")))
    objects.append(rule_version(rules if rules is not None else online_rule_components()))
    if task is not None:
        objects.append(task_version(task))
    return collect_versions(objects)
