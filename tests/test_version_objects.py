from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from versions import (
    build_version_object,
    collect_versions,
    compare_version_sets,
    validate_version_object,
)
from versions.collectors import (
    index_version,
    knowledge_version,
    online_rule_components,
    parse_version,
    source_version,
    task_version,
)


def test_version_object_is_content_addressed_and_validated():
    first = build_version_object("parse", {"pipeline": "v2", "config": {"dpi": 144}})
    second = build_version_object("parse", {"config": {"dpi": 144}, "pipeline": "v2"})
    assert first["version_id"] == second["version_id"]
    assert validate_version_object(first) == first

    with pytest.raises(ValueError, match="version_kind_must_be_one_of"):
        build_version_object("unknown", {"a": 1})
    with pytest.raises(ValueError, match="require_nonempty_object"):
        build_version_object("parse", {})
    with pytest.raises(ValueError, match="version_object_id_mismatch"):
        validate_version_object({**first, "version_id": "sha256:0"})
    with pytest.raises(ValueError, match="unknown_fields"):
        validate_version_object({**first, "extra": 1})


def test_collect_rejects_duplicate_kinds():
    item = build_version_object("rule", {"a": 1})
    with pytest.raises(ValueError, match="duplicate_version_kind"):
        collect_versions([item, item])


def test_compare_reports_changed_components_and_absent_kinds():
    old = collect_versions([
        build_version_object("parse", {"pipeline": "v2", "config": {"dpi": 144}}),
        build_version_object("rule", {"patterns": 8}),
    ])
    new = collect_versions([
        build_version_object("parse", {"pipeline": "v2", "config": {"dpi": 200}}),
    ])
    report = {row["kind"]: row for row in compare_version_sets(old, new)}
    assert report["parse"]["changed"] is True
    assert report["parse"]["changed_components"] == ["config"]
    assert report["rule"]["changed"] is True
    assert report["rule"]["changed_components"] == ["<absent>"]


def test_collectors_build_objects_from_artifacts():
    document_ir = {
        "source_path": "/docs/a.pdf", "content_hash": "sha256:abc",
        "mime_type": "application/pdf", "metadata": {"pipeline": "document-ir-v2"},
    }
    assert source_version(document_ir)["kind"] == "source"
    parse = parse_version(document_ir, parser_config={"dpi": 144}, models={"layout": "PP-DocLayoutV3"})
    assert parse["components"]["models"]["layout"] == "PP-DocLayoutV3"

    knowledge = knowledge_version(
        {"structure_strategy": "chapter_tree", "length_policy": {"max_chars": 1600}},
        {"cross_page_policy": {"table": True, "paragraph": "no"}},
        extractor={"extractor_id": "rules"},
    )
    assert knowledge["components"]["cross_page_policy"]["paragraph"] == "no"

    index = index_version({
        "schema_version": "hybrid-retrieval-index.v1", "embedding_model": "bge",
        "embedding_dimension": 1024, "evidence_source": "knowledge_units",
    })
    assert index["components"]["embedding_model"] == "bge"

    task = task_version({"task_id": "task_1", "index_id": "sha256:x", "query_plan": {"query": "q"}})
    assert task["components"]["task_id"] == "task_1"


def test_online_rule_components_track_tunable_rules():
    components = online_rule_components()
    assert components["injection_pattern_count"] >= 1
    assert "topical_markers" in components
    assert components["title_path_limit"] == 8


def test_write_versions_cli_writes_and_compares(tmp_path):
    document_ir = tmp_path / "document.json"
    document_ir.write_text(json.dumps({
        "document_id": "doc1", "source_path": "/docs/a.pdf", "content_hash": "sha256:abc",
        "metadata": {"pipeline": "document-ir-v2"},
        "pages": [],
    }, ensure_ascii=False), encoding="utf-8")
    output = tmp_path / "versions.json"
    first = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "versions" / "write_versions.py"),
         "--document-ir", str(document_ir), "--output", str(output)],
        capture_output=True, text=True,
    )
    assert first.returncode == 0
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert {"source", "parse", "rule"} <= set(payload["versions"])

    changed = tmp_path / "document2.json"
    changed.write_text(json.dumps({
        "document_id": "doc1", "source_path": "/docs/a.pdf", "content_hash": "sha256:def",
        "metadata": {"pipeline": "document-ir-v2"},
        "pages": [],
    }, ensure_ascii=False), encoding="utf-8")
    second = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "versions" / "write_versions.py"),
         "--document-ir", str(changed), "--output", str(tmp_path / "versions2.json"),
         "--compare", str(output)],
        capture_output=True, text=True,
    )
    assert second.returncode == 0
    assert "变化 source" in second.stdout
