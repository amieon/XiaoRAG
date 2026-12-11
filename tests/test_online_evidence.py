from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hybrid_retrieval.assets import materialize_assets
from hybrid_retrieval.index import build_index
from hybrid_retrieval.search_corpus import prepare_search_corpus
from online import (
    EvidenceTaskService,
    build_query_plan,
    execute_document_context_tool,
    fingerprint_index,
    validate_query_plan,
)


def build(units, parents, embedder, index_dir, *, assets=None, asset_root=None):
    """测试入口：导出层先准备语料（派生＋向量＋BM25），索引层再装配。"""
    corpus = index_dir.parent / (index_dir.name + "-corpus")
    prepare_search_corpus(
        units, parents, embedder=embedder, output=corpus, assets=assets, asset_root=asset_root,
    )
    return build_index(corpus, index_dir)


def text_unit(
    uid: str, text: str, *, document_id: str = "doc1", principal: str = "group:dev",
    quality: str = "pass",
) -> dict:
    return {
        "schema_version": "retrieval-unit.v1",
        "unit_id": uid,
        "document_id": document_id,
        "parent_id": f"parent:{document_id}",
        "embedding_text": text,
        "body_text": text,
        "context_prefix": "",
        "title_path": ["第一章"],
        "clause_path": [],
        "source_refs": [{"block_id": f"block:{uid}", "page_number": 1}],
        "page_numbers": [1],
        "security": {"classification": "internal", "allowed_principals": [principal]},
        "quality_status": quality,
        "content_hash": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "asset_refs": [],
    }


class FakeSession:
    def __init__(self, units, responder=None, *, respect_allowed=True, hit_overrides=None):
        self.units_by_id = {unit["unit_id"]: unit for unit in units}
        self.responder = responder
        self.respect_allowed = respect_allowed
        self.hit_overrides = hit_overrides or {}
        self.calls = []

    def search(self, query, **options):
        self.calls.append((query, deepcopy(options)))
        allowed = set(options["allowed_unit_ids"])
        if self.responder is None:
            ids = sorted(allowed)
        else:
            ids = self.responder(query, options)
        if self.respect_allowed:
            ids = [uid for uid in ids if uid in allowed]
        result = []
        for rank, uid in enumerate(ids, 1):
            hit = {"unit_id": uid, "mode": "fake", "rank": rank, "score": 1.0 / rank}
            hit.update(self.hit_overrides.get(uid, {}))
            result.append(hit)
        return result


def explicit_plan(query="问题", groups=None, **limits):
    return build_query_plan(
        query,
        task_type="simple_fact",
        evidence_groups=groups or [{"group_id": "g1", "query": query}],
        limits={"top_k": 10, "candidate_k": 10, "max_refill_rounds": 0, **limits},
    )


def test_semantic_query_builds_one_required_group_and_validates_task_shapes():
    plan = build_query_plan("  系统   如何更新？ ")
    assert plan["schema_version"] == "query-plan.v1"
    assert plan["query"] == "系统 如何更新？"
    assert plan["evidence_groups"] == [{
        "group_id": "g1", "query": "系统 如何更新？", "required": True,
        "document_ids": [], "depends_on": [], "min_evidence_count": 1,
        "min_document_count": 1, "refill_queries": [], "evidence_source": "auto",
        "title_paths": [],
    }]
    assert validate_query_plan(plan) == plan

    with pytest.raises(ValueError, match="simple_fact_requires_explicit"):
        build_query_plan("字段是什么", task_type="simple_fact")
    with pytest.raises(ValueError, match="comparison_requires"):
        build_query_plan(
            "比较 A 和 B", task_type="comparison",
            evidence_groups=[{"group_id": "a", "query": "A"}],
        )
    comparison = build_query_plan(
        "比较 A 和 B", task_type="comparison",
        evidence_groups=[{"group_id": "a", "query": "A"}, {"group_id": "b", "query": "B"}],
    )
    assert [group["group_id"] for group in comparison["evidence_groups"]] == ["a", "b"]


@pytest.mark.parametrize("groups, error", [
    ([{"group_id": "a", "depends_on": ["missing"]}], "dependency_unknown"),
    ([{"group_id": "a", "depends_on": ["a"]}], "self_dependency"),
    ([
        {"group_id": "a", "depends_on": ["b"]},
        {"group_id": "b", "depends_on": ["a"]},
    ], "dependency_cycle"),
])
def test_multi_hop_rejects_unknown_self_and_cyclic_dependencies(groups, error):
    with pytest.raises(ValueError, match=error):
        build_query_plan("多跳问题", task_type="multi_hop", evidence_groups=groups)


def test_query_plan_rejects_scope_escape_unknown_fields_and_bad_budgets():
    with pytest.raises(ValueError, match="scope_escapes"):
        build_query_plan(
            "问题", document_ids=["doc1"],
            evidence_groups=[{"query": "子问题", "document_ids": ["doc2"]}],
            task_type="simple_fact",
        )
    with pytest.raises(ValueError, match="unknown_fields"):
        validate_query_plan({**build_query_plan("问题"), "principals": ["admin"]})
    with pytest.raises(ValueError, match="candidate_k"):
        build_query_plan("问题", limits={"top_k": 10, "candidate_k": 5})
    with pytest.raises(ValueError, match="max_refill_rounds"):
        build_query_plan("问题", limits={"max_refill_rounds": 3})
    with pytest.raises(ValueError, match="limits_require_object"):
        validate_query_plan({**build_query_plan("问题"), "limits": []})
    with pytest.raises(ValueError, match="not_single_string"):
        build_query_plan("问题", document_ids="doc1")


def test_permission_quality_and_document_scope_are_applied_before_search():
    units = [
        text_unit("allowed", "可访问正文"),
        text_unit("other-user", "他人正文", principal="group:other"),
        text_unit("review", "待复核正文", quality="review"),
        text_unit("unknown", "未知质量正文", quality="unknown"),
        text_unit("other-doc", "其他文档", document_id="doc2"),
    ]
    session = FakeSession(units)
    service = EvidenceTaskService(session, index_id="sha256:test")
    plan = build_query_plan("问题", document_ids=["doc1"])
    result = service.build_task_context(plan, principals=["group:dev"])

    assert result["status"] == "sufficient"
    assert [row["unit_id"] for row in result["evidence"]] == ["allowed"]
    assert session.calls[0][1]["allowed_unit_ids"] == {"allowed"}
    assert "security" not in result["evidence"][0]
    assert result["evidence"][0]["security_checked"] is True
    assert result["evidence"][0]["source_verified"] is True
    assert result["answer_policy"] == "answer_from_task_context_evidence_only"


def test_empty_principals_is_forbidden_without_calling_retrieval():
    session = FakeSession([text_unit("u1", "正文")])
    result = EvidenceTaskService(session, index_id="index").build_task_context(
        build_query_plan("问题"), principals=[],
    )
    assert result["status"] == "forbidden"
    assert result["evidence"] == []
    assert result["gaps"][0]["reason"] == "caller_principals_required"
    assert session.calls == []


def test_out_of_scope_backend_hit_and_catalog_payload_mismatch_fail_closed():
    units = [text_unit("u1", "授权"), text_unit("u2", "越权", principal="group:other")]
    session = FakeSession(units, lambda query, options: ["u1", "u2"], respect_allowed=False)
    with pytest.raises(ValueError, match="outside_authorized"):
        EvidenceTaskService(session, index_id="index").build_task_context(
            build_query_plan("问题"), principals=["group:dev"],
        )

    mismatched = FakeSession(
        [text_unit("u1", "本地正文")], hit_overrides={"u1": {"body_text": "数据库正文被替换"}},
    )
    with pytest.raises(ValueError, match="payload_mismatch:body_text"):
        EvidenceTaskService(mismatched, index_id="index").build_task_context(
            build_query_plan("问题"), principals=["group:dev"],
        )


def test_invalid_source_is_rejected_and_audited_not_counted_as_coverage():
    broken = text_unit("u1", "正文")
    broken["source_refs"] = []
    session = FakeSession([broken])
    result = EvidenceTaskService(session, index_id="index").build_task_context(
        build_query_plan("问题", limits={"max_refill_rounds": 0}), principals=["group:dev"],
    )
    assert result["status"] == "insufficient"
    assert result["evidence"] == []
    group = result["evidence_groups"][0]
    assert group["rejected_candidate_reasons"] == {"source_refs_missing": 1}
    assert result["gaps"][0]["type"] == "retrieval_coverage"


def test_refill_rounds_expand_candidates_then_use_only_explicit_queries():
    units = [text_unit("u1", "第一文档"), text_unit("u2", "第二文档", document_id="doc2")]

    def respond(query, options):
        if query == "原问题":
            return ["u1"] if options["candidate_k"] == 20 else []
        if query == "扩展查询":
            return ["u1", "u2"]
        raise AssertionError(query)

    session = FakeSession(units, respond)
    plan = explicit_plan(
        "原问题",
        groups=[{
            "group_id": "g1", "query": "原问题", "min_evidence_count": 2,
            "min_document_count": 2, "refill_queries": ["扩展查询"],
        }],
        max_refill_rounds=2,
    )
    result = EvidenceTaskService(session, index_id="index").build_task_context(
        plan, principals=["group:dev"],
    )
    assert result["status"] == "sufficient"
    assert [(query, options["candidate_k"]) for query, options in session.calls] == [
        ("原问题", 10), ("原问题", 20), ("扩展查询", 40),
    ]
    assert result["refill_rounds"] == 2
    assert result["coverage"]["retained_evidence_count"] == 2


def test_multi_hop_waits_for_dependency_and_can_continue_after_refill():
    units = [text_unit("u1", "前置"), text_unit("u2", "后续")]

    def respond(query, options):
        if query == "第一步":
            return ["u1"] if options["candidate_k"] == 20 else []
        return ["u2"]

    session = FakeSession(units, respond)
    plan = build_query_plan(
        "多跳", task_type="multi_hop",
        evidence_groups=[
            {"group_id": "g1", "query": "第一步"},
            {"group_id": "g2", "query": "第二步", "depends_on": ["g1"]},
        ],
        limits={"candidate_k": 10, "max_refill_rounds": 1},
    )
    result = EvidenceTaskService(session, index_id="index").build_task_context(
        plan, principals=["group:dev"],
    )
    assert result["status"] == "sufficient"
    assert [(query, options["candidate_k"]) for query, options in session.calls] == [
        ("第一步", 10), ("第一步", 20), ("第二步", 20),
    ]


def test_blocked_dependency_produces_gap_without_cross_hop_search():
    session = FakeSession([text_unit("u1", "前置"), text_unit("u2", "后续")], lambda q, o: [])
    plan = build_query_plan(
        "多跳", task_type="multi_hop",
        evidence_groups=[
            {"group_id": "g1", "query": "第一步"},
            {"group_id": "g2", "query": "第二步", "depends_on": ["g1"]},
        ],
        limits={"max_refill_rounds": 0},
    )
    result = EvidenceTaskService(session, index_id="index").build_task_context(
        plan, principals=["group:dev"],
    )
    assert result["status"] == "insufficient"
    assert [call[0] for call in session.calls] == ["第一步"]
    assert any(gap["reason"] == "dependency_evidence_group_not_covered" for gap in result["gaps"])


def test_context_budget_gap_prevents_false_sufficient_status():
    units = [text_unit("a", "aaaa"), text_unit("b", "bbbb")]
    session = FakeSession(units)
    plan = build_query_plan(
        "比较", task_type="comparison",
        evidence_groups=[
            {"group_id": "a", "query": "A", "document_ids": ["doc1"]},
            {"group_id": "b", "query": "B", "document_ids": ["doc1"]},
        ],
        limits={"candidate_k": 10, "max_refill_rounds": 0, "context_budget_chars": 4},
    )
    # 两个查询都返回两条，但各组只保留自己的第一条作为本组新证据；改用响应明确隔离。
    session.responder = lambda query, options: ["a"] if query == "A" else ["b"]
    result = EvidenceTaskService(session, index_id="index").build_task_context(
        plan, principals=["group:dev"],
    )
    assert result["status"] == "partial"
    assert result["coverage"]["retrieval_covered_group_count"] == 2
    assert result["coverage"]["context_covered_group_count"] == 1
    assert result["context_budget"]["used_chars"] == 4
    assert result["gaps"] == [{
        "group_id": "b", "type": "context_budget",
        "reason": "required_evidence_not_retained_within_context_budget",
    }]
    assert result["answer_policy"] == "insufficient_evidence_do_not_conclude"


def test_explicit_caption_asset_can_be_evidence_without_faking_body_text():
    asset = text_unit("asset:caption", "")
    asset.update({
        "schema_version": "retrieval-asset-search.v1",
        "record_type": "asset",
        "body_text": "",
        "embedding_text": "图1 系统结构",
        "search_text": "图1 系统结构",
        "search_text_origin": "explicit_caption",
        "search_text_sources": [{"caption_block_id": "caption", "target_block_id": "image"}],
        "asset_refs": [{"block_id": "image", "file": {"path": "assets/image.png", "sha256": "a" * 64}}],
    })
    result = EvidenceTaskService(FakeSession([asset]), index_id="index").build_task_context(
        build_query_plan("系统结构图"), principals=["group:dev"],
    )
    row = result["evidence"][0]
    assert result["status"] == "sufficient"
    assert row["record_type"] == "asset" and row["body_text"] == ""
    assert row["search_text"] == "图1 系统结构"
    assert result["context_budget"]["used_chars"] == len("图1 系统结构")


def test_agent_tool_binds_identity_at_runtime_and_rejects_privilege_or_budget_override():
    class ToolService:
        def __init__(self):
            self.calls = []

        def build_task_context(self, plan, *, principals):
            self.calls.append((plan, list(principals)))
            return {"schema_version": "task-context.v1", "status": "sufficient"}

    service = ToolService()
    raw = execute_document_context_tool(
        json.dumps({"query": "问题", "top_k": 5}), service=service,
        principals=["group:runtime"], max_top_k=20,
    )
    assert json.loads(raw)["status"] == "sufficient"
    assert service.calls[0][1] == ["group:runtime"]
    assert service.calls[0][0]["limits"]["top_k"] == 5

    for arguments, error in [
        (None, "arguments_must_be_json_object"),
        ({"query": "问题", "principals": ["admin"]}, "unknown_fields"),
        ({"query": "问题", "dsn": "secret"}, "unknown_fields"),
        ({"query": "问题", "top_k": 21}, "retrieval_budget_exceeded"),
        ({"query": "问题", "context_budget_chars": 30001}, "context_budget_exceeded"),
    ]:
        with pytest.raises(ValueError, match=error):
            execute_document_context_tool(arguments, service=service, principals=["group:runtime"])
    assert len(service.calls) == 1


class TinyEmbedder:
    model_id = "tiny-online-index"

    def encode(self, texts):
        return np.asarray([[float(index + 1), 1.0] for index, _ in enumerate(texts)], dtype=np.float32)


def test_index_fingerprint_is_stable_content_addressed_and_verifies_assets(tmp_path):
    source = tmp_path / "source"
    (source / "assets").mkdir(parents=True)
    (source / "assets/image.png").write_bytes(b"real-image")
    materialized, _ = materialize_assets(
        [{"document_id": "doc1", "asset_refs": [{"block_id": "image", "path": "assets/image.png"}]}],
        source, tmp_path / "export",
    )
    asset = {
        **materialized[0], "schema_version": "retrieval-asset.v1", "unit_id": "asset-child",
        "asset_unit_id": "asset-1", "parent_id": "parent:doc1", "body_text": "",
        "search_text": "图1 系统结构", "search_text_origin": "explicit_caption",
        "search_text_sources": [{"caption_block_id": "caption", "target_block_id": "image"}],
        "source_refs": [{"block_id": "image", "page_number": 1}], "page_numbers": [1],
        "security": {"allowed_principals": ["group:dev"]}, "quality_status": "pass",
    }
    index = tmp_path / "index"
    build(
        [text_unit("u1", "正文")], [], TinyEmbedder(), index,
        assets=[asset], asset_root=tmp_path / "export",
    )
    first = fingerprint_index(index)
    assert first.startswith("sha256:") and len(first) == 71
    assert fingerprint_index(index) == first

    units_path = index / "units.jsonl"
    units_path.write_bytes(units_path.read_bytes() + b"\n")
    assert fingerprint_index(index) != first

    managed_file = index / asset["asset_refs"][0]["file"]["path"]
    managed_file.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="asset_file_content_hash_mismatch"):
        fingerprint_index(index)


def test_task_context_cli_uses_env_dsn_and_runtime_principal(monkeypatch, capsys, tmp_path):
    namespace = runpy.run_path(str(ROOT / "scripts" / "online" / "query_task_context.py"))
    session = FakeSession([text_unit("u1", "可访问正文")])
    connections = []

    def fake_session(index, **options):
        connections.append((index, options))
        return session

    replacements = {
        "fingerprint_index": lambda index: "sha256:cli-index",
        "PgvectorHybridSession": fake_session,
    }
    monkeypatch.setenv("PGVECTOR_DSN", "postgresql://secret")
    monkeypatch.setattr(sys, "argv", [
        "query_task_context.py", "--index", str(tmp_path / "index"), "--schema", "retrieval_exp01",
        "--query", "问题", "--principal", "group:dev", "--candidate-k", "10",
        "--max-refill-rounds", "0",
    ])
    with patch.dict(namespace["main"].__globals__, replacements):
        assert namespace["main"]() == 0
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "sufficient" and result["index_id"] == "sha256:cli-index"
    assert result["evidence"][0]["unit_id"] == "u1"
    assert connections[0][1]["dsn"] == "postgresql://secret"
    assert "postgresql://secret" not in json.dumps(result, ensure_ascii=False)


def test_task_context_cli_can_save_forbidden_result_and_return_exit_code_3(
    monkeypatch, capsys, tmp_path,
):
    namespace = runpy.run_path(str(ROOT / "scripts" / "online" / "query_task_context.py"))
    session = FakeSession([text_unit("u1", "正文")])
    output = tmp_path / "result/context.json"
    monkeypatch.setenv("PGVECTOR_DSN", "secret")
    monkeypatch.setattr(sys, "argv", [
        "query_task_context.py", "--index", str(tmp_path / "index"), "--schema", "retrieval_exp01",
        "--query", "问题", "--output", str(output), "--fail-on-insufficient",
    ])
    with patch.dict(namespace["main"].__globals__, {
        "fingerprint_index": lambda index: "index",
        "PgvectorHybridSession": lambda index, **options: session,
    }):
        assert namespace["main"]() == 3
    result = json.loads(output.read_text(encoding="utf-8"))
    assert result["status"] == "forbidden" and result["evidence"] == []
    assert session.calls == []
    assert "status=forbidden" in capsys.readouterr().out
