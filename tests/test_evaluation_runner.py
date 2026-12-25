from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from evaluation.io import jsonl_bytes, read_json, read_jsonl
from evaluation.runner import (
    DirectQueryPlanner,
    LocalBm25TaskSession,
    _answer_output_instruction,
    _preflight_eligible_candidate,
    prediction_without_citations,
    run_from_chat_result,
    run_xiaorag_evaluation,
)
from evaluation.tasks import validate_eval_tasks
from online import PlanGuardrails
from test_evaluation_foundation import task


def test_prediction_removes_only_evidence_citations():
    assert prediction_without_citations("HTML [ev_a] 与 CSS[ev_b]") == "HTML 与 CSS"
    assert prediction_without_citations("保留 [1] 和 [evidence]") == "保留 [1] 和 [evidence]"


def test_chat_result_maps_answer_citations_and_context_pages():
    result = {
        "status": "answered", "stop_reason": "ready",
        "answer": "HTML [ev_a]", "evidence_ids": ["ev_a"],
        "task_contexts": [{"evidence": [{
            "evidence_id": "ev_a", "document_id": "doc_test", "unit_id": "u3",
            "page_numbers": [3, 5],
        }]}],
    }
    run = run_from_chat_result(task(), result, [
        {"document_id": "doc_test", "page_number": 3, "unit_id": "u3", "rank": 1},
    ])
    assert run["prediction"] == "HTML"
    assert run["status"] == "answered"
    assert [row["page_number"] for row in run["context_evidence"]] == [3, 5]
    assert run["context_evidence"][0]["rank"] is None


def test_context_observations_use_full_answer_view_not_only_cited_ids():
    # 回答器视图里有 ev_a(页3) 与 ev_b(页9)，模型正文只引用了 ev_a；
    # context_evidence 应记录全部送入模型的证据（页3和页9），而不是只有被引用的页3。
    result = {
        "status": "answered", "stop_reason": "ready",
        "answer": "HTML [ev_a]", "evidence_ids": ["ev_a"],
        "answer_view_evidence_ids": ["ev_a", "ev_b"],
        "task_contexts": [{"evidence": [
            {"evidence_id": "ev_a", "document_id": "doc_test", "unit_id": "u3",
             "page_numbers": [3]},
            {"evidence_id": "ev_b", "document_id": "doc_test", "unit_id": "u9",
             "page_numbers": [9]},
        ]}],
    }
    run = run_from_chat_result(task(), result, [
        {"document_id": "doc_test", "page_number": 3, "unit_id": "u3", "rank": 1},
    ])
    assert [row["page_number"] for row in run["context_evidence"]] == [3, 9]

    # 显式空视图列表代表回答器确实没看到证据，不应回退成引用列表
    empty_view = dict(result, answer_view_evidence_ids=[])
    run_empty = run_from_chat_result(task(), empty_view, [
        {"document_id": "doc_test", "page_number": 3, "unit_id": "u3", "rank": 1},
    ])
    assert run_empty["context_evidence"] == []


def test_insufficient_is_refusal_but_runtime_failure_is_error():
    insufficient = run_from_chat_result(task(), {
        "status": "insufficient", "stop_reason": "no_new_evidence_progress",
        "answer": "当前文档证据不足。", "task_contexts": [],
    }, [])
    assert insufficient["status"] == "impossible"
    assert insufficient["error"] is None
    failed = run_from_chat_result(task(), {
        "status": "error", "stop_reason": "planner_error", "error": "bad model",
        "answer": "", "task_contexts": [],
    }, [])
    assert failed["status"] == "error"
    assert failed["error"] == "bad model"
    no_candidates = run_from_chat_result(task(), {
        "status": "insufficient", "stop_reason": "no_new_evidence_progress",
        "answer": "当前文档证据不足。",
        "task_contexts": [{"gaps": [{
            "group_id": "g1", "reason": "no_permission_and_quality_eligible_candidates",
        }]}],
    }, [])
    assert no_candidates["status"] == "error"
    assert "no_permission_and_quality_eligible_candidates" in no_candidates["error"]
    answerer_failed = run_from_chat_result(task(), {
        "status": "partial", "stop_reason": "ready",
        "error": "chat_answer_body_and_evidence_id_list_must_match",
        "answer": "已获取部分相关证据，但回答生成失败。", "task_contexts": [],
    }, [])
    assert answerer_failed["status"] == "error"
    assert answerer_failed["error"] == "chat_answer_body_and_evidence_id_list_must_match"


def test_local_bm25_session_records_actual_returned_page_ranks():
    session = LocalBm25TaskSession.__new__(LocalBm25TaskSession)
    session.observations = []
    hits = [{
        "document_id": "doc_test", "unit_id": "u3", "rank": 1,
        "page_numbers": [3, 3, 5],
    }]
    with patch("evaluation.runner.LocalBm25Session.search", return_value=hits) as search:
        result = LocalBm25TaskSession.search(
            session, "q", top_k=5, candidate_k=20, allowed_unit_ids={"u3"},
        )
    assert result == hits
    assert search.call_args.kwargs["top_k"] == 20
    assert [(row["page_number"], row["rank"]) for row in session.observations] == [(3, 1), (5, 1)]


def test_direct_planner_builds_valid_bounded_plan_without_model_call():
    planner = DirectQueryPlanner(
        object(), task(), PlanGuardrails(
            max_top_k=10, max_candidate_k=50,
            max_context_budget_chars=8000, max_refill_rounds=1,
        ),
    )
    plan = planner.plan("问题", {}, budget=None)
    assert plan["task_type"] == "semantic"
    assert plan["document_ids"] == ["doc_test"]
    assert len(plan["evidence_groups"]) == 1
    assert plan["limits"]["top_k"] == 10
    assert plan["limits"]["candidate_k"] == 50
    assert plan["limits"]["context_budget_chars"] == 8000
    assert plan["limits"]["max_refill_rounds"] == 1


def test_direct_planner_uses_runtime_max_top_k_without_hardcoded_ten():
    planner = DirectQueryPlanner(
        object(), task(), PlanGuardrails(
            max_top_k=20, max_candidate_k=50,
            max_context_budget_chars=20000, max_refill_rounds=2,
        ),
    )
    plan = planner.plan("问题", {}, budget=None)
    assert plan["limits"]["top_k"] == 20
    assert plan["limits"]["candidate_k"] == 50
    assert plan["limits"]["context_budget_chars"] == 20000


def test_concise_answer_instruction_never_leaks_gold_type_or_value():
    import copy

    instructions = []
    for kind, gold in (
        ("unanswerable", None), ("integer", 4087), ("number", 55.25),
        ("text", "Secret Gold Phrase"), ("list", ["Alpha", "Beta"]), ("claims", ["ClaimX"]),
    ):
        row = copy.deepcopy(task())
        row["answer_spec"] = {
            **row["answer_spec"], "type": kind, "value": gold,
            "aliases": ["UniqueAliasXYZ"] if gold is not None else [],
        }
        instructions.append(_answer_output_instruction(row))

    # 不同金标类型（尤其 unanswerable）与金标值必须产出完全一致的 prompt，杜绝反推标签。
    assert len(set(instructions)) == 1
    instruction = instructions[0]
    assert "status=answered" in instruction and "Final Open" in instruction
    assert "最短充分" in instruction
    assert "不得给出确定答案、名次或唯一候选" in instruction
    assert "以“证据不足，无法确定”开头并" not in instruction
    for leak in ("4087", "55.25", "Secret Gold Phrase", "Alpha", "ClaimX", "UniqueAliasXYZ", "证据不足时明确说明无法回答，不猜测答案"):
        assert leak not in instruction


def test_preflight_rejects_zero_eligible_candidates_before_model_call():
    session = LocalBm25TaskSession.__new__(LocalBm25TaskSession)
    session.units_by_id = {"u3": {
        "document_id": "doc_test", "quality_status": "unknown",
        "security": {"allowed_principals": ["group:test"]},
    }}
    with pytest.raises(ValueError, match="no_permission_or_quality"):
        _preflight_eligible_candidate(session, task(), {
            "accepted_quality_statuses": ["pass"], "principals": ["group:test"],
        })
    _preflight_eligible_candidate(session, task(), {
        "accepted_quality_statuses": ["unknown"], "principals": ["group:test"],
    })


def test_runner_writes_real_result_shape_and_strictly_guards_resume(tmp_path):
    tasks = validate_eval_tasks([task()])
    task_manifest = {"task_set_sha256": hashlib.sha256(jsonl_bytes(tasks)).hexdigest()}

    class FakeSession:
        def __init__(self, index_dir):
            self.units_by_id = {"u3": {
                "document_id": "doc_test", "quality_status": "pass",
                "security": {"allowed_principals": ["group:test"]},
            }}
            self.observations = []

        def reset_observations(self):
            self.observations = [{
                "document_id": "doc_test", "page_number": 3, "unit_id": "u3", "rank": 1,
            }]

    class FakeEngine:
        def run_turn(self, question, history):
            assert history["recent_turns"] == []
            return {
                "status": "answered", "stop_reason": "ready", "answer": "HTML [ev_a]",
                "evidence_ids": [], "task_contexts": [], "model_usage": {"calls": 1},
            }

    config = {"accepted_quality_statuses": ["pass"], "principals": ["group:test"]}
    output = tmp_path / "run"
    with patch("evaluation.runner.fingerprint_index", return_value="index-v1"), \
            patch("evaluation.runner.LocalBm25TaskSession", FakeSession), \
            patch("evaluation.runner.EvidenceTaskService", return_value=object()):
        manifest = run_xiaorag_evaluation(
            tasks, task_manifest, index_dir="index", output_dir=output,
            client=object(), config=config,
            engine_factory=lambda **kwargs: FakeEngine(),
        )
        assert manifest["status"] == "completed"
        assert manifest["frozen"]["retrieval_backend"] == "local_bm25"
        runs = read_jsonl(output / "runs.jsonl")
        assert runs[0]["prediction"] == "HTML"
        assert runs[0]["retrieved"][0]["page_number"] == 3
        turn = read_json(next((output / "turns").glob("*.json")))
        assert turn["result"]["answer"] == "HTML [ev_a]"
        with pytest.raises(ValueError, match="already_completed"):
            run_xiaorag_evaluation(
                tasks, task_manifest, index_dir="index", output_dir=output,
                client=object(), config=config, resume=True,
                engine_factory=lambda **kwargs: FakeEngine(),
            )
        previous = read_json(output / "run-manifest.json")
        previous["status"] = "running"
        (output / "run-manifest.json").write_text(json.dumps(previous), encoding="utf-8")
        with pytest.raises(ValueError, match="frozen_config_mismatch"):
            run_xiaorag_evaluation(
                tasks, task_manifest, index_dir="index", output_dir=output,
                client=object(), config={**config, "principals": ["group:other"]}, resume=True,
                engine_factory=lambda **kwargs: FakeEngine(),
            )


def test_degraded_loop_with_answer_is_scored_instead_of_counted_as_error():
    degraded = run_from_chat_result(task(), {
        "status": "partial", "stop_reason": "replan_contract_error",
        "error": "comparison_requires_at_least_two_required_symmetric_evidence_groups",
        "degraded_from": "replan_contract_error",
        "answer": "证据不足，无法确定 [ev_a]", "task_contexts": [],
    }, [])
    assert degraded["status"] == "answered"
    assert degraded["error"] is None
    assert degraded["prediction"] == "证据不足，无法确定"

    degraded_empty = run_from_chat_result(task(), {
        "status": "partial", "stop_reason": "reviewer_error",
        "error": "chat_model_response_content_empty", "degraded_from": "reviewer_error",
        "answer": "  ", "task_contexts": [],
    }, [])
    assert degraded_empty["status"] == "error"
    assert degraded_empty["error"] == "chat_model_response_content_empty"


def test_hybrid_backend_freezes_embedding_and_fusion_settings(tmp_path):
    tasks = validate_eval_tasks([task()])
    task_manifest = {"task_set_sha256": hashlib.sha256(jsonl_bytes(tasks)).hexdigest()}
    captured = {}

    class FakeHybridSession:
        model_id = "models\\bge-m3"

        def __init__(self, index_dir, **kwargs):
            captured["index_dir"] = index_dir
            captured.update(kwargs)
            self.units_by_id = {"u3": {
                "document_id": "doc_test", "quality_status": "pass",
                "security": {"allowed_principals": ["group:test"]},
            }}
            self.observations = []

        def reset_observations(self):
            self.observations = []

    class FakeEngine:
        def run_turn(self, question, history):
            return {
                "status": "answered", "stop_reason": "ready", "answer": "HTML [ev_a]",
                "evidence_ids": [], "task_contexts": [],
            }

    config = {
        "accepted_quality_statuses": ["pass"], "principals": ["group:test"],
        "retrieval_backend": "local_hybrid", "retrieval_rrf_k": 60,
        "retrieval_dense_weight": 1.0, "retrieval_bm25_weight": 1.0,
        "retrieval_device": "cpu", "retrieval_embed_batch_size": 8,
    }
    with patch("evaluation.runner.fingerprint_index", return_value="index-v1"), \
            patch("evaluation.runner.LocalHybridTaskSession", FakeHybridSession), \
            patch("evaluation.runner.EvidenceTaskService", return_value=object()):
        manifest = run_xiaorag_evaluation(
            tasks, task_manifest, index_dir="index", output_dir=tmp_path / "run",
            client=object(), config=config, engine_factory=lambda **kwargs: FakeEngine(),
        )
    frozen = manifest["frozen"]
    assert frozen["retrieval_backend"] == "local_hybrid"
    assert frozen["embedding_model"] == "models\\bge-m3"
    assert frozen["embedding_device"] == "cpu" and frozen["embedding_batch_size"] == 8
    assert frozen["retrieval_rrf_k"] == 60 and frozen["retrieval_dense_weight"] == 1.0
    # 运行期配置键不进冻结配置，只留下改名后的记录项。
    assert "retrieval_device" not in frozen and "retrieval_embed_batch_size" not in frozen
    assert captured["rrf_k"] == 60 and captured["dense_weight"] == 1.0
    assert captured["bm25_weight"] == 1.0
    assert captured["device"] == "cpu" and captured["batch_size"] == 8


def test_bm25_backend_rejects_fusion_weights_it_would_ignore(tmp_path):
    tasks = validate_eval_tasks([task()])
    task_manifest = {"task_set_sha256": hashlib.sha256(jsonl_bytes(tasks)).hexdigest()}
    config = {
        "accepted_quality_statuses": ["pass"], "principals": ["group:test"],
        "retrieval_dense_weight": 2.0,
    }
    with patch("evaluation.runner.fingerprint_index", return_value="index-v1"):
        with pytest.raises(ValueError, match="eval_local_bm25_backend_ignores_fusion_weights"):
            run_xiaorag_evaluation(
                tasks, task_manifest, index_dir="index", output_dir=tmp_path / "run",
                client=object(), config=config,
            )


def test_unknown_retrieval_backend_is_rejected(tmp_path):
    tasks = validate_eval_tasks([task()])
    task_manifest = {"task_set_sha256": hashlib.sha256(jsonl_bytes(tasks)).hexdigest()}
    config = {
        "accepted_quality_statuses": ["pass"], "principals": ["group:test"],
        "retrieval_backend": "local_pgvector",
    }
    with patch("evaluation.runner.fingerprint_index", return_value="index-v1"):
        with pytest.raises(ValueError, match="eval_unsupported_retrieval_backend"):
            run_xiaorag_evaluation(
                tasks, task_manifest, index_dir="index", output_dir=tmp_path / "run",
                client=object(), config=config,
            )
