from __future__ import annotations

import json
from pathlib import Path
import runpy
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from feedback import (
    ISSUE_CATEGORIES,
    append_jsonl,
    build_issue,
    build_update,
    context_from_turn,
    issue_states,
    issues_from_context,
    issues_from_turn,
    open_issues,
    read_jsonl,
    scope_from_turn,
    validate_issue,
    validate_update,
)


def gap_context():
    return {
        "task_id": "task_1", "index_id": "sha256:x", "evidence_source": "knowledge_units",
        "status": "insufficient",
        "query_plan": {"document_ids": ["doc1"]},
        "gaps": [{"group_id": "g1", "type": "retrieval_coverage",
                  "reason": "required_evidence_group_not_covered"}],
        "conflicts": [],
        "evidence": [],
        "routing": {"mode": "routed"},
    }


def conflict_context():
    return {
        "task_id": "task_2", "index_id": "sha256:x", "evidence_source": "facts",
        "status": "sufficient", "query_plan": {"document_ids": []},
        "gaps": [],
        "conflicts": [{
            "conflict_id": "cf_1", "type": "fact_value_conflict", "subject": "系统",
            "predicate": "当前版本", "distinct_value_count": 2, "evidence_ids": ["ev_a", "ev_b"],
        }],
        "conflict_detection": "structured_fact_fields_and_explicit_key_value_lines",
        "evidence": [
            {"evidence_id": "ev_a", "document_id": "doc1", "unit_id": "u1",
             "source_refs": [{"block_id": "b1", "page_number": 3}]},
            {"evidence_id": "ev_b", "document_id": "doc2", "unit_id": "u9",
             "source_refs": [{"block_id": "b7", "page_number": 8}]},
        ],
    }


def test_issue_requires_valid_kind_category_and_scope():
    issue = build_issue(
        kind="gap", category="retrieval_eval", summary=" 证据组 g1 未覆盖 ",
        why="需要补充检索", reporter_id="alice",
        scope={"group_ids": ["g1"], "page_numbers": [3]},
    )
    assert issue["summary"] == "证据组 g1 未覆盖"
    assert issue["target_layer"] == "retrieval"
    assert issue["status"] == "open"
    assert validate_issue(issue) == issue
    assert ISSUE_CATEGORIES["page_quality"] == "layer1"

    with pytest.raises(ValueError, match="category_invalid"):
        build_issue(kind="gap", category="unknown", summary="s", why="w", reporter_id="a")
    with pytest.raises(ValueError, match="kind_invalid"):
        build_issue(kind="weird", category="other", summary="s", why="w", reporter_id="a")
    with pytest.raises(ValueError, match="page_numbers_require_positive_integers"):
        build_issue(kind="gap", category="other", summary="s", why="w", reporter_id="a",
                    scope={"page_numbers": [0]})
    with pytest.raises(ValueError, match="unknown_fields"):
        validate_issue({**issue, "extra": 1})


def test_issue_id_is_content_addressed_so_recollecting_is_idempotent():
    first = build_issue(kind="gap", category="other", summary="s", why="w", reporter_id="a")
    second = build_issue(kind="gap", category="other", summary="s", why="w", reporter_id="a")
    assert first["issue_id"] == second["issue_id"]


def test_gap_and_conflict_become_issues_with_locatable_scope():
    gap_issue, = issues_from_context(gap_context(), reporter_id="system")
    assert gap_issue["kind"] == "gap"
    assert gap_issue["category"] == "retrieval_eval"
    assert gap_issue["scope"]["group_ids"] == ["g1"]
    assert gap_issue["scope"]["document_ids"] == ["doc1"]
    assert gap_issue["scope"]["task_ids"] == ["task_1"]

    conflict_issue, = issues_from_context(conflict_context(), reporter_id="system")
    assert conflict_issue["kind"] == "conflict"
    assert conflict_issue["category"] == "fact_extraction"
    assert conflict_issue["scope"]["document_ids"] == ["doc1", "doc2"]
    assert conflict_issue["scope"]["block_ids"] == ["b1", "b7"]
    assert conflict_issue["scope"]["page_numbers"] == [3, 8]
    assert conflict_issue["scope"]["evidence_ids"] == ["ev_a", "ev_b"]


def test_permission_gap_is_not_treated_as_a_retrieval_problem():
    context = gap_context()
    context["gaps"] = [{
        "group_id": "g1", "type": "retrieval_coverage",
        "reason": "no_permission_and_quality_eligible_candidates",
    }]
    issue, = issues_from_context(context, reporter_id="system")
    assert issue["category"] == "permission"
    assert issue["target_layer"] == "config"


def test_failed_turn_becomes_an_answer_issue():
    issues = issues_from_turn(
        {"status": "rejected", "stop_reason": "query_rejected", "error": "prompt_injection",
         "question": "问题", "task_contexts": []},
        reporter_id="system",
    )
    assert len(issues) == 1
    assert issues[0]["kind"] == "answer"
    assert issues[0]["context"]["stop_reason"] == "query_rejected"


def test_updates_are_validated_and_states_follow_the_latest_decision():
    issue = build_issue(kind="gap", category="other", summary="s", why="w", reporter_id="a")
    first = build_update(issue_id=issue["issue_id"], reviewer="bob", decision="deferred",
                         conclusion="先观察")
    second = build_update(issue_id=issue["issue_id"], reviewer="carol", decision="accepted",
                          conclusion="确认需要重跑", action="reprocess_pages",
                          action_scope={"page_numbers": [3]})
    assert validate_update(second)["action"] == "reprocess_pages"
    states = issue_states([issue], [first, second])
    assert states[0]["status"] == "accepted"
    assert open_issues([issue], [first])[0]["status"] == "deferred"
    assert open_issues([issue], [first, second]) == []

    with pytest.raises(ValueError, match="decision_invalid"):
        build_update(issue_id="x", reviewer="r", decision="maybe", conclusion="c")
    with pytest.raises(ValueError, match="action_invalid"):
        build_update(issue_id="x", reviewer="r", decision="accepted", conclusion="c", action="magic")


def test_store_is_append_only_and_deduplicates_by_key(tmp_path):
    path = tmp_path / "issues.jsonl"
    issue = build_issue(kind="gap", category="other", summary="s", why="w", reporter_id="a")
    assert append_jsonl(path, [issue], key="issue_id") == 1
    assert append_jsonl(path, [issue], key="issue_id") == 0
    assert len(read_jsonl(path)) == 1


def test_turn_scope_and_context_carry_evidence_location():
    result = {"task_contexts": [conflict_context()], "question": "版本是多少",
              "status": "sufficient", "stop_reason": "ready"}
    scope = scope_from_turn(result)
    assert scope["document_ids"] == ["doc1", "doc2"]
    assert scope["unit_ids"] == ["u1", "u9"]
    context = context_from_turn(result)
    assert context["question"] == "版本是多少"
    assert context["conflicts"][0]["subject"] == "系统"


def test_review_cli_lists_and_records_decisions(tmp_path):
    issues_path = tmp_path / "issues.jsonl"
    updates_path = tmp_path / "updates.jsonl"
    issue = build_issue(kind="gap", category="retrieval_eval", summary="证据组 g1 未覆盖",
                        why="缺证据", reporter_id="alice",
                        scope={"group_ids": ["g1"], "page_numbers": [3]})
    issues_path.write_text(json.dumps(issue, ensure_ascii=False) + "\n", encoding="utf-8")

    listed = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "feedback" / "review_issues.py"),
         "--issues", str(issues_path), "--updates", str(updates_path)],
        capture_output=True, text=True,
    )
    assert listed.returncode == 0
    assert issue["issue_id"] in listed.stdout and "open" in listed.stdout

    decided = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "feedback" / "review_issues.py"),
         "--issues", str(issues_path), "--updates", str(updates_path),
         "--decide", issue["issue_id"], "--decision", "accepted", "--reviewer", "bob",
         "--conclusion", "确认缺证据", "--action", "reprocess_pages",
         "--action-scope", '{"page_numbers": [3]}'],
        capture_output=True, text=True,
    )
    assert decided.returncode == 0
    assert json.loads(decided.stdout)["decision"] == "accepted"
    assert len(read_jsonl(updates_path)) == 1

    after = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "feedback" / "review_issues.py"),
         "--issues", str(issues_path), "--updates", str(updates_path)],
        capture_output=True, text=True,
    )
    assert issue["issue_id"] not in after.stdout

    unknown = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "feedback" / "review_issues.py"),
         "--issues", str(issues_path), "--updates", str(updates_path),
         "--decide", "issue_missing", "--decision", "accepted", "--reviewer", "bob",
         "--conclusion", "x"],
        capture_output=True, text=True,
    )
    assert unknown.returncode != 0
