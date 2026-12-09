from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from doc_parser.reprocess import PageReprocessError, reprocess_pages
from feedback import (
    apply_updates,
    build_execution,
    build_issue,
    build_update,
    pending_updates,
    plan_update,
    read_jsonl,
    validate_execution,
)
from knowledge_extraction.base import AssertionExtractor
from knowledge_extraction.models import ExtractionCandidates, FactCandidate
from knowledge_extraction.reextract import reextract_units
from knowledge_extraction.units import ExtractionUnit


def issue():
    return build_issue(
        kind="gap", category="page_quality", summary="第 3 页表格缺列", why="OCR 漏列",
        reporter_id="alice", scope={"page_numbers": [3]},
    )


def accepted_update(action="reprocess_pages", scope=None):
    return build_update(
        issue_id=issue()["issue_id"], reviewer="bob", decision="accepted",
        conclusion="确认需要处理", action=action, action_scope=scope or {"page_numbers": [3]},
    )


def test_execution_record_is_validated():
    update = accepted_update()
    record = build_execution(update=update, executor="carol", status="succeeded",
                             started_at="2026-01-01T00:00:00+00:00", outputs={"a": 1})
    assert validate_execution(record) == record
    with pytest.raises(ValueError, match="status_invalid"):
        validate_execution({**record, "status": "done"})
    with pytest.raises(ValueError, match="unknown_fields"):
        validate_execution({**record, "extra": 1})


def test_only_latest_accepted_decision_is_executed(tmp_path):
    target = issue()
    deferred = build_update(issue_id=target["issue_id"], reviewer="bob", decision="deferred",
                            conclusion="先观察")
    accepted = build_update(issue_id=target["issue_id"], reviewer="bob", decision="accepted",
                            conclusion="确认需要处理", action="reprocess_pages",
                            action_scope={"page_numbers": [3]})
    rejected = build_update(issue_id=target["issue_id"], reviewer="bob", decision="rejected",
                            conclusion="不需要处理")
    # 延后与拒绝都不进入执行；只有最新决策是 accepted 才待执行。
    assert pending_updates([target], [deferred], []) == []
    assert pending_updates([target], [deferred, accepted], [])[0]["decision"] == "accepted"
    assert pending_updates([target], [deferred, accepted, rejected], []) == []


def test_succeeded_execution_removes_update_from_pending(tmp_path):
    target = issue()
    update = accepted_update()
    path = tmp_path / "exec.jsonl"
    result = apply_updates([target], [update], path, executor="carol",
                           handlers={"reprocess_pages": lambda update: {"pages": [3]}})
    assert result["executions"][0]["status"] == "succeeded"
    assert pending_updates([target], [update], read_jsonl(path)) == []


def test_planned_actions_produce_commands_and_missing_paths_are_reported():
    planned = plan_update(accepted_update(
        action="rebuild_units", scope={"document_ir": "doc.json", "chunks_out": "out"},
    ))
    assert planned["mode"] == "planned"
    assert "build_chunks.py" in planned["command"]

    incomplete = plan_update(accepted_update(action="rebuild_index", scope={"chunks": "c"}))
    assert incomplete["mode"] == "planned" and incomplete["command"] is None
    assert "missing_action_scope_paths" in incomplete["reason"]

    manual = plan_update(accepted_update(action="adjust_rule"))
    assert manual["mode"] == "manual" and manual["reason"] == "requires_manual_change"


def test_dry_run_writes_nothing_and_handler_failure_is_recorded(tmp_path):
    target = issue()
    update = accepted_update()
    path = tmp_path / "exec.jsonl"
    dry = apply_updates([target], [update], path, executor="carol", dry_run=True)
    assert dry["dry_run"] is True and not path.exists()

    def failing(update):
        raise RuntimeError("解析后端不可用")

    result = apply_updates([target], [update], path, executor="carol",
                           handlers={"reprocess_pages": failing})
    assert result["executions"][0]["status"] == "failed"
    assert "解析后端不可用" in result["executions"][0]["error"]

    skipped = apply_updates([target], [update], tmp_path / "second.jsonl", executor="carol")
    assert skipped["executions"][0]["status"] == "skipped"
    assert skipped["executions"][0]["note"] == "no_handler_for_action"


def test_reprocess_pages_replaces_only_target_pages():
    ir = {
        "document_id": "doc1",
        "pages": [
            {"page_id": "p1", "page_no": 1, "width": 100, "height": 100, "blocks": [
                {"block_id": "p1_b0", "page_id": "p1", "block_type": "paragraph",
                 "bbox": [0, 0, 10, 10], "text": "第一页"}]},
            {"page_id": "p2", "page_no": 2, "width": 100, "height": 100, "blocks": [
                {"block_id": "p2_b0", "page_id": "p2", "block_type": "paragraph",
                 "bbox": [0, 0, 10, 10], "text": "第二页旧"}]},
        ],
        "relations": [
            {"relation_id": "r1", "relation_type": "references",
             "source_id": "p1_b0", "target_id": "p2_b0"},
            {"relation_id": "r2", "relation_type": "references",
             "source_id": "p1_b0", "target_id": "p2_gone"},
        ],
    }

    def parse(number):
        return {
            "page_id": f"p{number}", "page_no": number, "width": 100, "height": 100,
            "blocks": [{"block_id": f"p{number}_b0", "page_id": f"p{number}",
                        "block_type": "paragraph", "bbox": [0, 0, 10, 10], "text": "第二页新"}],
        }

    result = reprocess_pages(ir, [2], parse)
    assert [page["blocks"][0]["text"] for page in result["pages"]] == ["第一页", "第二页新"]
    assert [row["relation_id"] for row in result["relations"]] == ["r1"]
    assert result["metadata"]["reprocessed_pages"] == [2]
    assert result["metadata"]["reprocess_dropped_relations"][0]["relation_id"] == "r2"

    with pytest.raises(PageReprocessError, match="page_not_found"):
        reprocess_pages(ir, [9], parse)
    with pytest.raises(PageReprocessError, match="page_number_mismatch"):
        reprocess_pages(ir, [2], lambda number: {**parse(number), "page_no": 5})


def test_reprocess_fails_closed_on_invalid_result():
    ir = {
        "document_id": "doc1",
        "pages": [{"page_id": "p1", "page_no": 1, "width": 100, "height": 100, "blocks": []}],
    }
    with pytest.raises(PageReprocessError, match="reprocess_result_invalid"):
        reprocess_pages(ir, [1], lambda number: {"page_id": "p1", "page_no": 1, "blocks": "not-a-list"})


class ScriptedExtractor(AssertionExtractor):
    extractor_id = "scripted"
    implementation = "test"

    def __init__(self, responses=None):
        super().__init__()
        self.responses = list(responses or [])
        self.calls = []

    def extract(self, unit):
        self.calls.append(unit.unit_id)
        return self.responses.pop(0) if self.responses else ExtractionCandidates()


def _previous_row(unit):
    return {
        "unit_id": unit.unit_id, "unit_content_hash": unit.content_hash,
        "facts": [], "relations": [], "evidence": [], "rejected": [],
        "context_requests": [], "context_unit_ids": [],
    }


def test_reextract_only_touches_requested_units():
    first = ExtractionUnit(unit_id="u1", document_id="doc1", body_text="甲")
    second = ExtractionUnit(unit_id="u2", document_id="doc1", body_text="乙")
    previous = {"units": [_previous_row(first), _previous_row(second)]}
    extractor = ScriptedExtractor()
    snapshot = reextract_units(
        previous=previous, units=[first, second], affected_unit_ids=["u2"], extractor=extractor,
    )
    assert extractor.calls == ["u2"]
    assert snapshot["reextraction"]["reextracted_unit_ids"] == ["u2"]
    assert snapshot["reextraction"]["kept_unit_count"] == 1


def test_reextract_covers_stale_hashes_and_cross_unit_references():
    first = ExtractionUnit(unit_id="u1", document_id="doc1", body_text="甲")
    second = ExtractionUnit(unit_id="u2", document_id="doc1", body_text="乙")
    stale = dict(_previous_row(first), unit_content_hash="旧哈希")
    referencing = dict(
        _previous_row(second),
        facts=[{"source_unit_ids": ["u1"], "fact_id": "f1"}],
    )
    previous = {"units": [stale, referencing]}
    extractor = ScriptedExtractor()
    snapshot = reextract_units(
        previous=previous, units=[first, second], affected_unit_ids=[], extractor=extractor,
    )
    assert set(snapshot["reextraction"]["reextracted_unit_ids"]) == {"u1", "u2"}
    assert extractor.calls == ["u1", "u2"]


def test_reextract_rejects_unknown_units_and_keeps_previous_untouched():
    unit = ExtractionUnit(unit_id="u1", document_id="doc1", body_text="甲")
    with pytest.raises(ValueError, match="reextract_unknown_unit_ids"):
        reextract_units(previous=None, units=[unit], affected_unit_ids=["u9"], extractor=None)
    previous = {"units": [_previous_row(unit)]}
    snapshot = reextract_units(
        previous=previous, units=[unit], affected_unit_ids=["u1"], extractor=ScriptedExtractor(),
    )
    assert previous["units"][0]["unit_content_hash"] == unit.content_hash
    assert snapshot["schema_version"] == "knowledge-extraction.v1"
