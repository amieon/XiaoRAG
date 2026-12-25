from __future__ import annotations

from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from online.context_views import build_reviewer_answer_view


def _contexts(n: int = 20) -> list[dict]:
    return [{
        "evidence_source": "knowledge_units",
        "evidence": [
            {
                "evidence_id": f"ev_{i}", "document_id": "doc1", "unit_id": f"u{i}",
                "body_text": f"metric row {i} value {i * 10}", "page_numbers": [i + 1],
            }
            for i in range(n)
        ],
    }]


def test_strict_keeps_only_reviewer_selected_ids():
    review = {"status": "ready", "answer_evidence_ids": ["ev_3"]}
    view, only_ids, _chars, _vt, trace = build_reviewer_answer_view(
        _contexts(), view_chars=20000, latest_review=review,
        final_open_ids=[], has_vision_assets=False, filter_mode="strict",
    )
    assert [row["evidence_id"] for row in view["evidence"]] == ["ev_3"]
    assert only_ids == ["ev_3"]
    assert trace["applied"] is True and trace["extra_included_ids"] == []


def test_conservative_append_prioritizes_selected_and_caps_extra_items():
    review = {"status": "ready", "answer_evidence_ids": ["ev_17"]}
    view, only_ids, _chars, _vt, trace = build_reviewer_answer_view(
        _contexts(30), view_chars=20000, latest_review=review,
        final_open_ids=[], has_vision_assets=False,
        filter_mode="conservative_append", max_extra_items=4,
    )
    ids = [row["evidence_id"] for row in view["evidence"]]
    assert ids[0] == "ev_17", "reviewer 点名证据必须排在最前"
    assert len(ids) == 5
    assert len(trace["extra_included_ids"]) == 4
    assert "ev_17" in (only_ids or [])
    # 字符预算不够装下全部补入项时，补入项可以被省略，但点名项绝不能被挤掉。
    # 选 ev_3 保证它在基础视图（180 字符能装约 7 条）内可见，而 max_extra=20 会明显超预算。
    review_tight = {"status": "ready", "answer_evidence_ids": ["ev_3"]}
    tight_view, _o, _c, _v, _t = build_reviewer_answer_view(
        _contexts(30), view_chars=180, latest_review=review_tight,
        final_open_ids=[], has_vision_assets=False,
        filter_mode="conservative_append", max_extra_items=20,
    )
    tight_ids = {row["evidence_id"] for row in tight_view["evidence"]}
    assert "ev_3" in tight_ids
    assert tight_view["used_chars"] <= 180


def test_non_ready_review_keeps_full_view_in_both_modes():
    review = {"status": "need_more", "answer_evidence_ids": ["ev_3"]}
    for mode in ("strict", "conservative_append"):
        view, only_ids, _c, _v, trace = build_reviewer_answer_view(
            _contexts(10), view_chars=20000, latest_review=review,
            final_open_ids=[], has_vision_assets=False, filter_mode=mode,
        )
        assert only_ids is None and trace["applied"] is False
        assert len(view["evidence"]) == 10


def test_invalid_filter_mode_or_max_extra_rejected():
    with pytest.raises(ValueError, match="answer_view_filter_mode_invalid"):
        build_reviewer_answer_view(
            _contexts(), view_chars=1000, latest_review=None,
            has_vision_assets=False, filter_mode="banana",
        )
    with pytest.raises(ValueError, match="answer_view_filter_max_extra_invalid"):
        build_reviewer_answer_view(
            _contexts(), view_chars=1000, latest_review=None,
            has_vision_assets=False, max_extra_items=-1,
        )
