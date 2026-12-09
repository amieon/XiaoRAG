from __future__ import annotations

from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from doc_chunking.prepare import prepare_document


LOW = [0, 700, 400, 780]
HIGH = [0, 20, 400, 60]


def raw_block(page_id, ident, text, order, kind="paragraph", **extra):
    return {
        "block_id": ident, "page_id": page_id, "block_type": kind,
        "bbox": [0, order * 10, 100, order * 10 + 5], "text": text,
        "reading_order": order, **extra,
    }


def paragraph_ir(left_text, right_text, *, bbox_left=None, bbox_right=None):
    return {
        "document_id": "doc", "pages": [
            {"page_id": "p1", "page_no": 1, "width": 600, "height": 800, "blocks": [
                raw_block("p1", "left", left_text, 0, bbox=bbox_left or LOW),
            ]},
            {"page_id": "p2", "page_no": 2, "width": 600, "height": 800, "blocks": [
                raw_block("p2", "right", right_text, 0, bbox=bbox_right or HIGH),
            ]},
        ], "relations": [],
    }


HIGH_PAIR = ("审批时限为 5 个工作日（", "该期限含法定节假日）")
MEDIUM_PAIR = ("本制度适用于全体员工的", "日常报销与差旅审批。")


def test_default_policy_never_merges_paragraphs():
    prepared = prepare_document(paragraph_ir(*HIGH_PAIR))
    assert prepared["cross_page_policy"] == {"table": True, "paragraph": "no"}
    assert len(prepared["blocks"]) == 2
    decision, = prepared["cross_page_decisions"]
    assert decision["accepted"] is False
    assert decision["policy"] == "paragraph_policy:no"
    assert decision["confidence_tier"] == "high"
    audit = next(item for item in prepared["merges"])
    assert audit["status"] == "rejected"
    assert audit["reason"] == "relation_not_explicitly_accepted"


def test_high_policy_merges_only_high_tier():
    merged = prepare_document(
        paragraph_ir(*HIGH_PAIR),
        config={"preprocess": {"cross_page_auto_accept": {"paragraph": "high"}}},
    )
    assert len(merged["blocks"]) == 1
    assert merged["blocks"][0]["text"] == HIGH_PAIR[0] + "\n" + HIGH_PAIR[1]
    assert merged["cross_page_decisions"][0]["accepted"] is True

    pending = prepare_document(
        paragraph_ir(*MEDIUM_PAIR),
        config={"preprocess": {"cross_page_auto_accept": {"paragraph": "high"}}},
    )
    assert len(pending["blocks"]) == 2
    assert pending["cross_page_decisions"][0]["confidence_tier"] == "medium"
    assert pending["cross_page_decisions"][0]["accepted"] is False


def test_medium_policy_merges_medium_and_high():
    for pair, tier in ((HIGH_PAIR, "high"), (MEDIUM_PAIR, "medium")):
        prepared = prepare_document(
            paragraph_ir(*pair),
            config={"preprocess": {"cross_page_auto_accept": {"paragraph": "medium"}}},
        )
        assert len(prepared["blocks"]) == 1
        assert prepared["cross_page_decisions"][0]["confidence_tier"] == tier
        assert prepared["cross_page_decisions"][0]["accepted"] is True


def test_auto_acceptance_keeps_fragments_and_relation_ids_for_rollback():
    prepared = prepare_document(
        paragraph_ir(*HIGH_PAIR),
        config={"preprocess": {"cross_page_auto_accept": {"paragraph": "high"}}},
    )
    merged = prepared["blocks"][0]
    assert [item["block_id"] for item in merged["metadata"]["fragments"]] == ["left", "right"]
    preprocess = merged["metadata"]["chunk_preprocess"]
    assert preprocess["source_block_ids"] == ["left", "right"]
    assert len(preprocess["relation_ids"]) == 1
    assert merged["metadata"]["acceptance"]["mode"] == "auto"


def test_invalid_policy_is_rejected():
    with pytest.raises(ValueError, match="paragraph_must_be_no_high_or_medium"):
        prepare_document(
            paragraph_ir(*HIGH_PAIR),
            config={"preprocess": {"cross_page_auto_accept": {"paragraph": "always"}}},
        )
    with pytest.raises(ValueError, match="table_must_be_boolean"):
        prepare_document(
            paragraph_ir(*HIGH_PAIR),
            config={"preprocess": {"cross_page_auto_accept": {"table": "yes"}}},
        )
    with pytest.raises(ValueError, match="requires_object"):
        prepare_document(
            paragraph_ir(*HIGH_PAIR),
            config={"preprocess": {"cross_page_auto_accept": "high"}},
        )


def test_merge_can_still_be_disabled_globally():
    prepared = prepare_document(
        paragraph_ir(*HIGH_PAIR),
        config={
            "preprocess": {
                "merge_cross_page": False,
                "cross_page_auto_accept": {"paragraph": "high"},
            },
        },
    )
    assert len(prepared["blocks"]) == 2
    audit = next(item for item in prepared["merges"])
    assert audit["reason"] == "cross_page_merge_disabled"
