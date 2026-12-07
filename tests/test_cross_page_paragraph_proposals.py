from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from doc_chunking import normalize_document, prepare_document
from doc_chunking.cross_page_paragraphs import (
    PRODUCER,
    evaluate_cross_page_paragraph_boundaries,
    propose_cross_page_paragraph_relations,
)


def make_ir(spec):
    pages = {}
    for page_no, block_id, text, kind, bbox in spec:
        page = pages.setdefault(page_no, {
            "page_id": f"p{page_no}", "page_no": page_no,
            "width": 600, "height": 800, "blocks": [],
        })
        page["blocks"].append({
            "block_id": block_id, "page_id": page["page_id"], "block_type": kind,
            "bbox": bbox, "text": text, "reading_order": len(page["blocks"]),
        })
    return {"document_id": "doc1", "pages": [pages[key] for key in sorted(pages)]}


LOW = [10, 700, 400, 780]
HIGH = [10, 20, 400, 60]


def evaluate(spec):
    ir = make_ir(spec)
    return evaluate_cross_page_paragraph_boundaries(normalize_document(ir), ir=ir)


def propose(spec):
    ir = make_ir(spec)
    return propose_cross_page_paragraph_relations(normalize_document(ir), ir=ir)


def test_two_strong_signals_reach_high_tier():
    entries = evaluate([
        (1, "a", "审批时限为 5 个工作日（", "paragraph", LOW),
        (2, "b", "该期限含法定节假日）", "paragraph", HIGH),
    ])
    assert len(entries) == 1
    entry = entries[0]
    assert entry["tier"] == "high"
    assert set(entry["strong_signals"]) == {"unclosed_bracket", "continuation_head"}
    assert entry["blockers"] == []


def test_single_strong_signal_stays_medium():
    entries = evaluate([
        (1, "a", "本制度适用于全体员工的", "paragraph", LOW),
        (2, "b", "日常报销与差旅审批。", "paragraph", HIGH),
    ])
    assert entries[0]["tier"] == "medium"
    assert entries[0]["strong_signals"] == ["unfinished_tail_word"]


def test_two_medium_signals_reach_medium_without_any_strong_signal():
    entries = evaluate([
        (1, "a", "审批时限为 5 个工作日，", "paragraph", LOW),
        (2, "b", "节假日顺延计算。", "paragraph", HIGH),
    ])
    entry = entries[0]
    assert entry["tier"] == "medium"
    assert entry["strong_signals"] == []
    assert "tail_punctuation" in entry["medium_signals"]
    assert "page_boundary_geometry" in entry["medium_signals"]


def test_sentence_final_tail_blocks_the_proposal():
    entries = evaluate([
        (1, "a", "审批时限为 5 个工作日。", "paragraph", LOW),
        (2, "b", "该期限含法定节假日。", "paragraph", HIGH),
    ])
    assert entries[0]["tier"] == "none"
    assert entries[0]["blockers"] == ["sentence_final_tail"]


def test_right_starting_a_new_item_blocks_the_proposal():
    entries = evaluate([
        (1, "a", "本制度适用于全体员工", "paragraph", LOW),
        (2, "b", "第四条 报销上限为 2000 元。", "paragraph", HIGH),
    ])
    assert entries[0]["tier"] == "none"
    assert "right_starts_new_item" in entries[0]["blockers"]


def test_numbering_continuation_across_pages_is_a_strong_signal():
    entries = evaluate([
        (1, "a", "（3）审批时限为 5 个工作日", "paragraph", LOW),
        (2, "b", "（4）节假日顺延计算", "paragraph", HIGH),
    ])
    assert "numbering_continuation" in entries[0]["strong_signals"]
    assert entries[0]["tier"] == "medium"


def test_clause_numbering_continuation_uses_chinese_numerals():
    entries = evaluate([
        (1, "a", "第三条 审批时限为 5 个工作日", "paragraph", LOW),
        (2, "b", "第四条 报销上限为 2000 元", "paragraph", HIGH),
    ])
    assert "numbering_continuation" in entries[0]["strong_signals"]


def test_only_adjacent_physical_pages_with_same_kind_are_evaluated():
    same_page = evaluate([
        (1, "a", "审批时限为 5 个工作日，", "paragraph", LOW),
        (1, "b", "节假日顺延计算。", "paragraph", HIGH),
    ])
    assert same_page == []

    kind_mismatch = evaluate([
        (1, "a", "审批时限为 5 个工作日，", "paragraph", LOW),
        (2, "b", "节假日顺延计算。", "list_item", HIGH),
    ])
    assert kind_mismatch == []


def test_empty_text_and_claimed_pairs_are_blocked():
    empty = evaluate([
        (1, "a", "   ", "paragraph", LOW),
        (2, "b", "节假日顺延计算。", "paragraph", HIGH),
    ])
    assert empty[0]["blockers"] == ["empty_text"]

    ir = make_ir([
        (1, "a", "审批时限为 5 个工作日，", "paragraph", LOW),
        (2, "b", "节假日顺延计算。", "paragraph", HIGH),
    ])
    blocks = normalize_document(ir)
    claimed = [{"relation_type": "paragraph_continuation", "source_id": "a", "target_id": "b"}]
    entries = evaluate_cross_page_paragraph_boundaries(blocks, claimed, ir=ir)
    assert entries[0]["blockers"] == ["already_claimed"]


def test_geometry_signals_need_page_sizes():
    ir = make_ir([
        (1, "a", "审批时限为 5 个工作日，", "paragraph", LOW),
        (2, "b", "节假日顺延计算。", "paragraph", HIGH),
    ])
    blocks = normalize_document(ir)
    with_geometry = evaluate_cross_page_paragraph_boundaries(blocks, ir=ir)
    without = evaluate_cross_page_paragraph_boundaries(blocks)
    assert "page_boundary_geometry" in with_geometry[0]["medium_signals"]
    assert "page_boundary_geometry" not in without[0]["medium_signals"]


def test_proposals_are_proposed_and_never_accepted():
    relations = propose([
        (1, "a", "审批时限为 5 个工作日（", "paragraph", LOW),
        (2, "b", "该期限含法定节假日）", "paragraph", HIGH),
    ])
    assert len(relations) == 1
    relation = relations[0]
    assert relation["relation_type"] == "paragraph_continuation"
    # 与表格候选一致：accepted 只写在 metadata，顶层不重复声明。
    assert "accepted" not in relation
    metadata = relation["metadata"]
    assert metadata["status"] == "proposed" and metadata["decision"] == "proposed"
    assert metadata["accepted"] is False
    assert metadata["producer"] == PRODUCER
    assert metadata["confidence_tier"] == "high"
    assert metadata["merge_requires"] == "explicit_acceptance"
    assert metadata["review"] == "recommended"
    assert metadata["left_tail"].endswith("（")
    assert metadata["right_head"].startswith("该")


def test_medium_proposals_require_review():
    relations = propose([
        (1, "a", "本制度适用于全体员工的", "paragraph", LOW),
        (2, "b", "日常报销与差旅审批。", "paragraph", HIGH),
    ])
    assert relations[0]["metadata"]["confidence_tier"] == "medium"
    assert relations[0]["metadata"]["review"] == "required"


def test_prepare_document_proposes_but_never_merges():
    ir = make_ir([
        (1, "a", "审批时限为 5 个工作日（", "paragraph", LOW),
        (2, "b", "该期限含法定节假日）", "paragraph", HIGH),
    ])
    prepared = prepare_document(ir)
    assert len(prepared["proposed_paragraph_relations"]) == 1
    # 候选被注入关系后必然被门禁拒绝，块保持独立。
    assert [block["block_id"] for block in prepared["blocks"]] == ["a", "b"]
    rejected = [
        item for item in prepared["merges"]
        if item["relation_type"] == "paragraph_continuation"
    ]
    assert rejected and rejected[0]["status"] == "rejected"
    assert rejected[0]["reason"] == "relation_not_explicitly_accepted"


def test_explicit_acceptance_merges_the_paragraph():
    ir = make_ir([
        (1, "a", "审批时限为 5 个工作日（", "paragraph", LOW),
        (2, "b", "该期限含法定节假日）", "paragraph", HIGH),
    ])
    ir["relations"] = [{
        "relation_id": "r1", "relation_type": "paragraph_continuation",
        "source_id": "a", "target_id": "b", "accepted": True, "decision": "accepted",
    }]
    prepared = prepare_document(ir)
    assert len(prepared["blocks"]) == 1
    assert prepared["blocks"][0]["text"] == "审批时限为 5 个工作日（\n该期限含法定节假日）"
    merged = [item for item in prepared["merges"] if item["status"] == "merged"]
    assert merged and merged[0]["relation_id"] == "r1"
