from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from doc_chunking.prepare import prepare_document
from doc_chunking.relations import propose_cross_page_table_relations


def raw_block(page_id, ident, text, order, kind="paragraph", **extra):
    return {
        "block_id": ident, "page_id": page_id, "block_type": kind,
        "bbox": [0, order * 10, 100, order * 10 + 5], "text": text,
        "reading_order": order, **extra,
    }


def table_ir(*, right_rows=None, right_text="表格续页", accepted=None, paragraph=False):
    left_rows = [["Name", "Value"], ["A", 1]]
    right_rows = right_rows if right_rows is not None else [["Name", "Value"], ["B", 2]]
    second_kind = "paragraph" if paragraph else "table"
    second_metadata = {} if paragraph else {
        "rows": right_rows, "header_row_count": 1, "header_status": "confirmed",
    }
    relations = []
    if accepted is not None:
        relations.append({
            "relation_id": "upstream", "relation_type": "cross_page_table",
            "source_id": "left", "target_id": "right",
            "metadata": {"decision": accepted},
        })
    return {
        "document_id": "doc", "pages": [
            {"page_id": "p1", "page_no": 1, "width": 100, "height": 100, "blocks": [
                raw_block("p1", "left", "表格首页", 0, "table", metadata={
                    "rows": left_rows, "header_row_count": 1, "header_status": "confirmed",
                }),
            ]},
            {"page_id": "p2", "page_no": 2, "width": 100, "height": 100, "blocks": [
                raw_block("p2", "header", "页眉", 0, "header"),
                raw_block("p2", "right", right_text, 1, second_kind, metadata=second_metadata),
            ]},
        ], "relations": relations,
    }


def test_repeated_header_proposal_is_auto_accepted_and_merged_by_default():
    original = table_ir()
    snapshot = deepcopy(original)
    prepared = prepare_document(original)
    assert original == snapshot
    proposal, = prepared["proposed_relations"]
    assert proposal["relation_type"] == "cross_page_table"
    assert proposal["source_id"] == "left" and proposal["target_id"] == "right"
    # 提案本身仍保持 proposed 快照；接受状态写在注入关系与决策记录里。
    assert proposal["metadata"]["status"] == "proposed"
    assert proposal["metadata"]["accepted"] is False
    assert "matching_repeated_header_rows:1" in proposal["evidence"]
    assert prepared["cross_page_policy"] == {"table": True, "paragraph": "no"}
    decision, = prepared["cross_page_decisions"]
    assert decision["accepted"] is True
    assert decision["policy"] == "table_default_auto_accept"
    assert len(prepared["blocks"]) == 1
    audit = next(item for item in prepared["merges"] if item["relation_id"] == proposal["relation_id"])
    assert audit["status"] == "merged"


def test_table_auto_accept_can_be_disabled_to_keep_the_old_proposed_only_behavior():
    prepared = prepare_document(
        table_ir(),
        config={"preprocess": {"cross_page_auto_accept": {"table": False, "paragraph": "no"}}},
    )
    assert len(prepared["blocks"]) == 2
    decision, = prepared["cross_page_decisions"]
    assert decision["accepted"] is False
    assert decision["policy"] == "table_policy_disabled"
    audit = next(item for item in prepared["merges"])
    assert audit["status"] == "rejected"
    assert audit["reason"] == "relation_not_explicitly_accepted"


def test_upstream_accepted_table_relation_still_merges_without_duplicate_proposal():
    prepared = prepare_document(table_ir(accepted="accepted"))
    assert prepared["proposed_relations"] == []
    assert len(prepared["blocks"]) == 1
    merged = prepared["blocks"][0]
    assert merged["metadata"]["rows"] == [["Name", "Value"], ["A", 1], ["B", 2]]
    assert prepared["merges"][0]["status"] == "merged"


def test_explicit_continuation_marker_can_propose_without_repeated_header():
    ir = table_ir(right_rows=[["B", 2]], right_text="续表 1")
    ir["pages"][1]["blocks"][1]["metadata"].update(header_row_count=0, header_status="confirmed")
    prepared = prepare_document(ir)
    proposal, = prepared["proposed_relations"]
    assert "explicit_continuation_marker" in proposal["evidence"]
    assert proposal["metadata"]["repeat_header_rows"] == 0
    # 显式续表标记属于文档自声明证据，默认接受并合并。
    assert len(prepared["blocks"]) == 1


def test_different_headers_intervening_body_and_paragraphs_do_not_get_candidates():
    different = prepare_document(table_ir(right_rows=[["Other", "Value"], ["B", 2]]))
    assert different["proposed_relations"] == []

    intervening = table_ir()
    intervening["pages"][1]["blocks"].insert(1, raw_block("p2", "heading", "新章节", 1, "section_heading"))
    intervening["pages"][1]["blocks"][1]["metadata"] = {"heading_level": 1}
    assert prepare_document(intervening)["proposed_relations"] == []

    paragraphs = table_ir(paragraph=True, right_text="这一句话还没有说完")
    paragraphs["pages"][0]["blocks"][0] = raw_block("p1", "left", "另一个未完句", 0)
    prepared = prepare_document(paragraphs)
    assert prepared["proposed_relations"] == []
    assert len(prepared["blocks"]) == 2


def test_unknown_or_mismatched_columns_never_create_candidate():
    ir = table_ir()
    for block in (ir["pages"][0]["blocks"][0], ir["pages"][1]["blocks"][1]):
        block["metadata"]["column_count"] = 2
    ir["pages"][1]["blocks"][1]["metadata"]["column_count"] = 3
    from doc_chunking.model import normalize_document
    assert propose_cross_page_table_relations(normalize_document(ir)) == []
