from __future__ import annotations

from copy import deepcopy
import hashlib
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hybrid_retrieval.search_corpus import asset_search_records
from hybrid_retrieval.table_rows import (
    TABLE_SEARCH_NORMALIZATION,
    normalized_table_search_text,
    table_row_records,
)
from hybrid_retrieval.tokenizer import TOKENIZER_VERSION, tokenize
from online import EvidenceTaskService, build_query_plan
from online.page_hints import parse_page_hints


SECURITY = {"classification": "internal", "allowed_principals": ["group:dev"]}
MARKUP = (
    "Index of /paws-public/ <fcel>File Name<fcel>File Size<fcel>Date<nl>"
    "<fcel>Parent directory/<fcel>-<fcel>-<nl>"
    "<fcel>UniversalBot.ipynb<fcel>555<fcel>05-Jul-2019 11:09<nl>"
    "<fcel>VariousTests.ipynb<fcel>8704<fcel>08-Jun-2019 14:33"
)


def test_tokenizer_emits_sub_tokens_for_domains_but_not_numbers():
    assert TOKENIZER_VERSION == "unicode-cjk-bigram-v2"
    assert "wiki" in tokenize("https://w.wiki/6gb")
    assert tokenize("18.29") == ["18.29"]
    assert tokenize("2012-13") == ["2012-13"]


def test_table_markup_is_rewritten_into_header_value_search_text():
    normalized = normalized_table_search_text(MARKUP)
    assert normalized is not None
    assert "表头：File Name | File Size | Date" in normalized
    assert "File Size：555" in normalized
    assert "fcel" not in normalized and "ecel" not in normalized
    assert normalized_table_search_text("plain text") is None
    assert normalized_table_search_text("<fcel>a<fcel>b") is None


def test_table_markup_with_mismatched_columns_preserves_raw_text_instead_of_guessing():
    four_headers = "<fcel>A<fcel>B<fcel>C<fcel>D<nl><fcel>1<fcel>2<fcel>3<fcel>4<fcel>5<nl>"
    five_headers = "<fcel>A<fcel>B<fcel>C<fcel>D<fcel>E<nl><fcel>1<fcel>2<fcel>3<fcel>4<nl>"
    assert normalized_table_search_text(four_headers) is None
    assert normalized_table_search_text(five_headers) is None


def test_table_markup_merge_tokens_do_not_leak_into_search_text():
    text = "<fcel>A<lcel><nl><fcel>1<fcel>2<nl><ucel><ucel><nl>"
    normalized = normalized_table_search_text(text)
    assert normalized is not None
    assert all(token not in normalized for token in ("fcel", "ecel", "lcel", "ucel", "xcel", "<nl>"))


def test_page_hints_are_parsed_deterministically():
    assert parse_page_hints("the orange box in page 47") == [47]
    assert parse_page_hints("see pages 47-49") == [47, 48, 49]
    assert parse_page_hints("第 47 页的表格") == [47]
    assert parse_page_hints("p.98 table") == [98]
    assert parse_page_hints("no page reference here") is None


def _asset(search_text: str | None) -> dict:
    return {
        "schema_version": "retrieval-asset.v1",
        "asset_unit_id": "native_fixed:doc1:c1:assets",
        "unit_id": "native_fixed:doc1:c1",
        "document_id": "doc1",
        "parent_id": "native_fixed:doc1:p1",
        "source_parent_id": "p1",
        "title_path": [],
        "clause_path": [],
        "kind": "flat",
        "content_kinds": ["chart"],
        "asset_refs": [{
            "block_id": "b1", "path": "assets/a.png",
            "file": {"schema_version": "asset-file.v1", "path": "assets/aa/a.png",
                     "sha256": "0" * 64, "size_bytes": 1, "mime_type": "image/png"},
        }],
        "quality_status": "pass",
        "quality": {"status": "pass"},
        "body_text": "",
        "context_prefix": "",
        "text_indexed": False,
        "search_text": search_text,
        "search_text_indexed": search_text is not None,
        "search_text_origin": "explicit_caption" if search_text else None,
        "search_text_sources": (
            [{"type": "caption_metadata.caption_of", "caption_block_id": "cap",
              "target_block_id": "b1", "text": search_text}] if search_text else []
        ),
        "search_text_content_hash": None,
        "source_refs": [{"block_id": "b1", "page_number": 47}],
        "native_refs": [],
        "page_numbers": [47],
        "security": deepcopy(SECURITY),
        "provenance": {"producer": "native_fixed"},
        "block_metadata": [{"block_id": "b1", "metadata": {"raw_label": "chart"}}],
        "page_contexts": [],
    }


def test_asset_inventory_records_are_opt_in():
    asset = _asset("图1 系统结构")
    assert [row["search_text_origin"] for row in asset_search_records([asset])] == ["explicit_caption"]
    records = asset_search_records([asset], include_inventory=True)
    origins = [row["search_text_origin"] for row in records]
    assert origins == ["explicit_caption", "asset_inventory"]
    inventory = records[1]
    assert inventory["unit_id"].endswith(":inventory")
    assert inventory["body_text"] == ""
    assert inventory["derivation"] == "derived_asset_inventory_not_original_body"
    assert "page 47" in inventory["search_text"]
    assert "chart" in inventory["search_text"]
    assert "caption: 图1 系统结构" in inventory["search_text"]
    # 无题注资产也能进清单，题注显式标记为 none。
    uncaptioned = asset_search_records([_asset(None)], include_inventory=True)
    assert len(uncaptioned) == 1
    assert "caption: none" in uncaptioned[0]["search_text"]


def _table_unit(unit_id: str = "native_fixed:doc1:c1", *, pages=(98,)) -> dict:
    return {
        "schema_version": "retrieval-unit.v1",
        "unit_id": unit_id,
        "source_chunk_id": "c1",
        "document_id": "doc1",
        "parent_id": "native_fixed:doc1:p1",
        "embedding_text": MARKUP,
        "body_text": MARKUP,
        "context_prefix": "",
        "title_path": [],
        "clause_path": [],
        "content_kinds": ["table"],
        "asset_refs": [],
        "quality_status": "pass",
        "quality": {"status": "pass"},
        "source_refs": [{"block_id": "b1", "page_number": pages[0]}],
        "native_refs": [],
        "page_numbers": list(pages),
        "security": deepcopy(SECURITY),
        "provenance": {"producer": "native_fixed"},
        "content_hash": hashlib.sha256(MARKUP.encode("utf-8")).hexdigest(),
        "block_metadata": [{
            "block_id": "b1", "kind": "table", "quality_status": "pass",
            "metadata": {"table_structure": {
                "schema_version": "table-structure.v1",
                "row_count": 3, "column_count": 3, "header_row_count": 1,
                "cells": [
                    {"row_index": 0, "col_index": 0, "row_span": 1, "col_span": 1,
                     "text": "File Name", "is_header": True},
                    {"row_index": 0, "col_index": 1, "row_span": 1, "col_span": 1,
                     "text": "File Size", "is_header": True},
                    {"row_index": 0, "col_index": 2, "row_span": 1, "col_span": 1,
                     "text": "Date", "is_header": True},
                    {"row_index": 1, "col_index": 0, "row_span": 1, "col_span": 1, "text": "UniversalBot.ipynb"},
                    {"row_index": 1, "col_index": 1, "row_span": 1, "col_span": 1, "text": "555"},
                    {"row_index": 1, "col_index": 2, "row_span": 1, "col_span": 1, "text": "05-Jul-2019"},
                    {"row_index": 2, "col_index": 0, "row_span": 1, "col_span": 1, "text": "VariousTests.ipynb"},
                    {"row_index": 2, "col_index": 1, "row_span": 1, "col_span": 1, "text": "8704"},
                    {"row_index": 2, "col_index": 2, "row_span": 1, "col_span": 1, "text": "08-Jun-2019"},
                ],
            }},
        }],
    }


def _text_unit(unit_id: str, text: str, *, pages) -> dict:
    return {
        "schema_version": "retrieval-unit.v1",
        "unit_id": unit_id,
        "document_id": "doc1",
        "parent_id": "native_fixed:doc1:p1",
        "embedding_text": text,
        "body_text": text,
        "context_prefix": "",
        "title_path": [],
        "clause_path": [],
        "source_refs": [{"block_id": f"block:{unit_id}", "page_number": pages[0]}],
        "page_numbers": list(pages),
        "security": deepcopy(SECURITY),
        "quality_status": "pass",
        "content_hash": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "asset_refs": [],
    }


class FakeSession:
    def __init__(self, units, responder=None):
        self.units_by_id = {unit["unit_id"]: unit for unit in units}
        self.responder = responder
        self.calls = []

    def search(self, query, **options):
        self.calls.append((query, deepcopy(options)))
        allowed = options["allowed_unit_ids"]
        ids = (
            self.responder(query, options)
            if self.responder is not None else sorted(allowed)
        )
        ids = [uid for uid in ids if uid in allowed]
        return [
            {"unit_id": uid, "mode": "fake", "rank": rank, "score": 1.0 / rank}
            for rank, uid in enumerate(ids, 1)
        ]


def test_table_family_expansion_adds_sibling_rows_and_parent_unit():
    unit = _table_unit()
    rows = table_row_records([unit])
    session = FakeSession([unit, *rows])
    service = EvidenceTaskService(session, index_id="sha256:test")
    result = service.build_task_context(
        build_query_plan("最小的两个文件大小之和是多少"), principals=["group:dev"],
    )
    unit_ids = {row["unit_id"] for row in result["evidence"]}
    assert unit["unit_id"] in unit_ids
    assert {row["unit_id"] for row in rows} <= unit_ids


def test_page_hint_filter_restricts_candidates_and_falls_back():
    page47 = _text_unit("native_fixed:doc1:c47", "orange box url https://w.wiki/6gb", pages=(47,))
    page80 = _text_unit("native_fixed:doc1:c80", "other page content", pages=(80,))
    session = FakeSession([page47, page80])
    service = EvidenceTaskService(session, index_id="sha256:test")
    result = service.build_task_context(
        build_query_plan("what is the web address in the orange box in page 47"),
        principals=["group:dev"],
    )
    group = result["evidence_groups"][0]
    assert group["page_hints"] == [47]
    assert group["page_filter"]["applied"] is True
    assert {row["unit_id"] for row in result["evidence"]} == {page47["unit_id"]}
    # 第一次检索只在页码过滤后的候选里发生。
    assert session.calls[0][1]["allowed_unit_ids"] == {page47["unit_id"]}


def test_page_hint_filter_uses_printed_page_offset():
    # 题面说 page 2，文档印刷页码 = 物理页 - 3，所以证据在物理页 5
    printed = _text_unit("native_fixed:doc1:c05", "strategy map rectangle text", pages=(5,))
    other = _text_unit("native_fixed:doc1:c09", "unrelated appendix text", pages=(9,))
    session = FakeSession([printed, other])
    session.local_manifest = {"page_number_offsets": {"doc1": -3}}
    service = EvidenceTaskService(session, index_id="sha256:test")
    result = service.build_task_context(
        build_query_plan("what is on page 2"), principals=["group:dev"],
    )
    group = result["evidence_groups"][0]
    assert group["page_hints"] == [2]
    assert group["page_filter"]["applied"] is True
    assert {row["unit_id"] for row in result["evidence"]} == {printed["unit_id"]}
    assert session.calls[0][1]["allowed_unit_ids"] == {printed["unit_id"]}


def test_page_hint_filter_still_matches_physical_page_without_offset():
    page47 = _text_unit("native_fixed:doc1:c47", "orange box text", pages=(47,))
    page50 = _text_unit("native_fixed:doc1:c50", "other content", pages=(50,))
    session = FakeSession([page47, page50])
    service = EvidenceTaskService(session, index_id="sha256:test")
    result = service.build_task_context(
        build_query_plan("what is on page 47"), principals=["group:dev"],
    )
    assert {row["unit_id"] for row in result["evidence"]} == {page47["unit_id"]}


def test_open_evidence_injects_linked_visual_unit():
    visual = _text_unit("native_fixed:doc1:c1", "figure text bbox1 bbox2", pages=(47,))
    visual["content_kinds"] = ["image"]
    visual["source_refs"] = [{"block_id": "b1", "page_number": 47}]
    inventories = asset_search_records([_asset(None)], include_inventory=True)
    asset = next(record for record in inventories if record["search_text_origin"] == "asset_inventory")
    session = FakeSession([visual, asset], responder=lambda query, options: [asset["unit_id"]])
    service = EvidenceTaskService(session, index_id="sha256:test")
    plan = build_query_plan("what does the figure show")
    first = service.build_task_context(plan, principals=["group:dev"])
    asset_row = next(row for row in first["evidence"] if row["unit_id"] == asset["unit_id"])
    assert asset_row["record_type"] == "asset"
    assert vision_unit_ids(first) == []
    second = service.build_task_context(
        plan, principals=["group:dev"], open_evidence=[asset_row],
    )
    opened = [row for row in second["evidence"] if row["unit_id"] == visual["unit_id"]]
    assert len(opened) == 1
    assert opened[0]["retrieval"]["mode"] == "opened"
    assert opened[0]["retrieval"]["opened_from"] == asset_row["evidence_id"]
    assert "bbox1 bbox2" in opened[0]["body_text"]


def vision_unit_ids(context):
    return [row["unit_id"] for row in context["evidence"] if row["unit_id"] == "native_fixed:doc1:c1"]


def test_open_evidence_ignores_non_asset_rows():
    visual = _text_unit("native_fixed:doc1:c1", "figure text", pages=(47,))
    visual["content_kinds"] = ["image"]
    visual["source_refs"] = [{"block_id": "b1", "page_number": 47}]
    session = FakeSession([visual], responder=lambda query, options: [visual["unit_id"]])
    service = EvidenceTaskService(session, index_id="sha256:test")
    plan = build_query_plan("what does the figure show")
    row = {"evidence_id": "ev_text", "record_type": "text", "unit_id": "native_fixed:doc1:c1",
           "document_id": "doc1", "source_refs": [{"block_id": "b1"}]}
    context = service.build_task_context(plan, principals=["group:dev"], open_evidence=[row])
    modes = {row.get("retrieval", {}).get("mode") for row in context["evidence"]}
    assert "opened" not in modes


def test_page_hint_filter_falls_back_when_no_candidate_matches():
    page80 = _text_unit("native_fixed:doc1:c80", "only page eighty content", pages=(80,))
    session = FakeSession([page80])
    service = EvidenceTaskService(session, index_id="sha256:test")
    result = service.build_task_context(
        build_query_plan("what is on page 47"), principals=["group:dev"],
    )
    group = result["evidence_groups"][0]
    assert group["page_filter"]["applied"] is False
    assert group["page_filter"]["fallback_used"] is False
    # 过滤后候选为空时退回全量候选，页码写错不至于直接无证据。
    assert {row["unit_id"] for row in result["evidence"]} == {page80["unit_id"]}


def test_asset_inventory_evidence_is_marked_derived():
    asset = _asset(None)
    records = asset_search_records([asset], include_inventory=True)
    session = FakeSession(records)
    service = EvidenceTaskService(session, index_id="sha256:test")
    result = service.build_task_context(
        build_query_plan("how many charts are in this report"), principals=["group:dev"],
    )
    evidence = result["evidence"][0]
    assert evidence["record_type"] == "asset"
    assert evidence["evidence_origin"] == "derived_asset_inventory_text"
    assert evidence["derivation"] == "derived_asset_inventory_not_original_body"
    assert evidence["body_text"] == ""
    assert "asset inventory" in evidence["search_text"]


def test_search_view_normalization_constant_is_stable():
    assert TABLE_SEARCH_NORMALIZATION == "table_markup_v1"


def test_asset_inventory_is_excluded_from_non_counting_queries():
    from online.service import inventory_query

    assert inventory_query("how many charts are in this report") is True
    assert inventory_query("list all tables in this document") is True
    assert inventory_query("这份报告有多少张图") is True
    assert inventory_query("What year is the report for?") is False

    text_unit = _text_unit("native_fixed:doc1:c5", "Highlights of the year 2015", pages=(3,))
    inventory = asset_search_records([_asset(None)], include_inventory=True)[0]
    session = FakeSession([text_unit, inventory])
    service = EvidenceTaskService(
        session, index_id="sha256:test",
        routing={"asset_inventory_scope": "counting_only"},
    )

    generic = service.build_task_context(
        build_query_plan("What year is the report for?"), principals=["group:dev"],
    )
    assert {row["unit_id"] for row in generic["evidence"]} == {text_unit["unit_id"]}
    assert session.calls[0][1]["allowed_unit_ids"] == {text_unit["unit_id"]}

    counting = service.build_task_context(
        build_query_plan("how many charts are in this report"), principals=["group:dev"],
    )
    assert inventory["unit_id"] in {row["unit_id"] for row in counting["evidence"]}


def test_asset_inventory_scope_can_be_forced_on_or_off():
    text_unit = _text_unit("native_fixed:doc1:c5", "Highlights of the year 2015", pages=(3,))
    inventory = asset_search_records([_asset(None)], include_inventory=True)[0]
    session = FakeSession([text_unit, inventory])
    # 默认必须保留资产清单：例如 000028 依赖第47页资产题注（Wiki Query Service code）
    # 才能确定网址属于"橙色框"里的链接，通用查询屏蔽清单会让答案退回"证据不足"。
    default = EvidenceTaskService(session, index_id="sha256:test")
    result = default.build_task_context(
        build_query_plan("What year is the report for?"), principals=["group:dev"],
    )
    assert inventory["unit_id"] in {row["unit_id"] for row in result["evidence"]}

    always = EvidenceTaskService(
        session, index_id="sha256:test", routing={"asset_inventory_scope": "always"},
    )
    result = always.build_task_context(
        build_query_plan("What year is the report for?"), principals=["group:dev"],
    )
    assert inventory["unit_id"] in {row["unit_id"] for row in result["evidence"]}

    never_session = FakeSession([text_unit, inventory])
    never = EvidenceTaskService(
        never_session, index_id="sha256:test", routing={"asset_inventory_scope": "never"},
    )
    result = never.build_task_context(
        build_query_plan("how many charts are in this report"), principals=["group:dev"],
    )
    assert inventory["unit_id"] not in {row["unit_id"] for row in result["evidence"]}

    with pytest.raises(ValueError, match="asset_inventory_scope"):
        EvidenceTaskService(
            FakeSession([text_unit]), index_id="sha256:test",
            routing={"asset_inventory_scope": "sometimes"},
        )


def _asset_variant(index: int) -> dict:
    asset = _asset(None)
    suffix = f"c{index}"
    asset["asset_unit_id"] = f"native_fixed:doc1:{suffix}:assets"
    asset["unit_id"] = f"native_fixed:doc1:{suffix}"
    asset["asset_refs"][0]["block_id"] = f"b{index}"
    asset["source_refs"] = [{"block_id": f"b{index}", "page_number": 40 + index}]
    asset["page_numbers"] = [40 + index]
    asset["block_metadata"] = [{"block_id": f"b{index}", "metadata": {"raw_label": "image"}}]
    return asset


def test_full_scan_enumerates_complete_asset_inventory_for_counting_queries():
    records = asset_search_records([_asset_variant(i) for i in range(3)], include_inventory=True)
    assert len(records) == 3
    # 检索只返回一条，full_scan 仍须补全全部清单记录（确定性全量，不靠 top_k）。
    session = FakeSession(records, responder=lambda query, options: [records[0]["unit_id"]])
    service = EvidenceTaskService(session, index_id="sha256:test")
    result = service.build_task_context(
        build_query_plan("how many charts are in this report"), principals=["group:dev"],
    )
    evidence = result["evidence"]
    assert {row["unit_id"] for row in evidence} == {row["unit_id"] for row in records}
    assert any(row["retrieval"].get("mode") == "full_scan" for row in evidence)
    attempts = result["evidence_groups"][0]["search_attempts"]
    assert attempts[0]["full_scan"] == {"applied": True, "record_count": 3, "truncated": False}


def test_full_scan_can_be_disabled_by_routing_config():
    records = asset_search_records([_asset_variant(i) for i in range(3)], include_inventory=True)
    session = FakeSession(records, responder=lambda query, options: [records[0]["unit_id"]])
    service = EvidenceTaskService(
        session, index_id="sha256:test", routing={"full_scan": "off"},
    )
    result = service.build_task_context(
        build_query_plan("how many charts are in this report"), principals=["group:dev"],
    )
    assert {row["unit_id"] for row in result["evidence"]} == {records[0]["unit_id"]}
    with pytest.raises(ValueError, match="full_scan"):
        EvidenceTaskService(session, index_id="sha256:test", routing={"full_scan": "sometimes"})


def test_inventory_query_ignores_superlative_number_of_and_non_enumerative_what_which():
    from online.service import inventory_query

    # 最值比较里的 "least/most number of" 不是计数题（000024 / 000018）。
    assert inventory_query(
        "which mission includes the launch of least number of satellites?"
    ) is False
    assert inventory_query(
        "which continent has the most number of registered participant?"
    ) is False
    # "What does the map show?" / "in the chart" 是问图内容，不是枚举资产（000020 / 000015）。
    assert inventory_query("What does the map in the report shows?") is False
    assert inventory_query(
        "What range does red color represents in the chart that tracks the West Nile Virus?"
    ) is False
    assert inventory_query(
        "Among all charts in this report, how many compare the general public with Latinos?"
    ) is True
    assert inventory_query(
        "How many charts and tables in this report are sourced from annual totals?"
    ) is True


def test_full_scan_asset_inventory_keeps_priority_while_section_scan_yields_to_bm25():
    from online.service import EvidenceTaskService

    records = asset_search_records([_asset_variant(i) for i in range(3)], include_inventory=True)
    text = _text_unit("native_fixed:doc1:c9", "正文证据" * 2000, pages=(9,))
    session = FakeSession(
        [text, *records],
        responder=lambda query, options: [text["unit_id"], records[0]["unit_id"]],
    )
    service = EvidenceTaskService(session, index_id="sha256:test")
    result = service.build_task_context(
        build_query_plan(
            "how many charts are in this report",
            limits={
                "top_k": 10, "candidate_k": 10, "max_refill_rounds": 0,
                "context_budget_chars": 12000,
            },
        ),
        principals=["group:dev"],
    )
    # 预算被正文耗尽时，紧凑的资产清单仍须全部保留在上下文里。
    retained = {row["unit_id"] for row in result["evidence"]}
    assert {row["unit_id"] for row in records} <= retained
    inventory_rows = [
        row for row in result["evidence"]
        if row["retrieval"].get("full_scan_kind") == "asset_inventory"
    ]
    assert {row["retrieval"].get("mode") for row in inventory_rows} == {"full_scan"}
    assert all("rank" not in row["retrieval"] for row in inventory_rows)

    # 非视觉计数题的章节全量记录排在正常 BM25 命中之后，不挤掉相关正文。
    section = _text_unit("native_fixed:doc1:c1", "第一节" * 1500, pages=(1,))
    hit = _text_unit("native_fixed:doc1:c2", "命中的正文", pages=(2,))
    session = FakeSession(
        [section, hit], responder=lambda query, options: [hit["unit_id"]],
    )
    service = EvidenceTaskService(session, index_id="sha256:test")
    result = service.build_task_context(
        build_query_plan(
            "how many chapters are in this report",
            limits={
                "top_k": 10, "candidate_k": 10, "max_refill_rounds": 0,
                "context_budget_chars": 2000,
            },
        ),
        principals=["group:dev"],
    )
    assert result["evidence"][0]["unit_id"] == hit["unit_id"]
    assert result["evidence"][0]["retrieval"].get("mode") != "full_scan"
    assert any(
        row["retrieval"].get("full_scan_kind") == "section_unit"
        for row in result["evidence"]
    ) is False


def test_visual_noise_filter_drops_corrupted_ocr_but_keeps_real_visual_text():
    from hybrid_retrieval.adapter import _visual_noise_reason

    def child(text, kinds=("image",), with_asset=True):
        return {
            "body_text": text, "content_kinds": list(kinds),
            "asset_refs": [{"block_id": "b1"}] if with_asset else [],
            "metadata": {},
        }

    assert _visual_noise_reason(child("◇ ◇ ◇ ◇")) == "visual_noise_no_alphanumeric"
    assert _visual_noise_reason(child("←→")) == "visual_noise_trivial_text"
    assert _visual_noise_reason(child("1m 1.5m 1.5m 1.5m")) == "visual_noise_no_word"
    assert _visual_noise_reason(child("/\n\n^\n\n1\n\n🏆\n\nL\n\nSARAL\n\n1\n\n🌙\n\nD\n\nCommercial")) == "visual_noise_single_char_tokens"
    assert _visual_noise_reason(child("Semi-cryogenic Cold Flow Test facility at IPRC")) is None
    # 无 OCR 文本的纯照片是合法视觉资产（机构外观照），不能按噪声过滤。
    assert _visual_noise_reason(child("")) is None
    # 混合了 vision_footnote 的图表块不按纯视觉噪声处理。
    assert _visual_noise_reason(child("←→", kinds=("chart", "vision_footnote"))) is None
    # 没有资产引用的正文块永不误删。
    assert _visual_noise_reason(child("←→", with_asset=False)) is None
