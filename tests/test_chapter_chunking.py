from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from chapter_tree.tree import ChapterTreeConfig, build_chapter_tree_from_ir
from doc_chunking.engine import chunk_document, load_config
from doc_chunking.validation import validate_result
from doc_parser.preparation import _attach_docx_native_structure, _extract_docx


def ir_with_texts(items: list[tuple[str, str, dict]]) -> dict:
    blocks = []
    for index, (block_id, text, metadata) in enumerate(items):
        blocks.append({
            "block_id": block_id, "page_id": "p0", "block_type": "text", "text": text,
            "reading_order": index, "bbox": [0, index * 10, 10, index * 10 + 5],
            "metadata": metadata,
        })
    return {
        "document_id": "chunks", "schema_version": "0.1",
        "pages": [{"page_id": "p0", "page_no": 1, "width": 100, "height": 1000, "blocks": blocks}],
    }


def test_clause_is_child_boundary_not_extra_chapter_or_parent():
    ir = ir_with_texts([
        ("b0", "第一章 总则", {}),
        ("b1", "第一条 为明确责任，制定本合同。", {}),
        ("b2", "第二条 本合同适用于软件交付。", {}),
        ("b3", "第三条 双方应当遵守约定。", {}),
    ])
    result = chunk_document(ir, config=load_config())
    assert result["decision"]["strategy"] == "chapter_tree"
    assert len(result["parents"]) == 1
    assert len(result["children"]) == 3
    assert [child["clause_path"] for child in result["children"]] == [["第一条"], ["第二条"], ["第三条"]]
    assert result["chapter_tree"]["stats"]["section_count"] == 1
    assert validate_result(result, ir)["status"] == "passed"


def test_native_list_is_not_heading_and_explicit_continuation_stays_together():
    list_metadata = {"list_structures": [{
        "source": "docx_numbering", "num_id": "7", "level": 0,
        "ordinal": 1, "rendered_marker": "1.", "number_format": "decimal",
    }]}
    ir = ir_with_texts([
        ("b0", "1. 安装依赖", list_metadata),
        ("b1", "安装完成后检查版本。", {"list_continuation": True}),
        ("b2", "2. 启动服务", {"list_structures": [{**list_metadata["list_structures"][0], "ordinal": 2}]}),
    ])
    tree, _ = build_chapter_tree_from_ir(ir)
    assert tree["stats"]["heading_block_count"] == 0
    result = chunk_document(ir, config=load_config())
    assert len(result["parents"]) == 1
    assert len(result["children"]) == 1
    child = result["children"][0]
    assert child["metadata"]["split_reasons"] == ["atomic_list_item", "explicit_list_continuation"]
    assert [part["logical_block_id"] for part in child["metadata"]["body_parts"]] == ["b0", "b1", "b2"]
    assert validate_result(result, ir)["status"] == "passed"


def test_real_docx_numbering_is_extracted_and_aligned_by_rendered_marker(tmp_path):
    import pytest
    pytest.importorskip("docx")
    from docx import Document
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    path = tmp_path / "numbered.docx"
    document = Document()
    for text in ("安装依赖", "启动服务"):
        paragraph = document.add_paragraph(text)
        properties = OxmlElement("w:numPr")
        level = OxmlElement("w:ilvl")
        level.set(qn("w:val"), "0")
        number = OxmlElement("w:numId")
        number.set(qn("w:val"), "1")
        properties.extend([level, number])
        paragraph._p.get_or_add_pPr().append(properties)
    document.save(path)
    native = _extract_docx(path)
    assert [item["ordinal"] for item in native["lists"]] == [1, 2]
    assert all(item["source"] == "docx_numbering" for item in native["lists"])
    marker = native["lists"][0]["rendered_marker"]
    rendered = [{"text": f"{marker} 安装依赖"}]
    attached = _attach_docx_native_structure(rendered, native)
    assert attached[0]["list_structure"]["num_id"] == "1"
    assert attached[0]["native_structure_match"] == "unique_exact_text"


def test_empty_heading_and_body_blocks_keep_source_coverage_without_adding_text():
    ir = ir_with_texts([("b0", "", {}), ("b1", "正文。", {}), ("b2", "", {})])
    result = chunk_document(
        ir, config=load_config(),
        predictions=[{"block_id": "b0", "label": "heading", "heading_level": 1}],
    )
    assert len(result["children"]) == 1
    child = result["children"][0]
    assert child["body_text"] == "正文。"
    assert child["source_block_ids"] == ["b0", "b1", "b2"]
    assert child["metadata"]["source_only_empty_block_ids"] == ["b0", "b2"]
    assert [part["logical_block_id"] for part in child["metadata"]["body_parts"]] == ["b1"]
    assert validate_result(result, ir)["status"] == "passed"


def test_wholly_empty_group_has_provenance_but_no_fabricated_text():
    ir = ir_with_texts([("b0", "", {}), ("b1", "", {})])
    result = chunk_document(ir, config=load_config())
    assert len(result["children"]) == 1
    child = result["children"][0]
    assert child["text"] == "" and child["body_text"] == ""
    assert child["source_block_ids"] == ["b0", "b1"]
    assert child["metadata"]["body_parts"] == []
    assert validate_result(result, ir)["status"] == "passed"


def test_excluded_block_predictions_are_scoped_but_unknown_ids_still_fail():
    ir = ir_with_texts([
        ("b0", "页眉", {"raw_label": "header"}),
        ("b1", "真正的正文。", {}),
    ])
    predictions = [
        {"block_id": "b0", "label": "heading", "heading_level": 1},
        {"block_id": "b1", "label": "body", "heading_level": None},
    ]
    result = chunk_document(
        ir, config=load_config(), predictions=predictions, require_predictions=True,
    )
    assert result["chapter_tree"]["stats"]["input_block_count"] == 1
    assert result["chapter_tree"]["stats"]["heading_block_count"] == 0
    assert result["decision"]["counts"]["prediction_input_count"] == 2
    assert result["decision"]["counts"]["prediction_excluded_count"] == 1
    assert result["children"][0]["body_text"] == "真正的正文。"
    assert validate_result(result, ir)["status"] == "passed"

    import pytest
    with pytest.raises(ValueError, match="predictions_reference_unknown_blocks"):
        chunk_document(
            ir, config=load_config(),
            predictions=[*predictions, {"block_id": "not-in-ir", "label": "body"}],
            require_predictions=True,
        )


def test_chunk_cli_emits_structural_chunks_and_tree(tmp_path):
    ir = ir_with_texts([("b0", "第一章 总则", {}), ("b1", "第一条 正文。", {})])
    original = tmp_path / "original.txt"
    original.write_text("完整原始文件", encoding="utf-8")
    from document_identity import DOCUMENT_IDENTITY_SCHEME, document_key_for_source
    ir["source_path"] = str(original.resolve())
    ir["identity_scheme"] = DOCUMENT_IDENTITY_SCHEME
    ir["document_id"] = document_key_for_source(original)
    ir["content_hash"] = hashlib.sha256(original.read_bytes()).hexdigest()
    source = tmp_path / "document.json"
    source.write_text(json.dumps(ir, ensure_ascii=False), encoding="utf-8")
    output = tmp_path / "out"
    completed = subprocess.run([
        sys.executable, str(ROOT / "scripts" / "offline" / "build_chunks.py"),
        "--input", str(source), "--output", str(output), "--mode", "upstream",
    ], cwd=ROOT, text=True, capture_output=True, check=True)
    summary = json.loads(completed.stdout)
    assert summary["parent_count"] == 1 and summary["child_count"] == 1
    lines = (output / "chunks.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert {json.loads(line)["level"] for line in lines} == {"parent", "child"}
    groups = json.loads((output / "chapter-groups.json").read_text(encoding="utf-8"))
    assert groups["schema_version"] == "chapter-groups.v1"
    assert groups["strategy"] == "chapter_tree"
    assert groups["self_check"]["status"] == "passed"
    assert json.loads((output / "self_check.json").read_text(encoding="utf-8"))["integrity"]["status"] == "passed"
    source_manifest = json.loads((output / "source.json").read_text(encoding="utf-8"))
    assert source_manifest["source_path"] == str(original.resolve())
    assert source_manifest["source_sha256"] == ir["content_hash"]
    assert (output / "source/original.txt").read_bytes() == original.read_bytes()


def test_native_fixed_and_chapter_tree_share_the_frozen_groups_contract():
    ir = ir_with_texts([
        ("b0", "原生标题", {"native_structures": [{
            "source": "docx_style", "role": "heading", "heading_level": 1,
        }]}),
        ("b1", "第二章 仅编号提升", {}),
        ("b2", "正文。", {}),
    ])
    native = chunk_document(ir, config=load_config(), structure_strategy="native_fixed")
    ours = chunk_document(ir, config=load_config(), structure_strategy="chapter_tree")
    for result in (native, ours):
        groups = result["chapter_groups"]
        assert groups["schema_version"] == "chapter-groups.v1"
        assert groups["self_check"]["status"] == "passed"
        assert groups["self_check"]["missing_block_count"] == 0
        assert all(group["source_block_ids"] for group in groups["groups"])
        assert validate_result(result, ir)["status"] == "passed"
    assert native["decision"]["strategy"] == "native_fixed"
    assert native["chapter_tree"]["stats"]["heading_block_count"] == 1
    assert ours["chapter_tree"]["stats"]["heading_block_count"] == 2
    assert native["chapter_groups"]["groups"][0]["strategy"] == "native_fixed"

    import pytest
    with pytest.raises(ValueError, match="native_fixed_does_not_consume"):
        chunk_document(
            ir, config=load_config(), structure_strategy="native_fixed",
            predictions=[{"block_id": "b2", "label": "body"}],
        )


def test_modal_structure_quality_and_explicit_caption_survive_the_whole_chain():
    from copy import deepcopy
    from hybrid_retrieval.adapter import adapt_structural_chunks
    from knowledge_extraction.structural import build_structural_relations
    from knowledge_extraction.units import ExtractionUnit

    ir = ir_with_texts([
        ("image", "", {"asset_path": "assets/figure-1.png", "quality_status": "review"}),
        ("caption", "图1 系统结构", {"caption_of": "image"}),
        ("formula", "E=mc^2", {"latex": "E=mc^2", "syntax_status": "valid"}),
        ("table", "| A |\n| 1 |", {"rows": [["A"], [1]], "header_row_count": 1}),
    ])
    blocks = ir["pages"][0]["blocks"]
    blocks[0]["block_type"] = "figure"
    blocks[1]["block_type"] = "figure_caption"
    blocks[2]["block_type"] = "display_formula"
    blocks[3]["block_type"] = "table"
    ir["pages"][0]["image_ref"] = "pages/0001.png"
    ir["pages"][0]["metadata"] = {"quality_status": "review", "route": "vlm"}
    config = deepcopy(load_config())
    config["sizing"].update(min_chars=1, target_chars=1)

    result = chunk_document(ir, config=config)
    assert validate_result(result, ir)["status"] == "passed"
    children = {child["source_block_ids"][0]: child for child in result["children"]}
    image = children["image"]
    assert image["body_text"] == ""
    assert image["content_kinds"] == ["figure"]
    assert image["asset_refs"][0]["path"] == "assets/figure-1.png"
    assert image["quality_status"] == "review"
    assert image["metadata"]["page_contexts"][0]["image_ref"] == "pages/0001.png"
    assert image["metadata"]["page_contexts"][0]["metadata"]["route"] == "vlm"
    assert children["formula"]["metadata"]["block_metadata"][0]["metadata"]["latex"] == "E=mc^2"
    assert children["table"]["metadata"]["block_metadata"][0]["metadata"]["rows"] == [["A"], [1]]
    assert children["caption"]["metadata"]["block_metadata"][0]["metadata"]["caption_of"] == "image"

    security = {"classification": "internal", "allowed_principals": ["group:test"]}
    exported = adapt_structural_chunks(
        result["parents"] + result["children"], security=security, producer="chapter_tree",
    )
    image_asset = next(item for item in exported["asset_units"] if item["source_chunk_id"] == image["chunk_id"])
    assert image_asset["schema_version"] == "retrieval-asset.v1"
    assert image_asset["text_indexed"] is False
    assert image_asset["search_text"] == "图1 系统结构"
    assert image_asset["search_text_sources"][0]["caption_block_id"] == "caption"
    assert image_asset["quality_status"] == "review"
    assert image_asset["asset_refs"][0]["path"] == "assets/figure-1.png"
    formula_unit = next(
        item for item in exported["retrieval_units"]
        if item["source_chunk_id"] == children["formula"]["chunk_id"]
    )
    assert formula_unit["block_metadata"][0]["metadata"]["syntax_status"] == "valid"

    units = [ExtractionUnit.from_dict(item) for item in result["parents"] + result["children"]]
    structural = build_structural_relations(units)
    caption_relations = [item for item in structural.relations if item.relation_type == "caption_of"]
    assert [
        (item.source_id, item.target_id) for item in caption_relations
    ] == [(children["caption"]["chunk_id"], children["image"]["chunk_id"])]
    assert not structural.diagnostics



def test_integrity_validation_rejects_lost_modal_asset_and_page_information():
    from copy import deepcopy
    import pytest

    ir = ir_with_texts([
        ("image", "", {"asset_path": "assets/figure.png", "quality_status": "review"}),
        ("formula", "x^2", {"latex": "x^{2}", "syntax_status": "valid"}),
    ])
    ir["pages"][0]["blocks"][0]["block_type"] = "figure"
    ir["pages"][0]["blocks"][1]["block_type"] = "display_formula"
    ir["pages"][0]["image_ref"] = "pages/0001.png"
    ir["pages"][0]["metadata"] = {"quality_status": "review", "route": "vlm"}
    config = deepcopy(load_config())
    config["sizing"].update(min_chars=1, target_chars=1)
    result = chunk_document(ir, config=config)
    assert validate_result(result, ir)["status"] == "passed"

    lost_formula = deepcopy(result)
    formula = next(item for item in lost_formula["children"] if item["source_block_ids"] == ["formula"])
    formula["metadata"]["block_metadata"][0]["metadata"].pop("latex")
    with pytest.raises(ValueError, match="chunk_integrity_block_metadata_lost"):
        validate_result(lost_formula, ir)

    lost_asset = deepcopy(result)
    image = next(item for item in lost_asset["children"] if item["source_block_ids"] == ["image"])
    image["asset_refs"] = []
    with pytest.raises(ValueError, match="chunk_integrity_asset_refs_differ_from_ir"):
        validate_result(lost_asset, ir)

    lost_page = deepcopy(result)
    lost_page["children"][0]["source_refs"][0]["page_image_ref"] = None
    lost_page["children"][0]["metadata"]["page_contexts"][0]["image_ref"] = None
    with pytest.raises(ValueError, match="chunk_integrity_source_location_differs_from_ir"):
        validate_result(lost_page, ir)


def test_asset_refs_order_does_not_trigger_false_integrity_failure():
    """同一批资产引用仅元素顺序不同应通过校验，漏项仍必须报错。"""
    from copy import deepcopy
    import pytest

    ir = ir_with_texts([
        ("b0", "标题段", {"asset_path": "assets/a0.png"}),
        ("b1", "正文段", {"asset_path": "assets/a1.png"}),
    ])
    config = deepcopy(load_config())
    config["sizing"].update(min_chars=100, target_chars=1000)
    result = chunk_document(ir, config=config)
    multi = [c for c in result["children"] if len(c.get("asset_refs") or []) >= 2]
    assert multi, "测试构造应产生至少一个含 >=2 个资产引用的块"
    target = multi[0]

    swapped = deepcopy(result)
    for c in swapped["children"]:
        if c["chunk_id"] == target["chunk_id"]:
            c["asset_refs"] = list(reversed(c["asset_refs"]))
    assert validate_result(swapped, ir)["status"] == "passed"

    missing = deepcopy(swapped)
    for c in missing["children"]:
        if c["chunk_id"] == target["chunk_id"]:
            c["asset_refs"] = c["asset_refs"][:1]
    with pytest.raises(ValueError, match="chunk_integrity_asset_refs_differ_from_ir"):
        validate_result(missing, ir)
