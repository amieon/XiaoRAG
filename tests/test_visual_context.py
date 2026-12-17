from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from doc_chunking.engine import chunk_document, load_config
from doc_chunking.validation import validate_result
from doc_chunking.visual_context import attach_visual_context


def _block(block_id, text, bbox, *, page=1, kind="paragraph", native_kind="text", raw_label="text"):
    return {
        "block_id": block_id, "text": text, "page": page, "bbox": bbox,
        "kind": kind, "native_kind": native_kind, "raw_label": raw_label,
    }


def _child(chunk_id, blocks, *, content_kinds=None, body_text=None, context_prefix="", prefix_meta=None):
    body_parts, metadata_blocks = [], []
    for block in blocks:
        body_parts.append({
            "logical_block_id": block["block_id"], "start": 0, "end": len(block["text"]),
            "text": block["text"],
            "source_refs": [{
                "block_id": block["block_id"], "page_number": block["page"],
                "bbox": list(block["bbox"]),
            }],
        })
        metadata_blocks.append({
            "block_id": block["block_id"], "kind": block["kind"],
            "native_kind": block["native_kind"],
            "metadata": {"raw_label": block["raw_label"]},
        })
    body = body_text if body_text is not None else "\n\n".join(block["text"] for block in blocks)
    full = f"{context_prefix}\n\n{body}" if context_prefix else body
    child = {
        "chunk_id": chunk_id, "content_kinds": content_kinds or sorted({
            block["native_kind"] for block in blocks
        }),
        "context_prefix": context_prefix, "body_text": body, "text": full,
        "length": {"characters": len(full), "body_characters": len(body)},
        "source_refs": [{"block_id": block["block_id"], "page_number": block["page"]} for block in blocks],
        "metadata": {"body_parts": body_parts, "block_metadata": metadata_blocks},
    }
    if prefix_meta:
        child["metadata"].update(prefix_meta)
    return child


def _chart(bbox=(100, 100, 400, 300), text="Category | Better off | 72% Less well off | 5%"):
    return _child("doc:p1:c0002", [
        _block("b2", text, bbox, kind="chart", native_kind="chart", raw_label="chart"),
    ], content_kinds=["chart"])


def test_title_like_line_above_chart_becomes_context_prefix():
    line = _block("b1", "% of adults who say their children will be ... better off", (100, 40, 400, 80))
    title_child = _child("doc:p1:c0001", [line])
    chart = _chart()
    before = deepcopy(chart)
    assert attach_visual_context([title_child, chart]) == 1
    assert chart["context_prefix"] == line["text"]
    assert chart["text"] == line["text"] + "\n\n" + chart["body_text"]
    assert chart["length"]["characters"] == len(chart["text"])
    assert chart["body_text"] == before["body_text"]
    assert chart["metadata"]["visual_context"]["source"] == "adjacent_title_line"
    assert chart["metadata"]["visual_context"]["source_block_id"] == "b1"
    assert title_child["context_prefix"] == ""


def test_explicit_caption_wins_even_without_title_cue():
    caption = _block(
        "b1", "Trends in attitudes, 2008 to 2015", (100, 40, 400, 80),
        kind="caption", native_kind="figure_title", raw_label="figure_title",
    )
    chart = _chart()
    attach_visual_context([_child("doc:p1:c0001", [caption]), chart])
    assert chart["context_prefix"] == caption["text"]
    assert chart["metadata"]["visual_context"]["source"] == "adjacent_caption"


def test_heading_directly_above_chart_is_used_when_no_caption():
    heading = _block(
        "b1", "Since 2008, most subgroups are more optimistic", (100, 30, 400, 70),
        kind="heading", native_kind="paragraph_title", raw_label="paragraph_title",
    )
    chart = _chart()
    attach_visual_context([_child("doc:p1:c0001", [heading]), chart])
    assert chart["context_prefix"] == heading["text"]
    assert chart["metadata"]["visual_context"]["source"] == "adjacent_heading"


def test_plain_paragraph_above_chart_is_not_attached():
    paragraph = _block("b1", "This is ordinary body text ending like a sentence.", (100, 40, 400, 80))
    chart = _chart()
    assert attach_visual_context([_child("doc:p1:c0001", [paragraph]), chart]) == 0
    assert chart["context_prefix"] == ""
    assert chart["text"] == chart["body_text"]


def test_paragraph_starting_with_percent_but_ending_with_period_is_rejected():
    paragraph = _block(
        "b1", "% of adults who agree continued to fall across most years.", (100, 40, 400, 80),
    )
    chart = _chart()
    assert attach_visual_context([_child("doc:p1:c0001", [paragraph]), chart]) == 0


def test_block_in_other_column_or_page_is_ignored():
    other_column = _block("b1", "% of adults in the left column", (100, 40, 250, 80))
    chart = _chart(bbox=(300, 100, 560, 300))
    assert attach_visual_context([_child("doc:p1:c0001", [other_column]), chart]) == 0
    other_page = _block("b1", "% of adults on another page", (100, 40, 400, 80), page=2)
    assert attach_visual_context([_child("doc:p1:c0001", [other_page]), chart]) == 0


def test_existing_prefix_is_preserved_and_non_visual_or_empty_chunks_are_untouched():
    line = _block("b1", "% of adults who say better off", (100, 40, 400, 80))
    title_child = _child("doc:p1:c0001", [line])
    chart = _child("doc:p1:c0002", [
        _block("b2", "Category | A | 5%", (100, 100, 400, 300), kind="chart", native_kind="chart", raw_label="chart"),
    ], content_kinds=["chart"], context_prefix="第一章 > 概述")
    text_child = _child("doc:p1:c0003", [_block("b3", "ordinary body", (100, 400, 400, 450))])
    empty_chart = _child("doc:p1:c0004", [
        _block("b4", "", (100, 500, 400, 700), kind="chart", native_kind="chart", raw_label="chart"),
    ], content_kinds=["chart"], body_text="")
    before_text = deepcopy(text_child)
    assert attach_visual_context([title_child, chart, text_child, empty_chart]) == 1
    assert chart["context_prefix"] == "第一章 > 概述\n" + line["text"]
    assert chart["text"].startswith("第一章 > 概述\n" + line["text"] + "\n\nCategory")
    assert text_child == before_text
    assert empty_chart["context_prefix"] == ""


def test_mixed_caption_chart_chunk_is_not_rewritten():
    caption = _block(
        "b2", "My caption", (100, 40, 400, 80),
        kind="caption", native_kind="figure_title", raw_label="figure_title",
    )
    chart = _block("b3", "Year | 2015 | 81", (100, 100, 400, 300), kind="chart", native_kind="chart", raw_label="chart")
    mixed = _child("doc:p1:c0002", [caption, chart], content_kinds=["figure_title", "chart"])
    before = deepcopy(mixed)
    assert attach_visual_context([_child("doc:p1:c0001", [caption]), mixed]) == 0
    assert mixed == before


def test_ir_block_type_chart_gets_adjacent_title_line():
    blocks = [
        {
            "block_id": "b1", "page_id": "p1", "block_type": "text",
            "text": "% of adults who say better off", "reading_order": 0,
            "bbox": [100, 40, 400, 80],
        },
        {
            "block_id": "b2", "page_id": "p1", "block_type": "chart",
            "text": "Category | Percentage Better off | 72% Less well off | 5%",
            "reading_order": 1, "bbox": [100, 100, 400, 300],
        },
    ]
    ir = {
        "document_id": "visual-doc", "schema_version": "0.1",
        "pages": [{"page_id": "p1", "page_no": 1, "width": 500, "height": 400, "blocks": blocks}],
    }
    result = chunk_document(ir, config=load_config())
    chart = [child for child in result["children"] if "chart" in child["content_kinds"]]
    assert len(chart) == 1
    assert chart[0]["context_prefix"].endswith("% of adults who say better off")
    assert chart[0]["text"].startswith(chart[0]["context_prefix"] + "\n\n")
    assert chart[0]["metadata"]["visual_context"]["source"] == "adjacent_title_line"
    assert result["decision"]["counts"]["visual_context_child_count"] == 1
    assert validate_result(result, ir)["status"] == "passed"
