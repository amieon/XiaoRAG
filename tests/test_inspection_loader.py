"""查看器装配层回归：用合成产物验证跨层 join 与缺层降级。"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from inspection import loader  # noqa: E402
from inspection.server import ViewerState  # noqa: E402

DOCUMENT_ID = "demo"


def _write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


def _write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )


def _block(block_id: str, page_id: str, block_type: str, bbox, text: str, order: int) -> dict:
    return {
        "block_id": block_id, "page_id": page_id, "block_type": block_type,
        "bbox": bbox, "polygon": None, "text": text, "reading_order": order,
        "confidence": 0.91, "parent_id": None,
        "source": {"engine": "light_ocr", "raw_block_id": f"raw-{block_id}", "raw_page": 1},
        "metadata": {"quality": {"status": "pass"}},
    }


def build_fixture(root: Path, *, full: bool = True) -> Path:
    parsed = root / "parsed"
    document_path = parsed / "documents" / DOCUMENT_ID / "results" / "document.json"
    _write_json(document_path, {
        "schema_version": "document-ir.v1", "document_id": DOCUMENT_ID,
        "source_path": "demo.pdf", "content_hash": "abc",
        "pages": [
            {
                "page_id": "p0001", "page_no": 1, "width": 1000, "height": 1400,
                "image_ref": "pages/0001.png", "metadata": {},
                "blocks": [
                    _block("b1", "p0001", "heading", [100, 100, 500, 140], "第一章 总则", 0),
                    _block("b2", "p0001", "paragraph", [100, 160, 900, 260], "甲方为X公司。", 1),
                    _block("b3", "p0001", "image", [100, 300, 600, 600], "", 2),
                ],
            },
            {
                "page_id": "p0002", "page_no": 2, "width": 1000, "height": 1400,
                "image_ref": "pages/0002.png", "metadata": {},
                "blocks": [
                    _block("b4", "p0002", "table", [100, 100, 900, 500], "表1", 0),
                ],
            },
        ],
        "relations": [{
            "relation_id": "rel1", "relation_type": "paragraph_continuation",
            "source_id": "b2", "target_id": "b4", "confidence": 0.8, "evidence": [], "metadata": {},
        }],
    })
    _write_json(parsed / "manifest.json", {"schema_version": "preparation.v1", "pages": []})
    (parsed / "pages").mkdir(parents=True, exist_ok=True)
    (parsed / "pages" / "0001.png").write_bytes(b"fake-png")
    if not full:
        return document_path

    _write_jsonl(root / "headings.jsonl", [
        {"document_id": DOCUMENT_ID, "block_id": "b1", "label": "heading", "confidence": 0.93,
         "level": 2, "parent_id": "h0", "heading_id": "h1"},
        {"document_id": DOCUMENT_ID, "block_id": "b2", "label": "body", "confidence": 0.99},
    ])
    _write_jsonl(root / "chunks" / "chunks.jsonl", [
        {"schema_version": "structural-chunk.v1", "document_id": DOCUMENT_ID, "chunk_id": "c0",
         "level": "parent", "parent_id": None, "child_ids": ["c1"], "kind": "body",
         "title_path": ["第一章 总则"], "page_numbers": [1], "page_start": 1, "page_end": 1,
         "text": "第一章 总则\n甲方为X公司。", "body_text": "甲方为X公司。",
         "length": {"characters": 16}, "quality_status": "pass",
         "source_block_ids": ["b1", "b2"], "asset_refs": [], "metadata": {"split_reasons": []}},
        {"schema_version": "structural-chunk.v1", "document_id": DOCUMENT_ID, "chunk_id": "c1",
         "level": "child", "parent_id": "c0", "child_ids": [], "kind": "body",
         "title_path": ["第一章 总则"], "page_numbers": [1], "page_start": 1, "page_end": 1,
         "text": "甲方为X公司。", "body_text": "甲方为X公司。",
         "length": {"characters": 8}, "quality_status": "pass",
         "source_block_ids": ["b2"], "asset_refs": [], "metadata": {"split_reasons": ["length"]}},
        {"schema_version": "structural-chunk.v1", "document_id": DOCUMENT_ID, "chunk_id": "c3",
         "level": "child", "parent_id": "c0", "child_ids": [], "kind": "asset",
         "title_path": ["第一章 总则"], "page_numbers": [1], "page_start": 1, "page_end": 1,
         "text": "", "body_text": "", "length": {"characters": 0}, "quality_status": "pass",
         "source_block_ids": ["b3"], "asset_refs": [{"block_id": "b3", "kind": "image"}],
         "metadata": {"split_reasons": []}},
        {"schema_version": "structural-chunk.v1", "document_id": DOCUMENT_ID, "chunk_id": "c4",
         "level": "child", "parent_id": "c0", "child_ids": [], "kind": "table",
         "title_path": ["第一章 总则"], "page_numbers": [2], "page_start": 2, "page_end": 2,
         "text": "表1", "body_text": "表1", "length": {"characters": 2}, "quality_status": "pass",
         "source_block_ids": ["b4"], "asset_refs": [], "metadata": {"split_reasons": []}},
    ])
    _write_json(root / "chunks" / "chapter-tree.json", {
        "schema_version": "chapter-tree.v1",
        "nodes": [{"block_id": "b1", "level": 2, "title": "第一章 总则",
                   "title_path": ["第一章 总则"], "kind": "section", "source": "explicit_numbering"}],
    })

    export = root / "retrieval"
    _write_jsonl(export / "retrieval-units.jsonl", [
        {"schema_version": "retrieval-unit.v1", "unit_id": "demo:c1", "source_chunk_id": "c1",
         "document_id": DOCUMENT_ID, "parent_id": "demo:c0", "kind": "body",
         "title_path": ["第一章 总则"], "embedding_text": "甲方为X公司。", "body_text": "甲方为X公司。",
         "source_refs": [{"block_id": "b2"}], "page_numbers": [1], "content_hash": "hash-c1",
         "security": {"classification": "internal"}},
        {"schema_version": "retrieval-unit.v1", "unit_id": "demo:c4", "source_chunk_id": "c4",
         "document_id": DOCUMENT_ID, "parent_id": "demo:c0", "kind": "table",
         "title_path": ["第一章 总则"], "embedding_text": "表1", "body_text": "表1",
         "source_refs": [{"block_id": "b4"}], "page_numbers": [2], "content_hash": "hash-c4",
         "table_row_scope": {"row_start": 1, "row_end": 3}},
    ])
    _write_jsonl(export / "retrieval-parents.jsonl", [
        {"schema_version": "retrieval-parent.v1", "parent_id": "demo:c0", "source_parent_id": "c0",
         "document_id": DOCUMENT_ID, "text": "第一章 总则\n甲方为X公司。", "body_text": "甲方为X公司。",
         "title_path": ["第一章 总则"], "child_ids": ["demo:c1"]},
    ])
    _write_jsonl(export / "retrieval-assets.jsonl", [
        {"schema_version": "retrieval-asset.v1", "asset_unit_id": "demo:c3:assets", "unit_id": "demo:c3",
         "source_chunk_id": "c3", "document_id": DOCUMENT_ID,
         "asset_refs": [{"block_id": "b3", "kind": "image"}],
         "search_text": "图1 架构图", "search_text_origin": "explicit_caption",
         "search_text_sources": [{"block_id": "b2", "text": "图1 架构图"}],
         "search_text_indexed": True, "text_indexed": False},
    ])
    _write_jsonl(export / "retrieval-asset-search.jsonl", [
        {"schema_version": "retrieval-asset-search.v1", "unit_id": "demo:c3",
         "document_id": DOCUMENT_ID, "search_text": "图1 架构图"},
    ])
    _write_jsonl(export / "retrieval-table-rows.jsonl", [
        {"schema_version": "retrieval-table-row.v1", "unit_id": "demo:c4:r2",
         "source_unit_id": "demo:c4", "document_id": DOCUMENT_ID, "source_row_numbers": [2],
         "derivation": "table_row", "embedding_text": "项目：金额", "body_text": ""},
    ])

    index = root / "index"
    _write_json(index / "manifest.json", {
        "schema_version": "retrieval-index.v1", "embedding_model": "bge-small-zh-v1.5",
        "embedding_dimension": 4, "vector_dtype": "float32", "tokenizer": "tokenizer.v1",
        "unit_count": 2,
    })
    _write_json(index / "embedding-unit-ids.json", ["demo:c1", "demo:c3", "demo:c4:r2"])
    _write_json(index / "bm25-index.json", {"schema_version": "bm25.v1", "tokenizer": "tokenizer.v1"})
    _write_jsonl(index / "units.jsonl", [
        {"unit_id": "demo:c1", "vector_ref": {"model_id": "bge-small-zh-v1.5", "content_hash": "hash-c1"}},
    ])
    import numpy as np
    index.mkdir(parents=True, exist_ok=True)
    np.save(index / "embeddings.npy", np.zeros((3, 4), dtype="float32"), allow_pickle=False)

    extraction = root / "extraction"
    _write_jsonl(extraction / "facts.jsonl", [
        {"fact_id": "f1", "document_id": DOCUMENT_ID, "fact_type": "attribute",
         "subject": "甲方", "predicate": "名称", "object": "X公司", "value_raw": "X公司",
         "value_normalized": "X公司", "source_unit_ids": ["c1"], "evidence_ids": ["e1"],
         "extractor_id": "rules", "profile_id": "default", "status": "source_verified"},
    ])
    _write_jsonl(extraction / "evidence.jsonl", [
        {"evidence_id": "e1", "document_id": DOCUMENT_ID, "unit_id": "c1",
         "unit_content_hash": "hash-c1", "quote": "甲方为X公司", "body_start": 0, "body_end": 6,
         "source_refs": [{"block_id": "b2"}], "verification": "exact_unit_body_match",
         "mapping": "unit_source_refs"},
    ])
    _write_jsonl(extraction / "relations.jsonl", [
        {"relation_id": "r1", "document_id": DOCUMENT_ID, "relation_type": "refers_to",
         "source_id": None, "source_text": "甲方", "target_text": "X公司",
         "source_unit_ids": ["c1"], "evidence_ids": ["e1"], "origin": "model",
         "status": "source_verified", "metadata": {}},
    ])
    return document_path


class LoaderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.document_path = build_fixture(self.root)
        self.discovery = loader.discover(self.root)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _block(self, view: dict, block_id: str) -> dict:
        for page in view["pages"]:
            for block in page["blocks"]:
                if block["block_id"] == block_id:
                    return block
        raise AssertionError(f"missing block {block_id}")

    def test_discovery_finds_every_layer(self) -> None:
        self.assertEqual(self.discovery.documents, [self.document_path])
        self.assertTrue(self.discovery.headings)
        self.assertTrue(self.discovery.chunks)
        self.assertTrue(self.discovery.trees)
        self.assertTrue(self.discovery.exports)
        self.assertTrue(self.discovery.indexes)
        self.assertTrue(self.discovery.extractions)

    def test_layers_report_availability_and_counts(self) -> None:
        view = loader.build_view(self.discovery, self.document_path)
        layers = view["layers"]
        self.assertTrue(all(layer["available"] for layer in layers.values()))
        self.assertEqual(layers["parse"]["block_count"], 4)
        self.assertEqual(layers["chunks"]["records"], 4)
        self.assertEqual(layers["export"]["units"], 2)
        self.assertEqual(layers["index"]["rows"], 3)
        self.assertEqual(layers["extraction"]["facts"], 1)

    def test_block_joins_across_layers(self) -> None:
        view = loader.build_view(self.discovery, self.document_path)
        block = self._block(view, "b2")
        self.assertEqual(block["heading"][0]["label"], "body")
        self.assertEqual({item["chunk_id"] for item in block["chunks"]}, {"c0", "c1"})
        self.assertEqual(len(block["units"]), 1)
        unit = block["units"][0]
        self.assertEqual(unit["unit_id"], "demo:c1")
        self.assertEqual(unit["source_block_ids"], ["b2"])
        self.assertEqual(unit["index"]["row"], 0)
        self.assertEqual(unit["index"]["vector_file"], "embeddings.npy")
        self.assertEqual(unit["index"]["embedding_dimension"], 4)
        self.assertEqual(unit["index"]["bm25_file"], "bm25-index.json")
        self.assertEqual(unit["index"]["vector_ref"]["model_id"], "bge-small-zh-v1.5")
        self.assertEqual([item["parent_id"] for item in block["parents"]], ["demo:c0"])
        self.assertEqual(len(block["facts"]), 1)
        fact = block["facts"][0]
        self.assertEqual(fact["object"], "X公司")
        self.assertEqual(fact["evidence"][0]["quote"]["text"], "甲方为X公司")
        self.assertEqual(block["relations"][0]["relation_type"], "refers_to")
        self.assertEqual(block["ir_relations"][0]["relation_type"], "paragraph_continuation")

    def test_heading_block_exposes_level_and_tree(self) -> None:
        view = loader.build_view(self.discovery, self.document_path)
        block = self._block(view, "b1")
        self.assertEqual(block["heading"][0]["level"], 2)
        self.assertEqual(block["heading"][0]["parent_id"], "h0")
        self.assertEqual(block["tree"][0]["title_path"], ["第一章 总则"])

    def test_chapter_tree_layer_exposes_full_tree(self) -> None:
        view = loader.build_view(self.discovery, self.document_path)
        tree = view["chapter_tree"]
        self.assertIsNotNone(tree)
        self.assertEqual(tree["schema_version"], "chapter-tree.v1")
        self.assertEqual(tree["nodes"][0]["title_path"], ["第一章 总则"])
        self.assertTrue(tree["path"].endswith("chapter-tree.json"))

    def test_modern_chapter_tree_maps_heading_block_id(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            document_path = build_fixture(root, full=False)
            _write_json(root / "chunks" / "chapter-tree.json", {
                "schema_version": "chapter-tree.v1",
                "document_id": DOCUMENT_ID,
                "root_section_id": "sec0",
                "nodes": [
                    {"section_id": "sec0", "parent_section_id": None, "child_section_ids": ["sec1"],
                     "level": 0, "kind": "root", "title": "", "title_path": [],
                     "heading_block_id": None, "content_block_ids": []},
                    {"section_id": "sec1", "parent_section_id": "sec0", "child_section_ids": [],
                     "level": 1, "kind": "section", "title": "第一章 总则",
                     "title_path": ["第一章 总则"], "heading_block_id": "b1",
                     "heading_source": "docx_style_outline", "content_block_ids": ["b2"]},
                ],
                "stats": {"section_count": 1, "max_depth": 1},
                "warnings": [{"type": "heading_level_defaulted", "block_id": "b1", "level": 1}],
                "config": {"heading_mode": "hybrid"},
                "self_check": {"status": "passed"},
            })
            discovery = loader.discover(root)
            view = loader.build_view(discovery, document_path)
            tree = view["chapter_tree"]
            self.assertEqual(tree["stats"]["section_count"], 1)
            self.assertEqual(tree["warnings"][0]["type"], "heading_level_defaulted")
            node = self._block(view, "b1")["tree"][0]
            self.assertEqual(node["title"], "第一章 总则")
            self.assertEqual(node["heading_source"], "docx_style_outline")

    def test_asset_block_reports_caption_and_missing_reference(self) -> None:
        view = loader.build_view(self.discovery, self.document_path)
        block = self._block(view, "b3")
        cross = block["cross_modal"]
        self.assertTrue(cross["is_asset_block"])
        self.assertEqual(cross["captions"][0]["text"], "图1 架构图")
        self.assertEqual(cross["body_reference"]["status"], "missing")
        self.assertIn("paragraph_continuation", cross["body_reference"]["relation_types_present"])
        self.assertEqual(block["assets"][0]["search_text_origin"], "explicit_caption")

    def test_table_block_exposes_derived_rows(self) -> None:
        view = loader.build_view(self.discovery, self.document_path)
        block = self._block(view, "b4")
        unit = block["units"][0]
        self.assertEqual(unit["table_row_scope"], {"row_start": 1, "row_end": 3})
        self.assertEqual(unit["table_rows"][0]["source_row_numbers"], [2])
        self.assertEqual(unit["table_rows"][0]["derivation"], "table_row")

    def test_page_image_resolution(self) -> None:
        view = loader.build_view(self.discovery, self.document_path)
        self.assertTrue(view["pages"][0]["image_available"])
        self.assertFalse(view["pages"][1]["image_available"])
        state = ViewerState(self.discovery)
        self.assertEqual(state.page_image(0, "p0001").name, "0001.png")
        self.assertIsNone(state.page_image(0, "p0002"))
        self.assertIsNone(state.page_image(0, "nope"))

    def test_missing_layers_do_not_fail(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            document_path = build_fixture(root, full=False)
            discovery = loader.discover(root)
            view = loader.build_view(discovery, document_path)
            self.assertTrue(view["layers"]["parse"]["available"])
            for key in ("headings", "chunks", "tree", "export", "index", "extraction"):
                self.assertFalse(view["layers"][key]["available"], key)
            block = view["pages"][0]["blocks"][1]
            self.assertEqual(block["chunks"], [])
            self.assertEqual(block["units"], [])
            self.assertEqual(block["facts"], [])

    def test_cli_list_reports_documents(self) -> None:
        result = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "debug" / "inspect_document.py"),
             "--root", str(self.root), "--list"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        payload = json.loads(result.stdout)
        self.assertEqual(payload["documents"][0]["document_id"], DOCUMENT_ID)
        self.assertEqual(payload["documents"][0]["block_count"], 4)


if __name__ == "__main__":
    unittest.main()
