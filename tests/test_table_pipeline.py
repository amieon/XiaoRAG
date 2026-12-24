from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from doc_parser.pipeline import RegionPipeline


HTML_TABLE = (
    "<table><thead><tr><th>名称</th><th>数量</th></tr></thead>"
    "<tbody><tr><td>甲</td><td>3</td></tr></tbody></table>"
)


class TableBackend:
    def __init__(self, table_result):
        self.table_result = table_result

    def detect_layout(self, image):
        return {"res": {"boxes": [
            {"label": "table", "coordinate": [0, 0, 120, 80], "score": 0.9},
            {"label": "text", "coordinate": [0, 85, 120, 95], "score": 0.9},
        ]}}

    def recognize_text(self, images):
        return [{"result": "正文段落", "line_scores": [0.9]} for _ in images]

    def recognize_vlm(self, groups):
        for group in groups.values():
            group["vlm_results"] = [
                {"result": self.table_result if query == "Table Recognition:" else "vlm"}
                for query in group["queries"]
            ]


class TablePipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.image_path = Path(self.temp.name) / "page.png"
        Image.fromarray(np.full((100, 160, 3), 255, dtype=np.uint8)).save(self.image_path)

    def tearDown(self):
        self.temp.cleanup()

    def _parse(self, table_result):
        pipeline = RegionPipeline(TableBackend(table_result))
        return pipeline.parse_image(
            self.image_path, document_id="doc1", page_no=1,
        )

    def test_table_block_gets_structured_metadata(self):
        result = self._parse(HTML_TABLE)
        table = next(block for block in result.page.blocks if block.block_type == "table")
        structure = table.metadata["table_structure"]
        self.assertEqual(structure["format"], "html")
        self.assertEqual(structure["row_count"], 2)
        self.assertEqual(structure["column_count"], 2)
        self.assertEqual(structure["header_row_count"], 1)
        self.assertNotIn("table_structure_error", table.metadata)
        # 原文保持不变，结构只是附加元数据。
        self.assertEqual(table.text, HTML_TABLE)

    def test_otsl_table_block_is_structured_without_rewriting_text(self):
        otsl = "<fcel>名称<ecel><fcel>数量<nl><fcel>甲<ecel><fcel>3<nl>"
        result = self._parse(otsl)
        table = next(block for block in result.page.blocks if block.block_type == "table")
        self.assertEqual(table.metadata["table_structure"]["format"], "otsl")
        self.assertEqual(table.text, otsl)

    def test_unparsable_table_text_is_marked_not_guessed(self):
        result = self._parse("这是一段没有结构的表格识别结果")
        table = next(block for block in result.page.blocks if block.block_type == "table")
        self.assertNotIn("table_structure", table.metadata)
        self.assertEqual(table.metadata["table_structure_error"], "unparsed_table_text")

    def test_mismatched_otsl_columns_keep_original_text_and_error_marker(self):
        otsl = "<fcel>A<fcel>B<fcel>C<fcel>D<nl><fcel>1<fcel>2<fcel>3<fcel>4<fcel>5<nl>"
        result = self._parse(otsl)
        table = next(block for block in result.page.blocks if block.block_type == "table")
        self.assertNotIn("table_structure", table.metadata)
        self.assertEqual(table.metadata["table_structure_error"], "unparsed_table_text")
        self.assertEqual(table.text, otsl)

    def test_non_table_blocks_are_not_parsed_as_tables(self):
        result = self._parse(HTML_TABLE)
        text_block = next(block for block in result.page.blocks if block.block_type != "table")
        self.assertNotIn("table_structure", text_block.metadata)
        self.assertNotIn("table_structure_error", text_block.metadata)


if __name__ == "__main__":
    unittest.main()
