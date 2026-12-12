from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


def _load_script():
    spec = importlib.util.spec_from_file_location(
        "heading_source_stats_cli", ROOT / "scripts" / "debug" / "heading_source_stats.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SCRIPT = _load_script()


def tree(document_id, decisions, nodes, stats):
    return {
        "schema_version": "chapter-tree.v1",
        "document_id": document_id,
        "root_section_id": f"{document_id}:sec00000",
        "section_order": "preorder",
        "nodes": nodes,
        "block_decisions": decisions,
        "stats": stats,
        "warnings": [],
        "config": {"heading_mode": "hybrid"},
        "self_check": {"status": "passed"},
    }


def node(section_id, title, block_ids, content_block_ids):
    return {
        "section_id": section_id, "parent_section_id": None, "child_section_ids": [],
        "order": 0, "depth": 1, "level": 1, "kind": "section", "title": title,
        "title_path": [title], "heading_block_id": block_ids[0], "heading_source": None,
        "block_ids": block_ids, "content_block_ids": content_block_ids,
    }


class HeadingSourceStatsTests(unittest.TestCase):
    def _corpus(self, root: Path):
        first = root / "doc-a"
        first.mkdir(parents=True)
        (first / "chapter-tree.json").write_text(json.dumps(tree(
            "doc-a",
            [
                {"block_id": "a_b0", "is_heading": False, "source": "body"},
                {"block_id": "a_b2", "is_heading": False, "source": "body"},
                {"block_id": "a_b4", "is_heading": False, "source": "body"},
                {"block_id": "a_b1", "is_heading": True, "heading_level": 1,
                 "section_id": "doc-a:sec00001", "source": "zero_shot_llm"},
                {"block_id": "a_b3", "is_heading": True, "heading_level": 2,
                 "section_id": "doc-a:sec00002", "source": "upstream_layout_label"},
                {"block_id": "a_b5", "is_heading": True, "heading_level": 2,
                 "section_id": "doc-a:sec00003", "source": "explicit_numbering"},
            ],
            [
                node("doc-a:sec00000", "", ["a_b0", "a_b1", "a_b2", "a_b3", "a_b4", "a_b5"], []),
                node("doc-a:sec00001", "第一章 总则", ["a_b1", "a_b2"], ["a_b2"]),
                node("doc-a:sec00002", "本项目实施周期为 90 日历天", ["a_b3"], []),
                node("doc-a:sec00003", "1. 投标文件格式", ["a_b5"], []),
            ],
            {"input_block_count": 6, "heading_block_count": 3, "section_count": 3,
             "empty_section_count": 2, "max_depth": 1, "flat_document": False},
        ), ensure_ascii=False), encoding="utf-8")
        second = root / "doc-b"
        second.mkdir(parents=True)
        (second / "chapter-tree.json").write_text(json.dumps(tree(
            "doc-b",
            [
                {"block_id": "b_b0", "is_heading": False, "source": "body"},
                {"block_id": "b_b2", "is_heading": False, "source": "body"},
                {"block_id": "b_b1", "is_heading": True, "heading_level": 1,
                 "section_id": "doc-b:sec00001", "source": "docx_style"},
            ],
            [
                node("doc-b:sec00000", "", ["b_b0", "b_b1", "b_b2"], []),
                node("doc-b:sec00001", "概述", ["b_b1", "b_b2"], ["b_b2"]),
            ],
            {"input_block_count": 3, "heading_block_count": 1, "section_count": 1,
             "empty_section_count": 0, "max_depth": 1, "flat_document": False},
        ), ensure_ascii=False), encoding="utf-8")
        return root

    def test_counts_sources_empty_sections_and_model_disagreement(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = self._corpus(Path(temporary) / "chunks")
            predictions_path = Path(temporary) / "headings.jsonl"
            rows = [
                {"document_id": "doc-a", "block_id": "a_b1", "label": "heading"},
                {"document_id": "doc-a", "block_id": "a_b2", "label": "body"},
                # 模型说 body，但版面标签／编号规则仍把它抬成标题。
                {"document_id": "doc-a", "block_id": "a_b3", "label": "body"},
                {"document_id": "doc-a", "block_id": "a_b5", "label": "body"},
                # 模型说 heading，但树里不是标题。
                {"document_id": "doc-a", "block_id": "a_b4", "label": "heading"},
                {"document_id": "doc-b", "block_id": "b_b1", "label": "heading"},
            ]
            predictions_path.write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                encoding="utf-8",
            )
            trees = SCRIPT.load_trees(root)
            summary = SCRIPT.summarize(trees, SCRIPT.load_predictions(predictions_path), top=5)

            self.assertEqual(summary["document_count"], 2)
            self.assertEqual(summary["input_block_count"], 9)
            self.assertEqual(summary["heading_block_count"], 4)
            self.assertEqual(summary["empty_section_count"], 2)
            self.assertEqual(summary["source_counts"], {
                "zero_shot_llm": 1, "upstream_layout_label": 1,
                "explicit_numbering": 1, "docx_style": 1,
            })
            self.assertEqual(summary["model_body_but_heading"], {
                "upstream_layout_label": 1, "explicit_numbering": 1,
            })
            self.assertEqual(summary["model_body_but_heading_total"], 2)
            self.assertEqual(summary["model_heading_but_body_total"], 1)
            self.assertEqual(
                summary["samples"]["upstream_layout_label"][0]["title"],
                "本项目实施周期为 90 日历天",
            )
            self.assertEqual(
                summary["samples"]["upstream_layout_label"][0]["model_label"], "body",
            )

            text = SCRIPT.render(summary)
            self.assertIn("upstream_layout_label", text)
            self.assertIn("模型判 body 仍成标题", text)

    def test_body_decisions_are_not_counted_and_stats_mismatch_fails(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "chunks"
            self._corpus(root)
            summary = SCRIPT.summarize(SCRIPT.load_trees(root))
            # 正文块的 source=body 不应进入标题来源分布。
            self.assertNotIn("body", summary["source_counts"])
            self.assertEqual(sum(summary["source_counts"].values()), 4)

            broken = root / "doc-b" / "chapter-tree.json"
            tree = json.loads(broken.read_text(encoding="utf-8"))
            tree["stats"]["heading_block_count"] = 5
            broken.write_text(json.dumps(tree, ensure_ascii=False), encoding="utf-8")
            with self.assertRaises(ValueError):
                SCRIPT.summarize(SCRIPT.load_trees(root))

    def test_rejects_wrong_schema_and_duplicate_predictions(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "chapter-tree.json").write_text(
                json.dumps({"schema_version": "other.v1"}), encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                SCRIPT.load_trees(root)

            predictions_path = root / "headings.jsonl"
            row = json.dumps({"document_id": "d", "block_id": "b", "label": "body"})
            predictions_path.write_text(row + "\n" + row + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                SCRIPT.load_predictions(predictions_path)

            bad = root / "bad.jsonl"
            bad.write_text(
                json.dumps({"document_id": "d", "block_id": "b", "label": "title"}) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                SCRIPT.load_predictions(bad)

    def test_cli_runs_without_predictions(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = self._corpus(Path(temporary) / "chunks")
            completed = SCRIPT.main.__wrapped__ if hasattr(SCRIPT.main, "__wrapped__") else None
            self.assertIsNone(completed)
            argv = sys.argv
            sys.argv = ["heading_source_stats.py", "--input", str(root)]
            try:
                self.assertEqual(SCRIPT.main(), 0)
            finally:
                sys.argv = argv


if __name__ == "__main__":
    unittest.main()
