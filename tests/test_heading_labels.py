from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import heading_labels
from doc_chunking import model as chunk_model


class HeadingLabelUnificationTests(unittest.TestCase):
    def test_raw_label_kinds_derive_title_and_furniture_groups_from_sets(self):
        heading_labels_in_kinds = {
            label for label, kind in heading_labels.RAW_LABEL_KINDS.items() if kind == "heading"
        }
        self.assertEqual(heading_labels_in_kinds, set(heading_labels.TITLE_RAW_LABELS))
        self.assertEqual(
            {label for label, kind in heading_labels.RAW_LABEL_KINDS.items() if kind == "header"},
            set(heading_labels.HEADER_RAW_LABELS),
        )
        self.assertEqual(
            {label for label, kind in heading_labels.RAW_LABEL_KINDS.items() if kind == "footer"},
            set(heading_labels.FOOTER_RAW_LABELS),
        )
        self.assertEqual(chunk_model.KINDS, heading_labels.RAW_LABEL_KINDS)

    def test_alias_map_covers_label_files_and_model_outputs(self):
        for alias in ("document_title", "doc_title", "paragraph_title", "section_heading", "标题"):
            self.assertEqual(heading_labels.LABEL_ALIASES[alias], heading_labels.HEADING_LABEL)
        for alias in ("body", "text", "paragraph", "body_text", "正文"):
            self.assertEqual(heading_labels.LABEL_ALIASES[alias], heading_labels.BODY_LABEL)
        # 只有顶层一份：两个消费方直接引用同一个 dict，而不是各抄一份。
        from chapter_tree import heading_classifier, zero_shot_classifier
        self.assertIs(heading_classifier.LABEL_ALIASES, heading_labels.LABEL_ALIASES)
        self.assertIs(zero_shot_classifier.LABEL_ALIASES, heading_labels.LABEL_ALIASES)

    def test_vision_footnote_kind_is_unchanged(self):
        # 加入 CAPTION_RAW_LABELS 只影响标题判定（排除／拒绝提升），不改归一化后的 kind。
        self.assertNotIn("vision_footnote", heading_labels.RAW_LABEL_KINDS)
        self.assertNotIn("watermark", heading_labels.RAW_LABEL_KINDS)


if __name__ == "__main__":
    unittest.main()
