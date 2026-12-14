from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "headings" / "train_heading_encoder.py"


def write_document(root: Path, document_id: str, blocks) -> None:
    """blocks: (block_id, text, raw_label) 列表，按顺序落成一页。"""
    pages = [{
        "page_no": 1,
        "blocks": [
            {
                "block_id": block_id, "block_type": "paragraph", "text": text,
                "reading_order": index, "metadata": {"raw_label": raw_label},
            }
            for index, (block_id, text, raw_label) in enumerate(blocks)
        ],
    }]
    directory = root / document_id
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "document.json").write_text(
        json.dumps({"document_id": document_id, "pages": pages}, ensure_ascii=False),
        encoding="utf-8",
    )


def write_predictions(path: Path, labels: dict) -> None:
    lines = []
    for key, label in labels.items():
        document_id, block_id = key
        lines.append(json.dumps(
            {"document_id": document_id, "block_id": block_id, "label": label},
            ensure_ascii=False,
        ))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_annotations(path: Path, records) -> None:
    """records: (document_id, block_id, decision, text, sha_override)。"""
    lines = []
    for document_id, block_id, decision, text, sha_override in records:
        digest = sha_override or hashlib.sha256(text.encode("utf-8")).hexdigest()
        lines.append(json.dumps({
            "document_id": document_id, "block_id": block_id,
            "decision": decision, "text_sha256": digest,
            "reviewer": "test", "confirmed_at": "2026-12-15T00:00:00+08:00",
            "evidence": {},
        }, ensure_ascii=False))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_dry_run(parsed: Path, predictions: Path, annotations: Path) -> str:
    environment = dict(os.environ, PYTHONIOENCODING="utf-8")
    completed = subprocess.run(
        [
            sys.executable, str(SCRIPT),
            "--parsed", str(parsed), "--predictions", f"DeepSeek={predictions}",
            "--annotations", str(annotations), "--output", str(parsed / "model"),
            "--split", "random", "--val-ratio", "0", "--dry-run",
        ],
        cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8",
        errors="replace", env=environment,
    )
    if completed.returncode != 0:
        raise AssertionError(completed.stdout + completed.stderr)
    return completed.stdout


def sample_count(output: str) -> int:
    match = re.search(r"可用样本 (\d+)", output)
    if match is None:
        raise AssertionError(f"输出里没有可用样本行：{output}")
    return int(match.group(1))


CAPTION_BLOCKS = [
    ("doc_a_p0001_b0000", "第一章 总则", "paragraph_title"),
    ("doc_a_p0001_b0001", "为规范公司治理，制定本办法。", "text"),
    ("doc_a_p0001_b0002", "图5 组网拓扑", "figure_title"),
    ("doc_a_p0001_b0003", "表1 参数表", "table_title"),
]
BODY_BLOCKS = [
    ("doc_b_p0001_b0000", "第二条 适用范围", "paragraph_title"),
    ("doc_b_p0001_b0001", "本办法适用于集团总部。", "text"),
]


class HeadingEncoderLabelTests(unittest.TestCase):
    def build(self, annotations):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        parsed = Path(directory.name)
        write_document(parsed, "doc_a", CAPTION_BLOCKS)
        write_document(parsed, "doc_b", BODY_BLOCKS)
        predictions = parsed / "predictions.jsonl"
        write_predictions(predictions, {
            ("doc_a", "doc_a_p0001_b0000"): "heading",
            ("doc_a", "doc_a_p0001_b0001"): "body",
            ("doc_a", "doc_a_p0001_b0002"): "body",
            ("doc_a", "doc_a_p0001_b0003"): "body",
            ("doc_b", "doc_b_p0001_b0000"): "heading",
            ("doc_b", "doc_b_p0001_b0001"): "body",
        })
        path = parsed / "annotations.jsonl"
        write_annotations(path, annotations)
        return run_dry_run(parsed, predictions, path)

    def test_caption_blocks_labelled_heading_are_excluded_and_reported(self):
        output = self.build([
            ("doc_a", "doc_a_p0001_b0002", "heading", "图5 组网拓扑", None),
            ("doc_a", "doc_a_p0001_b0003", "heading", "表1 参数表", None),
        ])
        self.assertEqual(sample_count(output), 4)
        self.assertIn("'caption_heading': 2", output)
        self.assertIn("doc_a/doc_a_p0001_b0002", output)
        self.assertIn("doc_a/doc_a_p0001_b0003", output)

    def test_caption_block_labelled_body_is_kept_as_negative(self):
        output = self.build([
            ("doc_a", "doc_a_p0001_b0002", "body", "图5 组网拓扑", None),
        ])
        self.assertEqual(sample_count(output), 6)
        self.assertNotIn("caption_heading", output)

    def test_vision_footnote_labelled_heading_is_excluded(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        parsed = Path(directory.name)
        write_document(parsed, "doc_c", [
            ("doc_c_p0001_b0000", "第一章 总则", "paragraph_title"),
            ("doc_c_p0001_b0001", "龙芯中科技术股份有限公司", "vision_footnote"),
            ("doc_c_p0001_b0002", "正文。", "text"),
        ])
        predictions = parsed / "predictions.jsonl"
        write_predictions(predictions, {
            ("doc_c", "doc_c_p0001_b0000"): "heading",
            ("doc_c", "doc_c_p0001_b0001"): "body",
            ("doc_c", "doc_c_p0001_b0002"): "body",
        })
        annotations = parsed / "annotations.jsonl"
        write_annotations(annotations, [
            ("doc_c", "doc_c_p0001_b0001", "heading", "龙芯中科技术股份有限公司", None),
        ])
        output = run_dry_run(parsed, predictions, annotations)
        self.assertEqual(sample_count(output), 2)
        self.assertIn("'caption_heading': 1", output)
        self.assertIn("doc_c/doc_c_p0001_b0001", output)

    def test_stale_annotation_sha_excludes_block_before_consensus(self):
        output = self.build([
            ("doc_a", "doc_a_p0001_b0001", "heading", "为规范公司治理，制定本办法。", "0" * 64),
        ])
        self.assertEqual(sample_count(output), 5)
        self.assertIn("'stale_annotation': 1", output)


if __name__ == "__main__":
    unittest.main()
