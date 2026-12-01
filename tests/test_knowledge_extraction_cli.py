from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "extract_knowledge.py"


def write_units(path: Path) -> None:
    rows = [
        {"chunk_id": "p", "document_id": "doc", "body_text": "示例文档", "child_ids": ["c1", "c2"]},
        {"chunk_id": "c1", "document_id": "doc", "body_text": "名称：测试\n详见图1。", "parent_id": "p", "source_refs": [{"block_id": "b1"}]},
        {"chunk_id": "c2", "document_id": "doc", "body_text": "图1 示例", "kind": "caption", "parent_id": "p", "source_refs": [{"block_id": "b2"}]},
    ]
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


class KnowledgeExtractionCliTests(unittest.TestCase):
    def test_rules_cli_writes_separate_derived_layers_without_mutating_input(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source, output = root / "chunks.jsonl", root / "out"
            write_units(source)
            before = source.read_bytes()
            completed = subprocess.run(
                [sys.executable, str(SCRIPT), "--input", str(source), "--output", str(output)],
                cwd=ROOT, text=True, capture_output=True, timeout=30,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertEqual(source.read_bytes(), before)
            self.assertEqual(len(jsonl(output / "facts.jsonl")), 1)
            relations = jsonl(output / "relations.jsonl")
            self.assertEqual(len(relations), 4)
            self.assertEqual({row["relation_type"] for row in relations}, {"contains", "adjacent", "references"})
            self.assertEqual(len(jsonl(output / "evidence.jsonl")), 2)
            manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["counts"]["rejected_candidate_count"], 0)
            self.assertEqual(manifest["scope"], "derived_records_only; original_knowledge_units_unchanged")
            self.assertNotIn("api_key", json.dumps(manifest))
            rerun = subprocess.run(
                [sys.executable, str(SCRIPT), "--input", str(source), "--output", str(output)],
                cwd=ROOT, text=True, capture_output=True, timeout=30,
            )
            self.assertNotEqual(rerun.returncode, 0)
            self.assertIn("输出目录必须为空", rerun.stderr)

    def test_structure_only_never_constructs_model_extractor(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source, output = root / "units.jsonl", root / "structure"
            write_units(source)
            completed = subprocess.run(
                [sys.executable, str(SCRIPT), "--input", str(source), "--output", str(output),
                 "--structure-only", "--extractor", "deepseek", "--config", str(root / "missing.json")],
                cwd=ROOT, text=True, capture_output=True, timeout=30,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertEqual(jsonl(output / "facts.jsonl"), [])
            self.assertEqual(len(jsonl(output / "relations.jsonl")), 4)
            manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
            self.assertIsNone(manifest["extractor"])
            self.assertTrue(manifest["structure_only"])
            self.assertEqual(manifest["counts"]["semantic_unit_count"], 0)


if __name__ == "__main__":
    unittest.main()
