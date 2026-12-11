from __future__ import annotations

import io
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from doc_parser.document_ir import Block, DocumentIR, Page, SourceRef
from doc_parser.orchestration import run_folder, run_path
from doc_parser.pipeline import PageParseResult, ParserConfig, write_page_result
from doc_parser.preparation import NativeProcessError


class FakePool:
    def __init__(self, owner):
        self.owner = owner
        self.closed = False
        self.lock = threading.Lock()

    def parse_pages(self, jobs):
        results = []
        for job in jobs:
            image_path = Path(job["image_path"])
            document_id, page_no = job["document_id"], job["page_no"]
            with self.lock:
                self.owner.page_calls.append((document_id, page_no))
            page_id = f"{document_id}_p{page_no:04d}"
            page = Page(
                page_id=page_id, page_no=page_no, width=40, height=30,
                image_ref=job.get("image_ref"),
                source=SourceRef(engine="fake_layout", raw_page=page_no),
                blocks=[Block(
                    block_id=f"{page_id}_b0000", page_id=page_id,
                    block_type="paragraph", bbox=[0, 0, 40, 30],
                    text=f"fake:{image_path.name}", reading_order=0,
                    source=SourceRef(engine="fake_ocr", raw_page=page_no),
                    metadata={"raw_label": "text"},
                )],
            )
            if getattr(self.owner, "with_assets", False):
                asset_name = f"{page_id}_b0001.png"
                asset_path = Path(job["output_dir"]) / "assets" / asset_name
                asset_path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(np.full((4, 4, 3), 127, dtype=np.uint8)).save(asset_path)
                page.blocks.append(Block(
                    block_id=f"{page_id}_b0001", page_id=page_id,
                    block_type="figure", bbox=[0, 0, 4, 4], text="", reading_order=1,
                    source=SourceRef(engine="fake_layout", raw_page=page_no),
                    metadata={
                        "raw_label": "image", "asset_path": f"assets/{asset_name}",
                        "asset_paths": [f"./assets/{asset_name}"],
                        "refs": [f"assets/{asset_name}"],
                    },
                ))
            result = PageParseResult(page=page, records=[], markdown=page.blocks[0].text, layout={"boxes": []})
            write_page_result(job["output_dir"], result)
            results.append(result)
        return results

    def parallelism_report(self):
        return {"worker_count": 1, "mode": "fake"}

    def close(self):
        self.closed = True
        self.owner.closed = True


class OrchestrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.inputs = self.root / "inputs"
        self.inputs.mkdir()

    def tearDown(self):
        self.temp.cleanup()

    def _image(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.full((30, 40, 3), 255, dtype=np.uint8)).save(path)

    def test_prepare_only_recurses_and_native_results_are_real_ir(self):
        (self.inputs / "a.txt").write_text("hello", encoding="utf-8")
        (self.inputs / "nested").mkdir()
        (self.inputs / "nested" / "a.json").write_text('{"x": 1}', encoding="utf-8")
        self._image(self.inputs / "nested" / "page.png")
        (self.inputs / "unknown.bin").write_bytes(b"not-a-document")
        (self.inputs / ".idea").mkdir()
        (self.inputs / ".idea" / "workspace.xml").write_text("ignored", encoding="utf-8")
        output = self.inputs / "generated"

        manifest = run_folder(self.inputs, output, prepare_only=True)
        self.assertEqual(manifest["status"], "success")
        self.assertEqual(manifest["file_count"], 4)
        self.assertEqual(manifest["counts"]["success"], 3)
        self.assertEqual(manifest["counts"]["unsupported"], 1)
        self.assertEqual(manifest["parallelism"]["gpu"]["worker_count"], 0)
        self.assertEqual(manifest["runtime_shutdown"], "not_required")
        text_ir = DocumentIR.from_dict(json.loads(
            (output / "documents/a.txt/results/document.json").read_text(encoding="utf-8")
        ))
        image_ir = DocumentIR.from_dict(json.loads(
            (output / "documents/nested/page.png/results/document.json").read_text(encoding="utf-8")
        ))
        self.assertEqual(text_ir.pages[0].blocks[0].text, "hello")
        self.assertTrue(image_ir.pages[0].metadata["prepared_only"])

    def test_full_folder_reuses_and_closes_one_pool(self):
        self._image(self.inputs / "one.png")
        self._image(self.inputs / "nested" / "two.png")
        owner = type("PoolOwner", (), {"created": 0, "closed": False, "page_calls": []})()

        def factory():
            owner.created += 1
            return FakePool(owner)

        output = self.root / "out"
        manifest = run_folder(self.inputs, output, runtime_pool_factory=factory)
        self.assertEqual(manifest["status"], "success")
        self.assertEqual(owner.created, 1)
        self.assertTrue(owner.closed)
        self.assertEqual(len(owner.page_calls), 2)
        self.assertEqual(manifest["parallelism"]["gpu"]["mode"], "fake")
        self.assertEqual(manifest["runtime_shutdown"], "completed")
        self.assertEqual(
            json.loads((output / "batch-manifest.json").read_text(encoding="utf-8"))["runtime_shutdown"],
            "completed",
        )
        for relative in ("one.png", "nested/two.png"):
            path = output / "documents" / relative / "results/document.json"
            payload = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(payload["pages"][0]["blocks"][0]["text"], "fake:0001.png")
            self.assertIn(Path(relative).name, payload["source_path"])
            self.assertFalse((output / "documents" / relative / "results/knowledge-units").exists())

    def test_batch_manifest_is_pending_on_disk_before_pool_close(self):
        self._image(self.inputs / "one.png")
        owner = type("PoolOwner", (), {
            "created": 0, "closed": False, "page_calls": [], "output": self.root / "out",
            "during_close": None,
        })()

        class InspectingPool(FakePool):
            def close(self):
                path = self.owner.output / "batch-manifest.json"
                self.owner.during_close = json.loads(path.read_text(encoding="utf-8"))
                super().close()

        manifest = run_folder(self.inputs, owner.output, runtime_pool_factory=lambda: InspectingPool(owner))
        self.assertEqual(owner.during_close["runtime_shutdown"], "pending")
        self.assertEqual(owner.during_close["files"][0]["status"], "success")
        self.assertEqual(manifest["runtime_shutdown"], "completed")

    def test_close_failure_preserves_batch_results_and_trace_report(self):
        self._image(self.inputs / "one.png")
        owner = type("PoolOwner", (), {"created": 0, "closed": False, "page_calls": []})()
        output = self.root / "out"

        class FailingClosePool(FakePool):
            def close(self):
                raise RuntimeError("simulated close failure")

        with self.assertRaisesRegex(RuntimeError, "simulated close failure"):
            run_folder(self.inputs, output, runtime_pool_factory=lambda: FailingClosePool(owner))

        manifest = json.loads((output / "batch-manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["status"], "success")
        self.assertEqual(manifest["runtime_shutdown"], "failed")
        self.assertEqual(manifest["runtime_shutdown_error"]["error_type"], "RuntimeError")
        self.assertEqual(manifest["parallelism"]["gpu"]["mode"], "fake")
        self.assertTrue((output / "documents/one.png/results/document.json").is_file())

    def test_page_assets_are_rebased_for_document_ir_without_rewriting_page_result(self):
        self._image(self.inputs / "one.png")
        owner = type("PoolOwner", (), {
            "created": 0, "closed": False, "page_calls": [], "with_assets": True,
        })()
        output = self.root / "asset-out"

        run_path(self.inputs / "one.png", output, runtime_pool=FakePool(owner))

        document_path = output / "results/document.json"
        document = json.loads(document_path.read_text(encoding="utf-8"))
        figure = document["pages"][0]["blocks"][1]["metadata"]
        asset_name = f"{document['pages'][0]['page_id']}_b0001.png"
        expected = f"pages/0001/assets/{asset_name}"
        self.assertEqual(figure["asset_path"], expected)
        self.assertEqual(figure["asset_paths"], [expected])
        self.assertEqual(figure["refs"], [expected])
        self.assertEqual(document["metadata"]["asset_path_base"], "document_json_parent")
        self.assertTrue((document_path.parent / expected).is_file())

        page_result = json.loads(
            (output / "results/pages/0001/page_result.json").read_text(encoding="utf-8")
        )
        page_figure = page_result["page"]["blocks"][1]["metadata"]
        self.assertEqual(page_figure["asset_path"], f"assets/{asset_name}")
        self.assertEqual(page_figure["asset_paths"], [f"./assets/{asset_name}"])
        self.assertEqual(page_figure["refs"], [f"assets/{asset_name}"])

    def test_nested_archive_has_flat_provenance_and_real_ir(self):
        inner = io.BytesIO()
        with zipfile.ZipFile(inner, "w") as archive:
            archive.writestr("b.txt", "nested text")
        source = self.inputs / "bundle.zip"
        with zipfile.ZipFile(source, "w") as archive:
            archive.writestr("a.txt", "outer text")
            archive.writestr("inner.zip", inner.getvalue())
        output = self.root / "archive-out"

        manifest = run_path(source, output, prepare_only=True)

        self.assertEqual(manifest["native_page_count"], 2)
        self.assertEqual(manifest["knowledge_build"], "scripts/offline/build_chunks.py")
        prepared = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(prepared["document_count"], 2)
        self.assertNotIn("children", prepared)
        self.assertEqual(
            [item["source_path"] for item in prepared["documents"]],
            ["bundle.zip/a.txt", "bundle.zip/inner.zip/b.txt"],
        )
        document = DocumentIR.from_dict(json.loads(
            (output / "results/document.json").read_text(encoding="utf-8")
        ))
        self.assertEqual(
            [page.blocks[0].text for page in document.pages],
            ["outer text", "nested text"],
        )

    def test_native_ir_has_one_deferred_unified_knowledge_build_path(self):
        source = self.inputs / "native.txt"
        source.write_text("第一段。\n\n第二段。", encoding="utf-8")
        output = self.root / "native-out"
        manifest = run_path(source, output, prepare_only=True)
        self.assertEqual(manifest["knowledge_build"], "scripts/offline/build_chunks.py")
        self.assertFalse((output / "results/knowledge-units").exists())
        document = json.loads((output / "results/document.json").read_text(encoding="utf-8"))
        self.assertIn("第一段。", document["pages"][0]["blocks"][0]["text"])

    def test_same_source_path_keeps_logical_ids_when_content_changes(self):
        source = self.inputs / "same.txt"
        source.write_text("MYSQL", encoding="utf-8")
        run_path(source, self.root / "before", prepare_only=True)
        before = json.loads(
            (self.root / "before/results/document.json").read_text(encoding="utf-8")
        )

        source.write_text("MYSQL2", encoding="utf-8")
        run_path(source, self.root / "after", prepare_only=True)
        after = json.loads(
            (self.root / "after/results/document.json").read_text(encoding="utf-8")
        )

        self.assertEqual(before["identity_scheme"], "source-path-sha256-v1")
        self.assertEqual(after["identity_scheme"], "source-path-sha256-v1")
        self.assertEqual(before["schema_version"], "0.2")
        self.assertEqual(before["document_id"], after["document_id"])
        self.assertEqual(before["pages"][0]["page_id"], after["pages"][0]["page_id"])
        self.assertEqual(
            before["pages"][0]["blocks"][0]["block_id"],
            after["pages"][0]["blocks"][0]["block_id"],
        )
        self.assertNotEqual(before["content_hash"], after["content_hash"])
        self.assertEqual(before["pages"][0]["blocks"][0]["text"], "MYSQL")
        self.assertEqual(after["pages"][0]["blocks"][0]["text"], "MYSQL2")

    def test_bad_file_does_not_stop_later_file(self):
        (self.inputs / "a.png").write_bytes(b"broken")
        (self.inputs / "b.txt").write_text("still runs", encoding="utf-8")
        manifest = run_folder(self.inputs, self.root / "out", prepare_only=True)
        self.assertEqual(manifest["status"], "partial")
        self.assertEqual(manifest["counts"]["failed"], 1)
        self.assertEqual(manifest["counts"]["success"], 1)
        self.assertIn("still runs", (self.root / "out/documents/b.txt/results/document.json").read_text(encoding="utf-8"))

    def test_native_worker_failure_is_one_failed_job_and_later_file_continues(self):
        from doc_parser import orchestration

        (self.inputs / "a.pptx").write_bytes(b"fixture")
        (self.inputs / "b.txt").write_text("still runs", encoding="utf-8")
        original = orchestration.run_document

        def fail_first(source, output, **kwargs):
            if source.name == "a.pptx":
                raise NativeProcessError(
                    "office_text_extraction", str(source),
                    page_no=2, exit_code=3221226505, detail="native fail-fast",
                )
            return original(source, output, **kwargs)

        with patch("doc_parser.orchestration.run_document", side_effect=fail_first):
            manifest = run_folder(
                self.inputs, self.root / "native-out", prepare_only=True,
                config=ParserConfig(cpu_workers=1),
            )
        self.assertEqual(manifest["status"], "partial")
        self.assertEqual(manifest["counts"], {"success": 1, "failed": 1, "unsupported": 0})
        failed = manifest["files"][0]
        self.assertEqual(failed["error_type"], "NativeProcessError")
        self.assertIn("page=2", failed["error"])
        self.assertIn("0xC0000409", failed["error"])
        error_path = self.root / "native-out/documents/a.pptx/job-error.json"
        self.assertEqual(json.loads(error_path.read_text(encoding="utf-8")), failed)
        self.assertIn(
            "still runs",
            (self.root / "native-out/documents/b.txt/results/document.json").read_text(encoding="utf-8"),
        )

    def test_run_path_maps_single_file_page_limit_argument(self):
        source = self.inputs / "one.txt"
        source.write_text("single", encoding="utf-8")
        result = run_path(source, self.root / "single-out", prepare_only=True, max_pages_per_document=2)
        self.assertEqual(result["page_count"], 1)

    def test_cpu_document_preparation_really_runs_in_parallel(self):
        for index in range(3):
            (self.inputs / f"{index}.txt").write_text(str(index), encoding="utf-8")
        from doc_parser import orchestration
        original = orchestration.prepare_document
        lock = threading.Lock()
        active = 0
        maximum = 0

        def slow_prepare(*args, **kwargs):
            nonlocal active, maximum
            with lock:
                active += 1
                maximum = max(maximum, active)
            try:
                time.sleep(0.06)
                return original(*args, **kwargs)
            finally:
                with lock:
                    active -= 1

        with patch("doc_parser.orchestration.prepare_document", side_effect=slow_prepare):
            result = run_folder(
                self.inputs, self.root / "out", prepare_only=True,
                config=ParserConfig(cpu_workers=3),
            )
        self.assertEqual(result["counts"]["success"], 3)
        self.assertGreaterEqual(maximum, 2)
        self.assertEqual(result["parallelism"]["cpu_worker_count"], 3)


if __name__ == "__main__":
    unittest.main()
