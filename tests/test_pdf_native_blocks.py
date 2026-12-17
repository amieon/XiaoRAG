from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

fitz = pytest.importorskip("fitz")

from doc_parser.preparation import prepare_document


def _pdf_with_text(path: Path) -> None:
    document = fitz.open()
    page = document.new_page(width=300, height=200)
    page.insert_text((40, 80), "Law of good Gestalt. Elements tend to be grouped.")
    document.save(path)
    document.close()


def _packages(output: Path) -> list[dict]:
    return [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted((output / "page_packages").glob("*/page.json"))
    ]


def test_pdf_text_layer_becomes_native_blocks(tmp_path):
    source = tmp_path / "sample.pdf"
    _pdf_with_text(source)
    output = tmp_path / "prepared"
    manifest = prepare_document(source, output, dpi=72)
    extraction = manifest["native_text_extraction"]
    assert extraction["scope"] == "pdf_text_layer"
    assert extraction["status"] == "success"
    package = _packages(output)[0]
    assert package["policy"]["pdf_text_layer_policy"] == "use"
    texts = [block["text"] for block in package["native_blocks"]]
    assert any("Law of good Gestalt" in text for text in texts)
    assert manifest["pages"][0]["native_block_count"] == len(package["native_blocks"])


def test_pdf_native_blocks_can_be_disabled(tmp_path):
    source = tmp_path / "sample.pdf"
    _pdf_with_text(source)
    output = tmp_path / "prepared"
    manifest = prepare_document(source, output, dpi=72, pdf_native_blocks=False)
    assert "native_text_extraction" not in manifest
    package = _packages(output)[0]
    assert package["native_blocks"] == []
    assert package["policy"]["pdf_text_layer_policy"] == "ignore"


def test_pdf_native_extraction_failure_degrades_to_no_native_blocks(tmp_path):
    source = tmp_path / "sample.pdf"
    _pdf_with_text(source)
    output = tmp_path / "prepared"

    def boom(*args, **kwargs):
        raise RuntimeError("native_worker_protocol_failed:office_text_extraction")

    with pytest.MonkeyPatch.context() as patcher:
        patcher.setattr("doc_parser.preparation._office_visible_blocks_isolated", boom)
        manifest = prepare_document(source, output, dpi=72)

    assert manifest["native_text_extraction"]["status"] == "failed"
    package = _packages(output)[0]
    assert package["native_blocks"] == []
    assert package["policy"]["pdf_text_layer_policy"] == "ignore"
