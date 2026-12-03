from __future__ import annotations

from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from doc_chunking.engine import chunk_document
from document_identity import DOCUMENT_IDENTITY_SCHEME, document_key_for_source
from hybrid_retrieval.adapter import adapt_structural_chunks
from hybrid_retrieval.assets import materialize_assets, verify_materialized_assets
from hybrid_retrieval.hybrid import LocalBm25Session
from hybrid_retrieval.index import build_index, query_index
from versioning import publish_version


SECURITY = {"classification": "internal", "allowed_principals": ["group:test"]}
IMAGE_BYTES = b"\x89PNG\r\n\x1a\nexplicit-test-image"


class CaptionEmbedder:
    """显式测试向量，只验证文本代理数据流，不代表真实模型效果。"""

    model_id = "caption-proxy-test-vectors"

    def __init__(self):
        self.calls = []

    def encode(self, texts):
        self.calls.append(list(texts))
        return np.asarray([
            [1.0, 0.0] if "图1 系统结构" in text else [0.0, 1.0]
            for text in texts
        ], dtype=np.float32)


def _load_exporter():
    spec = importlib.util.spec_from_file_location(
        "asset_chain_export", ROOT / "scripts" / "export_retrieval_units.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_index_builder():
    spec = importlib.util.spec_from_file_location(
        "asset_chain_index_cli", ROOT / "scripts" / "build_retrieval_index.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_captioned_asset_is_fixed_exported_indexed_and_versioned(tmp_path):
    original = tmp_path / "原件.txt"
    original.write_text("完整原始文档", encoding="utf-8")
    document_id = document_key_for_source(original)
    results = tmp_path / "parsed/results"
    (results / "assets").mkdir(parents=True)
    (results / "assets/figure-1.png").write_bytes(IMAGE_BYTES)
    ir = {
        "document_id": document_id, "schema_version": "0.2",
        "identity_scheme": DOCUMENT_IDENTITY_SCHEME,
        "source_path": str(original.resolve()),
        "content_hash": hashlib.sha256(original.read_bytes()).hexdigest(),
        "pages": [{
            "page_id": "p1", "page_no": 1, "width": 100, "height": 100,
            "image_ref": "pages/0001.png", "blocks": [
                {
                    "block_id": "image", "page_id": "p1", "block_type": "figure",
                    "text": "", "reading_order": 0, "bbox": [0, 0, 40, 40],
                    "metadata": {"asset_path": "assets/figure-1.png", "quality_status": "review"},
                },
                {
                    "block_id": "caption", "page_id": "p1", "block_type": "figure_caption",
                    "text": "图1 系统结构", "reading_order": 1, "bbox": [0, 45, 80, 55],
                    "metadata": {"caption_of": "image"},
                },
            ],
        }],
    }
    document_path = results / "document.json"
    document_path.write_text(json.dumps(ir, ensure_ascii=False), encoding="utf-8")
    before_input = document_path.read_bytes()
    chunks_dir = tmp_path / "chunks"
    chunk_config = json.loads((ROOT / "src/doc_chunking/config.json").read_text(encoding="utf-8"))
    chunk_config["sizing"].update(min_chars=1, target_chars=1)
    config_path = tmp_path / "chunk-config.json"
    config_path.write_text(json.dumps(chunk_config), encoding="utf-8")
    completed = subprocess.run([
        sys.executable, str(ROOT / "scripts/build_chunks.py"),
        "--input", str(document_path), "--output", str(chunks_dir),
        "--structure-strategy", "native_fixed", "--config", str(config_path),
    ], cwd=ROOT, text=True, capture_output=True)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert document_path.read_bytes() == before_input
    asset_manifest = json.loads((chunks_dir / "asset-manifest.json").read_text(encoding="utf-8"))
    assert asset_manifest["asset_file_count"] == 1
    assert asset_manifest["files"][0]["source_block_ids"] == ["image"]
    chunk_records = _read_jsonl(chunks_dir / "chunks.jsonl")
    image_chunks = [
        record for record in chunk_records
        if record["level"] == "child" and record["source_block_ids"] == ["image"]
    ]
    assert len(image_chunks) == 1
    file_ref = image_chunks[0]["asset_refs"][0]["file"]
    assert file_ref["sha256"] == hashlib.sha256(IMAGE_BYTES).hexdigest()
    assert file_ref["size_bytes"] == len(IMAGE_BYTES)
    assert file_ref["mime_type"] == "image/png"
    assert (chunks_dir / file_ref["path"]).read_bytes() == IMAGE_BYTES
    assert image_chunks[0]["asset_refs"][0]["path"] == "assets/figure-1.png"

    exporter = _load_exporter()
    embedder = CaptionEmbedder()
    export = tmp_path / "export"
    manifest = exporter._export_chunks(
        (chunks_dir / "chunks.jsonl").read_bytes(), chunk_records,
        security=SECURITY, producer="native_fixed", output=export,
        source_dir=chunks_dir, embedder=embedder,
    )
    assert manifest["asset_file_count"] == 1
    assert (export / file_ref["path"]).read_bytes() == IMAGE_BYTES
    assets = _read_jsonl(export / "retrieval-assets.jsonl")
    assert len(assets) == 1
    asset = assets[0]
    assert asset["body_text"] == "" and asset["text_indexed"] is False
    assert asset["search_text"] == "图1 系统结构"
    assert asset["search_text_origin"] == "explicit_caption"
    assert asset["search_text_sources"][0]["caption_block_id"] == "caption"
    assert asset["search_text_sources"][0]["target_block_id"] == "image"

    # 上游文件之后发生变化也不影响已经固化的导出和版本快照。
    (results / "assets/figure-1.png").write_bytes(b"changed-upstream")
    index = tmp_path / "index"
    index_manifest = build_index(
        _read_jsonl(export / "retrieval-units.jsonl"),
        _read_jsonl(export / "retrieval-parents.jsonl"),
        CaptionEmbedder(), index, assets=assets, asset_root=export,
    )
    assert index_manifest["asset_unit_count"] == 1
    assert index_manifest["searchable_asset_count"] == 1
    assert (index / file_ref["path"]).read_bytes() == IMAGE_BYTES
    for mode in ("bm25", "dense"):
        hits = query_index(
            index, "图1 系统结构", mode=mode, top_k=10,
            embedder=CaptionEmbedder() if mode == "dense" else None,
        )
        hit = next(item for item in hits if item["record_type"] == "asset")
        assert hit["asset_unit_id"] == asset["asset_unit_id"]
        assert hit["asset_refs"][0]["file"]["path"] == file_ref["path"]
        assert hit["search_text"] == "图1 系统结构"
        assert hit["source_refs"][0]["block_id"] == "image"
        assert hit["page_numbers"] == [1] and hit["security"] == SECURITY
        assert hit["body_text"] == ""

    interactive_hits = LocalBm25Session(index).search("图1 系统结构", top_k=10)
    interactive_asset = next(item for item in interactive_hits if item["record_type"] == "asset")
    assert interactive_asset["asset_refs"][0]["file"]["path"] == file_ref["path"]
    assert interactive_asset["search_text_sources"][0]["caption_block_id"] == "caption"

    store = tmp_path / "store"
    published = publish_version(export, store)
    assert published["asset_file_count"] == 1
    current_path = next((store / "documents").glob("doc_*/current.json"))
    current = json.loads(current_path.read_text(encoding="utf-8"))
    version_dir = current_path.parent / "versions" / f"r{current['revision']:06d}"
    versioned_asset = _read_jsonl(version_dir / "retrieval-assets.jsonl")[0]
    assert versioned_asset["asset_refs"][0]["file"] == file_ref
    assert (version_dir / file_ref["path"]).read_bytes() == IMAGE_BYTES

    # 已纳入快照的资产被篡改时，另一次发布必须失败，不能沿用哈希声明。
    (export / file_ref["path"]).write_bytes(b"tampered")
    with pytest.raises(ValueError, match="asset_file_content_hash_mismatch"):
        publish_version(export, tmp_path / "tampered-store")


def test_missing_absolute_traversal_and_tampered_assets_fail_closed(tmp_path):
    root = tmp_path / "input"
    root.mkdir()
    record = {"document_id": "doc", "asset_refs": [{
        "block_id": "image", "path": "assets/image.png",
    }]}
    with pytest.raises(ValueError, match="asset_source_file_missing"):
        materialize_assets([record], root, tmp_path / "missing-output")

    outside = tmp_path / "outside.png"
    outside.write_bytes(IMAGE_BYTES)
    for path in (str(outside), "../outside.png", "..\\outside.png"):
        broken = deepcopy(record)
        broken["asset_refs"][0]["path"] = path
        with pytest.raises(ValueError, match="asset_path"):
            materialize_assets([broken], root, tmp_path / ("bad-" + str(len(path))))

    (root / "assets").mkdir()
    (root / "assets/image.png").write_bytes(IMAGE_BYTES)
    records, manifest = materialize_assets([record], root, tmp_path / "fixed")
    assert manifest["asset_file_count"] == 1
    output = tmp_path / "fixed"
    verify_materialized_assets(records, output)
    target = output / records[0]["asset_refs"][0]["file"]["path"]
    target.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="asset_file_content_hash_mismatch"):
        verify_materialized_assets(records, output)


@pytest.mark.parametrize(("pointer", "expected"), [
    ("caption_of", "图1 系统结构"),
    ("caption_ids", "图1 系统结构"),
    ("adjacent_only", None),
])
def test_caption_proxy_requires_explicit_pointer_even_when_image_and_caption_share_child(pointer, expected):
    image_metadata = {"asset_path": "assets/figure-1.png"}
    caption_metadata = {}
    if pointer == "caption_of":
        caption_metadata["caption_of"] = "image"
    elif pointer == "caption_ids":
        image_metadata["caption_ids"] = ["caption"]
    ir = {
        "document_id": "caption-binding", "pages": [{
            "page_id": "p1", "page_no": 1, "width": 100, "height": 100,
            "blocks": [
                {"block_id": "image", "page_id": "p1", "block_type": "figure", "text": "",
                 "reading_order": 0, "bbox": [0, 0, 40, 40], "metadata": image_metadata},
                {"block_id": "caption", "page_id": "p1", "block_type": "figure_caption",
                 "text": "图1 系统结构", "reading_order": 1, "bbox": [0, 45, 80, 55],
                 "metadata": caption_metadata},
            ],
        }],
    }
    result = chunk_document(ir)
    adapted = adapt_structural_chunks(
        result["parents"] + result["children"], security=SECURITY, producer="chapter_tree",
    )
    asset, = adapted["asset_units"]
    assert asset["search_text"] == expected
    assert asset["search_text_indexed"] is (expected is not None)
    assert bool(asset["search_text_sources"]) is (expected is not None)


def test_uncaptioned_empty_image_never_produces_empty_text_embedding(tmp_path):
    root = tmp_path / "input"
    (root / "assets").mkdir(parents=True)
    (root / "assets/image.png").write_bytes(IMAGE_BYTES)
    record = {"document_id": "doc", "asset_refs": [{
        "block_id": "image", "path": "assets/image.png",
    }]}
    fixed, _ = materialize_assets([record], root, tmp_path / "fixed")
    # 最小 child 结构只用于索引边界；正常适配器测试另覆盖完整 parent/child 契约。
    asset = {
        "schema_version": "retrieval-asset.v1", "asset_unit_id": "doc:image:assets",
        "unit_id": "doc:image", "document_id": "doc", "parent_id": None,
        "asset_refs": fixed[0]["asset_refs"], "body_text": "",
        "text_indexed": False, "search_text": None, "search_text_indexed": False,
        "search_text_sources": [],
    }

    class NoEmptyEmbedder:
        model_id = "no-empty-assets"

        def encode(self, texts):
            raise AssertionError("无题注图片不能进入文本编码")

    with pytest.raises(ValueError, match="retrieval_units_or_captioned_assets_required"):
        build_index([], [], NoEmptyEmbedder(), tmp_path / "index", assets=[asset], asset_root=tmp_path / "fixed")


def test_index_cli_defaults_to_sibling_assets_and_rejects_explicit_missing_file(
    tmp_path, monkeypatch, capsys,
):
    export = tmp_path / "export"
    (export / "assets").mkdir(parents=True)
    (export / "assets/image.png").write_bytes(IMAGE_BYTES)
    fixed, _ = materialize_assets(
        [{"document_id": "doc", "asset_refs": [{
            "block_id": "image", "path": "assets/image.png",
        }]}],
        export, export,
    )
    unit = {
        "schema_version": "retrieval-unit.v1", "unit_id": "text", "document_id": "doc",
        "parent_id": None, "embedding_text": "普通正文", "body_text": "普通正文",
    }
    asset = {
        "schema_version": "retrieval-asset.v1", "asset_unit_id": "image:assets",
        "unit_id": "image", "document_id": "doc", "parent_id": None,
        "asset_refs": fixed[0]["asset_refs"], "body_text": "", "text_indexed": False,
        "search_text": "图1 系统结构", "search_text_indexed": True,
        "search_text_origin": "explicit_caption",
        "search_text_sources": [{"caption_block_id": "caption"}],
    }
    (export / "retrieval-units.jsonl").write_text(
        json.dumps(unit, ensure_ascii=False) + "\n", encoding="utf-8",
    )
    (export / "retrieval-parents.jsonl").write_text("", encoding="utf-8")
    (export / "retrieval-assets.jsonl").write_text(
        json.dumps(asset, ensure_ascii=False) + "\n", encoding="utf-8",
    )
    builder = _load_index_builder()
    monkeypatch.setattr(
        builder, "SentenceTransformerEmbedder", lambda *args, **kwargs: CaptionEmbedder(),
    )
    index = tmp_path / "index"
    monkeypatch.setattr(sys, "argv", [
        "build_retrieval_index.py", "--units", str(export / "retrieval-units.jsonl"),
        "--model", "fake-local-model", "--output", str(index),
    ])

    builder.main()

    manifest = json.loads(capsys.readouterr().out)
    assert manifest["unit_count"] == 1
    assert manifest["searchable_asset_count"] == 1
    assert manifest["asset_file_count"] == 1
    file_path = asset["asset_refs"][0]["file"]["path"]
    assert (index / file_path).read_bytes() == IMAGE_BYTES

    monkeypatch.setattr(sys, "argv", [
        "build_retrieval_index.py", "--units", str(export / "retrieval-units.jsonl"),
        "--assets", str(tmp_path / "missing-assets.jsonl"),
        "--model", "fake-local-model", "--output", str(tmp_path / "other-index"),
    ])
    with pytest.raises(SystemExit) as error:
        builder.main()
    assert error.value.code == 2
    assert "显式指定的 retrieval-assets.jsonl 不存在" in capsys.readouterr().err
