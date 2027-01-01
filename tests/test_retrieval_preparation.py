from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from doc_chunking.engine import write_source_snapshot
from document_identity import DOCUMENT_IDENTITY_SCHEME, document_key_for_source
from hybrid_retrieval.adapter import adapt_structural_chunks


SECURITY = {"classification": "internal", "allowed_principals": ["group:engineering"]}


def chunks():
    refs = [{"block_id": "b0", "page_number": 1, "unit_id": "p0", "char_start": 0, "char_end": 4}]
    common = {
        "schema_version": "structural-chunk.v1", "document_id": "doc1",
        "strategy": "chapter_tree", "format_channel": "document", "kind": "section",
        "title_path": ["第一章"], "clause_path": ["第一条"],
        "context_prefix": "第一章 > 第一条", "source_refs": refs,
        "source_block_ids": ["b0"], "native_refs": [], "page_numbers": [1],
        "page_start": 1, "page_end": 1, "unit_ids": ["p0"],
    }
    parent = {
        **common, "chunk_id": "doc1:p00001", "level": "parent", "parent_id": None,
        "child_ids": ["doc1:p00001:c0001"], "body_text": "测试正文",
        "text": "第一章 > 第一条\n\n测试正文",
        "length": {"characters": 20, "unit": "unicode_codepoints", "token_count": None},
        "metadata": {"split_reasons": []},
    }
    child = {
        **common, "chunk_id": "doc1:p00001:c0001", "level": "child",
        "parent_id": "doc1:p00001", "child_ids": [], "body_text": "测试正文",
        "text": "第一章 > 第一条\n\n测试正文",
        "length": {"characters": 20, "unit": "unicode_codepoints", "token_count": None},
        "metadata": {"split_reasons": ["whole_block"], "oversize_character_budget": False},
    }
    return [parent, child]


def attach_original(chunks_path: Path, original: Path, text: str):
    original.write_text(text, encoding="utf-8")
    document_id = document_key_for_source(original)
    records = [json.loads(line) for line in chunks_path.read_text(encoding="utf-8").splitlines()]
    for record in records:
        record["document_id"] = document_id
    chunks_path.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8",
    )
    return write_source_snapshot({
        "document_id": document_id, "identity_scheme": DOCUMENT_IDENTITY_SCHEME,
        "source_path": str(original.resolve()),
        "content_hash": hashlib.sha256(original.read_bytes()).hexdigest(),
    }, {}, chunks_path.parent)


def test_both_producers_share_schema_and_only_ids_and_provenance_differ():
    native_records = deepcopy(chunks())
    for record in native_records:
        record["strategy"] = "native_fixed"
    native = adapt_structural_chunks(native_records, security=SECURITY, producer="native_fixed")
    ours = adapt_structural_chunks(chunks(), security=SECURITY, producer="chapter_tree")
    a, b = native["retrieval_units"][0], ours["retrieval_units"][0]
    assert a["schema_version"] == b["schema_version"] == "retrieval-unit.v1"
    assert a["embedding_text"] == b["embedding_text"] == chunks()[1]["text"]
    assert a["content_hash"] == b["content_hash"]
    assert a["unit_id"] != b["unit_id"]
    assert a["provenance"]["producer"] == "native_fixed"
    assert b["provenance"]["producer"] == "chapter_tree"
    assert a["parent_id"] == native["parents"][0]["parent_id"]
    assert b["parent_id"] == ours["parents"][0]["parent_id"]


def test_adapter_preserves_security_refs_and_does_not_rewrite_text():
    result = adapt_structural_chunks(chunks(), security=SECURITY, producer="chapter_tree")
    unit = result["retrieval_units"][0]
    assert unit["security"] == SECURITY
    assert unit["source_refs"] == chunks()[1]["source_refs"]
    assert unit["body_text"] == "测试正文"
    assert result["self_check"]["text_rewritten"] is False


def test_empty_children_are_audited_and_empty_parents_are_omitted_without_rewriting_source():
    mixed = chunks()
    empty_sibling = deepcopy(mixed[1])
    empty_sibling["chunk_id"] = "doc1:p00001:c0002"
    empty_sibling["text"] = " \n"
    empty_sibling["body_text"] = ""
    mixed[0]["child_ids"].append(empty_sibling["chunk_id"])
    mixed.append(empty_sibling)

    empty_parent = deepcopy(mixed[0])
    empty_parent["chunk_id"] = "doc1:p00002"
    empty_parent["child_ids"] = ["doc1:p00002:c0001"]
    empty_parent["text"] = ""
    empty_parent["body_text"] = ""
    empty_only_child = deepcopy(mixed[1])
    empty_only_child["chunk_id"] = "doc1:p00002:c0001"
    empty_only_child["parent_id"] = empty_parent["chunk_id"]
    empty_only_child["text"] = ""
    empty_only_child["body_text"] = ""
    mixed.extend([empty_parent, empty_only_child])
    original = deepcopy(mixed)

    result = adapt_structural_chunks(mixed, security=SECURITY, producer="chapter_tree")
    assert [item["source_chunk_id"] for item in result["retrieval_units"]] == [
        "doc1:p00001:c0001",
    ]
    assert [item["source_parent_id"] for item in result["parents"]] == ["doc1:p00001"]
    assert result["self_check"]["excluded_empty_child_ids"] == [
        "doc1:p00001:c0002", "doc1:p00002:c0001",
    ]
    assert result["self_check"]["excluded_empty_parent_ids"] == ["doc1:p00002"]
    assert mixed == original


def test_wholly_empty_document_has_no_indexable_units_or_parents():
    empty = chunks()
    for record in empty:
        record["text"] = ""
        record["body_text"] = ""
    result = adapt_structural_chunks(empty, security=SECURITY, producer="chapter_tree")
    assert result["retrieval_units"] == [] and result["parents"] == []
    assert result["self_check"]["excluded_empty_child_count"] == 1
    assert result["self_check"]["excluded_empty_parent_count"] == 1


def test_missing_security_fails_closed():
    with pytest.raises(ValueError, match="security"):
        adapt_structural_chunks(chunks(), security={}, producer="chapter_tree")


def test_dangling_parent_and_missing_source_are_rejected():
    broken = chunks()
    broken[1]["parent_id"] = "missing"
    with pytest.raises(ValueError, match="dangling_parent"):
        adapt_structural_chunks(broken, security=SECURITY, producer="chapter_tree")
    no_source = chunks()
    no_source[0]["source_refs"] = []
    no_source[1]["source_refs"] = []
    with pytest.raises(ValueError, match="locatable_source"):
        adapt_structural_chunks(no_source, security=SECURITY, producer="chapter_tree")


def test_export_cli_round_trip(tmp_path):
    source = tmp_path / "chunks.jsonl"
    source.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in chunks()), encoding="utf-8")
    original = tmp_path / "受管原文.txt"
    attach_original(source, original, "用于发布的完整原件")
    policy = tmp_path / "security.json"
    policy.write_text(json.dumps(SECURITY, ensure_ascii=False), encoding="utf-8")
    output = tmp_path / "out"
    completed = subprocess.run([
        sys.executable, str(ROOT / "scripts" / "offline" / "export_retrieval_units.py"),
        "--input", str(source), "--security", str(policy),
        "--producer", "chapter_tree", "--output", str(output),
    ], cwd=ROOT, text=True, capture_output=True, check=True)
    assert json.loads(completed.stdout)["status"] == "passed"
    unit = json.loads((output / "retrieval-units.jsonl").read_text(encoding="utf-8").strip())
    parent = json.loads((output / "retrieval-parents.jsonl").read_text(encoding="utf-8").strip())
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert unit["parent_id"] == parent["parent_id"]
    assert manifest["embedding_field"] == "embedding_text"
    assert manifest["vectorization_performed"] is False
    assert manifest["source_path"] == str(original.resolve())
    assert manifest["source_sha256"] == hashlib.sha256(original.read_bytes()).hexdigest()
    assert (output / manifest["source_snapshot"]["path"]).read_text(encoding="utf-8") == "用于发布的完整原件"


def test_export_cli_batch_uses_only_passed_nonempty_documents_and_merges(tmp_path):
    source = tmp_path / "chunks-batch"
    policy = tmp_path / "security.json"
    policy.write_text(json.dumps(SECURITY, ensure_ascii=False), encoding="utf-8")

    def write_document(name, records, integrity="passed"):
        directory = source / name
        directory.mkdir(parents=True)
        (directory / "chunks.jsonl").write_text("".join(
            json.dumps(item, ensure_ascii=False) + "\n" for item in records
        ), encoding="utf-8")
        (directory / "self_check.json").write_text(json.dumps({
            "integrity": {"status": integrity},
        }), encoding="utf-8")
        if records and any(record.get("text") for record in records):
            attach_original(
                directory / "chunks.jsonl",
                tmp_path / f"{name}-原件.txt", f"{name}的完整原件",
            )

    second = json.loads(json.dumps(chunks()))
    for record in second:
        record["document_id"] = "doc2"
        record["chunk_id"] = record["chunk_id"].replace("doc1", "doc2")
        if record["parent_id"] is not None:
            record["parent_id"] = record["parent_id"].replace("doc1", "doc2")
        record["child_ids"] = [item.replace("doc1", "doc2") for item in record["child_ids"]]
    write_document("甲", chunks())
    write_document("乙", second)
    write_document("失败", chunks(), integrity="failed")
    write_document("空", [])
    wholly_empty = chunks()
    for record in wholly_empty:
        record["document_id"] = "doc-empty"
        record["text"] = ""
        record["body_text"] = ""
    write_document("全空正文", wholly_empty)
    (source / "batch-manifest.json").write_text(json.dumps({
        "documents": [{
            "document": "上游失败", "status": "failed",
            "error_type": "ValueError", "error": "missing_heading_predictions",
        }],
    }), encoding="utf-8")

    output = tmp_path / "retrieval-batch"
    completed = subprocess.run([
        sys.executable, str(ROOT / "scripts" / "offline" / "export_retrieval_units.py"),
        "--input", str(source), "--security", str(policy),
        "--producer", "chapter_tree", "--output", str(output),
    ], cwd=ROOT, text=True, capture_output=True)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    summary = json.loads(completed.stdout[completed.stdout.index("{"):])
    assert summary["status"] == "passed" and summary["mode"] == "batch"
    assert summary["document_count"] == 2 and summary["unit_count"] == 2
    assert summary["parent_count"] == 2 and summary["skipped_count"] == 4
    merged = json.loads((output / "merged" / "manifest.json").read_text(encoding="utf-8"))
    assert merged["merge_complete"] is True and merged["input_count"] == 2
    units = [json.loads(line) for line in (
        output / "merged" / "retrieval-units.jsonl"
    ).read_text(encoding="utf-8").splitlines()]
    assert {item["document_id"] for item in units} == {
        document_key_for_source(tmp_path / "甲-原件.txt"),
        document_key_for_source(tmp_path / "乙-原件.txt"),
    }
    batch = json.loads((output / "batch-manifest.json").read_text(encoding="utf-8"))
    assert {item["reason"] for item in batch["skipped_documents"]} == {
        "integrity_not_passed", "empty_chunk_file", "upstream_chunk_failed",
        "no_nonempty_retrieval_units",
    }
    assert not (output / "documents" / "全空正文").exists()


def test_export_cli_precomputes_content_addressed_vectors_offline_and_deduplicates(tmp_path):
    records = chunks()
    duplicate = deepcopy(records[1])
    duplicate["chunk_id"] = "doc1:p00001:c0002"
    records[0]["child_ids"].append(duplicate["chunk_id"])
    records.append(duplicate)
    source = tmp_path / "chunks.jsonl"
    source.write_text("".join(
        json.dumps(item, ensure_ascii=False) + "\n" for item in records
    ), encoding="utf-8")
    original = tmp_path / "向量原件.txt"
    attach_original(source, original, "包含预计算向量的完整原件")
    policy = tmp_path / "security.json"
    policy.write_text(json.dumps(SECURITY, ensure_ascii=False), encoding="utf-8")

    fake_modules = tmp_path / "fake-modules"
    fake_modules.mkdir()
    model_log = tmp_path / "fake-model-calls.jsonl"
    (fake_modules / "sentence_transformers.py").write_text(
        "import json, os\n"
        "import numpy as np\n"
        "class SentenceTransformer:\n"
        "    def __init__(self, model_id, device='cpu', local_files_only=False):\n"
        "        assert local_files_only is True\n"
        "        self.model_id = model_id\n"
        "        with open(os.environ['FAKE_MODEL_LOG'], 'a', encoding='utf-8') as f:\n"
        "            f.write(json.dumps({'event': 'init', 'model': model_id}) + '\\n')\n"
        "    def encode(self, texts, **kwargs):\n"
        "        with open(os.environ['FAKE_MODEL_LOG'], 'a', encoding='utf-8') as f:\n"
        "            f.write(json.dumps({'event': 'encode', 'texts': list(texts)}) + '\\n')\n"
        "        return np.asarray([[float(len(text)), 1.0, 0.0, -1.0] for text in texts], dtype=np.float32)\n",
        encoding="utf-8",
    )
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(fake_modules) + os.pathsep + str(ROOT / "src")
    environment["FAKE_MODEL_LOG"] = str(model_log)
    output = tmp_path / "vectorized"
    completed = subprocess.run([
        sys.executable, str(ROOT / "scripts" / "offline" / "export_retrieval_units.py"),
        "--input", str(source), "--security", str(policy),
        "--producer", "chapter_tree", "--output", str(output),
        "--model", "offline-export-test-model", "--device", "cpu", "--batch-size", "8",
    ], cwd=ROOT, env=environment, text=True, capture_output=True, check=True)
    assert json.loads(completed.stdout)["status"] == "passed"

    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["vectorization_performed"] is True
    assert manifest["embedding_model"] == "offline-export-test-model"
    assert manifest["embedding_dimension"] == 4
    assert manifest["encoded_unique_text_count"] == 1
    units = [json.loads(line) for line in (
        output / "retrieval-units.jsonl"
    ).read_text(encoding="utf-8").splitlines()]
    assert len(units) == 2
    assert units[0]["vector_ref"] == units[1]["vector_ref"]
    ref = units[0]["vector_ref"]
    assert ref["embedding_model"] == "offline-export-test-model"
    assert ref["backend"] == "local_npy"
    vector = np.load(output / ref["path"], allow_pickle=False)
    assert vector.shape == (4,) and vector.dtype == np.float32
    assert np.isfinite(vector).all()
    calls = [json.loads(line) for line in model_log.read_text(encoding="utf-8").splitlines()]
    assert [call["event"] for call in calls] == ["init", "encode"]
    assert len(calls[1]["texts"]) == 1



def test_pure_asset_document_exports_merges_and_publishes_without_text_vectors(tmp_path):
    import importlib.util
    from hybrid_retrieval.merge import merge_retrieval_exports
    from versioning import publish_version

    source = tmp_path / "chunks.jsonl"
    records = chunks()
    for record in records:
        record["text"] = ""
        record["body_text"] = ""
        record["content_kinds"] = ["image"]
        record["asset_refs"] = [{
            "block_id": "b0", "kind": "image", "path": "assets/figure-1.png",
            "source_field": "asset_path",
        }]
    source.write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in records),
        encoding="utf-8",
    )
    original = tmp_path / "纯图片原件.txt"
    attach_original(source, original, "固定原件，图片仅保留资产引用")
    (tmp_path / "assets").mkdir()
    (tmp_path / "assets/figure-1.png").write_bytes(b"real-image-bytes")

    spec = importlib.util.spec_from_file_location(
        "pure_asset_export", ROOT / "scripts" / "offline" / "export_retrieval_units.py",
    )
    exporter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exporter)

    class NoTextEmbedder:
        model_id = "must-not-encode-empty-assets"

        def encode(self, texts):
            raise AssertionError("纯资产文档不应调用文本向量编码")

    output = tmp_path / "asset-export"
    manifest = exporter._export_chunks(
        source.read_bytes(), [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()],
        security=SECURITY, producer="chapter_tree", output=output,
        source_dir=tmp_path, embedder=NoTextEmbedder(),
    )
    assert manifest["unit_count"] == manifest["parent_count"] == 0
    assert manifest["asset_unit_count"] == 1
    assert manifest["vectorization_performed"] is False
    assert not (output / "vectors").exists()
    asset = json.loads((output / "retrieval-assets.jsonl").read_text(encoding="utf-8").strip())
    assert asset["text_indexed"] is False
    assert asset["asset_refs"][0]["path"] == "assets/figure-1.png"

    merged = merge_retrieval_exports([output], tmp_path / "asset-merged")
    assert merged["unit_count"] == 0 and merged["asset_unit_count"] == 1
    assert merged["vectorization_performed"] is False

    published = publish_version(output, tmp_path / "asset-store")
    assert published["status"] == "created" and published["revision"] == 0
    assert published["vectors_precomputed"] is False
    assert published["newly_copied_vector_count"] == 0
    current_path = next((tmp_path / "asset-store" / "documents").glob("doc_*/current.json"))
    version = current_path.parent / "versions" / "r000000"
    assert (version / "retrieval-units.jsonl").read_text(encoding="utf-8") == ""
    assert (version / "retrieval-parents.jsonl").read_text(encoding="utf-8") == ""
    versioned_asset = json.loads((version / "retrieval-assets.jsonl").read_text(encoding="utf-8").strip())
    assert versioned_asset["unit_id"] is None
    assert versioned_asset["source_unit_id"] == asset["unit_id"]
    assert versioned_asset["source_asset_unit_id"] == asset["asset_unit_id"]
    assert versioned_asset["asset_refs"] == asset["asset_refs"]


def test_export_allows_asset_manifest_difference_only_from_visual_noise_children(tmp_path):
    import importlib.util

    source = tmp_path / "chunks.jsonl"
    records = chunks()
    records[0]["child_ids"] = ["doc1:p00001:c0001", "doc1:p00001:c0002"]
    records[1]["content_kinds"] = ["image"]
    records[1]["asset_refs"] = [{
        "block_id": "b0", "kind": "image", "path": "assets/figure-1.png", "source_field": "asset_path",
    }]
    noise = deepcopy(records[1])
    noise["chunk_id"] = "doc1:p00001:c0002"
    noise["body_text"] = "○ [ ]"
    noise["text"] = "第一章 > 第一条\n\n○ [ ]"
    noise["source_block_ids"] = ["b1"]
    noise["asset_refs"] = [{
        "block_id": "b1", "kind": "image", "path": "assets/figure-2.png", "source_field": "asset_path",
    }]
    records.append(noise)
    source.write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in records),
        encoding="utf-8",
    )
    attach_original(source, tmp_path / "原件.txt", "固定原件，两张图片仅保留资产引用")
    (tmp_path / "assets").mkdir()
    (tmp_path / "assets/figure-1.png").write_bytes(b"real-image-bytes")
    (tmp_path / "assets/figure-2.png").write_bytes(b"noise-image-bytes")

    spec = importlib.util.spec_from_file_location(
        "noise_export", ROOT / "scripts" / "offline" / "export_retrieval_units.py",
    )
    exporter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exporter)

    output = tmp_path / "noise-export"
    manifest = exporter._export_chunks(
        source.read_bytes(),
        [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()],
        security=SECURITY, producer="chapter_tree", output=output, source_dir=tmp_path,
    )
    # 噪声 child 连同它的资产单元一起剔除，其余资产不受影响。
    assert manifest["asset_unit_count"] == 1
    assert manifest["asset_file_count"] == 1
    assert manifest["self_check"]["excluded_visual_noise_child_count"] == 1
    assert manifest["self_check"]["excluded_visual_noise_child_ids"] == ["doc1:p00001:c0002"]

    # 同一资产文件同时被正常 child 引用时，不能借噪声剔除把清单条目一起抹掉。
    input_manifest = {
        "schema_version": "asset-manifest.v1", "asset_file_count": 1,
        "files": [{"path": "assets/shared.png", "source_block_ids": ["b0", "b1"]}],
    }
    asset_manifest = {"schema_version": "asset-manifest.v1", "asset_file_count": 0, "files": []}
    self_check = {"excluded_visual_noise_child_ids": ["doc1:p00001:c0002"]}
    chunks_for_check = [
        {"chunk_id": "doc1:p00001:c0001", "source_block_ids": ["b0"]},
        {"chunk_id": "doc1:p00001:c0002", "source_block_ids": ["b1"]},
    ]
    assert not exporter._asset_manifest_without_visual_noise(
        input_manifest, asset_manifest, self_check, chunks_for_check,
    )



def test_shared_asset_noise_provenance_pruning_is_allowed_and_verified():
    import importlib.util

    from hybrid_retrieval.assets import _asset_manifest

    spec = importlib.util.spec_from_file_location(
        "noise_export_shared", ROOT / "scripts" / "offline" / "export_retrieval_units.py",
    )
    exporter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exporter)

    shared_file = {
        "schema_version": "asset-file.v1",
        "path": "assets/ab/" + "ab" * 32 + ".png",
        "sha256": "ab" * 32, "size_bytes": 128, "mime_type": "image/png",
    }
    noise_file = {
        "schema_version": "asset-file.v1",
        "path": "assets/cd/" + "cd" * 32 + ".png",
        "sha256": "cd" * 32, "size_bytes": 64, "mime_type": "image/png",
    }
    noise_child = {
        "chunk_id": "doc1:p00001:c0002", "level": "child", "source_block_ids": ["b1", "b1n"],
        "asset_refs": [
            {"block_id": "b1", "path": "pages/1/assets/shared.png", "file": deepcopy(shared_file)},
            {"block_id": "b1n", "path": "pages/1/assets/noise.png", "file": deepcopy(noise_file)},
        ],
    }
    kept_child = {
        "chunk_id": "doc1:p00001:c0001", "level": "child", "source_block_ids": ["b0"],
        "asset_refs": [
            {"block_id": "b0", "path": "pages/2/assets/shared.png", "file": deepcopy(shared_file)},
        ],
    }
    chunks_for_check = [kept_child, noise_child]
    self_check = {"excluded_visual_noise_child_ids": [noise_child["chunk_id"]]}
    input_manifest = _asset_manifest(chunks_for_check)
    good_manifest = _asset_manifest([kept_child])

    # 共享图片保留且噪声来源引用被剪掉、纯噪声图片被丢弃：应当放行
    assert exporter._asset_manifest_without_visual_noise(
        input_manifest, good_manifest, self_check, chunks_for_check,
    )

    # 负向 1：把仍被 b0 正常块引用的共享图片整体删掉 -> 拒绝
    assert not exporter._asset_manifest_without_visual_noise(
        input_manifest, {"schema_version": "asset-manifest.v1", "asset_file_count": 0, "files": []},
        self_check, chunks_for_check,
    )

    # 负向 2：导出清单没剔除纯噪声文件（多保留了噪声专属资产） -> 拒绝
    assert not exporter._asset_manifest_without_visual_noise(
        input_manifest, input_manifest, self_check, chunks_for_check,
    )

    # 负向 3：篡改保留文件的 sha256 -> 拒绝
    bad_hash = deepcopy(good_manifest)
    bad_hash["files"][0]["sha256"] = "ef" * 32
    assert not exporter._asset_manifest_without_visual_noise(
        input_manifest, bad_hash, self_check, chunks_for_check,
    )

    # 负向 4：把正常块引用也一并抹掉（source_block_ids 变空） -> 拒绝
    bad_blocks = deepcopy(good_manifest)
    bad_blocks["files"][0]["source_block_ids"] = []
    assert not exporter._asset_manifest_without_visual_noise(
        input_manifest, bad_blocks, self_check, chunks_for_check,
    )
