from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def write_document(root: Path, name: str, text: str) -> str:
    document_id = f"doc-{name}"
    directory = root / name / "results"
    directory.mkdir(parents=True)
    (directory / "page_result.json").write_text("[]", encoding="utf-8")
    (directory / "document.json").write_text(json.dumps({
        "document_id": document_id, "schema_version": "0.1",
        "pages": [{
            "page_id": "p0", "page_no": 1, "width": 100, "height": 100,
            "blocks": [{
                "block_id": "b0", "page_id": "p0", "block_type": "text", "text": text,
                "reading_order": 0, "bbox": [0, 0, 10, 10], "metadata": {},
            }],
        }],
    }, ensure_ascii=False), encoding="utf-8")
    return document_id


def test_python_batch_continues_after_failure_and_resumes_completed_documents(tmp_path):
    source = tmp_path / "输入"
    first = write_document(source, "甲", "第一份正文。")
    write_document(source, "乙", "缺少预测。")
    third = write_document(source, "丙", "")
    derived = source / "派生DocumentIR"
    derived.mkdir(parents=True)
    derived_ir = json.loads((source / "甲" / "results" / "document.json").read_text(encoding="utf-8"))
    derived_ir["document_id"] = "doc-丁"
    (derived / "document.json").write_text(json.dumps(derived_ir, ensure_ascii=False), encoding="utf-8")
    (source / "源文件同名目录" / "document.json").mkdir(parents=True)
    predictions = tmp_path / "预测.jsonl"
    rows = [
        {"document_id": first, "block_id": "b0", "label": "body"},
        {"document_id": third, "block_id": "b0", "label": "body"},
        {"document_id": "doc-丁", "block_id": "b0", "label": "body"},
    ]
    predictions.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8",
    )
    output = tmp_path / "输出"
    command = [
        sys.executable, str(ROOT / "scripts" / "offline" / "build_chunks_batch.py"),
        "--input", str(source), "--predictions", str(predictions),
        "--output-root", str(output), "--mode", "hybrid",
    ]
    completed = subprocess.run(command, cwd=ROOT, text=True, capture_output=True)
    assert completed.returncode == 1, completed.stdout + completed.stderr
    manifest = json.loads((output / "batch-manifest.json").read_text(encoding="utf-8"))
    assert manifest["document_count"] == 4
    assert manifest["success_count"] == 3 and manifest["failure_count"] == 1
    assert manifest["status"] == "failed"
    assert [row["document"] for row in manifest["documents"] if row["status"] == "failed"] == ["乙"]
    assert (output / "甲" / "chunks.jsonl").is_file()
    assert (output / "丙" / "chunks.jsonl").is_file()
    assert (output / "派生DocumentIR" / "chunks.jsonl").is_file()
    assert not (output / "乙" / "chunks.jsonl").exists()

    rows.append({"document_id": "doc-乙", "block_id": "b0", "label": "body"})
    predictions.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8",
    )
    resumed = subprocess.run(command, cwd=ROOT, text=True, capture_output=True)
    assert resumed.returncode == 0, resumed.stdout + resumed.stderr
    manifest = json.loads((output / "batch-manifest.json").read_text(encoding="utf-8"))
    assert manifest["success_count"] == 1 and manifest["skipped_count"] == 3
    assert manifest["failure_count"] == 0 and manifest["status"] == "success"

    changed_ir_path = source / "甲" / "results" / "document.json"
    changed_ir = json.loads(changed_ir_path.read_text(encoding="utf-8"))
    changed_ir["pages"][0]["blocks"][0]["text"] = "同一路径的新内容"
    changed_ir_path.write_text(json.dumps(changed_ir, ensure_ascii=False), encoding="utf-8")
    stale = subprocess.run(command, cwd=ROOT, text=True, capture_output=True)
    assert stale.returncode == 1, stale.stdout + stale.stderr
    stale_manifest = json.loads((output / "batch-manifest.json").read_text(encoding="utf-8"))
    assert stale_manifest["skipped_count"] == 3
    assert [row["document"] for row in stale_manifest["documents"] if row["status"] == "failed"] == ["甲"]
    assert "拒绝复用陈旧产物" in stale.stdout


def test_python_batch_allows_empty_or_fully_excluded_ir_without_predictions(tmp_path):
    source = tmp_path / "输入"
    empty_id = write_document(source, "空文档", "")
    empty_path = source / "空文档" / "results" / "document.json"
    empty_ir = json.loads(empty_path.read_text(encoding="utf-8"))
    empty_ir["pages"][0]["blocks"] = []
    empty_path.write_text(json.dumps(empty_ir, ensure_ascii=False), encoding="utf-8")

    furniture_id = write_document(source, "纯页眉", "仅页眉")
    furniture_path = source / "纯页眉" / "results" / "document.json"
    furniture_ir = json.loads(furniture_path.read_text(encoding="utf-8"))
    furniture_ir["pages"][0]["blocks"][0]["metadata"]["raw_label"] = "header"
    furniture_path.write_text(json.dumps(furniture_ir, ensure_ascii=False), encoding="utf-8")

    predictions = tmp_path / "空预测.jsonl"
    predictions.write_text("", encoding="utf-8")
    output = tmp_path / "输出"
    completed = subprocess.run([
        sys.executable, str(ROOT / "scripts" / "offline" / "build_chunks_batch.py"),
        "--input", str(source), "--predictions", str(predictions),
        "--output-root", str(output), "--mode", "hybrid",
    ], cwd=ROOT, text=True, capture_output=True)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    manifest = json.loads((output / "batch-manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "success" and manifest["success_count"] == 2
    assert {row["document_id"] for row in manifest["documents"]} == {empty_id, furniture_id}
    assert all(row["parent_count"] == row["child_count"] == 0 for row in manifest["documents"])
    for name in ("空文档", "纯页眉"):
        check = json.loads((output / name / "self_check.json").read_text(encoding="utf-8"))
        assert check["integrity"]["status"] == "passed"



def test_native_fixed_batch_needs_no_predictions_and_reuses_its_own_checkpoint(tmp_path):
    source = tmp_path / "native-input"
    document_id = write_document(source, "原生文档", "第二章 编号文本不提升为标题")
    output = tmp_path / "native-output"
    command = [
        sys.executable, str(ROOT / "scripts" / "offline" / "build_chunks_batch.py"),
        "--input", str(source), "--output-root", str(output),
        "--structure-strategy", "native_fixed",
    ]
    completed = subprocess.run(command, cwd=ROOT, text=True, capture_output=True)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    manifest = json.loads((output / "batch-manifest.json").read_text(encoding="utf-8"))
    assert manifest["structure_strategy"] == "native_fixed"
    assert manifest["predictions"] is None
    assert manifest["success_count"] == 1
    groups = json.loads((output / "原生文档" / "chapter-groups.json").read_text(encoding="utf-8"))
    decision = json.loads((output / "原生文档" / "decision.json").read_text(encoding="utf-8"))
    assert groups["schema_version"] == "chapter-groups.v1"
    assert groups["strategy"] == decision["structure_strategy"] == "native_fixed"
    assert groups["self_check"]["status"] == "passed"
    assert decision["counts"]["prediction_input_count"] == 0

    resumed = subprocess.run(command, cwd=ROOT, text=True, capture_output=True)
    assert resumed.returncode == 0, resumed.stdout + resumed.stderr
    manifest = json.loads((output / "batch-manifest.json").read_text(encoding="utf-8"))
    assert manifest["skipped_count"] == 1 and manifest["success_count"] == 0

    predictions = tmp_path / "不应消费.jsonl"
    predictions.write_text(json.dumps({
        "document_id": document_id, "block_id": "b0", "label": "heading",
    }) + "\n", encoding="utf-8")
    rejected = subprocess.run(
        [*command, "--predictions", str(predictions)],
        cwd=ROOT, text=True, capture_output=True,
    )
    assert rejected.returncode != 0
    assert "native_fixed 不消费 --predictions" in rejected.stderr


def test_batch_checkpoint_detects_changed_asset_bytes_at_same_path(tmp_path):
    source = tmp_path / "asset-input"
    write_document(source, "图片文档", "")
    document_path = source / "图片文档/results/document.json"
    ir = json.loads(document_path.read_text(encoding="utf-8"))
    block = ir["pages"][0]["blocks"][0]
    block.update(block_type="figure", text="")
    block["metadata"] = {"raw_label": "image", "asset_path": "assets/figure.png"}
    document_path.write_text(json.dumps(ir, ensure_ascii=False), encoding="utf-8")
    asset = document_path.parent / "assets/figure.png"
    asset.parent.mkdir()
    asset.write_bytes(b"first-image-bytes")
    output = tmp_path / "asset-output"
    command = [
        sys.executable, str(ROOT / "scripts" / "offline" / "build_chunks_batch.py"),
        "--input", str(source), "--output-root", str(output),
        "--structure-strategy", "native_fixed",
    ]

    completed = subprocess.run(command, cwd=ROOT, text=True, capture_output=True)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    manifest = json.loads((output / "batch-manifest.json").read_text(encoding="utf-8"))
    assert manifest["documents"][0]["asset_file_count"] == 1

    resumed = subprocess.run(command, cwd=ROOT, text=True, capture_output=True)
    assert resumed.returncode == 0, resumed.stdout + resumed.stderr
    assert json.loads(
        (output / "batch-manifest.json").read_text(encoding="utf-8")
    )["skipped_count"] == 1

    asset.write_bytes(b"changed-image-bytes-at-the-same-path")
    stale = subprocess.run(command, cwd=ROOT, text=True, capture_output=True)
    assert stale.returncode == 1, stale.stdout + stale.stderr
    assert "拒绝复用陈旧产物" in stale.stdout
    stale_manifest = json.loads((output / "batch-manifest.json").read_text(encoding="utf-8"))
    assert stale_manifest["failure_count"] == 1
    assert stale_manifest["documents"][0]["status"] == "failed"
