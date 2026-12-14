from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("run_document_build", ROOT / "scripts" / "orchestration" / "run_document_build.py")
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


def options(tmp_path: Path, **overrides):
    source = tmp_path / "incoming"
    source.mkdir(exist_ok=True)
    (source / "document.txt").write_text("小数据集", encoding="utf-8")
    security = tmp_path / "security.json"
    security.write_text(json.dumps({
        "classification": "internal", "allowed_principals": ["group:test"],
    }), encoding="utf-8")
    values = {
        "input": source,
        "output": tmp_path / "run",
        "security": security,
        "embedding_model": "tiny-embedding-model",
        "heading_mode": "zero-shot",
        "heading_model": "Qwen",
        "local_model": None,
        "base_url": "http://127.0.0.1:8000/v1",
        "hierarchy_mode": "streaming",
        "heading_device": "cpu",
        "embedding_device": "cpu",
        "heading_batch_size": 4,
        "batch_size": 8,
        "timeout": 30.0,
        "max_tokens": 512,
        "disable_thinking": True,
        "without_response_format": False,
        "structure_strategy": "chapter_tree",
        "allow_model_download": False,
        "reuse_vectors": [],
        "store": None,
        "ocr_python": None,
        "parser_config": None,
        "chunk_config": None,
        "dpi": 150,
        "cpu_workers": 1,
        "gpu_workers": 0,
        "gpu_cache_cleanup": False,
        "gpu_cache_cleanup_scope": None,
        "gpu_memory_trace": False,
        "prepare_only": False,
    }
    values.update(overrides)
    return argparse.Namespace(**values)


def fake_successful_stages(tmp_path: Path):
    calls = []

    def run(command, cwd, check):
        calls.append(command)
        assert cwd == ROOT and check is False
        script = Path(command[1]).name
        output = Path(command[command.index("--output") + 1]) if "--output" in command else None
        if script == "run_parser.py":
            output.mkdir(parents=True)
        elif script == "classify_headings.py":
            output.write_text("", encoding="utf-8")
        elif script == "build_chunks_batch.py":
            output = Path(command[command.index("--output-root") + 1])
            output.mkdir(parents=True)
        elif script == "export_retrieval_units.py":
            export = output / "documents" / "sample"
            export.mkdir(parents=True)
            (export / "manifest.json").write_text("{}", encoding="utf-8")
            (export / "retrieval-units.jsonl").write_text("{}\n", encoding="utf-8")
            (export / "retrieval-parents.jsonl").write_text("{}\n", encoding="utf-8")
            (export / "retrieval-assets.jsonl").write_text("", encoding="utf-8")
        return SimpleNamespace(returncode=0)

    return calls, run


def test_runner_executes_four_stages_in_order_and_optionally_publishes(tmp_path, monkeypatch):
    calls, fake_run = fake_successful_stages(tmp_path)
    monkeypatch.setattr(runner.subprocess, "run", fake_run)
    published = []

    def fake_publish(export, store):
        published.append((export, store))
        return {
            "source_path": "sample.txt", "status": "created", "revision": 0,
            "document_key": "doc_sample", "version_id": "doc_sample:r000000:test",
        }

    monkeypatch.setattr(runner, "publish_version", fake_publish)
    store = tmp_path / "store"
    result = runner.run_pipeline(options(tmp_path, store=store))
    assert result["status"] == "passed"
    assert result["completed_stages"] == ["parse", "headings", "chunks", "vector_export"]
    assert [Path(command[1]).name for command in calls] == [
        "run_parser.py", "classify_headings.py", "build_chunks_batch.py", "export_retrieval_units.py",
    ]
    heading_command = calls[1]
    assert "--hierarchy-mode" in heading_command and "streaming" in heading_command
    assert "--disable-thinking" in heading_command
    export_command = calls[3]
    assert export_command[export_command.index("--model") + 1] == "tiny-embedding-model"
    assert len(published) == 1 and published[0][1] == store.resolve()
    assert result["versions"][0]["status"] == "created"
    assert json.loads((tmp_path / "run" / "pipeline-result.json").read_text(encoding="utf-8")) == result


def test_runner_can_isolate_ocr_interpreter_without_changing_other_stages(tmp_path, monkeypatch):
    calls, fake_run = fake_successful_stages(tmp_path)
    monkeypatch.setattr(runner.subprocess, "run", fake_run)
    ocr_python = tmp_path / "ocr-env" / "Scripts" / "python.exe"
    ocr_python.parent.mkdir(parents=True)
    ocr_python.write_text("test placeholder", encoding="utf-8")
    result = runner.run_pipeline(options(tmp_path, ocr_python=ocr_python))
    assert calls[0][0] == str(ocr_python.resolve())
    assert all(command[0] == runner.sys.executable for command in calls[1:])
    assert result["python"] == runner.sys.executable
    assert result["ocr_python"] == str(ocr_python.resolve())


def test_gpu_experiment_flags_are_forwarded_only_to_parse(tmp_path, monkeypatch):
    calls, fake_run = fake_successful_stages(tmp_path)
    monkeypatch.setattr(runner.subprocess, "run", fake_run)
    runner.run_pipeline(options(
        tmp_path, gpu_cache_cleanup=True, gpu_cache_cleanup_scope="worker", gpu_memory_trace=True,
    ))

    assert "--gpu-cache-cleanup" in calls[0]
    assert calls[0][calls[0].index("--gpu-cache-cleanup-scope") + 1] == "worker"
    assert "--gpu-memory-trace" in calls[0]
    assert all("--gpu-cache-cleanup" not in command for command in calls[1:])
    assert all("--gpu-cache-cleanup-scope" not in command for command in calls[1:])
    assert all("--gpu-memory-trace" not in command for command in calls[1:])


def test_reuse_vectors_is_forwarded_only_to_vector_export(tmp_path, monkeypatch):
    calls, fake_run = fake_successful_stages(tmp_path)
    monkeypatch.setattr(runner.subprocess, "run", fake_run)
    previous = tmp_path / "old-export"
    previous.mkdir()
    result = runner.run_pipeline(options(tmp_path, reuse_vectors=[previous]))

    export_command = calls[3]
    assert export_command.count("--reuse-vectors") == 1
    assert export_command[export_command.index("--reuse-vectors") + 1] == str(previous)
    assert all("--reuse-vectors" not in command for command in calls[:3])
    assert result["reuse_vectors"] == [str(previous)]


def test_reuse_vectors_missing_directory_is_rejected_before_any_stage(tmp_path, monkeypatch):
    calls, fake_run = fake_successful_stages(tmp_path)
    monkeypatch.setattr(runner.subprocess, "run", fake_run)
    with pytest.raises(ValueError, match="pipeline_reuse_vectors_dir_not_found"):
        runner.run_pipeline(options(tmp_path, reuse_vectors=[tmp_path / "missing"]))
    assert calls == []


def test_runner_stops_at_failed_stage_and_rejects_mixed_output(tmp_path, monkeypatch):
    calls = []

    def fail_headings(command, cwd, check):
        calls.append(Path(command[1]).name)
        return SimpleNamespace(returncode=3 if len(calls) == 2 else 0)

    monkeypatch.setattr(runner.subprocess, "run", fail_headings)
    with pytest.raises(RuntimeError, match="pipeline_stage_failed:headings:exit=3"):
        runner.run_pipeline(options(tmp_path))
    assert calls == ["run_parser.py", "classify_headings.py"]

    occupied = options(tmp_path, output=tmp_path / "occupied")
    occupied.output.mkdir()
    (occupied.output / "old.txt").write_text("旧实验", encoding="utf-8")
    with pytest.raises(ValueError, match="output_must_be_new_or_empty"):
        runner.run_pipeline(occupied)



def test_native_fixed_runner_skips_heading_prediction(tmp_path, monkeypatch):
    calls, fake_run = fake_successful_stages(tmp_path)
    monkeypatch.setattr(runner.subprocess, "run", fake_run)
    result = runner.run_pipeline(options(tmp_path, structure_strategy="native_fixed"))

    assert result["completed_stages"] == ["parse", "chunks", "vector_export"]
    assert [Path(command[1]).name for command in calls] == [
        "run_parser.py", "build_chunks_batch.py", "export_retrieval_units.py",
    ]
    chunk_command = calls[1]
    assert chunk_command[chunk_command.index("--structure-strategy") + 1] == "native_fixed"
    assert "--predictions" not in chunk_command
    export_command = calls[2]
    assert export_command[export_command.index("--producer") + 1] == "native_fixed"
    assert result["predictions"] is None
    assert result["structure_strategy"] == "native_fixed"
