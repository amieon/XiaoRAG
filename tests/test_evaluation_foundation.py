from __future__ import annotations

from copy import deepcopy
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from document_identity import document_key_for_source
from evaluation.adapters import adapt_mmlongbench_doc, import_mmlongbench_doc
from evaluation.answers import score_answer
from evaluation.evidence import score_page_evidence, validate_eval_run
from evaluation.io import read_jsonl, write_json, write_jsonl
from evaluation.report import score_evaluation, summarize_scores
from evaluation.tasks import validate_eval_task, validate_eval_tasks


DOC = {
    "document_id": "doc_test",
    "sha256": "a" * 64,
    "source_name": "sample.pdf",
    "source_path": "sample.pdf",
}


def task(*, answer=None, pages=(3, 5), task_id="task-1"):
    answer = answer or {
        "type": "text", "value": "HTML", "aliases": ["HyperText Markup Language"],
        "unit": "", "absolute_tolerance": 0.0, "relative_tolerance": 0.0,
        "ordered": False, "required_claims": [],
    }
    unanswerable = answer["type"] == "unanswerable"
    groups = []
    if pages and not unanswerable:
        groups = [{
            "group_id": "g1", "required": True, "depends_on": [],
            "alternatives": [{
                "document_id": "doc_test", "pages": list(pages),
                "text_spans": [], "table_refs": [], "regions": [], "source_block_ids": [],
            }],
        }]
    return {
        "schema_version": "eval-task.v1",
        "task_id": task_id,
        "source": {
            "dataset": "synthetic", "sample_id": task_id,
            "split": "dev", "dataset_version": "fixture-v1",
        },
        "documents": [dict(DOC)],
        "question": "问题？",
        "history": [],
        "answer_spec": answer,
        "evidence": {"granularity": "page" if groups else "unknown", "groups": groups},
        "task_type": "semantic",
        "complexity_tags": (
            ["unanswerable"] if unanswerable
            else ["cross_page"] if len(pages) > 1
            else []
        ),
        "should_reject": unanswerable,
        "evaluation_capabilities": {
            "answer_scoring": True, "page_recall": bool(groups),
            "unit_recall": False, "human_review": False,
        },
        "source_metadata": {"doc_type": "test", "evidence_sources": ["Pure-text (Plain-text)"]},
    }


def run(*, task_id="task-1", prediction="HTML", status="answered", retrieved=None, error=None):
    return {
        "schema_version": "eval-run.v1",
        "task_id": task_id,
        "prediction": prediction,
        "status": status,
        "retrieved": retrieved if retrieved is not None else [
            {"document_id": "doc_test", "page_number": 3, "unit_id": "u3", "rank": 1},
            {"document_id": "doc_test", "page_number": 5, "unit_id": "u5", "rank": 5},
        ],
        "context_evidence": [],
        "error": error,
    }


def answer_spec(kind, value, **options):
    return {
        "type": kind, "value": value, "aliases": options.pop("aliases", []),
        "unit": options.pop("unit", ""), "absolute_tolerance": options.pop("absolute_tolerance", 0.0),
        "relative_tolerance": options.pop("relative_tolerance", 0.0),
        "ordered": options.pop("ordered", False), "required_claims": options.pop("required_claims", []),
        **options,
    }


def test_task_validation_roundtrip_does_not_mutate_input():
    raw = task()
    original = deepcopy(raw)
    validated = validate_eval_task(raw)
    assert raw == original
    assert validated["evidence"]["groups"][0]["alternatives"][0]["pages"] == [3, 5]
    assert validated["complexity_tags"] == ["cross_page"]


@pytest.mark.parametrize("mutate, error", [
    (lambda row: row.update({"extra": 1}), "unknown_fields"),
    (lambda row: row.update({"schema_version": "other"}), "unsupported_eval_task_schema"),
    (lambda row: row["documents"][0].update({"sha256": "A" * 64}), "sha256"),
    (lambda row: row["documents"][0].update({"source_path": "../secret.pdf"}), "safe_relative_path"),
    (lambda row: row["evidence"]["groups"][0]["alternatives"][0].update({"pages": [True]}), "positive_integer"),
    (lambda row: row["evidence"]["groups"][0]["alternatives"][0].update({"document_id": "other"}), "outside_task_scope"),
    (lambda row: row.update({"should_reject": True}), "must_match_unanswerable"),
])
def test_task_validation_fails_closed(mutate, error):
    raw = task()
    mutate(raw)
    with pytest.raises(ValueError, match=error):
        validate_eval_task(raw)


def test_unanswerable_task_cannot_have_gold_evidence():
    raw = task(answer=answer_spec("unanswerable", None))
    raw["should_reject"] = True
    raw["evidence"] = task()["evidence"]
    raw["evaluation_capabilities"]["page_recall"] = True
    with pytest.raises(ValueError, match="unanswerable_task_forbids_evidence_groups"):
        validate_eval_task(raw)


def test_duplicate_task_ids_rejected():
    with pytest.raises(ValueError, match="duplicate_eval_task_id"):
        validate_eval_tasks([task(), task()])


def test_dependency_cycle_rejected():
    raw = task()
    group = raw["evidence"]["groups"][0]
    group["depends_on"] = ["g2"]
    second = deepcopy(group)
    second["group_id"] = "g2"
    second["depends_on"] = ["g1"]
    raw["evidence"]["groups"].append(second)
    with pytest.raises(ValueError, match="dependency_cycle"):
        validate_eval_task(raw)


def _upstream_samples():
    return [
        {
            "doc_id": "a.pdf", "doc_type": "Research report / Introduction",
            "question": "What is the percentage?", "answer": "18.29%",
            "evidence_pages": "[3, 5]", "evidence_sources": "['Pure-text (Plain-text)']",
            "answer_format": "Float",
        },
        {
            "doc_id": "a.pdf", "doc_type": "Research report / Introduction",
            "question": "Which group and what drop?", "answer": "['White', '10%']",
            "evidence_pages": "[11]", "evidence_sources": "['Chart']", "answer_format": "List",
        },
        {
            "doc_id": "a.pdf", "doc_type": "Research report / Introduction",
            "question": "What about 2024?", "answer": "Not answerable",
            "evidence_pages": "[]", "evidence_sources": "[]", "answer_format": "None",
        },
        {
            "doc_id": "b.pdf", "doc_type": "Financial report", "question": "How many?",
            "answer": "8", "evidence_pages": "[2, 22]",
            "evidence_sources": "['Pure-text (Plain-text)', 'Table']", "answer_format": "Int",
        },
        {
            "doc_id": "b.pdf", "doc_type": "Financial report", "question": "Missing pages",
            "answer": "$1577.00", "evidence_pages": "[]", "evidence_sources": "['Table']",
            "answer_format": "Float",
        },
    ]


def _write_upstream(tmp_path):
    samples = tmp_path / "samples.json"
    documents = tmp_path / "documents"
    documents.mkdir()
    write_json(samples, _upstream_samples())
    (documents / "a.pdf").write_bytes(b"%PDF synthetic a")
    (documents / "b.pdf").write_bytes(b"%PDF synthetic b")
    return samples, documents


def test_mmlong_adapter_real_field_shapes_and_capabilities(tmp_path):
    samples, documents = _write_upstream(tmp_path)
    tasks, manifest = adapt_mmlongbench_doc(samples, documents, split="dev")
    assert len(tasks) == 5
    assert tasks[0]["answer_spec"]["type"] == "number"
    assert tasks[0]["answer_spec"]["unit"] == "percent"
    assert tasks[0]["evidence"]["groups"][0]["alternatives"][0]["pages"] == [3, 5]
    assert tasks[0]["complexity_tags"] == ["cross_page"]
    assert tasks[1]["answer_spec"]["value"] == ["White", "10%"]
    assert tasks[2]["should_reject"] is True
    assert tasks[2]["evaluation_capabilities"]["page_recall"] is False
    assert tasks[4]["answer_spec"]["value"] == 1577.0
    assert tasks[4]["complexity_tags"] == ["evidence_pages_missing", "table"]
    assert tasks[4]["evaluation_capabilities"]["page_recall"] is False
    assert tasks[0]["documents"][0]["document_id"] == document_key_for_source(documents / "a.pdf")
    assert manifest["task_count"] == 5
    assert manifest["document_count"] == 2
    assert manifest["source_samples_sha256"] == hashlib.sha256(samples.read_bytes()).hexdigest()
    assert manifest["source_license"] == "CC-BY-NC-4.0"


def test_mmlong_zero_based_pages_are_explicitly_converted(tmp_path):
    samples, documents = _write_upstream(tmp_path)
    rows = _upstream_samples()[:1]
    rows[0]["evidence_pages"] = "[0, 4]"
    write_json(samples, rows)
    tasks, _ = adapt_mmlongbench_doc(samples, documents, page_index_base=0)
    assert tasks[0]["evidence"]["groups"][0]["alternatives"][0]["pages"] == [1, 5]


def test_mmlong_import_writes_deterministic_bundle_and_protects_output(tmp_path):
    samples, documents = _write_upstream(tmp_path)
    first = tmp_path / "first"
    manifest = import_mmlongbench_doc(first, samples, documents, limit=2)
    assert manifest["task_count"] == 2
    assert len(read_jsonl(first / "tasks.jsonl")) == 2
    with pytest.raises(ValueError, match="not_empty"):
        import_mmlongbench_doc(first, samples, documents)


def test_mmlong_expected_document_hash_mismatch_fails(tmp_path):
    samples, documents = _write_upstream(tmp_path)
    with pytest.raises(ValueError, match="sha256_mismatch"):
        adapt_mmlongbench_doc(samples, documents, expected_document_hashes={"a.pdf": "0" * 64})


def test_mmlong_never_executes_non_literal_data(tmp_path):
    samples, documents = _write_upstream(tmp_path)
    rows = _upstream_samples()[:1]
    rows[0]["answer_format"] = "List"
    rows[0]["answer"] = "[__import__('os').system('touch PWNED')]"
    write_json(samples, rows)
    with pytest.raises(ValueError, match="list_answer_invalid"):
        adapt_mmlongbench_doc(samples, documents)
    assert not (tmp_path / "PWNED").exists()


@pytest.mark.parametrize("spec,prediction,expected", [
    (answer_spec("text", "HTML", aliases=["HyperText Markup Language"]), "hypertext markup language", True),
    (answer_spec("text", "HTML"), "The answer is HTML [ev_0123456789abcdef01234567]", True),
    (answer_spec("integer", 8), "8", True),
    (answer_spec("integer", 8), "8.5", False),
    (answer_spec("number", 18.29, unit="percent", relative_tolerance=0.01), "18.29%", True),
    (answer_spec("number", 18.29, unit="percent", relative_tolerance=0.01), "0.1829", True),
    (answer_spec("number", 18.29, unit="percent", relative_tolerance=0.01), "1829", False),
    (answer_spec("number", 12.0, unit="percent"), "12.0 percentage points", True),
    (answer_spec("number", 12.0, unit="percent"), "12 percentage point", True),
    (answer_spec("number", 12.0, unit="percent"), "约12 percentage points左右", False),
    (answer_spec("number", 1577.0), "$1,577.00", True),
    (answer_spec("list", ["Circle", "Rectangle"]), '["Rectangle", "Circle"]', True),
    (answer_spec("list", ["Circle", "Rectangle"], ordered=True), '["Rectangle", "Circle"]', False),
    (answer_spec("list", [1500, 8000]), "[1500, 8000]", True),
])
def test_deterministic_answer_scoring(spec, prediction, expected):
    result = score_answer(spec, prediction)
    assert result["correct"] is expected
    assert result["score"] == (1.0 if expected else result["score"])


def test_answer_scoring_marks_non_exact_text_and_claims_for_review():
    text = score_answer(answer_spec("text", "A long semantic answer"), "A different wording")
    assert text["score"] is not None
    assert text["needs_human_review"] is True
    claims = score_answer(answer_spec("claims", None, required_claims=["必要结论"]), "任意回答")
    assert claims["score"] is None
    assert claims["correct"] is None
    assert claims["needs_human_review"] is True
    failed = score_answer(
        answer_spec("unanswerable", None), "无法回答，因为运行失败", status="error",
    )
    assert failed["correct"] is False
    assert failed["score"] == 0.0
    assert failed["method"] == "run_error"
    assert failed["needs_human_review"] is False


@pytest.mark.parametrize("prediction,status,expected", [
    ("Not answerable", "answered", True),
    ("文档未提及该信息", "answered", True),
    ("没有足够信息回答", "answered", True),
    ("2024", "answered", False),
    ("文档没有记载", "impossible", True),
])
def test_unanswerable_scoring(prediction, status, expected):
    assert score_answer(answer_spec("unanswerable", None), prediction, status=status)["correct"] is expected


def test_page_recall_uses_best_rank_and_requires_all_pages_in_group():
    current = task()
    complete = score_page_evidence(current, validate_eval_run(run(), current), top_k=10)
    assert complete["page_recall"] == 1.0
    assert complete["complete_page_recall"] is True
    partial_run = run(retrieved=[
        {"document_id": "doc_test", "page_number": 3, "rank": 1},
        {"document_id": "doc_test", "page_number": 5, "rank": 20},
        {"document_id": "doc_test", "page_number": 5, "rank": 10},
        {"document_id": "doc_test", "page_number": 5, "rank": 11},
    ])
    # 最小 rank=10，因此仍命中；证明重复检索结果不会按最后一次覆盖最早名次。
    partial = score_page_evidence(current, validate_eval_run(partial_run, current), top_k=10)
    assert partial["page_recall"] == 1.0
    missing_run = run(retrieved=[{"document_id": "doc_test", "page_number": 3, "rank": 1}])
    missing = score_page_evidence(current, validate_eval_run(missing_run, current), top_k=10)
    assert missing["page_recall"] == 0.5
    assert missing["complete_page_recall"] is False
    assert missing["groups"][0]["missing_pages"] == [["doc_test", 5]]


def test_page_recall_uses_best_acceptable_alternative():
    current = task()
    current["evidence"]["groups"][0]["alternatives"].append({
        "document_id": "doc_test", "pages": [4],
        "text_spans": [], "table_refs": [], "regions": [], "source_block_ids": [],
    })
    current = validate_eval_task(current)
    observed = run(retrieved=[{"document_id": "doc_test", "page_number": 4, "rank": 2}])
    result = score_page_evidence(current, validate_eval_run(observed, current), top_k=10)
    assert result["complete_page_recall"] is True
    assert result["gold_pages"] == 1
    assert result["groups"][0]["alternative_index"] == 1


def test_no_gold_pages_is_not_applicable_not_zero():
    current = task(answer=answer_spec("unanswerable", None), pages=())
    observed = run(prediction="Not answerable", retrieved=[])
    result = score_page_evidence(current, validate_eval_run(observed, current), top_k=10)
    assert result["status"] == "not_applicable"
    assert result["page_recall"] is None
    assert result["complete_page_recall"] is None


def test_run_scope_and_error_contract_fail_closed():
    current = task()
    observed = run(retrieved=[{"document_id": "doc_other", "page_number": 3, "rank": 1}])
    with pytest.raises(ValueError, match="outside_task_scope"):
        validate_eval_run(observed, current)
    with pytest.raises(ValueError, match="status_and_error_mismatch"):
        validate_eval_run(run(status="error"), current)
    with pytest.raises(ValueError, match="status_and_error_mismatch"):
        validate_eval_run(run(error="boom"), current)


def test_score_and_aggregate_keep_coverage_and_na_separate():
    tasks = [
        task(),
        task(answer=answer_spec("unanswerable", None), pages=(), task_id="task-2"),
        task(answer=answer_spec("number", 2.0), pages=(), task_id="task-3"),
    ]
    runs = [
        run(),
        run(task_id="task-2", prediction="Not answerable", retrieved=[]),
        run(task_id="task-3", prediction="2", retrieved=[]),
    ]
    rows = score_evaluation(tasks, runs, top_k=10)
    summary = summarize_scores(rows)
    overall = summary["overall"]
    assert overall["tasks"] == 3
    assert overall["answer_scored"] == 3
    assert overall["deterministic_answer_accuracy"] == 1.0
    assert overall["page_recall_tasks"] == 1
    assert overall["gold_pages"] == 2
    assert overall["matched_pages"] == 2
    assert overall["complete_page_recall_at_k"] == 1.0
    unanswerable = next(row for row in summary["buckets"] if row["scope_value"] == "unanswerable")
    assert unanswerable["tasks"] == 1
    assert unanswerable["page_recall_at_k"] is None


def test_missing_duplicate_and_unknown_runs_are_not_silent():
    with pytest.raises(ValueError, match="missing_eval_runs"):
        score_evaluation([task(), task(task_id="task-2", pages=())], [run()])
    with pytest.raises(ValueError, match="duplicate_eval_run"):
        score_evaluation([task()], [run(), run()])
    with pytest.raises(ValueError, match="unknown_eval_run"):
        score_evaluation([task()], [run(task_id="other")])
    partial = score_evaluation([task(), task(task_id="task-2", pages=())], [run()], allow_partial=True)
    assert len(partial) == 1


def _run_cli(*args, cwd):
    return subprocess.run(
        [sys.executable, *map(str, args)], cwd=cwd, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
    )


def test_cli_import_validate_and_score_end_to_end(tmp_path):
    samples, documents = _write_upstream(tmp_path)
    imported = tmp_path / "imported"
    command = ROOT / "scripts" / "eval" / "import_mmlongbench_doc.py"
    result = _run_cli(command, "--samples", samples, "--documents", documents,
                      "--output-dir", imported, cwd=ROOT)
    assert result.returncode == 0, result.stderr
    tasks_path = imported / "tasks.jsonl"
    result = _run_cli(ROOT / "scripts" / "eval" / "validate_tasks.py",
                      "--tasks", tasks_path, "--documents-root", documents, cwd=ROOT)
    assert result.returncode == 0, result.stderr

    tasks = read_jsonl(tasks_path)
    runs_path = tmp_path / "runs.jsonl"
    runs = []
    for item in tasks:
        document = item["documents"][0]
        pages = item["evidence"]["groups"][0]["alternatives"][0]["pages"] if item["evidence"]["groups"] else []
        spec = item["answer_spec"]
        if spec["type"] == "unanswerable":
            prediction = "Not answerable"
        elif spec["type"] == "list":
            prediction = json.dumps(spec["value"], ensure_ascii=False)
        elif spec["type"] == "number" and spec["unit"] == "percent":
            prediction = str(spec["value"]) + "%"
        else:
            prediction = str(spec["value"])
        runs.append({
            "schema_version": "eval-run.v1", "task_id": item["task_id"],
            "prediction": prediction, "status": "impossible" if spec["type"] == "unanswerable" else "answered",
            "retrieved": [
                {"document_id": document["document_id"], "page_number": page, "unit_id": "", "rank": rank}
                for rank, page in enumerate(pages, 1)
            ],
            "context_evidence": [], "error": None,
        })
    write_jsonl(runs_path, runs)
    scored = tmp_path / "scored"
    result = _run_cli(ROOT / "scripts" / "eval" / "score_run.py",
                      "--tasks", tasks_path, "--runs", runs_path,
                      "--task-manifest", imported / "manifest.json",
                      "--output-dir", scored, cwd=ROOT)
    assert result.returncode == 0, result.stderr
    summary = json.loads((scored / "summary.json").read_text(encoding="utf-8"))
    assert summary["run_count"] == 5
    assert summary["overall"]["deterministic_answer_accuracy"] == 1.0
    assert summary["overall"]["page_recall_tasks"] == 3
    assert summary["partial"] is False
    with (scored / "summary.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    overall = next(row for row in rows if row["scope"] == "overall")
    assert overall["tasks"] == "5"
    assert overall["page_recall_at_k"] == "1.0"


def test_cli_rejects_changed_frozen_task_file(tmp_path):
    samples, documents = _write_upstream(tmp_path)
    imported = tmp_path / "imported"
    import_mmlongbench_doc(imported, samples, documents, limit=1)
    tasks_path = imported / "tasks.jsonl"
    tasks = read_jsonl(tasks_path)
    tasks[0]["question"] = "changed"
    write_jsonl(tasks_path, tasks)
    runs_path = tmp_path / "runs.jsonl"
    write_jsonl(runs_path, [run(task_id=tasks[0]["task_id"])])
    result = _run_cli(ROOT / "scripts" / "eval" / "score_run.py",
                      "--tasks", tasks_path, "--runs", runs_path,
                      "--task-manifest", imported / "manifest.json",
                      "--output-dir", tmp_path / "scores", cwd=ROOT)
    assert result.returncode == 2
    assert "frozen_task_set_sha256_mismatch" in result.stderr


def test_upstream_annotation_anomalies_are_preserved_and_counted(tmp_path):
    samples, documents = _write_upstream(tmp_path)
    rows = [_upstream_samples()[0] for _ in range(4)]
    rows[0]["evidence_pages"] = "[0]"
    rows[1]["evidence_pages"] = "[3, 3, 5]"
    rows[2].update({"answer": "Not answerable", "answer_format": "None", "evidence_pages": "[3]"})
    rows[3].update({"answer": "GPT-4", "answer_format": "Int"})
    write_json(samples, rows)
    tasks, manifest = adapt_mmlongbench_doc(samples, documents)
    assert tasks[0]["complexity_tags"] == ["evidence_pages_invalid"]
    assert tasks[0]["source_metadata"]["upstream_evidence_pages_raw"] == [0]
    assert tasks[0]["evaluation_capabilities"]["page_recall"] is False
    assert tasks[1]["evidence"]["groups"][0]["alternatives"][0]["pages"] == [3, 5]
    assert tasks[1]["source_metadata"]["upstream_duplicate_pages_removed"] is True
    assert tasks[2]["evidence"]["groups"] == []
    assert "unanswerable_with_upstream_pages" in tasks[2]["complexity_tags"]
    assert tasks[3]["answer_spec"] == answer_spec("text", "GPT-4")
    assert tasks[3]["source_metadata"]["answer_format_normalized"] is True
    assert manifest["invalid_evidence_page_annotations"] == 1
    assert manifest["duplicate_evidence_page_annotations_normalized"] == 1
    assert manifest["answer_format_annotations_normalized"] == 1


def test_invalid_upstream_pages_can_fail_closed_on_request(tmp_path):
    samples, documents = _write_upstream(tmp_path)
    rows = _upstream_samples()[:1]
    rows[0]["evidence_pages"] = "[0]"
    write_json(samples, rows)
    with pytest.raises(ValueError, match="invalid_for_page_index_base"):
        adapt_mmlongbench_doc(samples, documents, invalid_evidence_policy="error")


def test_unknown_selected_document_id_is_not_silently_ignored(tmp_path):
    samples, documents = _write_upstream(tmp_path)
    with pytest.raises(ValueError, match="selected_doc_id_missing"):
        adapt_mmlongbench_doc(samples, documents, selected_doc_ids=["missing.pdf"])


def test_normalize_text_strips_curly_quote_pairs_and_nested_quotes():
    from evaluation.answers import normalize_text
    spec = {
        "type": "text", "value": "Start new search", "aliases": [],
        "ordered": False, "relative_tolerance": 0.0, "absolute_tolerance": 0.0,
        "unit": "", "required_claims": [],
    }
    for pred in ("“Start new search”", "‘Start new search’", "“ ‘Start new search’ ”", '"Start new search"'):
        result = score_answer(spec, pred)
        assert result["score"] == 1.0 and result["correct"] is True, pred
    assert normalize_text("“别的内容”") == "别的内容"
