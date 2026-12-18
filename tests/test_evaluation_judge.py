from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from evaluation.judge import (
    build_judge_cache,
    judge_cache_key,
    judge_evaluation,
    validate_judge_result,
)
from evaluation.tasks import validate_eval_task
from online import OpenAICompatibleChatClient


DOC = {
    "document_id": "doc_test",
    "sha256": "a" * 64,
    "source_name": "sample.pdf",
    "source_path": "sample.pdf",
}


def _spec(kind: str, value, **options) -> dict:
    return {
        "type": kind,
        "value": value,
        "aliases": options.get("aliases", []),
        "unit": options.get("unit", ""),
        "absolute_tolerance": 0.0,
        "relative_tolerance": 0.0,
        "ordered": False,
        "required_claims": options.get("required_claims", []),
    }


def _task(task_id: str, spec: dict, question: str = "问题？") -> dict:
    return {
        "schema_version": "eval-task.v1",
        "task_id": task_id,
        "source": {
            "dataset": "synthetic", "sample_id": task_id,
            "split": "dev", "dataset_version": "fixture-v1",
        },
        "documents": [dict(DOC)],
        "question": question,
        "history": [],
        "answer_spec": spec,
        "evidence": {
            "granularity": "page",
            "groups": [{
                "group_id": "g1", "required": True, "depends_on": [],
                "alternatives": [{
                    "document_id": "doc_test", "pages": [3], "text_spans": [],
                    "table_refs": [], "regions": [], "source_block_ids": [],
                }],
            }],
        },
        "task_type": "semantic",
        "complexity_tags": [],
        "should_reject": False,
        "evaluation_capabilities": {
            "answer_scoring": True, "page_recall": True,
            "unit_recall": False, "human_review": False,
        },
        "source_metadata": {"doc_type": "test", "evidence_sources": ["Pure-text (Plain-text)"]},
    }


def _run(task_id: str, prediction: str, *, status: str = "answered", error: str | None = None) -> dict:
    return {
        "schema_version": "eval-run.v1",
        "task_id": task_id,
        "prediction": prediction,
        "status": status,
        "retrieved": [
            {"document_id": "doc_test", "page_number": 3, "unit_id": "u3", "rank": 1},
        ],
        "context_evidence": [],
        "error": error,
    }


def _client(verdicts: dict[str, str], *, error_tasks: set[str] | None = None):
    calls: list[dict] = []
    error_tasks = error_tasks or set()

    def transport(payload):
        user = json.loads(payload["messages"][1]["content"])
        calls.append(user)
        task_id = user["task_id"]
        if task_id in error_tasks:
            raise RuntimeError("judge_boom")
        content = json.dumps({
            "extracted_answer": f"core:{task_id}",
            "verdict": verdicts[task_id],
            "reason": "测试裁决",
        }, ensure_ascii=False)
        return {
            "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
            "usage": {"total_tokens": 10},
        }

    client = OpenAICompatibleChatClient(
        base_url="http://example.invalid/v1", model="judge-test",
        require_api_key=False, transport=transport,
    )
    return client, calls


def test_judge_result_validation_is_strict():
    assert validate_judge_result({
        "extracted_answer": "HTML", "verdict": "correct", "reason": "等价",
    })["verdict"] == "correct"
    with pytest.raises(ValueError, match="verdict_invalid"):
        validate_judge_result({"extracted_answer": "x", "verdict": "yes", "reason": "x"})
    with pytest.raises(ValueError, match="unknown_fields"):
        validate_judge_result({
            "extracted_answer": "x", "verdict": "correct", "reason": "x", "extra": 1,
        })
    with pytest.raises(ValueError, match="reason_requires_nonempty"):
        validate_judge_result({"extracted_answer": "x", "verdict": "correct", "reason": " "})


def test_judge_evaluation_skips_deterministic_and_non_text_and_records_verdicts():
    tasks = [
        _task("t-exact", _spec("text", "HTML")),
        _task("t-correct", _spec("text", "HTML")),
        _task("t-wrong", _spec("text", "Some college or more")),
        _task("t-uncertain", _spec("text", "HTML")),
        _task("t-int", _spec("integer", 8)),
        _task("t-error", _spec("text", "HTML")),
    ]
    for task in tasks:
        validate_eval_task(task)
    runs = [
        _run("t-exact", "HTML"),
        _run("t-correct", "中文复述：HTML"),
        _run("t-wrong", "ages 18-29"),
        _run("t-uncertain", "maybe HTML"),
        _run("t-int", "8"),
        _run("t-error", "error", status="error", error="boom"),
    ]
    client, calls = _client({
        "t-correct": "correct", "t-wrong": "incorrect", "t-uncertain": "uncertain",
    })
    rows, summary = judge_evaluation(
        tasks, runs, client=client, judge_model="judge-test",
        base_url="http://example.invalid/v1",
    )
    by_id = {row["task_id"]: row for row in rows}
    assert by_id["t-exact"]["status"] == "deterministic_correct"
    assert by_id["t-exact"]["verdict"] == "correct"
    assert by_id["t-correct"]["status"] == "judged"
    assert by_id["t-correct"]["verdict"] == "correct"
    assert by_id["t-wrong"]["verdict"] == "incorrect"
    assert by_id["t-uncertain"]["verdict"] == "uncertain"
    assert by_id["t-int"]["status"] == "skipped_non_text"
    assert by_id["t-error"]["status"] == "run_error"
    assert [call["task_id"] for call in calls] == ["t-correct", "t-wrong", "t-uncertain"]
    assert calls[0]["gold_answer"] == "HTML"
    assert calls[0]["answer_type"] == "text"
    assert summary["text_like_tasks"] == 4
    assert summary["text_like_run_errors"] == 1
    assert summary["deterministic_exact_correct"] == 1
    assert summary["judge_correct"] == 1
    assert summary["judge_incorrect"] == 1
    assert summary["judge_uncertain"] == 1
    assert summary["judge_errors"] == 0
    assert summary["semantic_decided"] == 3
    assert summary["semantic_accuracy_on_decided"] == pytest.approx(2 / 3)
    assert summary["semantic_accuracy_on_text_tasks"] == pytest.approx(2 / 4)
    assert summary["api_calls_this_run"] == 3
    assert summary["tokens_used_this_run"] == 30


def test_judge_cache_reuses_successful_rows_and_retries_errors():
    tasks = [
        _task("t-ok", _spec("text", "HTML")),
        _task("t-bad", _spec("text", "HTML")),
    ]
    runs = [
        _run("t-ok", "复述 HTML"),
        _run("t-bad", "wrong"),
    ]
    client, calls = _client({"t-ok": "correct", "t-bad": "incorrect"}, error_tasks={"t-bad"})
    rows, summary = judge_evaluation(
        tasks, runs, client=client, judge_model="judge-test",
        base_url="http://example.invalid/v1",
    )
    assert summary["judge_errors"] == 1
    assert summary["api_calls_this_run"] == 2
    cache = build_judge_cache(rows)
    assert len(cache) == 1

    # 命中缓存不再调用模型；上次出错的行会用新响应重试
    def transport(payload):
        user = json.loads(payload["messages"][1]["content"])
        calls.append(user)
        content = json.dumps({
            "extracted_answer": "core", "verdict": "correct", "reason": "修正后",
        }, ensure_ascii=False)
        return {
            "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
            "usage": {"total_tokens": 12},
        }

    retry_client = OpenAICompatibleChatClient(
        base_url="http://example.invalid/v1", model="judge-test",
        require_api_key=False, transport=transport,
    )
    calls.clear()
    rows2, summary2 = judge_evaluation(
        tasks, runs, client=retry_client, judge_model="judge-test",
        base_url="http://example.invalid/v1", cache=cache,
    )
    assert summary2["cached_judgements"] == 1
    assert summary2["judge_errors"] == 0
    assert summary2["judge_correct"] == 2
    assert summary2["api_calls_this_run"] == 1
    assert summary2["tokens_used_this_run"] == 12
    by_id = {row["task_id"]: row for row in rows2}
    assert by_id["t-ok"]["judge"]["cached"] is True
    assert by_id["t-bad"]["judge"]["cached"] is False
    assert [call["task_id"] for call in calls] == ["t-bad"]


def test_claims_task_uses_required_claims_as_gold():
    task = _task("t-claims", _spec("claims", None, required_claims=["claim-a", "claim-b"]))
    validate_eval_task(task)
    client, calls = _client({"t-claims": "correct"})
    rows, summary = judge_evaluation(
        [task], [_run("t-claims", "claim-a and claim-b")],
        client=client, judge_model="judge-test", base_url="http://example.invalid/v1",
    )
    assert calls[0]["answer_type"] == "claims"
    assert calls[0]["gold_answer"] == ["claim-a", "claim-b"]
    assert rows[0]["status"] == "judged"
    assert rows[0]["verdict"] == "correct"
    assert summary["semantic_accuracy_on_decided"] == 1.0


def test_judge_cache_key_changes_with_prediction_or_model():
    task = _task("t", _spec("text", "HTML"))
    first = judge_cache_key(task, "a", judge_model="m1", base_url="http://x/v1")
    assert first == judge_cache_key(task, "a", judge_model="m1", base_url="http://x/v1/")
    assert first != judge_cache_key(task, "b", judge_model="m1", base_url="http://x/v1")
    assert first != judge_cache_key(task, "a", judge_model="m2", base_url="http://x/v1")


def test_judge_covers_lists_and_unparsable_numbers():
    tasks = [
        _task("t-list", _spec("list", ["White", "10%"])),
        _task("t-number", _spec("number", 18.29, unit="percent")),
        _task("t-int-ok", _spec("integer", 8)),
    ]
    for task in tasks:
        validate_eval_task(task)
    runs = [
        _run("t-list", "[\"Whites — 下降 10 个百分点\", \"10%\"]"),
        _run("t-number", "about 18.3 percent of the whole population"),
        _run("t-int-ok", "8"),
    ]
    client, calls = _client({"t-list": "correct", "t-number": "correct"})
    rows, summary = judge_evaluation(
        tasks, runs, client=client, judge_model="judge-test",
        base_url="http://example.invalid/v1",
    )
    by_id = {row["task_id"]: row for row in rows}
    # 列表答案在确定性匹配失败时交语义裁判。
    assert by_id["t-list"]["status"] == "judged"
    assert by_id["t-list"]["verdict"] == "correct"
    # 数值答案只在确定性解析失败时交裁判。
    assert by_id["t-number"]["status"] == "judged"
    # 能确定性判定的整数仍然不调模型。
    assert by_id["t-int-ok"]["status"] == "skipped_non_text"
    assert [call["task_id"] for call in calls] == ["t-list", "t-number"]
    assert calls[0]["answer_type"] == "list"
    assert summary["judged_answer_types"] == ["list", "number"]
    assert summary["judge_scoped_tasks"] == 2


def test_text_accuracy_does_not_count_non_text_correct_answers():
    tasks = [
        _task("t-text", _spec("text", "HTML")),
        _task("t-number", _spec("number", 18.29, unit="percent")),
    ]
    for task in tasks:
        validate_eval_task(task)
    runs = [
        _run("t-text", "ages 18-29"),
        _run("t-number", "about 18.3 percent of the whole population"),
    ]
    client, _ = _client({"t-text": "incorrect", "t-number": "correct"})
    _, summary = judge_evaluation(
        tasks, runs, client=client, judge_model="judge-test",
        base_url="http://example.invalid/v1",
    )
    # 非 text 题判对不能抬高 text 口径：分子分母都只数 text 题。
    assert summary["text_like_tasks"] == 1
    assert summary["text_like_correct"] == 0
    assert summary["semantic_accuracy_on_text_tasks"] == 0.0
    assert summary["semantic_accuracy_on_decided"] == pytest.approx(1 / 2)


def test_judge_covers_rounding_boundary_numbers_but_not_far_ones():
    spec = _spec("number", 18.29, unit="percent")
    spec["relative_tolerance"] = 0.01
    tasks = [
        _task("t-round", spec),
        _task("t-far", _spec("number", 18.29, unit="percent")),
    ]
    runs = [
        _run("t-round", "约18%"),
        _run("t-far", "5%"),
    ]
    client, calls = _client({"t-round": "correct"})
    rows, _ = judge_evaluation(
        tasks, runs, client=client, judge_model="judge-test",
        base_url="http://example.invalid/v1",
    )
    by_id = {row["task_id"]: row for row in rows}
    # 18% 与 gold 18.29 超出 1% 显式容差，但属于保留整数的普通舍入 → 交裁判。
    assert by_id["t-round"]["status"] == "judged"
    assert by_id["t-round"]["verdict"] == "correct"
    # 差得远的数值不调模型，维持确定性判错。
    assert by_id["t-far"]["status"] == "skipped_non_text"
    assert [call["task_id"] for call in calls] == ["t-round"]
