"""可选的 LLM 语义裁判：只补充自由文本/claims 答案，不改动确定性评分。

确定性评分继续负责 integer/number/list/unanswerable 与 text 的精确匹配；
本模块只对需要语义判断的自由文本答案调用一次裁判模型并输出可缓存的裁决。
"""
from __future__ import annotations

import copy
import hashlib
from typing import Any, Mapping

from .io import canonical_json
from .report import score_evaluation
from .tasks import validate_eval_tasks


JUDGE_SCHEMA = "eval-answer-judge.v1"
JUDGE_SUMMARY_SCHEMA = "eval-answer-judge-summary.v1"
JUDGE_PROMPT_VERSION = "answer-judge-v2"
JUDGE_VERDICTS = ("correct", "incorrect", "uncertain")
TEXT_LIKE_ANSWER_TYPES = {"text", "claims"}
# 列表答案在确定性匹配失败时交语义裁判（条目常带解释或翻译）。
JUDGE_ALWAYS_TYPES = {"text", "claims", "list"}
# 数值答案只在确定性解析失败时交裁判，避免放宽数值判定口径。
JUDGE_ON_PARSE_FAILURE_TYPES = {"number", "integer"}
JUDGE_RESULT_KEYS = {"extracted_answer", "verdict", "reason"}

JUDGE_SYSTEM_PROMPT = """You are a strict grading judge for open-ended question answering.
Given a question, a gold answer, and a model prediction, decide whether the prediction semantically matches the gold answer.

Grading rules:
1. The gold answer is the sole reference for correctness, even if you personally disagree with it.
2. Accept cross-language translation, paraphrase, synonyms, singular/plural forms, punctuation differences, and extra explanation or citations, provided the prediction's core answer matches the gold answer.
3. Mark "incorrect" if the prediction states a different entity, number, category, or conclusion, contradicts the gold answer, or refuses/avoids answering while the gold answer is answerable.
4. Mark "uncertain" if the prediction presents both the gold answer and a different alternative as co-equal answers, or is too ambiguous to decide.
5. Ignore citation markers such as [ev_...] and ignore whether citations are correct; judge only the textual answer.
6. For answer_type "claims", the gold answer is a list of required claims; mark "correct" only if the prediction entails all required claims, otherwise "incorrect".
7. For answer_type "list", the gold answer is a list of items; mark "correct" if the prediction contains every gold item (allowing translation, added explanation, and merged or extra items from the same source), unless it contradicts a gold item.
8. For answer_type "number" or "integer", extract the numeric answer from the prediction; mark "correct" if it matches the gold value within ordinary rounding (for example 18.3 vs 18.29), otherwise "incorrect".
9. extracted_answer must be a short quote or paraphrase of the prediction's core answer (empty string if none).
10. reason must be one or two concise sentences explaining the verdict.

Return ONLY a JSON object with exactly these keys:
{"extracted_answer": string, "verdict": "correct" | "incorrect" | "uncertain", "reason": string}
"""


def validate_judge_result(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError("judge_result_requires_object")
    unknown = sorted(set(value) - JUDGE_RESULT_KEYS)
    if unknown:
        raise ValueError(f"judge_result_unknown_fields:{','.join(unknown)}")
    missing = sorted(JUDGE_RESULT_KEYS - set(value))
    if missing:
        raise ValueError(f"judge_result_missing_fields:{','.join(missing)}")
    verdict = value["verdict"]
    if verdict not in JUDGE_VERDICTS:
        raise ValueError("judge_result_verdict_invalid")
    extracted_answer = value["extracted_answer"]
    if not isinstance(extracted_answer, str):
        raise ValueError("judge_result_extracted_answer_requires_string")
    reason = value["reason"]
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("judge_result_reason_requires_nonempty_string")
    return {
        "extracted_answer": " ".join(extracted_answer.split()),
        "verdict": verdict,
        "reason": " ".join(reason.split()),
    }


def _gold_answer(task: Mapping[str, Any]) -> Any:
    spec = task["answer_spec"]
    if spec["type"] == "claims":
        return list(spec.get("required_claims", []))
    return spec.get("value")


def _judge_payload(task: Mapping[str, Any], prediction: str) -> dict[str, Any]:
    spec = task["answer_spec"]
    return {
        "task_id": task["task_id"],
        "question": task["question"],
        "answer_type": spec["type"],
        "gold_answer": _gold_answer(task),
        "aliases": list(spec.get("aliases", [])),
        "unit": spec.get("unit", ""),
        "prediction": prediction,
    }


def _judgeable(
    answer_type: str, answer_row: Mapping[str, Any], *,
    spec: Mapping[str, Any] | None = None, prediction: Any = None,
) -> bool:
    """哪些答案需要语义裁判：自由文本/claims、列表、解析失败的数值，
    以及落在普通舍入范围内但超出显式容差的数值（如 18% vs gold 18.29）。"""
    if answer_type in JUDGE_ALWAYS_TYPES:
        return True
    if answer_type in JUDGE_ON_PARSE_FAILURE_TYPES:
        if str(answer_row.get("method") or "").endswith("parse_failed"):
            return True
        if (
            answer_row.get("correct") is not True
            and spec is not None and prediction is not None
        ):
            from .answers import number_within_rounding
            return number_within_rounding(spec, prediction)
    return False


def judge_cache_key(
    task: Mapping[str, Any],
    prediction: str,
    *,
    judge_model: str,
    base_url: str,
    prompt_version: str = JUDGE_PROMPT_VERSION,
    response_format: bool = True,
    disable_thinking: bool = False,
    max_tokens: int = 4096,
) -> str:
    payload = {
        "task_id": task["task_id"],
        "question": task["question"],
        "answer_spec": task["answer_spec"],
        "prediction": prediction,
        "judge_model": judge_model,
        "base_url": (base_url or "").rstrip("/"),
        "prompt_version": prompt_version,
        "response_format": bool(response_format),
        "disable_thinking": bool(disable_thinking),
        "max_tokens": max_tokens,
    }
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def build_judge_cache(rows: list[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """只缓存成功完成的裁判行；error 行不缓存，下次 --resume 可重试。"""
    cache: dict[str, dict[str, Any]] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        if row.get("status") != "judged":
            continue
        key = row.get("cache_key")
        if isinstance(key, str) and row.get("verdict") in JUDGE_VERDICTS:
            cache[key] = copy.deepcopy(dict(row))
    return cache


def _base_row(
    row: Mapping[str, Any],
    task: Mapping[str, Any],
    run: Mapping[str, Any],
) -> dict[str, Any]:
    spec = task["answer_spec"]
    return {
        "schema_version": JUDGE_SCHEMA,
        "task_id": row["task_id"],
        "answer_type": spec["type"],
        "status": "",
        "verdict": None,
        "correct": None,
        "extracted_answer": None,
        "reason": None,
        "prediction": run["prediction"],
        "gold_answer": _gold_answer(task),
        "run_status": row["run_status"],
        "run_error": row["error"],
        "deterministic": dict(row["answer"]),
        "judge": None,
        "error": None,
        "cache_key": None,
    }


def judge_evaluation(
    tasks: list[Mapping[str, Any]],
    runs: list[Mapping[str, Any]],
    *,
    client: Any,
    judge_model: str,
    base_url: str = "",
    response_format: bool = True,
    disable_thinking: bool = False,
    max_tokens: int = 4096,
    allow_partial: bool = False,
    cache: Mapping[str, Mapping[str, Any]] | None = None,
    prompt_version: str = JUDGE_PROMPT_VERSION,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    from online import ModelCallBudget, complete_json

    validated_tasks = validate_eval_tasks(list(tasks))
    task_by_id = {task["task_id"]: task for task in validated_tasks}
    scored_rows = score_evaluation(validated_tasks, list(runs), top_k=1, allow_partial=allow_partial)
    runs_by_id = {
        run["task_id"]: run
        for run in runs
        if isinstance(run, Mapping) and isinstance(run.get("task_id"), str)
    }
    cache = dict(cache or {})
    results: list[dict[str, Any]] = []
    api_calls = 0
    cached_judgements = 0
    tokens_used = 0

    for row in scored_rows:
        task = task_by_id[row["task_id"]]
        run = runs_by_id[row["task_id"]]
        result = _base_row(row, task, run)
        answer_type = task["answer_spec"]["type"]

        if row["run_status"] == "error":
            result["status"] = "run_error"
            results.append(result)
            continue
        if not _judgeable(
            answer_type, row["answer"],
            spec=task["answer_spec"], prediction=run["prediction"],
        ):
            result["status"] = "skipped_non_text"
            results.append(result)
            continue
        if row["answer"].get("correct") is True:
            result.update({
                "status": "deterministic_correct",
                "verdict": "correct",
                "correct": True,
                "reason": "deterministic_exact_match",
            })
            results.append(result)
            continue

        cache_key = judge_cache_key(
            task, run["prediction"], judge_model=judge_model, base_url=base_url,
            prompt_version=prompt_version, response_format=response_format,
            disable_thinking=disable_thinking, max_tokens=max_tokens,
        )
        result["cache_key"] = cache_key
        cached = cache.get(cache_key)
        if cached is not None:
            reused = copy.deepcopy(cached)
            reused["cache_key"] = cache_key
            if isinstance(reused.get("judge"), dict):
                reused["judge"]["cached"] = True
            results.append(reused)
            cached_judgements += 1
            continue

        budget = ModelCallBudget(max_calls=2, max_tokens=100000)
        try:
            judged = complete_json(
                client,
                system_prompt=JUDGE_SYSTEM_PROMPT,
                payload=_judge_payload(task, run["prediction"]),
                validator=validate_judge_result,
                budget=budget,
                max_tokens=max_tokens,
                response_format=response_format,
                max_corrections=1,
            )
            usage = budget.snapshot()
            api_calls += usage["used_calls"]
            tokens_used += usage["used_tokens"]
            result.update({
                "status": "judged",
                "verdict": judged["verdict"],
                "correct": judged["verdict"] == "correct",
                "extracted_answer": judged["extracted_answer"],
                "reason": judged["reason"],
                "judge": {
                    "model": judge_model,
                    "prompt_version": prompt_version,
                    "cached": False,
                    "usage": usage,
                },
            })
        except Exception as exc:  # 单题失败记录后可继续处理其余题
            usage = budget.snapshot()
            api_calls += usage["used_calls"]
            tokens_used += usage["used_tokens"]
            result.update({
                "status": "error",
                "error": f"{type(exc).__name__}:{exc}"[:1200],
                "judge": {
                    "model": judge_model,
                    "prompt_version": prompt_version,
                    "cached": False,
                    "usage": usage,
                },
            })
        results.append(result)

    summary = _summarize(
        results,
        task_count=len(validated_tasks),
        run_count=len(runs),
        judge_model=judge_model,
        prompt_version=prompt_version,
        api_calls=api_calls,
        cached_judgements=cached_judgements,
        tokens_used=tokens_used,
    )
    return results, summary


def _summarize(
    rows: list[Mapping[str, Any]],
    *,
    task_count: int,
    run_count: int,
    judge_model: str,
    prompt_version: str,
    api_calls: int,
    cached_judgements: int,
    tokens_used: int,
) -> dict[str, Any]:
    text_like_rows = [
        row for row in rows
        if row["answer_type"] in TEXT_LIKE_ANSWER_TYPES and row["run_status"] != "error"
    ]
    judged = [row for row in rows if row["status"] == "judged"]
    deterministic_correct = sum(row["status"] == "deterministic_correct" for row in rows)
    judge_correct = sum(row["verdict"] == "correct" for row in judged)
    judge_incorrect = sum(row["verdict"] == "incorrect" for row in judged)
    judge_uncertain = sum(row["verdict"] == "uncertain" for row in judged)
    judge_errors = sum(row["status"] == "error" for row in rows)
    decided = deterministic_correct + judge_correct + judge_incorrect
    correct = deterministic_correct + judge_correct
    # text 口径只数 text 题自己的正确数；不能把整数/数值/列表题的正确数算进分子。
    text_like_correct = sum(row.get("correct") is True for row in text_like_rows)
    judged_types = sorted({
        row["answer_type"] for row in rows
        if row["status"] in {"judged", "deterministic_correct"}
    })
    return {
        "schema_version": JUDGE_SUMMARY_SCHEMA,
        "judge_model": judge_model,
        "judge_prompt_version": prompt_version,
        "task_count": task_count,
        "run_count": run_count,
        "scored_rows": len(rows),
        "run_errors": sum(row["run_status"] == "error" for row in rows),
        "text_like_tasks": len(text_like_rows),
        "text_like_run_errors": sum(
            row["answer_type"] in TEXT_LIKE_ANSWER_TYPES and row["run_status"] == "error"
            for row in rows
        ),
        "non_text_tasks": sum(row["answer_type"] not in TEXT_LIKE_ANSWER_TYPES for row in rows),
        "judge_scoped_tasks": sum(
            row["status"] in {"judged", "deterministic_correct"} for row in rows
        ),
        "judged_answer_types": judged_types,
        "deterministic_exact_correct": deterministic_correct,
        "judge_correct": judge_correct,
        "judge_incorrect": judge_incorrect,
        "judge_uncertain": judge_uncertain,
        "judge_errors": judge_errors,
        "semantic_decided": decided,
        "semantic_accuracy_on_decided": (correct / decided) if decided else None,
        "text_like_correct": text_like_correct,
        "semantic_accuracy_on_text_tasks": (
            (text_like_correct / len(text_like_rows)) if text_like_rows else None
        ),
        "judge_incorrect_rate_on_decided": (judge_incorrect / decided) if decided else None,
        "api_calls_this_run": api_calls,
        "cached_judgements": cached_judgements,
        "tokens_used_this_run": tokens_used,
    }
