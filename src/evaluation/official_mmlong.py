"""MMLongBench-Doc 官方三阶段评测的第 2、3 步（答案抽取 + 官方规则评分）。

口径来源（本地官方仓库 `datasets/MMLongBench-Doc`）：
- `eval/prompt_for_answer_extraction.md`：官方抽取提示词（原样使用，不改写）。
- `eval/extract_answer.py`：抽取温度 0、`max_tokens=256`，输出两行 `Extracted answer:` / `Answer format:`。
- `eval/eval_score.py`：官方 `eval_score` 与 `eval_acc_and_f1`（Acc 为含 ANLS 部分分的均值；
  F1 为可回答题得分均值（recall）与“所有非 Not answerable 预测”上的精度（precision）的调和平均）。

与官方代码的两处显式差异（均与 VLMEvalKit 一致或为了安全）：
1. 官方 `run_api.py` 未捕获 `eval_score` 异常（例如 List 字符串带尾巴导致 `eval()` 抛 `SyntaxError`）；
   本模块按 VLMEvalKit `MMLongBench_acc` 的做法捕获异常并记 `score=0.0`，同时记录 `score_error` 便于审计。
2. `evidence_pages` / `evidence_sources` 用 `ast.literal_eval` 解析而非内建 `eval`。
"""
from __future__ import annotations

import ast
import contextlib
import copy
import hashlib
import importlib.util
import io
from pathlib import Path
import re
from typing import Any, Callable, Mapping, Optional

from .io import canonical_json


OFFICIAL_EXTRACTION_SCHEMA = "mmlongbench-official-extraction.v1"
OFFICIAL_PROMPT_VERSION = "mmlongbench-official-prompt-md-v1"
OFFICIAL_DEFAULT_EXTRACTOR = "gpt-4o"

_EXTRACTED_BLOCK_RE = re.compile(
    r"(?ms)^[ \t]*Extracted answer:[ \t]*(.*?)\n[ \t]*Answer format:[ \t]*([^\n]*)"
)
_EXTRACTED_SINGLE_RE = re.compile(r"(?m)^[ \t]*Extracted answer:[ \t]*(\S[^\n]*)[ \t]*$")


def load_official_scorer(eval_score_path: Path) -> Callable[[Any, Any, str], float]:
    """加载官方 `eval_score.py` 的 `eval_score`；返回包装函数，解析异常按 VLMEvalKit 记 0.0。"""
    path = Path(eval_score_path)
    if not path.is_file():
        raise FileNotFoundError(f"official_eval_score_not_found:{path}")
    spec = importlib.util.spec_from_file_location("mmlongbench_official_eval_score", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot_load_official_eval_score:{path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    raw_eval = getattr(module, "eval_score", None)
    if not callable(raw_eval):
        raise AttributeError("official_eval_score_missing_eval_score_function")

    return _OfficialScorer(raw_eval)


class _OfficialScorer:
    """官方 eval_score 的安全包装：异常按 VLMEvalKit 记 0.0，原因留在 last_error 供审计。

    模块 docstring 早就声明会记录 score_error；没有它就只能看到 0 分，无法区分
    "官方判错" 和 "官方打分器自己抛异常"。
    """

    def __init__(self, raw_eval: Callable[[Any, Any, str], float]) -> None:
        self._raw_eval = raw_eval
        self.last_error: str | None = None

    def __call__(self, gt: Any, pred: Any, answer_format: str) -> float:
        self.last_error = None
        with contextlib.redirect_stdout(io.StringIO()):
            try:
                return float(self._raw_eval(gt, pred, answer_format))
            except Exception as exc:
                self.last_error = f"{type(exc).__name__}:{exc}"[:200]
                return 0.0


def parse_extraction_response(text: Any) -> tuple[str, str]:
    """严格解析官方两行输出；缺失 `Extracted answer:` 时抛错交上层记 error（不静默猜）。"""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("official_extraction_empty_response")
    content = re.sub(r"^\s*```[a-zA-Z]*\s*|\s*```\s*$", "", text.strip())
    block = _EXTRACTED_BLOCK_RE.search(content)
    if block:
        pred, pred_format = block.group(1).strip(), block.group(2).strip()
        if pred and pred_format:
            return pred, pred_format
    single = _EXTRACTED_SINGLE_RE.search(content)
    if single and single.group(1).strip() != "Answer format:":
        pred = single.group(1).strip()
        fmt = re.search(r"(?m)^[ \t]*Answer format:[ \t]*([^\n]+)$", content)
        return pred, (fmt.group(1).strip() if fmt else "")
    raise ValueError("official_extraction_missing_or_empty_answer_field")


def build_extraction_messages(prompt_text: str, question: str, prediction: str) -> list[dict[str, str]]:
    """单条 user 消息承载官方提示词 + Question/Analysis（与 VLMEvalKit 单轮拼接一致，避免末条 assistant 补全歧义）。"""
    user = (
        prompt_text.rstrip()
        + "\n\n---\nQuestion: "
        + str(question)
        + "\nAnalysis: "
        + str(prediction or "")
        + "\n"
    )
    return [{"role": "user", "content": user}]


def official_cache_key(
    task_id: str,
    question: str,
    prediction: str,
    *,
    extractor_model: str,
    base_url: str,
    prompt_sha256: str,
    max_tokens: int,
    disable_thinking: bool,
) -> str:
    payload = {
        "task_id": task_id,
        "question": question,
        "prediction": prediction,
        "extractor_model": extractor_model,
        "base_url": (base_url or "").rstrip("/"),
        "prompt_version": OFFICIAL_PROMPT_VERSION,
        "prompt_sha256": prompt_sha256,
        "max_tokens": max_tokens,
        "disable_thinking": bool(disable_thinking),
        "response_format": False,
    }
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def build_official_extraction_cache(
    rows: list[Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    """只缓存成功抽取的行；error 行不缓存，便于 `--resume` 重试。"""
    cache: dict[str, dict[str, Any]] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        if row.get("status") == "extracted" and isinstance(row.get("cache_key"), str):
            cache[row["cache_key"]] = copy.deepcopy(dict(row))
    return cache


def align_upstream_samples(
    tasks: list[Mapping[str, Any]],
    upstream_samples: list[Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    """按 `source_metadata.source_row_index` 对齐上游样本，并严格校验题面一致。"""
    aligned: dict[str, dict[str, Any]] = {}
    for task in tasks:
        meta = task.get("source_metadata") or {}
        idx = meta.get("source_row_index")
        if type(idx) is not int or idx < 0 or idx >= len(upstream_samples):
            raise ValueError(f"official_alignment_invalid_source_row_index:{task.get('task_id')}")
        sample = upstream_samples[idx]
        if sample.get("question") != task.get("question"):
            raise ValueError(f"official_alignment_question_mismatch:{task.get('task_id')}")
        for field in ("answer", "answer_format"):
            if field not in sample:
                raise ValueError(f"official_alignment_missing_{field}:{task.get('task_id')}")
        aligned[str(task["task_id"])] = dict(sample)
    return aligned


def run_official_extraction(
    tasks: list[Mapping[str, Any]],
    runs: list[Mapping[str, Any]],
    upstream_by_task_id: Mapping[str, Mapping[str, Any]],
    *,
    client: Any,
    extractor_model: str,
    base_url: str,
    prompt_text: str,
    max_tokens: int = 256,
    disable_thinking: bool = True,
    cache: Mapping[str, Mapping[str, Any]] | None = None,
    allow_partial: bool = False,
    on_row: Optional[Callable[[dict[str, Any]], None]] = None,
    max_api_calls: int = 200,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """对 runs 逐题做官方提示词抽取（不读 gold，不读检索上下文，只看 question + prediction）。"""
    from online import ModelCallBudget

    if max_tokens < 128:
        raise ValueError("official_extraction_max_tokens_must_be_at_least_128")
    if type(max_api_calls) is not int or max_api_calls < 1:
        raise ValueError("official_extraction_max_api_calls_invalid")

    runs_by_id = {
        row["task_id"]: row for row in runs
        if isinstance(row, Mapping) and isinstance(row.get("task_id"), str)
    }
    cache_map = dict(cache or {})
    prompt_sha256 = hashlib.sha256(prompt_text.encode("utf-8")).hexdigest()
    results: list[dict[str, Any]] = []
    api_calls = 0
    tokens_used = 0
    cached_hits = 0
    run_errors = 0
    extraction_errors = 0

    for task in tasks:
        tid = str(task["task_id"])
        run = runs_by_id.get(tid)
        base = {
            "schema_version": OFFICIAL_EXTRACTION_SCHEMA,
            "task_id": tid,
            "upstream_question": upstream_by_task_id[tid]["question"],
            "gold_answer": upstream_by_task_id[tid]["answer"],
            "gold_format": upstream_by_task_id[tid]["answer_format"],
            "run_status": run.get("status") if run else "missing",
            "run_error": run.get("error") if run else "missing_run_record",
            "prediction": run.get("prediction") if run else None,
            "status": "",
            "extracted_res": None,
            "pred": None,
            "pred_format": None,
            "error": None,
            "cache_key": None,
            "usage": None,
        }
        if run is None and not allow_partial:
            raise ValueError(f"official_extraction_missing_run:{tid}")
        if run is None or run.get("status") == "error":
            run_errors += 1
            base["status"] = "run_error"
            results.append(base)
            if on_row is not None:
                on_row(base)
            continue

        prediction = str(run.get("prediction") or "")
        ckey = official_cache_key(
            tid, task["question"], prediction,
            extractor_model=extractor_model, base_url=base_url,
            prompt_sha256=prompt_sha256, max_tokens=max_tokens,
            disable_thinking=disable_thinking,
        )
        base["cache_key"] = ckey
        cached = cache_map.get(ckey)
        if cached is not None:
            reused = copy.deepcopy(cached)
            reused["usage"] = {**(reused.get("usage") or {}), "cached": True}
            results.append(reused)
            cached_hits += 1
            if on_row is not None:
                on_row(reused)
            continue

        # 硬调用上限保护：本次进程新发起的抽取调用超过 max_api_calls 即停止，留待 --resume 续跑
        if api_calls >= max_api_calls:
            base["status"] = "skipped_budget_cap"
            results.append(base)
            if on_row is not None:
                on_row(base)
            continue

        budget = ModelCallBudget(max_calls=1, max_tokens=100000)
        try:
            raw = client.complete(
                build_extraction_messages(prompt_text, task["question"], prediction),
                budget=budget,
                max_tokens=max_tokens,
                response_format=False,
                disable_thinking=disable_thinking,
            )
            pred, pred_format = parse_extraction_response(raw)
            usage = budget.snapshot()
            api_calls += usage["used_calls"]
            tokens_used += usage["used_tokens"]
            base.update({
                "status": "extracted",
                "extracted_res": raw,
                "pred": pred,
                "pred_format": pred_format,
                "usage": {**usage, "cached": False},
            })
        except Exception as exc:  # 记录失败，留给 --resume 重试，绝不把失败静默当 0 缓存
            usage = budget.snapshot()
            api_calls += usage["used_calls"]
            tokens_used += usage["used_tokens"]
            extraction_errors += 1
            base.update({
                "status": "error",
                "error": f"{type(exc).__name__}:{exc}"[:1000],
                "usage": {**usage, "cached": False},
            })
        results.append(base)
        if on_row is not None:
            on_row(base)

    summary = {
        "schema_version": OFFICIAL_EXTRACTION_SCHEMA + "-summary",
        "extractor_model": extractor_model,
        "extractor_is_official_default_gpt4o": extractor_model == OFFICIAL_DEFAULT_EXTRACTOR,
        "prompt_version": OFFICIAL_PROMPT_VERSION,
        "prompt_sha256": prompt_sha256,
        "max_tokens": max_tokens,
        "disable_thinking": bool(disable_thinking),
        "task_count": len(tasks),
        "extracted_count": sum(1 for r in results if r["status"] == "extracted"),
        "cached_count_this_run": cached_hits,
        "run_error_count": run_errors,
        "extraction_error_count": extraction_errors,
        "api_calls_this_run": api_calls,
        "tokens_used_this_run": tokens_used,
        "note": (
            "extracted_count 为状态成功的行数（含缓存命中）。"
            "若 extractor_model 不是 gpt-4o，本结果属于'官方抽取提示词+官方规则分+替代抽取器'口径，"
            "不能直接声称是官方 GPT-4o 抽取分数。"
        ),
    }
    return results, summary


def _literal_list(value: Any) -> list[Any]:
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        try:
            parsed = ast.literal_eval(value)
            return parsed if isinstance(parsed, list) else []
        except (ValueError, SyntaxError):
            return []
    return []


def aggregate_official_scores(
    upstream_by_task_id: Mapping[str, Mapping[str, Any]],
    scored_items: list[Mapping[str, Any]],
) -> dict[str, Any]:
    """复刻官方 `eval_acc_and_f1` 与 `show_results` 聚合，并附带 score==1.0 的严格满分率。"""
    items = list(scored_items)
    if not items:
        return {"question_number": 0}

    def _acc(rows: list[Mapping[str, Any]]) -> float:
        return sum(float(r["score"]) for r in rows) / len(rows) if rows else 0.0

    acc = _acc(items)
    answerable = [r for r in items if r["answer"] != "Not answerable"]
    pred_answerable = [r for r in items if r["pred"] != "Not answerable"]
    recall = sum(float(r["score"]) for r in answerable) / len(answerable) if answerable else 0.0
    precision = (
        sum(float(r["score"]) for r in answerable) / len(pred_answerable)
        if pred_answerable else 0.0
    )
    f1 = 2 * recall * precision / (recall + precision) if (recall + precision) > 0 else 0.0

    single = [
        r for r in items
        if len(_literal_list(upstream_by_task_id[r["task_id"]].get("evidence_pages"))) == 1
    ]
    cross = [
        r for r in items
        if len(_literal_list(upstream_by_task_id[r["task_id"]].get("evidence_pages"))) != 1
        and r["answer"] != "Not answerable"
    ]
    una = [r for r in items if r["answer"] == "Not answerable"]

    src_buckets: dict[str, list[Mapping[str, Any]]] = {}
    doc_buckets: dict[str, list[Mapping[str, Any]]] = {}
    fmt_buckets: dict[str, list[Mapping[str, Any]]] = {}
    for r in items:
        up = upstream_by_task_id[r["task_id"]]
        for src in _literal_list(up.get("evidence_sources")):
            src_buckets.setdefault(str(src), []).append(r)
        doc_buckets.setdefault(str(up.get("doc_type", "")), []).append(r)
        fmt_buckets.setdefault(str(up.get("answer_format", "")), []).append(r)

    def _pack(rows: list[Mapping[str, Any]]) -> dict[str, Any]:
        return {
            "accuracy": round(_acc(rows), 6),
            "strict_full_score_rate": round(sum(1 for r in rows if r["score"] == 1.0) / len(rows), 6) if rows else 0.0,
            "question_number": len(rows),
        }

    return {
        "question_number": len(items),
        "overall_acc": round(acc, 6),
        "overall_f1": round(f1, 6),
        "overall_strict_full_score_rate": _pack(items)["strict_full_score_rate"],
        "official_recall_component": round(recall, 6),
        "official_precision_component": round(precision, 6),
        "pred_not_answerable_count": sum(1 for r in items if r["pred"] == "Not answerable"),
        "single_page": _pack(single),
        "cross_page": _pack(cross),
        "unanswerable": _pack(una),
        "evidence_sources": {k: _pack(v) for k, v in sorted(src_buckets.items())},
        "document_types": {k: _pack(v) for k, v in sorted(doc_buckets.items())},
        "answer_formats": {k: _pack(v) for k, v in sorted(fmt_buckets.items())},
    }


def score_official_extractions(
    tasks: list[Mapping[str, Any]],
    extraction_rows: list[Mapping[str, Any]],
    upstream_by_task_id: Mapping[str, Mapping[str, Any]],
    official_scorer: Callable[[Any, Any, str], float],
    *,
    allow_partial: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """把抽取结果喂给官方 `eval_score`；抽取失败/运行失败按 0 分并显式记录状态。"""
    ext_by_id = {str(r["task_id"]): r for r in extraction_rows}
    scored: list[dict[str, Any]] = []
    included: list[Mapping[str, Any]] = []
    missing_or_failed_extraction = 0

    for task in tasks:
        tid = str(task["task_id"])
        up = upstream_by_task_id[tid]
        ext = ext_by_id.get(tid)
        status = ext.get("status") if ext else "missing_extraction"
        if ext is None and not allow_partial:
            raise ValueError(f"official_scoring_missing_extraction_row:{tid}")
        if status != "extracted":
            missing_or_failed_extraction += 1
            # 与官方 VLMEvalKit 一致：失败样本若仍纳入分母记 0 分；这里显式报告非抽取成功数。
            row = {
                "task_id": tid,
                "status": status,
                "answer": up["answer"],
                "answer_format": up["answer_format"],
                "pred": "Fail to extract" if status != "run_error" else "",
                "extracted_res": ext.get("extracted_res") if ext else None,
                "prediction": ext.get("prediction") if ext else None,
                "score": 0.0,
                "score_error": None,
            }
            scored.append(row)
            included.append(row)
            continue
        pred = str(ext["pred"])
        fmt = str(up["answer_format"])
        score = float(official_scorer(up["answer"], pred, fmt))
        row = {
            "task_id": tid,
            "status": "scored",
            "answer": up["answer"],
            "answer_format": fmt,
            "pred": pred,
            "pred_format": ext.get("pred_format"),
            "extracted_res": ext.get("extracted_res"),
            "prediction": ext.get("prediction"),
            "score": score,
            "score_error": getattr(official_scorer, "last_error", None),
        }
        scored.append(row)
        included.append(row)

    summary = aggregate_official_scores(upstream_by_task_id, included)
    summary["scored_status_counts"] = {
        s: sum(1 for r in scored if r["status"] == s)
        for s in sorted({r["status"] for r in scored})
    }
    summary["non_extracted_scored_as_zero"] = missing_or_failed_extraction
    return scored, summary
