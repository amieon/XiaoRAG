"""eval-run.v1 观测记录与页级必要证据评分。"""
from __future__ import annotations

from typing import Any, Mapping

from .tasks import _bool, _fields, _object, _text  # 同一协议内复用基础类型校验


EVAL_RUN_SCHEMA = "eval-run.v1"
PAGE_SCORE_SCHEMA = "eval-page-score.v1"
RUN_KEYS = {"schema_version", "task_id", "prediction", "status", "retrieved", "context_evidence", "error"}
OBSERVATION_KEYS = {"document_id", "page_number", "unit_id", "rank"}
RUN_STATUSES = {"answered", "impossible", "clarify", "error"}


def _observation(value: Any, document_ids: set[str], name: str, *, rank_required: bool) -> dict[str, Any]:
    value = _object(value, name)
    _fields(value, OBSERVATION_KEYS, name)
    document_id = _text(value.get("document_id"), f"{name}_document_id")
    if document_id not in document_ids:
        raise ValueError("run_document_outside_task_scope")
    page = value.get("page_number")
    if type(page) is not int or page < 1:
        raise ValueError("run_page_number_requires_positive_integer")
    rank = value.get("rank")
    if rank_required and (type(rank) is not int or rank < 1):
        raise ValueError("retrieved_rank_requires_positive_integer")
    if rank is not None and (type(rank) is not int or rank < 1):
        raise ValueError("observation_rank_requires_positive_integer")
    unit_id = value.get("unit_id", "")
    if not isinstance(unit_id, str):
        raise ValueError("observation_unit_id_requires_string")
    return {"document_id": document_id, "page_number": page, "unit_id": unit_id, "rank": rank}


def validate_eval_run(value: Mapping[str, Any], task: Mapping[str, Any]) -> dict[str, Any]:
    value = _object(value, "eval_run")
    _fields(value, RUN_KEYS, "eval_run")
    if value.get("schema_version") != EVAL_RUN_SCHEMA:
        raise ValueError("unsupported_eval_run_schema")
    task_id = _text(value.get("task_id"), "run_task_id")
    if task_id != task["task_id"]:
        raise ValueError("run_task_id_mismatch")
    prediction = value.get("prediction")
    if not isinstance(prediction, str):
        raise ValueError("run_prediction_requires_string")
    status = value.get("status")
    if status not in RUN_STATUSES:
        raise ValueError("unsupported_eval_run_status")
    error = value.get("error")
    if error is not None and (not isinstance(error, str) or not error.strip()):
        raise ValueError("run_error_requires_null_or_nonempty_string")
    if (status == "error") != (error is not None):
        raise ValueError("run_status_and_error_mismatch")
    retrieved = value.get("retrieved")
    context = value.get("context_evidence", [])
    if not isinstance(retrieved, list) or not isinstance(context, list):
        raise ValueError("run_evidence_requires_lists")
    document_ids = {item["document_id"] for item in task["documents"]}
    return {
        "schema_version": EVAL_RUN_SCHEMA,
        "task_id": task_id,
        "prediction": prediction,
        "status": status,
        "retrieved": [_observation(item, document_ids, "retrieved_item", rank_required=True) for item in retrieved],
        "context_evidence": [
            _observation(item, document_ids, "context_evidence_item", rank_required=False)
            for item in context
        ],
        "error": error,
    }


def score_page_evidence(task: Mapping[str, Any], run: Mapping[str, Any], *, top_k: int = 10) -> dict[str, Any]:
    if type(top_k) is not int or top_k < 1:
        raise ValueError("top_k_must_be_positive_integer")
    if not task["evaluation_capabilities"]["page_recall"]:
        return {
            "schema_version": PAGE_SCORE_SCHEMA,
            "status": "not_applicable",
            "top_k": top_k,
            "page_recall": None,
            "complete_page_recall": None,
            "matched_pages": 0,
            "gold_pages": 0,
            "groups": [],
            "reason": "dataset_has_no_usable_gold_evidence_pages",
        }
    # 同一页可能被多个单元命中；取最小名次，明确这是页级召回上界而非 Unit Recall。
    page_ranks: dict[tuple[str, int], int] = {}
    for item in run["retrieved"]:
        key = item["document_id"], item["page_number"]
        page_ranks[key] = min(item["rank"], page_ranks.get(key, item["rank"]))
    matched_total = 0
    gold_total = 0
    group_results = []
    required_groups = [group for group in task["evidence"]["groups"] if group["required"]]
    for group in required_groups:
        candidates = []
        for index, alternative in enumerate(group["alternatives"]):
            pages = {(alternative["document_id"], page) for page in alternative["pages"]}
            matched = sorted(
                (document_id, page) for document_id, page in pages
                if page_ranks.get((document_id, page), top_k + 1) <= top_k
            )
            missing = sorted(pages - set(matched))
            candidates.append({
                "alternative_index": index,
                "matched": matched,
                "missing": missing,
                "complete": not missing,
            })
        selected = max(candidates, key=lambda item: (len(item["matched"]), item["complete"], -item["alternative_index"]))
        matched_total += len(selected["matched"])
        gold_total += len(selected["matched"]) + len(selected["missing"])
        group_results.append({
            "group_id": group["group_id"],
            "alternative_index": selected["alternative_index"],
            "matched_pages": [[document_id, page] for document_id, page in selected["matched"]],
            "missing_pages": [[document_id, page] for document_id, page in selected["missing"]],
            "complete": selected["complete"],
        })
    complete = bool(group_results) and all(group["complete"] for group in group_results)
    return {
        "schema_version": PAGE_SCORE_SCHEMA,
        "status": "scored",
        "top_k": top_k,
        "page_recall": matched_total / gold_total if gold_total else None,
        "complete_page_recall": complete,
        "matched_pages": matched_total,
        "gold_pages": gold_total,
        "groups": group_results,
        "reason": "page_level_upper_bound_not_unit_recall",
    }
