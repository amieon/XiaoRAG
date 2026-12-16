"""MMLongBench-Doc samples.json → eval-task.v1。

只使用 ast.literal_eval 解析上游字符串化列表，绝不 eval 数据。默认页码基准为 1，
与上游样例中 question 的 page N 和 evidence_pages 的对应关系一致；其他版本必须
显式传 page_index_base=0，不在转换过程中猜测。
"""
from __future__ import annotations

import ast
import hashlib
import math
from pathlib import Path
import re
from typing import Any, Iterable, Mapping

from document_identity import DOCUMENT_IDENTITY_SCHEME, document_key_for_source

from ..io import (
    canonical_json,
    jsonl_bytes,
    prepare_empty_output_directory,
    read_json,
    require_sha256,
    sha256_file,
    write_json,
    write_jsonl,
)
from ..tasks import TASK_TYPES, validate_eval_tasks


DATASET_NAME = "MMLongBench-Doc"
DATASET_URL = "https://github.com/mayubo2333/MMLongBench-Doc"
DATASET_LICENSE = "CC-BY-NC-4.0"
ANSWER_FORMATS = {"Str", "Int", "Float", "List", "None"}
_NUMBER_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)$")


def _literal(value: Any, name: str) -> Any:
    if not isinstance(value, str):
        return value
    text = value.strip()
    if not text:
        raise ValueError(f"{name}_requires_nonempty_literal")
    try:
        return ast.literal_eval(text)
    except (SyntaxError, ValueError) as exc:
        raise ValueError(f"{name}_invalid_literal") from exc


def _string_list(value: Any, name: str) -> list[str]:
    parsed = _literal(value, name) if isinstance(value, str) else value
    if not isinstance(parsed, (list, tuple)) or any(not isinstance(item, str) for item in parsed):
        raise ValueError(f"{name}_requires_string_list")
    return [item.strip() for item in parsed]


def _pages(value: Any, base: int, invalid_policy: str) -> tuple[list[int], list[int], bool, bool]:
    parsed = _literal(value, "evidence_pages") if isinstance(value, str) else value
    if not isinstance(parsed, (list, tuple)) or any(type(page) is not int for page in parsed):
        raise ValueError("evidence_pages_requires_integer_list")
    raw_pages = list(parsed)
    invalid = any(page < base for page in raw_pages)
    if invalid:
        if invalid_policy == "error":
            raise ValueError("evidence_pages_invalid_for_page_index_base")
        # 例如上游 1-based 标注中的 [0]：保留审计，但绝不猜成第 1 页。
        return [], raw_pages, True, len(set(raw_pages)) != len(raw_pages)
    pages = [page + 1 if base == 0 else page for page in raw_pages]
    duplicates_removed = len(set(pages)) != len(pages)
    return sorted(set(pages)), raw_pages, False, duplicates_removed


def _numeric_text(value: Any) -> tuple[str, str]:
    text = str(value).strip().replace(",", "")
    unit = "number"
    if text.endswith("%"):
        unit = "percent"
        text = text[:-1].strip()
    if text.startswith(("$", "£", "€", "¥")):
        text = text[1:].strip()
    if not _NUMBER_RE.fullmatch(text):
        raise ValueError("mmlong_numeric_answer_invalid")
    return text, unit


def _list_item(value: Any) -> str | int | float:
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        raise ValueError("mmlong_list_answer_item_invalid")
    if isinstance(value, str):
        if not value.strip():
            raise ValueError("mmlong_list_answer_item_empty")
        return value.strip()
    if not math.isfinite(float(value)):
        raise ValueError("mmlong_list_answer_item_invalid")
    return value


def _answer(row: Mapping[str, Any]) -> tuple[dict[str, Any], bool, bool]:
    answer_format = row.get("answer_format")
    if answer_format not in ANSWER_FORMATS:
        raise ValueError("unsupported_mmlong_answer_format")
    raw = row.get("answer")
    is_unanswerable = isinstance(raw, str) and raw.strip().casefold() == "not answerable"
    if (answer_format == "None") != is_unanswerable:
        raise ValueError("mmlong_answer_format_none_mismatch")
    base = {
        "aliases": [], "unit": "", "absolute_tolerance": 0.0,
        "relative_tolerance": 0.0, "ordered": False, "required_claims": [],
    }
    if answer_format == "None":
        return {"type": "unanswerable", "value": None, **base}, True, False
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("mmlong_answer_requires_nonempty_string")
    if answer_format == "Str":
        return {"type": "text", "value": raw.strip(), **base}, False, False
    if answer_format in {"Int", "Float"}:
        try:
            text, unit = _numeric_text(raw)
            value = int(text) if answer_format == "Int" else float(text)
            if not math.isfinite(float(value)):
                raise ValueError("mmlong_numeric_answer_invalid")
        except ValueError:
            # 上游少量 Int 实际为时间、yes、GPT-4 等文本；保留答案并显式记账。
            return {"type": "text", "value": raw.strip(), **base}, False, True
        if answer_format == "Int":
            return {"type": "integer", "value": value, **base}, False, False
        return {
            "type": "number", "value": value, **base,
            "unit": unit, "relative_tolerance": 0.01,
        }, False, False
    parsed = _literal(raw, "mmlong_list_answer") if raw.lstrip().startswith("[") else raw
    if not isinstance(parsed, list):
        parsed = [parsed]
    return {
        "type": "list", "value": [_list_item(item) for item in parsed], **base,
    }, False, False


def _complexity(
    pages: list[int], sources: list[str], unanswerable: bool, invalid_pages: bool = False,
    answer_format_normalized: bool = False,
) -> list[str]:
    tags = []
    if answer_format_normalized:
        tags.append("answer_format_normalized")
    if invalid_pages:
        tags.append("evidence_pages_invalid")
    if unanswerable:
        tags.append("unanswerable")
        if pages:
            # 上游确有不可回答但仍给定位页的样本；仅留审计，不参与必要证据召回。
            tags.append("unanswerable_with_upstream_pages")
    elif not pages:
        if not invalid_pages:
            tags.append("evidence_pages_missing")
    elif len(pages) == 1:
        tags.append("single_page")
    else:
        tags.append("cross_page")
    if "Table" in sources:
        tags.append("table")
    classes = set()
    for source in sources:
        if source in {"Chart", "Figure", "Image"}:
            classes.add("visual")
        elif source == "Table":
            classes.add("table")
        else:
            classes.add("text")
    if "visual" in classes:
        tags.append("visual_evidence")
    if len(classes) > 1:
        tags.append("cross_modal")
    if len(sources) > 1:
        tags.append("multi_source")
    return sorted(set(tags))


def _safe_document_path(root: Path, source_name: str) -> Path:
    if not isinstance(source_name, str) or not source_name.strip():
        raise ValueError("mmlong_doc_id_requires_nonempty_string")
    root = root.resolve()
    path = (root / source_name).resolve()
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise ValueError("mmlong_document_path_escapes_root") from exc
    if not path.is_file():
        raise ValueError(f"mmlong_document_missing:{source_name}")
    return path


def adapt_mmlongbench_doc(
    samples_path: str | Path,
    documents_root: str | Path,
    *,
    dataset_version: str | None = None,
    split: str = "dev",
    page_index_base: int = 1,
    invalid_evidence_policy: str = "mark_unavailable",
    selected_doc_ids: Iterable[str] = (),
    limit: int | None = None,
    task_type: str = "semantic",
    expected_document_hashes: Mapping[str, str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    samples_path = Path(samples_path)
    documents_root = Path(documents_root)
    if page_index_base not in {0, 1}:
        raise ValueError("page_index_base_must_be_zero_or_one")
    if invalid_evidence_policy not in {"error", "mark_unavailable"}:
        raise ValueError("unsupported_invalid_evidence_policy")
    if task_type not in TASK_TYPES:
        raise ValueError("unsupported_eval_task_type")
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("limit_must_be_positive_integer")
    samples_hash = sha256_file(samples_path)
    version = dataset_version or f"samples-sha256:{samples_hash}"
    if not isinstance(version, str) or not version.strip():
        raise ValueError("dataset_version_requires_nonempty_string")
    selected = set(selected_doc_ids)
    rows = read_json(samples_path)
    if not isinstance(rows, list):
        raise ValueError("mmlong_samples_requires_list")
    expected_document_hashes = expected_document_hashes or {}
    tasks = []
    documents_by_name: dict[str, dict[str, Any]] = {}
    selected_rows = []
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"mmlong_sample_requires_object:{index}")
        if selected and row.get("doc_id") not in selected:
            continue
        selected_rows.append((index, row))
        if limit is not None and len(selected_rows) >= limit:
            break
    if selected and limit is None:
        found_doc_ids = {row.get("doc_id") for _, row in selected_rows}
        missing_doc_ids = sorted(selected - found_doc_ids)
        if missing_doc_ids:
            raise ValueError(f"mmlong_selected_doc_id_missing:{','.join(missing_doc_ids)}")
    if not selected_rows:
        raise ValueError("mmlong_selection_empty")
    for source_index, raw in selected_rows:
        source_name = raw.get("doc_id")
        path = _safe_document_path(documents_root, source_name)
        if source_name not in documents_by_name:
            digest = sha256_file(path)
            expected = expected_document_hashes.get(source_name)
            if expected is not None and require_sha256(expected, "expected_document_sha256") != digest:
                raise ValueError(f"mmlong_document_sha256_mismatch:{source_name}")
            relative = path.relative_to(documents_root.resolve()).as_posix()
            documents_by_name[source_name] = {
                "document_id": document_key_for_source(path),
                "sha256": digest,
                "source_name": source_name,
                "source_path": relative,
            }
        document = documents_by_name[source_name]
        question = raw.get("question")
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"mmlong_question_requires_nonempty_string:{source_index}")
        doc_type = raw.get("doc_type")
        if not isinstance(doc_type, str) or not doc_type.strip():
            raise ValueError(f"mmlong_doc_type_requires_nonempty_string:{source_index}")
        pages, raw_pages, invalid_pages, duplicate_pages_removed = _pages(
            raw.get("evidence_pages"), page_index_base, invalid_evidence_policy,
        )
        sources = _string_list(raw.get("evidence_sources"), "evidence_sources")
        answer, unanswerable, answer_format_normalized = _answer(raw)
        groups = []
        if pages and not unanswerable:
            groups = [{
                "group_id": "g1", "required": True, "depends_on": [],
                "alternatives": [{
                    "document_id": document["document_id"], "pages": pages,
                    "text_spans": [], "table_refs": [], "regions": [], "source_block_ids": [],
                }],
            }]
        tasks.append({
            "schema_version": "eval-task.v1",
            "task_id": f"mmlongbench-doc:{source_index:06d}",
            "source": {
                "dataset": DATASET_NAME, "sample_id": str(source_index), "split": split,
                "dataset_version": version,
            },
            "documents": [dict(document)],
            "question": question,
            "history": [],
            "answer_spec": answer,
            "evidence": {"granularity": "page" if groups else "unknown", "groups": groups},
            "task_type": task_type,
            "complexity_tags": _complexity(
                pages, sources, unanswerable, invalid_pages, answer_format_normalized,
            ),
            "should_reject": unanswerable,
            "evaluation_capabilities": {
                "answer_scoring": True, "page_recall": bool(groups),
                "unit_recall": False, "human_review": False,
            },
            "source_metadata": {
                "doc_type": doc_type,
                "evidence_sources": sources,
                "answer_format": raw["answer_format"],
                "answer_format_normalized": answer_format_normalized,
                "upstream_document_id": source_name,
                "upstream_evidence_pages": pages,
                "upstream_evidence_pages_raw": raw_pages,
                "upstream_evidence_pages_invalid": invalid_pages,
                "upstream_duplicate_pages_removed": duplicate_pages_removed,
                "upstream_pages_ignored_for_unanswerable": bool(unanswerable and pages),
                "evidence_page_index_base": page_index_base,
                "source_row_index": source_index,
            },
        })
    tasks = validate_eval_tasks(tasks)
    documents = [documents_by_name[name] for name in sorted(documents_by_name)]
    manifest = {
        "schema_version": "eval-task-set-manifest.v1",
        "dataset": DATASET_NAME,
        "dataset_version": version,
        "split": split,
        "source_url": DATASET_URL,
        "source_license": DATASET_LICENSE,
        "source_samples_sha256": samples_hash,
        "document_identity_scheme": DOCUMENT_IDENTITY_SCHEME,
        "evidence_page_index_base": page_index_base,
        "invalid_evidence_policy": invalid_evidence_policy,
        "page_number_convention": "pdf-physical-page-1-based",
        "task_type": task_type,
        "task_count": len(tasks),
        "document_count": len(documents),
        "unanswerable_with_upstream_pages": sum(
            task["source_metadata"]["upstream_pages_ignored_for_unanswerable"] for task in tasks
        ),
        "answerable_without_evidence_pages": sum(
            not task["should_reject"] and not task["evaluation_capabilities"]["page_recall"]
            for task in tasks
        ),
        "invalid_evidence_page_annotations": sum(
            task["source_metadata"]["upstream_evidence_pages_invalid"] for task in tasks
        ),
        "duplicate_evidence_page_annotations_normalized": sum(
            task["source_metadata"]["upstream_duplicate_pages_removed"] for task in tasks
        ),
        "answer_format_annotations_normalized": sum(
            task["source_metadata"]["answer_format_normalized"] for task in tasks
        ),
        "documents": documents,
        "task_set_sha256": hashlib.sha256(jsonl_bytes(tasks)).hexdigest(),
        "documents_sha256": hashlib.sha256(canonical_json(documents).encode("utf-8")).hexdigest(),
    }
    return tasks, manifest


def import_mmlongbench_doc(output_directory: str | Path, *args: Any, **kwargs: Any) -> dict[str, Any]:
    tasks, manifest = adapt_mmlongbench_doc(*args, **kwargs)
    output = prepare_empty_output_directory(output_directory)
    write_jsonl(output / "tasks.jsonl", tasks)
    write_jsonl(output / "documents.jsonl", manifest["documents"])
    write_json(output / "manifest.json", manifest)
    return manifest
