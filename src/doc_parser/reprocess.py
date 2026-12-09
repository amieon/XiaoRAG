"""页级重解析：只替换 DocumentIR 中的指定页，其余页与文档级字段保持不变。

真实的页面解析由调用方注入（需要 OCR/版面模型），本模块只负责拼接与校验：
新页必须通过 DocumentIR 校验，引用了已消失对象的关系会被显式丢弃并记录。
"""
from __future__ import annotations

from copy import deepcopy
from typing import Any, Callable, Mapping, Sequence

from .document_ir import DocumentIR


class PageReprocessError(ValueError):
    """页级重解析失败；code 供上层区分原因。"""

    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(code)


def reprocess_pages(
    document_ir: Mapping[str, Any], page_numbers: Sequence[int],
    parse_page: Callable[[int], Mapping[str, Any]],
) -> dict[str, Any]:
    """用重新解析的页面替换指定页，返回通过校验的新 DocumentIR 字典。"""
    if not isinstance(document_ir, Mapping) or not isinstance(document_ir.get("pages"), list):
        raise PageReprocessError("reprocess_requires_document_ir_pages")
    if not isinstance(page_numbers, (list, tuple)) or not page_numbers:
        raise PageReprocessError("reprocess_requires_page_numbers")
    if any(type(number) is not int or number < 1 for number in page_numbers):
        raise PageReprocessError("reprocess_page_numbers_require_positive_integers")
    wanted = list(dict.fromkeys(page_numbers))
    pages = deepcopy(list(document_ir["pages"]))
    by_number = {
        page.get("page_no"): index for index, page in enumerate(pages)
        if isinstance(page, Mapping)
    }
    missing = [number for number in wanted if number not in by_number]
    if missing:
        raise PageReprocessError(f"reprocess_page_not_found:{','.join(map(str, missing))}")
    for number in wanted:
        parsed = parse_page(number)
        if not isinstance(parsed, Mapping):
            raise PageReprocessError("reprocess_parser_must_return_page_object")
        if parsed.get("page_no") != number:
            raise PageReprocessError("reprocess_page_number_mismatch")
        pages[by_number[number]] = deepcopy(dict(parsed))
    payload = {**deepcopy(dict(document_ir)), "pages": pages}
    known = {
        page.get("page_id") for page in pages if isinstance(page, Mapping)
    }
    for page in pages:
        if isinstance(page, Mapping):
            known.update(
                block.get("block_id") for block in page.get("blocks", []) or []
                if isinstance(block, Mapping)
            )
    relations = payload.get("relations") or []
    kept, dropped = [], []
    for relation in relations:
        if not isinstance(relation, Mapping):
            dropped.append({"relation_id": None, "reason": "invalid_relation_object"})
            continue
        source, target = relation.get("source_id"), relation.get("target_id")
        if source in known and target in known:
            kept.append(relation)
        else:
            dropped.append({
                "relation_id": relation.get("relation_id"),
                "reason": "endpoint_missing_after_reprocess",
            })
    payload["relations"] = kept
    metadata = deepcopy(payload.get("metadata") or {})
    metadata["reprocessed_pages"] = sorted(set(
        list(metadata.get("reprocessed_pages") or []) + wanted
    ))
    metadata["reprocess_count"] = int(metadata.get("reprocess_count", 0)) + 1
    metadata["reprocess_dropped_relations"] = (
        list(metadata.get("reprocess_dropped_relations") or []) + dropped
    )
    payload["metadata"] = metadata
    try:
        return DocumentIR.from_dict(payload).to_dict()
    except Exception as exc:  # 校验失败一律失败关闭，不返回半成品
        raise PageReprocessError(f"reprocess_result_invalid:{type(exc).__name__}:{exc}") from exc
