"""Evidence 的逐字绑定、字符定位与来源块映射。"""
from __future__ import annotations

from copy import deepcopy
from typing import Any

from .models import Evidence, stable_id
from .units import ExtractionUnit


class EvidenceBindingError(ValueError):
    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(code)


class EvidenceBinder:
    """只信任 unit.body_text 中的逐字匹配，不信任模型生成的偏移量。"""

    def bind(
        self,
        unit: ExtractionUnit,
        quote: str,
        *,
        body_range: tuple[int, int] | None = None,
    ) -> Evidence:
        if not isinstance(quote, str) or not quote:
            raise EvidenceBindingError("evidence_quote_requires_nonempty_string")
        if body_range is None:
            start = unit.body_text.find(quote)
            if start < 0:
                raise EvidenceBindingError("evidence_quote_not_in_unit_body")
            if unit.body_text.find(quote, start + 1) >= 0:
                raise EvidenceBindingError("ambiguous_evidence_quote")
            end = start + len(quote)
        else:
            # 仅供程序已经定位的正则匹配使用；模型候选不能提供该参数。
            if (
                len(body_range) != 2
                or type(body_range[0]) is not int
                or type(body_range[1]) is not int
            ):
                raise EvidenceBindingError("invalid_program_body_range")
            start, end = body_range
            if start < 0 or end <= start or end > len(unit.body_text):
                raise EvidenceBindingError("invalid_program_body_range")
            if unit.body_text[start:end] != quote:
                raise EvidenceBindingError("program_body_range_quote_mismatch")
        refs, mapping = self._map_source_refs(unit, start, end)
        evidence_id = stable_id("ev_", {
            "document_id": unit.document_id, "unit_id": unit.unit_id,
            "unit_content_hash": unit.content_hash, "quote": quote,
            "body_start": start, "body_end": end, "source_refs": refs,
        })
        return Evidence(
            evidence_id=evidence_id, document_id=unit.document_id, unit_id=unit.unit_id,
            unit_content_hash=unit.content_hash, quote=quote, body_start=start, body_end=end,
            source_refs=refs, mapping=mapping,
        )

    def bind_many(self, unit: ExtractionUnit, quotes: list[str]) -> list[Evidence]:
        if not quotes:
            raise EvidenceBindingError("model_candidate_requires_evidence_quote")
        result: list[Evidence] = []
        seen: set[str] = set()
        for quote in quotes:
            evidence = self.bind(unit, quote)
            if evidence.evidence_id not in seen:
                result.append(evidence)
                seen.add(evidence.evidence_id)
        return result

    def _body_part_spans(self, unit: ExtractionUnit) -> list[dict[str, Any]] | None:
        parts = unit.metadata.get("body_parts")
        if not isinstance(parts, list) or not parts:
            return None
        spans: list[dict[str, Any]] = []
        cursor = 0
        for index, part in enumerate(parts):
            if not isinstance(part, dict) or not isinstance(part.get("text"), str):
                raise EvidenceBindingError("invalid_body_parts")
            text = part["text"]
            start, end = cursor, cursor + len(text)
            if unit.body_text[start:end] != text:
                raise EvidenceBindingError("body_parts_do_not_match_body_text")
            refs = part.get("source_refs", [])
            if not isinstance(refs, list) or any(not isinstance(ref, dict) for ref in refs):
                raise EvidenceBindingError("invalid_body_part_source_refs")
            spans.append({"start": start, "end": end, "text": text, "source_refs": refs})
            cursor = end
            if index + 1 < len(parts):
                if unit.body_text[cursor:cursor + 2] != "\n\n":
                    raise EvidenceBindingError("body_parts_do_not_match_body_text")
                cursor += 2
        if cursor != len(unit.body_text):
            raise EvidenceBindingError("body_parts_do_not_match_body_text")
        return spans

    def _map_source_refs(
        self, unit: ExtractionUnit, start: int, end: int,
    ) -> tuple[list[dict[str, Any]], str]:
        spans = self._body_part_spans(unit)
        if spans is None:
            # 无 body_parts 时仍精确保留 unit 内区间，但不虚构更细的块内偏移。
            return deepcopy(unit.source_refs), "unit_source_refs"
        result: list[dict[str, Any]] = []
        seen: set[tuple] = set()
        for span in spans:
            left, right = max(start, span["start"]), min(end, span["end"])
            if left >= right:
                continue
            local_start, local_end = left - span["start"], right - span["start"]
            for original in span["source_refs"]:
                ref = deepcopy(original)
                base = ref.get("char_start", 0)
                if type(base) is not int or base < 0:
                    raise EvidenceBindingError("invalid_source_ref_char_start")
                ref["char_start"] = base + local_start
                ref["char_end"] = base + local_end
                key = (
                    ref.get("unit_id"), ref.get("block_id"),
                    ref.get("char_start"), ref.get("char_end"),
                )
                if key not in seen:
                    result.append(ref)
                    seen.add(key)
        return result, "body_parts_exact"
