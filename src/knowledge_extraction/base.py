"""可插拔 AssertionExtractor 接口。"""
from __future__ import annotations

from abc import ABC, abstractmethod
import hashlib
import json
from typing import Any, Sequence

from .models import ExtractionCandidates, OPEN_GENERIC_PROFILE
from .units import ExtractionUnit


class AssertionExtractor(ABC):
    extractor_id = "abstract"
    extractor_version = "0"
    implementation = "abstract"

    def __init__(self, *, profile_id: str = OPEN_GENERIC_PROFILE) -> None:
        if not isinstance(profile_id, str) or not profile_id.strip():
            raise ValueError("profile_id_requires_nonempty_string")
        self.profile_id = profile_id.strip()

    @abstractmethod
    def extract(self, unit: ExtractionUnit) -> ExtractionCandidates:
        """返回未绑定 Evidence 的候选；发布前必须经过统一 pipeline 校验。"""

    def extract_with_context(
        self, unit: ExtractionUnit, context_units: Sequence[ExtractionUnit],
    ) -> ExtractionCandidates:
        """带相邻单元上下文重新提取；默认实现忽略上下文。"""
        return self.extract(unit)

    def parameters(self) -> dict[str, Any]:
        """可公开的非敏感参数；不得返回 API key、token 或请求头。"""
        return {}

    def descriptor(self) -> dict[str, Any]:
        return {
            "extractor_id": self.extractor_id,
            "extractor_version": self.extractor_version,
            "implementation": self.implementation,
            "profile_id": self.profile_id,
            "parameters": self.parameters(),
        }

    def cache_key(self, unit: ExtractionUnit) -> str:
        canonical = json.dumps(
            {"unit_content_hash": unit.content_hash, "extractor": self.descriptor()},
            ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
