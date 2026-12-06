"""混合检索模块：统一知识单元、dense／BM25 召回、加权 RRF 与 Cross-Encoder 重排。"""

from .adapter import (
    PARENT_SCHEMA,
    PRODUCERS,
    UNIT_SCHEMA,
    adapt_structural_chunks,
    validate_security,
)
from .facts import FACT_SCHEMA, adapt_facts, render_fact_text

__all__ = [
    "PARENT_SCHEMA", "PRODUCERS", "UNIT_SCHEMA", "FACT_SCHEMA",
    "adapt_structural_chunks", "validate_security", "adapt_facts", "render_fact_text",
]
