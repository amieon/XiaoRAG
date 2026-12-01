"""通用 Fact／Relation 派生、Evidence 校验与可插拔提取器。"""

from .base import AssertionExtractor
from .evidence import EvidenceBinder, EvidenceBindingError
from .factory import build_extractor
from .llm import DeepSeekAssertionExtractor, OpenAICompatibleAssertionExtractor, QwenOnlineAssertionExtractor
from .local_qwen import QwenLocalAssertionExtractor
from .models import (
    SCHEMA_VERSION, Evidence, ExtractionCandidates, Fact, FactCandidate,
    Qualifier, Relation, RelationCandidate,
)
from .pipeline import KnowledgeExtractionPipeline, extract_document
from .rules import RuleBasedAssertionExtractor
from .structural import StructuralResult, build_structural_relations
from .units import ExtractionUnit

__all__ = [
    "AssertionExtractor", "EvidenceBinder", "EvidenceBindingError", "build_extractor",
    "DeepSeekAssertionExtractor", "OpenAICompatibleAssertionExtractor",
    "QwenOnlineAssertionExtractor", "QwenLocalAssertionExtractor",
    "SCHEMA_VERSION", "Evidence", "ExtractionCandidates", "Fact", "FactCandidate",
    "Qualifier", "Relation", "RelationCandidate", "KnowledgeExtractionPipeline",
    "extract_document", "RuleBasedAssertionExtractor", "StructuralResult",
    "build_structural_relations", "ExtractionUnit",
]

VERSION = "0.1.0-generic-assertions"
