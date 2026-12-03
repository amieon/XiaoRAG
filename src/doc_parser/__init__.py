"""企业文档解析与 DocumentIR；正式知识构建统一走 doc_chunking。"""

from .document_ir import Block, DocumentIR, Page, Relation, SourceRef
from .pipeline import PageParseResult, ParserConfig, RegionPipeline

__all__ = [
    "Block", "DocumentIR", "Page", "Relation", "SourceRef",
    "PageParseResult", "ParserConfig", "RegionPipeline",
]
