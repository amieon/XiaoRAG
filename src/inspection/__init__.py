"""离线产物查看器的只读装配层。

把解析、标题预测、切块、检索单元与索引、知识抽取各层产物按 block_id 串起来，
供本地查看器逐块展示。装配层只读，不修改、不推断、不补写任何产物；
缺失的层只标记为不可用，不报错。
"""

from .loader import (
    Discovery,
    build_view,
    discover,
    list_documents,
    read_json,
    read_jsonl,
    resolve_page_image,
)

__all__ = [
    "Discovery",
    "build_view",
    "discover",
    "list_documents",
    "read_json",
    "read_jsonl",
    "resolve_page_image",
]
