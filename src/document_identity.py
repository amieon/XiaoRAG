"""逻辑文档身份与内容版本分离。

规范化原始绝对路径决定稳定 document_id；原件 SHA-256 只决定内容版本。
移动或改名会产生新逻辑文档，不通过相同内容猜测换绑关系。
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path


DOCUMENT_IDENTITY_SCHEME = "source-path-sha256-v1"


def normalized_source_path(source: str | Path) -> str:
    """Return the canonical absolute path used by every pipeline boundary."""
    return os.path.normcase(str(Path(source).expanduser().resolve(strict=False)))


def document_key_for_source(source: str | Path) -> str:
    normalized = normalized_source_path(source)
    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
    return "doc_" + digest[:16]
