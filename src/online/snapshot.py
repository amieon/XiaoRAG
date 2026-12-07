"""在线服务绑定的不可变本地索引快照身份与启动校验。"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from hybrid_retrieval.assets import verify_materialized_assets
from hybrid_retrieval.index import load_manifest, read_jsonl


# 可选文件也以明确缺失标记进入指纹，避免把不同形状索引误认为同一版本。
_INDEX_FILES = (
    "manifest.json", "embeddings.npy", "embedding-unit-ids.json",
    "units.jsonl", "parents.jsonl", "assets.jsonl", "asset-search.jsonl",
    "table-rows.jsonl",
    "bm25-index.json",
)


def fingerprint_index(index_dir: str | Path) -> str:
    """启动时校验索引及资产，并指纹化核心字节；不修改索引目录。"""
    root = Path(index_dir).resolve()
    manifest = load_manifest(root)
    assets_path = root / "assets.jsonl"
    assets = read_jsonl(assets_path) if assets_path.is_file() else []
    asset_search_path = root / "asset-search.jsonl"
    asset_search = read_jsonl(asset_search_path) if asset_search_path.is_file() else []
    # 即使某个清单文件被删除，也不能绕过其余检索记录中真实资产的启动复核。
    asset_records = [*assets, *asset_search]
    if asset_records:
        verify_materialized_assets(asset_records, root)
    digest = hashlib.sha256()
    digest.update(json.dumps(manifest, ensure_ascii=False, sort_keys=True).encode("utf-8"))
    for name in _INDEX_FILES:
        path = root / name
        digest.update(name.encode("utf-8") + b"\0")
        if not path.is_file():
            digest.update(b"<missing>\0")
            continue
        digest.update(b"<file>\0")
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        digest.update(b"\0")
    return "sha256:" + digest.hexdigest()
