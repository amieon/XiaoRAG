"""稠密向量编码与精确 Top-K；真实模型通过可选 sentence-transformers 加载。"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import shutil
from typing import Collection, Sequence
from uuid import uuid4

import numpy as np

from local_model_env import configure_local_hf_offline


VECTOR_STORE_VERSION = "local-content-addressed-npy-v1"


def text_content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def content_addressed_vector_ref(model_id: str, content_hash: str) -> dict[str, str]:
    vector_id = "vec_" + hashlib.sha256((model_id + "\0" + content_hash).encode("utf-8")).hexdigest()
    return {
        "backend": "local_npy", "store_version": VECTOR_STORE_VERSION,
        "embedding_model": model_id, "vector_id": vector_id,
        "path": f"vectors/{vector_id}.npy",
    }


class SentenceTransformerEmbedder:
    """生产嵌入器；依赖或模型缺失时明确失败，不使用随机向量冒充。"""

    def __init__(
        self, model_id: str, *, device: str = "cpu", batch_size: int = 16,
        allow_download: bool = False,
    ) -> None:
        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError("embedding_model_id_required")
        if batch_size < 1:
            raise ValueError("embedding_batch_size_must_be_positive")
        self.model_id = model_id
        self.device = device
        self.batch_size = batch_size
        self.allow_download = bool(allow_download)
        if not self.allow_download:
            # 只读本地缓存时一并关闭 hub 联网；必须在导入 sentence_transformers 之前写入。
            configure_local_hf_offline()
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "dense retrieval requires sentence-transformers; install requirements-retrieval.txt"
            ) from exc
        self._model = SentenceTransformer(
            model_id, device=device, local_files_only=not self.allow_download,
        )

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        vectors = self._model.encode(
            list(texts), batch_size=self.batch_size, convert_to_numpy=True,
            normalize_embeddings=True, show_progress_bar=False,
        )
        return _validated_vectors(vectors)


def _validated_vectors(vectors) -> np.ndarray:
    result = np.asarray(vectors, dtype=np.float32)
    if result.ndim != 2 or result.shape[0] < 1 or result.shape[1] < 1:
        raise ValueError("embedding_vectors_require_nonempty_2d_matrix")
    if not np.isfinite(result).all():
        raise ValueError("embedding_vectors_contain_nonfinite_values")
    return result


def _validated_reused_vector(path: Path) -> np.ndarray:
    """复用来源里的现成向量必须与本项目写出的格式完全一致，否则失败关闭。"""
    try:
        loaded = np.load(path, allow_pickle=False)
    except (OSError, ValueError) as exc:
        raise ValueError("reuse_vector_unreadable") from exc
    if not isinstance(loaded, np.ndarray) or loaded.ndim != 1 or loaded.shape[0] < 1:
        raise ValueError("reuse_vector_shape_invalid")
    if loaded.dtype != np.float32:
        raise ValueError("reuse_vector_dtype_invalid")
    if not np.isfinite(loaded).all():
        raise ValueError("reuse_vector_contains_nonfinite_values")
    return loaded


def attach_content_addressed_vectors(
    units: Sequence[dict], embedder, output: str | Path,
    *, reuse_dirs: Sequence[str | Path] = (),
) -> tuple[list[dict], dict]:
    """在构建期为去重正文生成向量；发布期只消费这些文件，不再运行模型。

    `reuse_dirs` 是显式给出的向量来源目录（导出目录或版本库根）。命中
    `vectors/<vector_id>.npy` 的正文直接复制现成文件、不再编码；`vector_id`
    由 `模型 + 正文哈希` 算出，所以同名文件必然对应同一模型与同一正文。
    复用的向量只校验形状／dtype／有限数值，无法证明它确实由该正文算出——
    这与版本发布的既有边界一致。
    """
    model_id = getattr(embedder, "model_id", None)
    if not isinstance(model_id, str) or not model_id:
        raise ValueError("embedder_model_id_required")
    output = Path(output)
    unique = {}
    hashes = []
    for unit in units:
        text = unit.get("embedding_text")
        if not isinstance(text, str) or not text:
            raise ValueError("embedding_text_required")
        content_hash = text_content_hash(text)
        if unit.get("content_hash") != content_hash:
            raise ValueError("embedding_unit_content_hash_mismatch")
        previous = unique.setdefault(content_hash, text)
        if previous != text:
            raise ValueError("embedding_content_hash_collision")
        hashes.append(content_hash)

    refs = {
        content_hash: content_addressed_vector_ref(model_id, content_hash)
        for content_hash in unique
    }
    for ref in refs.values():
        target = output / ref["path"]
        if target.exists():
            raise ValueError("vector_output_already_exists")

    # 先在复用来源里按内容寻址路径找现成向量；命中就不再进入编码批次。
    sources = [Path(item) for item in reuse_dirs]
    reused: dict[str, Path] = {}
    reused_dimensions: set[int] = set()
    for content_hash, ref in refs.items():
        for source in sources:
            candidate = source / ref["path"]
            if candidate.is_file():
                # 校验通过才认定可复用；只记路径与维度，不把向量留在内存里。
                reused_dimensions.add(int(_validated_reused_vector(candidate).shape[0]))
                reused[content_hash] = candidate
                break

    pending = [content_hash for content_hash in unique if content_hash not in reused]
    encoded: dict[str, np.ndarray] = {}
    if pending:
        vectors = _validated_vectors(embedder.encode([unique[content_hash] for content_hash in pending]))
        if vectors.shape[0] != len(pending):
            raise ValueError("embedding_count_mismatch")
        encoded = dict(zip(pending, vectors))
    elif not reused:
        # 没有任何可编码正文时保持原有失败语义，不伪造空维度。
        raise ValueError("embedding_vectors_require_nonempty_2d_matrix")

    # 复用与新编码的向量必须同维度，否则下游矩阵装配会错位。
    dimensions = reused_dimensions | {int(vector.shape[0]) for vector in encoded.values()}
    if len(dimensions) != 1:
        raise ValueError("embedding_dimension_mismatch_between_reused_and_encoded")
    dimension = dimensions.pop()

    for content_hash, ref in refs.items():
        target = output / ref["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(f".{target.stem}-{uuid4().hex}.tmp")
        try:
            if content_hash in reused:
                # 复用只搬运现成字节，不经过 np.save，避免重写引入差异。
                shutil.copyfile(reused[content_hash], temporary)
            else:
                with temporary.open("wb") as stream:
                    np.save(stream, np.asarray(encoded[content_hash], dtype=np.float32), allow_pickle=False)
            os.replace(temporary, target)
        finally:
            if temporary.exists():
                temporary.unlink()

    result = [{**unit, "vector_ref": refs[content_hash]} for unit, content_hash in zip(units, hashes)]
    return result, {
        "embedding_model": model_id,
        "embedding_dimension": dimension,
        "vector_dtype": "float32",
        "vector_store": VECTOR_STORE_VERSION,
        "encoded_unique_text_count": len(pending),
        "reused_unique_text_count": len(reused),
        "reuse_source_count": len(sources),
    }


def search_dense(
    embeddings: np.ndarray, unit_ids: Sequence[str], query_vector: np.ndarray, *, top_k: int = 10,
    allowed_unit_ids: Collection[str] | None = None,
) -> list[dict]:
    """只排序授权候选；不传 allowed_unit_ids 时保持原有全库行为。"""
    matrix = _validated_vectors(embeddings)
    if len(unit_ids) != matrix.shape[0] or len(set(unit_ids)) != len(unit_ids):
        raise ValueError("dense_unit_ids_do_not_match_embeddings")
    if type(top_k) is not int or top_k < 1:
        raise ValueError("top_k_must_be_positive")
    query = np.asarray(query_vector, dtype=np.float32)
    if query.ndim == 2 and query.shape[0] == 1:
        query = query[0]
    if query.ndim != 1 or query.shape[0] != matrix.shape[1] or not np.isfinite(query).all():
        raise ValueError("query_embedding_dimension_mismatch")
    if allowed_unit_ids is None:
        eligible = list(range(len(unit_ids)))
    else:
        allowed = set(allowed_unit_ids)
        eligible = [index for index, unit_id in enumerate(unit_ids) if unit_id in allowed]
    if not eligible:
        return []
    scores = matrix[eligible] @ query
    ranked_local = sorted(
        range(len(eligible)),
        key=lambda local: (-float(scores[local]), unit_ids[eligible[local]]),
    )[:top_k]
    return [
        {
            "unit_id": unit_ids[eligible[local]],
            "score": float(scores[local]), "rank": rank,
        }
        for rank, local in enumerate(ranked_local, 1)
    ]
