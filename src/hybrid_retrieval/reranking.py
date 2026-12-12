"""Cross-Encoder 重排：对 RRF 候选逐对计算 query/document 相关性分数。"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from local_model_env import configure_local_hf_offline


class CrossEncoderReranker:
    """生产重排器；默认离线，模型或依赖缺失时失败，不用随机分数兜底。"""

    def __init__(
        self, model_id: str, *, device: str = "cpu", batch_size: int = 8,
        max_length: int = 512, allow_download: bool = False,
    ) -> None:
        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError("reranker_model_id_required")
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("reranker_batch_size_must_be_positive")
        if type(max_length) is not int or max_length < 1:
            raise ValueError("reranker_max_length_must_be_positive")
        self.model_id = model_id
        self.device = device
        self.batch_size = batch_size
        self.max_length = max_length
        self.allow_download = bool(allow_download)
        if not self.allow_download:
            # 只读本地缓存时一并关闭 hub 联网；必须在导入 sentence_transformers 之前写入。
            configure_local_hf_offline()
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise RuntimeError(
                "cross-encoder reranking requires sentence-transformers; "
                "install requirements-retrieval.txt"
            ) from exc
        self._model = CrossEncoder(
            model_id, device=device, max_length=max_length,
            local_files_only=not self.allow_download,
        )

    def score_pairs(self, query: str, documents: Sequence[str]) -> np.ndarray:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query_must_be_nonempty")
        if any(not isinstance(document, str) or not document for document in documents):
            raise ValueError("reranker_documents_must_be_nonempty_strings")
        if not documents:
            return np.empty((0,), dtype=np.float32)
        scores = self._model.predict(
            [[query.strip(), document] for document in documents],
            batch_size=self.batch_size, convert_to_numpy=True,
            show_progress_bar=False,
        )
        result = np.asarray(scores, dtype=np.float64)
        if result.ndim == 0 and len(documents) == 1:
            result = result.reshape(1)
        if result.ndim == 2 and result.shape[1] == 1:
            result = result[:, 0]
        if result.ndim != 1 or result.shape[0] != len(documents):
            raise ValueError("reranker_scores_must_be_scalar_per_query_document_pair")
        if not np.isfinite(result).all():
            raise ValueError("reranker_scores_contain_nonfinite_values")
        return result


def rerank_rrf_hits(
    query: str, hits: Sequence[dict[str, Any]], *, reranker,
    top_k: int = 10,
) -> list[dict[str, Any]]:
    """重排 RRF 候选并保留原排名；模型输出分数不解释为已校准概率。"""
    if type(top_k) is not int or top_k < 1:
        raise ValueError("top_k_must_be_positive")
    if not hits:
        return []
    unit_ids = [hit.get("unit_id") for hit in hits]
    if any(not isinstance(unit_id, str) or not unit_id for unit_id in unit_ids):
        raise ValueError("reranker_hit_requires_unit_id")
    if len(set(unit_ids)) != len(unit_ids):
        raise ValueError("reranker_duplicate_unit_id")
    documents = []
    for hit in hits:
        # RRF 的 text 保留标题上下文＋正文；模型按自身 max_length 截断。
        document = hit.get("text") or hit.get("body_text")
        if not isinstance(document, str) or not document:
            raise ValueError("reranker_hit_text_required")
        documents.append(document)
    scores = np.asarray(reranker.score_pairs(query.strip(), documents), dtype=np.float64)
    if scores.ndim != 1 or scores.shape[0] != len(hits):
        raise ValueError("reranker_score_count_mismatch")
    if not np.isfinite(scores).all():
        raise ValueError("reranker_scores_contain_nonfinite_values")
    rows = []
    for hit, score in zip(hits, scores):
        rows.append({
            **hit, "mode": "hybrid_rrf_cross_encoder",
            "rrf_rank": hit["rank"], "rerank_score": float(score),
            "rerank_model": getattr(reranker, "model_id", None),
        })
    rows.sort(key=lambda row: (-row["rerank_score"], row["rrf_rank"], row["unit_id"]))
    return [
        {**row, "rank": rank, "rerank_rank": rank}
        for rank, row in enumerate(rows[:top_k], 1)
    ]
