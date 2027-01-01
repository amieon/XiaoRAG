"""dense＋BM25 的 RRF 融合；保留两路原始分数和排名贡献。"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Collection, Mapping, Sequence

import numpy as np

from .bm25 import load_bm25, search_bm25
from .embedding import SentenceTransformerEmbedder, search_dense
from .index import load_manifest, read_jsonl
from .pgvector_store import (
    _connect,
    load_stored_manifest,
    query_dense_pgvector,
    validate_schema_name,
)


DEFAULT_CANDIDATE_K = 50
DEFAULT_RRF_K = 60
FUSION_KERNELS = ("rrf", "exp_decay", "quantile_linear")


def _positive_int(value: int, name: str) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name}_must_be_positive_integer")
    return value


def _weight(value: float, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name}_must_be_finite_nonnegative")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name}_must_be_finite_nonnegative") from exc
    if not math.isfinite(result) or result < 0:
        raise ValueError(f"{name}_must_be_finite_nonnegative")
    return result


def fuse_rrf(
    dense_hits: Sequence[dict[str, Any]],
    bm25_hits: Sequence[dict[str, Any]],
    *, top_k: int = 10, candidate_k: int = DEFAULT_CANDIDATE_K,
    rrf_k: int = DEFAULT_RRF_K, dense_weight: float = 1.0,
    bm25_weight: float = 1.0,
) -> list[dict[str, Any]]:
    """按排名而非原始分数量纲融合；RRF 分数是排序分，不是相关概率。"""
    _positive_int(top_k, "top_k")
    _positive_int(candidate_k, "candidate_k")
    if candidate_k < top_k:
        raise ValueError("candidate_k_must_be_at_least_top_k")
    if type(rrf_k) is not int or rrf_k < 1:
        raise ValueError("rrf_k_must_be_positive_integer")
    dense_weight = _weight(dense_weight, "dense_weight")
    bm25_weight = _weight(bm25_weight, "bm25_weight")
    if dense_weight == 0 and bm25_weight == 0:
        raise ValueError("hybrid_requires_at_least_one_positive_weight")

    merged: dict[str, dict[str, Any]] = {}
    sources = (
        ("dense", dense_hits, dense_weight),
        ("bm25", bm25_hits, bm25_weight),
    )
    for source_name, hits, weight in sources:
        seen = set()
        for rank, hit in enumerate(hits[:candidate_k], 1):
            unit_id = hit.get("unit_id")
            if not isinstance(unit_id, str) or not unit_id:
                raise ValueError("hybrid_hit_requires_unit_id")
            if unit_id in seen:
                raise ValueError(f"hybrid_duplicate_{source_name}_unit_id")
            seen.add(unit_id)
            row = merged.setdefault(unit_id, {
                "unit_id": unit_id, "dense_rank": None, "bm25_rank": None,
                "dense_score": None, "bm25_score": None,
                "dense_contribution": 0.0, "bm25_contribution": 0.0,
                "matched_tokens": [],
            })
            # 同一 unit 在两路中的文档和 parent 必须一致，防止混合不同版本。
            for key in ("document_id", "parent_id"):
                old, new = row.get(key), hit.get(key)
                if old is not None and new is not None and old != new:
                    raise ValueError("hybrid_hit_version_mismatch")
                if new is not None:
                    row[key] = new
            row[f"{source_name}_rank"] = rank
            row[f"{source_name}_score"] = float(hit.get("score", 0.0))
            row[f"{source_name}_contribution"] = weight / (rrf_k + rank)
            if source_name == "bm25":
                row["matched_tokens"] = list(hit.get("matched_tokens") or [])
            for key in (
                "text", "body_text", "title_path", "clause_path", "source_refs",
                "page_numbers", "security", "record_type", "asset_unit_id",
                "source_unit_id", "asset_refs", "content_kinds", "search_text",
                "search_text_origin", "search_text_sources", "quality_status",
                "table_row", "derivation",
            ):
                if key in hit:
                    row[key] = hit[key]

    ranked = sorted(
        merged.values(),
        key=lambda row: (
            -(row["dense_contribution"] + row["bm25_contribution"]),
            min(row["dense_rank"] or 10**12, row["bm25_rank"] or 10**12),
            row["unit_id"],
        ),
    )[:top_k]
    result = []
    for rank, row in enumerate(ranked, 1):
        result.append({
            "mode": "hybrid_rrf", **row,
            "rrf_score": row["dense_contribution"] + row["bm25_contribution"],
            "rank": rank,
        })
    return result


def fuse_exp_decay(
    dense_hits: Sequence[dict[str, Any]],
    bm25_hits: Sequence[dict[str, Any]],
    *, top_k: int = 10, candidate_k: int = DEFAULT_CANDIDATE_K,
    tau_bm25: float = 5.0, tau_dense: float = 30.0,
    dense_weight: float = 1.0, bm25_weight: float = 1.0,
) -> list[dict[str, Any]]:
    """指数衰减排名核融合：第 r 名贡献 weight * exp(-(r-1)/tau)，峰值在 r=1 处自然为 1。

    默认 tau_bm25=5.0、tau_dense=30.0（BM25 快衰减只让头部精确词补位，dense 慢衰减保语义前排），
    排序与并列决胜规则与 fuse_rrf 完全一致；rrf_score 字段记录该核下的加和分。
    """
    _positive_int(top_k, "top_k")
    _positive_int(candidate_k, "candidate_k")
    if candidate_k < top_k:
        raise ValueError("candidate_k_must_be_at_least_top_k")
    try:
        tau_bm25 = float(tau_bm25)
        tau_dense = float(tau_dense)
    except (TypeError, ValueError) as exc:
        raise ValueError("exp_tau_must_be_finite_positive") from exc
    if not math.isfinite(tau_bm25) or tau_bm25 <= 0 or not math.isfinite(tau_dense) or tau_dense <= 0:
        raise ValueError("exp_tau_must_be_finite_positive")
    dense_weight = _weight(dense_weight, "dense_weight")
    bm25_weight = _weight(bm25_weight, "bm25_weight")
    if dense_weight == 0 and bm25_weight == 0:
        raise ValueError("hybrid_requires_at_least_one_positive_weight")

    merged: dict[str, dict[str, Any]] = {}
    sources = (
        ("dense", dense_hits, dense_weight, tau_dense),
        ("bm25", bm25_hits, bm25_weight, tau_bm25),
    )
    for source_name, hits, weight, tau in sources:
        seen = set()
        for rank, hit in enumerate(hits[:candidate_k], 1):
            unit_id = hit.get("unit_id")
            if not isinstance(unit_id, str) or not unit_id:
                raise ValueError("hybrid_hit_requires_unit_id")
            if unit_id in seen:
                raise ValueError(f"hybrid_duplicate_{source_name}_unit_id")
            seen.add(unit_id)
            row = merged.setdefault(unit_id, {
                "unit_id": unit_id, "dense_rank": None, "bm25_rank": None,
                "dense_score": None, "bm25_score": None,
                "dense_contribution": 0.0, "bm25_contribution": 0.0,
                "matched_tokens": [],
            })
            for key in ("document_id", "parent_id"):
                old, new = row.get(key), hit.get(key)
                if old is not None and new is not None and old != new:
                    raise ValueError("hybrid_hit_version_mismatch")
                if new is not None:
                    row[key] = new
            row[f"{source_name}_rank"] = rank
            row[f"{source_name}_score"] = float(hit.get("score", 0.0))
            row[f"{source_name}_contribution"] = weight * math.exp(-(rank - 1) / tau)
            if source_name == "bm25":
                row["matched_tokens"] = list(hit.get("matched_tokens") or [])
            for key in (
                "text", "body_text", "title_path", "clause_path", "source_refs",
                "page_numbers", "security", "record_type", "asset_unit_id",
                "source_unit_id", "asset_refs", "content_kinds", "search_text",
                "search_text_origin", "search_text_sources", "quality_status",
                "table_row", "derivation",
            ):
                if key in hit:
                    row[key] = hit[key]

    ranked = sorted(
        merged.values(),
        key=lambda row: (
            -(row["dense_contribution"] + row["bm25_contribution"]),
            min(row["dense_rank"] or 10**12, row["bm25_rank"] or 10**12),
            row["unit_id"],
        ),
    )[:top_k]
    result = []
    for rank, row in enumerate(ranked, 1):
        result.append({
            "mode": "hybrid_exp_decay", **row,
            "rrf_score": row["dense_contribution"] + row["bm25_contribution"],
            "rank": rank,
        })
    return result


def fuse_quantile_linear(
    dense_hits: Sequence[dict[str, Any]],
    bm25_hits: Sequence[dict[str, Any]],
    *, top_k: int = 10, candidate_k: int = DEFAULT_CANDIDATE_K,
    quantile_lo: float = 5.0, quantile_hi: float = 95.0,
    dense_weight: float = 1.0, bm25_weight: float = 1.0,
) -> list[dict[str, Any]]:
    """分位数尺度线性分数融合（quantile_linear）：各路按 [P_lo, P_hi] 锚点线性归一且不外加上下限截断。

    归一化公式 u(s) = (s - q_lo) / (q_hi - q_lo)（span 过小时记 1.0），未被该路召回的单元该路记 0：
    分位数锚点使单个离群分数不会撑大分母压扁正常值间距，同时允许 >1 的线性外推保留头部强信号边际奖励。
    默认 quantile_lo=5.0、quantile_hi=95.0、两路等权（dense_weight=1.0、bm25_weight=1.0）。
    排序与并列决胜规则与 fuse_rrf 一致；rrf_score 字段记录该核下的加和分（数值范围不局限在 [0, 1]）。
    """
    _positive_int(top_k, "top_k")
    _positive_int(candidate_k, "candidate_k")
    if candidate_k < top_k:
        raise ValueError("candidate_k_must_be_at_least_top_k")
    try:
        quantile_lo = float(quantile_lo)
        quantile_hi = float(quantile_hi)
    except (TypeError, ValueError) as exc:
        raise ValueError("quantile_bounds_invalid") from exc
    if (
        not math.isfinite(quantile_lo) or not math.isfinite(quantile_hi)
        or quantile_lo < 0.0 or quantile_hi > 100.0 or quantile_lo >= quantile_hi
    ):
        raise ValueError("quantile_bounds_invalid")
    dense_weight = _weight(dense_weight, "dense_weight")
    bm25_weight = _weight(bm25_weight, "bm25_weight")
    if dense_weight == 0 and bm25_weight == 0:
        raise ValueError("hybrid_requires_at_least_one_positive_weight")

    def _quantile_bounds(hits: Sequence[dict[str, Any]]) -> tuple[float, float]:
        vals = np.asarray([float(h.get("score", 0.0)) for h in hits[:candidate_k]], dtype=np.float64)
        if vals.size == 0:
            return 0.0, 1.0
        return float(np.percentile(vals, quantile_lo)), float(np.percentile(vals, quantile_hi))

    bounds = {"dense": _quantile_bounds(dense_hits), "bm25": _quantile_bounds(bm25_hits)}
    merged: dict[str, dict[str, Any]] = {}
    sources = (
        ("dense", dense_hits, dense_weight),
        ("bm25", bm25_hits, bm25_weight),
    )
    for source_name, hits, weight in sources:
        seen = set()
        qlo, qhi = bounds[source_name]
        span = qhi - qlo
        for rank, hit in enumerate(hits[:candidate_k], 1):
            unit_id = hit.get("unit_id")
            if not isinstance(unit_id, str) or not unit_id:
                raise ValueError("hybrid_hit_requires_unit_id")
            if unit_id in seen:
                raise ValueError(f"hybrid_duplicate_{source_name}_unit_id")
            seen.add(unit_id)
            row = merged.setdefault(unit_id, {
                "unit_id": unit_id, "dense_rank": None, "bm25_rank": None,
                "dense_score": None, "bm25_score": None,
                "dense_contribution": 0.0, "bm25_contribution": 0.0,
                "matched_tokens": [],
            })
            for key in ("document_id", "parent_id"):
                old, new = row.get(key), hit.get(key)
                if old is not None and new is not None and old != new:
                    raise ValueError("hybrid_hit_version_mismatch")
                if new is not None:
                    row[key] = new
            raw_score = float(hit.get("score", 0.0))
            row[f"{source_name}_rank"] = rank
            row[f"{source_name}_score"] = raw_score
            u = (raw_score - qlo) / span if span > 1e-12 else 1.0
            row[f"{source_name}_contribution"] = weight * u
            if source_name == "bm25":
                row["matched_tokens"] = list(hit.get("matched_tokens") or [])
            for key in (
                "text", "body_text", "title_path", "clause_path", "source_refs",
                "page_numbers", "security", "record_type", "asset_unit_id",
                "source_unit_id", "asset_refs", "content_kinds", "search_text",
                "search_text_origin", "search_text_sources", "quality_status",
                "table_row", "derivation",
            ):
                if key in hit:
                    row[key] = hit[key]

    ranked = sorted(
        merged.values(),
        key=lambda row: (
            -(row["dense_contribution"] + row["bm25_contribution"]),
            min(row["dense_rank"] or 10**12, row["bm25_rank"] or 10**12),
            row["unit_id"],
        ),
    )[:top_k]
    result = []
    for rank, row in enumerate(ranked, 1):
        result.append({
            "mode": "hybrid_quantile_linear", **row,
            "rrf_score": row["dense_contribution"] + row["bm25_contribution"],
            "rank": rank,
        })
    return result


class PgvectorDenseSession:
    """只查询 pgvector；嵌入模型在一个交互会话中只加载一次。"""

    def __init__(
        self, *, dsn: str, schema: str,
        device: str = "cuda", batch_size: int = 16,
    ) -> None:
        if not isinstance(dsn, str) or not dsn.strip():
            raise ValueError("PGVECTOR_DSN_required")
        self.schema = validate_schema_name(schema)
        self._dsn = dsn
        with _connect(dsn) as connection:
            self.stored_manifest = load_stored_manifest(connection, self.schema)
        self.model_id = self.stored_manifest["embedding_model"]
        self.embedder = SentenceTransformerEmbedder(
            self.model_id, device=device, batch_size=batch_size,
        )

    def search(
        self, query: str, *, top_k: int = 10,
        allowed_unit_ids: Collection[str] | None = None,
    ) -> list[dict[str, Any]]:
        options = {} if allowed_unit_ids is None else {"allowed_unit_ids": allowed_unit_ids}
        return query_dense_pgvector(
            self._dsn, self.schema, query, embedder=self.embedder, top_k=top_k, **options,
        )


class LocalBm25Session:
    """只查询本地 BM25；不连接数据库，也不加载嵌入模型。"""

    def __init__(self, index_dir: str | Path) -> None:
        self.index_dir = Path(index_dir)
        self.local_manifest = load_manifest(self.index_dir)
        units = read_jsonl(self.index_dir / "units.jsonl")
        asset_search_path = self.index_dir / "asset-search.jsonl"
        asset_search = read_jsonl(asset_search_path) if asset_search_path.is_file() else []
        table_rows_path = self.index_dir / "table-rows.jsonl"
        table_rows = read_jsonl(table_rows_path) if table_rows_path.is_file() else []
        search_records = [*units, *asset_search, *table_rows]
        self.units_by_id = {unit.get("unit_id"): unit for unit in search_records}
        if len(self.units_by_id) != len(search_records) or None in self.units_by_id:
            raise ValueError("hybrid_local_unit_ids_must_be_unique")
        parents_path = self.index_dir / "parents.jsonl"
        parents = read_jsonl(parents_path) if parents_path.is_file() else []
        # parent 不参与检索，只作为命中 child 之后的扩展上下文来源。
        self.parents_by_id = {
            row.get("parent_id"): row for row in parents if isinstance(row.get("parent_id"), str)
        }
        self.unit_count = len(units)
        self.bm25_index = load_bm25(self.index_dir / "bm25-index.json")
        if self.bm25_index.get("document_count") != len(search_records):
            raise ValueError("hybrid_bm25_unit_count_mismatch")

    def _materialize(self, hit: Mapping[str, Any], *, mode: str) -> dict[str, Any]:
        """把只带 unit_id/score/rank 的命中补成服务层需要的完整记录形状。"""
        unit = self.units_by_id.get(hit["unit_id"])
        if unit is None:
            raise ValueError("hybrid_hit_references_missing_unit")
        is_asset = unit.get("schema_version") == "retrieval-asset-search.v1"
        is_fact = unit.get("schema_version") == "retrieval-fact.v1"
        is_table_row = unit.get("schema_version") == "retrieval-table-row.v1"
        return {
            "mode": mode, **hit,
            "document_id": unit["document_id"], "parent_id": unit["parent_id"],
            "record_type": (
                "asset" if is_asset else ("table_row" if is_table_row else ("fact" if is_fact else "text"))
            ),
            "asset_unit_id": unit.get("asset_unit_id") if is_asset else None,
            "source_unit_id": unit.get("source_unit_id", unit["unit_id"]),
            "text": unit["embedding_text"], "body_text": unit["body_text"],
            "title_path": unit["title_path"], "clause_path": unit["clause_path"],
            "source_refs": unit["source_refs"], "page_numbers": unit["page_numbers"],
            "security": unit["security"], "asset_refs": unit.get("asset_refs", []),
            "content_kinds": unit.get("content_kinds", []),
            "search_text": unit.get("search_text") if is_asset else None,
            "search_text_origin": unit.get("search_text_origin") if is_asset else None,
            "search_text_sources": unit.get("search_text_sources", []) if is_asset else [],
            "quality_status": unit.get("quality_status", "unknown"),
            "table_row": unit.get("table_row") if is_table_row else None,
            "derivation": unit.get("derivation") if (is_fact or is_table_row) else None,
        }

    def search(
        self, query: str, *, top_k: int = 10,
        allowed_unit_ids: Collection[str] | None = None,
    ) -> list[dict[str, Any]]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query_must_be_nonempty")
        _positive_int(top_k, "top_k")
        sparse_hits = search_bm25(
            self.bm25_index, query.strip(), top_k=top_k,
            allowed_unit_ids=allowed_unit_ids,
        )
        return [self._materialize(hit, mode="bm25") for hit in sparse_hits]


class LocalDenseHybridSession(LocalBm25Session):
    """复用本地 BM25 与 units；dense 候选来自索引自带的 embeddings.npy。

    与 PgvectorHybridSession 的区别是不连接数据库：向量矩阵、unit 顺序和嵌入模型
    都来自同一个索引目录，因此没有跨库清单需要对齐。
    """

    def __init__(
        self, index_dir: str | Path, *, device: str = "cpu", batch_size: int = 16,
    ) -> None:
        super().__init__(index_dir)
        self.model_id = self.local_manifest.get("embedding_model")
        if not isinstance(self.model_id, str) or not self.model_id:
            raise ValueError("hybrid_local_index_requires_embedding_model")
        embeddings_path = self.index_dir / "embeddings.npy"
        ids_path = self.index_dir / "embedding-unit-ids.json"
        if not embeddings_path.is_file() or not ids_path.is_file():
            raise ValueError("hybrid_local_dense_artifacts_missing")
        self.embeddings = np.load(embeddings_path, allow_pickle=False)
        self.embedding_unit_ids = json.loads(ids_path.read_text(encoding="utf-8"))
        if (
            self.embeddings.ndim != 2
            or self.embeddings.shape[0] != len(self.embedding_unit_ids)
        ):
            raise ValueError("hybrid_local_dense_unit_ids_do_not_match_embeddings")
        if self.embeddings.shape[1] != self.local_manifest.get("embedding_dimension"):
            raise ValueError("hybrid_local_dense_dimension_mismatch")
        ids = set(self.embedding_unit_ids)
        if len(ids) != len(self.embedding_unit_ids):
            raise ValueError("hybrid_local_dense_unit_ids_must_be_unique")
        # dense 候选必须与本地目录一一对应：缺向量会静默少召回，越界会在装配时报错。
        missing = sorted(ids - set(self.units_by_id))
        if missing:
            raise ValueError(f"hybrid_local_dense_references_missing_unit:{missing[0]}")
        uncovered = sorted(set(self.units_by_id) - ids)
        if uncovered:
            raise ValueError(f"hybrid_local_dense_missing_unit_vectors:{uncovered[0]}")
        self.device = device
        self.batch_size = batch_size
        self.embedder = SentenceTransformerEmbedder(
            self.model_id, device=device, batch_size=batch_size,
        )

    def search(
        self, query: str, *, top_k: int = 10,
        candidate_k: int = DEFAULT_CANDIDATE_K, rrf_k: int = DEFAULT_RRF_K,
        dense_weight: float = 1.0, bm25_weight: float = 1.0,
        allowed_unit_ids: Collection[str] | None = None,
        fusion_kernel: str = "rrf",
        exp_tau_bm25: float = 5.0, exp_tau_dense: float = 30.0,
        quantile_lo: float = 5.0, quantile_hi: float = 95.0,
    ) -> list[dict[str, Any]]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query_must_be_nonempty")
        _positive_int(candidate_k, "candidate_k")
        dense_hits = search_dense(
            self.embeddings, self.embedding_unit_ids,
            self.embedder.encode([query.strip()]),
            top_k=candidate_k, allowed_unit_ids=allowed_unit_ids,
        )
        bm25_hits = super().search(
            query.strip(), top_k=candidate_k, allowed_unit_ids=allowed_unit_ids,
        )
        if fusion_kernel == "exp_decay":
            return fuse_exp_decay(
                [self._materialize(hit, mode="dense") for hit in dense_hits],
                bm25_hits, top_k=top_k, candidate_k=candidate_k,
                tau_bm25=exp_tau_bm25, tau_dense=exp_tau_dense,
                dense_weight=dense_weight, bm25_weight=bm25_weight,
            )
        if fusion_kernel == "quantile_linear":
            return fuse_quantile_linear(
                [self._materialize(hit, mode="dense") for hit in dense_hits],
                bm25_hits, top_k=top_k, candidate_k=candidate_k,
                quantile_lo=quantile_lo, quantile_hi=quantile_hi,
                dense_weight=dense_weight, bm25_weight=bm25_weight,
            )
        if fusion_kernel != "rrf":
            raise ValueError(f"unsupported_fusion_kernel:{fusion_kernel}")
        return fuse_rrf(
            [self._materialize(hit, mode="dense") for hit in dense_hits],
            bm25_hits, top_k=top_k, candidate_k=candidate_k, rrf_k=rrf_k,
            dense_weight=dense_weight, bm25_weight=bm25_weight,
        )


class PgvectorHybridSession(LocalBm25Session):
    """复用本地 BM25、units 和嵌入模型；dense 候选来自 pgvector。"""

    def __init__(
        self, index_dir: str | Path, *, dsn: str, schema: str,
        device: str = "cuda", batch_size: int = 16,
    ) -> None:
        if not isinstance(dsn, str) or not dsn.strip():
            raise ValueError("PGVECTOR_DSN_required")
        super().__init__(index_dir)
        self.schema = validate_schema_name(schema)
        self._dsn = dsn
        with _connect(dsn) as connection:
            self.stored_manifest = load_stored_manifest(connection, self.schema)
        for key in ("embedding_model", "embedding_dimension", "unit_count"):
            if self.stored_manifest.get(key) != self.local_manifest.get(key):
                raise ValueError(f"hybrid_pgvector_local_manifest_mismatch:{key}")
        if self.stored_manifest.get(
            "evidence_source", "knowledge_units",
        ) != self.local_manifest.get("evidence_source", "knowledge_units"):
            raise ValueError("hybrid_pgvector_local_manifest_mismatch:evidence_source")
        self.model_id = self.local_manifest["embedding_model"]
        # 一个交互会话只加载一次模型；BM25 postings 和 units 也已复用。
        self.embedder = SentenceTransformerEmbedder(
            self.model_id, device=device, batch_size=batch_size,
        )

    def search(
        self, query: str, *, top_k: int = 10,
        candidate_k: int = DEFAULT_CANDIDATE_K, rrf_k: int = DEFAULT_RRF_K,
        dense_weight: float = 1.0, bm25_weight: float = 1.0,
        allowed_unit_ids: Collection[str] | None = None,
    ) -> list[dict[str, Any]]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query_must_be_nonempty")
        _positive_int(candidate_k, "candidate_k")
        dense_options = {} if allowed_unit_ids is None else {"allowed_unit_ids": allowed_unit_ids}
        dense_hits = query_dense_pgvector(
            # query_dense_pgvector 会再次校验数据库模型与当前 embedder 一致。
            self._dsn, self.schema, query.strip(),
            embedder=self.embedder, top_k=candidate_k, **dense_options,
        )
        bm25_hits = super().search(
            query.strip(), top_k=candidate_k, allowed_unit_ids=allowed_unit_ids,
        )
        return fuse_rrf(
            dense_hits, bm25_hits, top_k=top_k, candidate_k=candidate_k,
            rrf_k=rrf_k, dense_weight=dense_weight, bm25_weight=bm25_weight,
        )
