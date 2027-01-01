"""quantile_linear 分位数线性分数融合单测（纯本地、0 API、不加载模型权重）。"""
from __future__ import annotations

import importlib.util
import random
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from hybrid_retrieval.hybrid import (
    FUSION_KERNELS,
    LocalBm25Session,
    LocalDenseHybridSession,
    fuse_quantile_linear,
)
from evaluation.runner import LocalHybridTaskSession


def _offline_reference_qlinear(d, b, *, top_k, candidate_k, qlo_pct=5.0, qhi_pct=95.0, wb=0.5):
    """逐行复刻离线评测 make_norm_fusion(..., kind='unclip') 的参考实现。"""
    d_sub, b_sub = d[:candidate_k], b[:candidate_k]
    pool = {}
    for rank, h in enumerate(d_sub, 1):
        uid = h["unit_id"]
        row = pool.setdefault(uid, {**h, "dense_rank": None, "bm25_rank": None, "dense_score": None, "bm25_score": None})
        row["dense_rank"] = rank
        row["dense_score"] = float(h.get("score", 0.0))
    for rank, h in enumerate(b_sub, 1):
        uid = h["unit_id"]
        row = pool.setdefault(uid, {**h, "dense_rank": None, "bm25_rank": None, "dense_score": None, "bm25_score": None})
        row["bm25_rank"] = rank
        row["bm25_score"] = float(h.get("score", 0.0))

    def norm(hits):
        vals = np.array([float(h.get("score", 0.0)) for h in hits], dtype=np.float64)
        if len(vals) == 0:
            return {}, 0.0
        qlo = float(np.percentile(vals, qlo_pct))
        qhi = float(np.percentile(vals, qhi_pct))
        span = qhi - qlo
        return {h["unit_id"]: ((float(h.get("score", 0.0)) - qlo) / span if span > 1e-12 else 1.0) for h in hits}, 0.0

    du, dm = norm(d_sub)
    bu, bm = norm(b_sub)
    scored = []
    for uid, row in pool.items():
        s = wb * bu.get(uid, bm) + (1.0 - wb) * du.get(uid, dm)
        scored.append((-s, min(row["dense_rank"] or 10**12, row["bm25_rank"] or 10**12), uid, s))
    scored.sort()
    return [(x[2], x[3]) for x in scored[:top_k]]


def _mk_hits(ids, scores=None, with_score=True):
    out = []
    for i, uid in enumerate(ids, 1):
        row = {
            "unit_id": uid, "document_id": "doc1", "parent_id": f"p_{uid}",
            "body_text": f"text of {uid}", "page_numbers": [i],
        }
        if with_score:
            row["score"] = float(scores[i - 1]) if scores is not None else 10.0 / i
        out.append(row)
    return out


@pytest.mark.parametrize("seed", range(10))
def test_quantile_linear_matches_offline_reference_exactly(seed):
    rng = random.Random(seed)
    all_ids = [f"u{i:03d}" for i in range(90)]
    d_ids = rng.sample(all_ids, rng.choice([20, 50]))
    b_ids = rng.sample(all_ids, rng.choice([20, 50]))
    # 混入离群高分/低分与并列分数，验证不截断外推与决胜规则
    d_scores = [rng.choice([0.5, 0.6, 0.8, 0.9, 25.0]) for _ in d_ids]
    b_scores = [rng.choice([10.0, 20.0, 30.0, 40.0, 5000.0]) for _ in b_ids]
    d = _mk_hits(d_ids, d_scores)
    b = _mk_hits(b_ids, b_scores)
    top_k = rng.choice([5, 10, 20])
    candidate_k = max(top_k, 50)

    # 源码默认权重 1:1 与离线 w_bm=0.5 仅差常数因子 2，排序与并列决胜必须逐题一致
    out = fuse_quantile_linear(d, b, top_k=top_k, candidate_k=candidate_k)
    ref = _offline_reference_qlinear(d, b, top_k=top_k, candidate_k=candidate_k, wb=0.5)
    assert [r["unit_id"] for r in out] == [u for u, _ in ref]
    for idx, (r, (_, expected_s)) in enumerate(zip(out, ref), 1):
        assert r["rrf_score"] == pytest.approx(2.0 * expected_s, rel=1e-12, abs=1e-12)
        assert r["rank"] == idx
        assert r["mode"] == "hybrid_quantile_linear"


def test_quantile_linear_allows_above_one_and_below_zero():
    # 20 个常规分 20..40 加 1 个极大离群 1000：分位数分母不受极值撑爆，极值 u 远大于 1，极低分离子 u < 0
    vals = list(np.linspace(20, 40, 20)) + [1000.0, 5.0]
    b = _mk_hits([f"b{i}" for i in range(len(vals))], vals)
    out = fuse_quantile_linear([], b, top_k=25, candidate_k=50)
    by_id = {r["unit_id"]: r for r in out}
    assert by_id["b20"]["rrf_score"] > 2.0  # 1000 分离群尖峰获得 >1 奖励
    assert by_id["b21"]["rrf_score"] < 0.0  # 最低分低于 P5 线性外推为负
    # 常规中间分 30 仍位于 [0,1] 中段，未被 1000 的极值压扁
    mid_scores = [by_id[f"b{i}"]["rrf_score"] for i in range(20)]
    assert max(mid_scores) > 0.8 and min(mid_scores) > -0.3


def test_quantile_linear_missing_stream_and_flat_scores():
    b = _mk_hits(["b1", "b2", "b3"], [10.0, 10.0, 10.0])
    out = fuse_quantile_linear([], b, top_k=5, candidate_k=50)
    # 单路全相等时 u=1.0，未在 dense 出现的单元 dense 侧贡献 0
    assert [r["unit_id"] for r in out] == ["b1", "b2", "b3"]
    assert all(r["rrf_score"] == pytest.approx(1.0) for r in out)
    assert all(r["dense_contribution"] == 0.0 for r in out)
    assert fuse_quantile_linear([], [], top_k=5) == []


@pytest.mark.parametrize("kwargs", [
    {"quantile_lo": 95, "quantile_hi": 5}, {"quantile_lo": 5, "quantile_hi": 5},
    {"quantile_lo": -1, "quantile_hi": 95}, {"quantile_lo": 0, "quantile_hi": 101},
    {"quantile_lo": float("nan")}, {"candidate_k": 2, "top_k": 5},
    {"dense_weight": 0, "bm25_weight": 0}, {"bm25_weight": -0.5},
])
def test_quantile_linear_invalid_params_raise(kwargs):
    params = {"top_k": 1, "candidate_k": 5, **kwargs}
    with pytest.raises(ValueError):
        fuse_quantile_linear([], [], **params)


def _fake_local_dense_session():
    sess = LocalDenseHybridSession.__new__(LocalDenseHybridSession)
    sess.embeddings = object()
    sess.embedding_unit_ids = ["d1", "d2"]
    sess.embedder = type("E", (), {"encode": lambda self, qs: [[0.1]]})()
    sess._materialize = lambda hit, mode="dense": {**hit, "body_text": hit.get("unit_id")}
    return sess


def test_dispatch_freeze_and_cli_config():
    sess = _fake_local_dense_session()
    fake_hits = _mk_hits(["a", "b", "c", "d", "e", "f", "g", "h", "i", "j"])
    with patch("hybrid_retrieval.hybrid.search_dense", return_value=fake_hits), patch.object(
        LocalBm25Session, "search", return_value=fake_hits,
    ):
        r_q = sess.search("hello", top_k=3, candidate_k=10, fusion_kernel="quantile_linear")
        assert all(r["mode"] == "hybrid_quantile_linear" for r in r_q)

    with patch.object(LocalDenseHybridSession, "__init__", return_value=None):
        s_def = LocalHybridTaskSession("dummy_dir")
        assert s_def.fusion_kernel == "rrf"
        s_q = LocalHybridTaskSession("dummy_dir", fusion_kernel="quantile_linear")
        assert (s_q.quantile_lo, s_q.quantile_hi) == (5.0, 95.0)
        with pytest.raises(ValueError):
            LocalHybridTaskSession("dummy_dir", fusion_kernel="quantile_linear", quantile_lo=90, quantile_hi=10)

    script_path = Path(__file__).resolve().parents[1] / "scripts/eval/run_xiaorag.py"
    spec = importlib.util.spec_from_file_location("run_xiaorag_for_qlinear_test", script_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    base_argv = [
        "--tasks", "t.jsonl", "--task-manifest", "m.json", "--index", "idx",
        "--output-dir", "out", "--principal", "group:engineering",
        "--fusion-kernel", "quantile_linear",
    ]
    cfg = mod._config(mod.build_parser().parse_args(base_argv))
    assert cfg["retrieval_fusion_kernel"] == "quantile_linear"
    assert (cfg["retrieval_quantile_lo"], cfg["retrieval_quantile_hi"]) == (5.0, 95.0)
    assert "quantile_linear" in FUSION_KERNELS
