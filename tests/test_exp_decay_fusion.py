"""exp_decay 指数衰减排名核融合与默认 RRF 隔离的单测（纯本地、0 API、不加载模型权重）。"""
from __future__ import annotations

import importlib.util
import math
import random
from pathlib import Path
from unittest.mock import patch

import pytest

from hybrid_retrieval.hybrid import (
    FUSION_KERNELS,
    LocalBm25Session,
    LocalDenseHybridSession,
    fuse_exp_decay,
    fuse_rrf,
)
from evaluation.runner import LocalHybridTaskSession


def _offline_reference_exp(d, b, *, top_k, candidate_k, tb=5.0, td=30.0):
    """复刻离线验证脚本 make_peak_strategy 的 exp_t5_d30 逻辑，作为对拍基准。"""
    d_sub, b_sub = d[:candidate_k], b[:candidate_k]
    kd = {h["unit_id"]: math.exp(-(rank - 1) / td) for rank, h in enumerate(d_sub, 1)}
    kb = {h["unit_id"]: math.exp(-(rank - 1) / tb) for rank, h in enumerate(b_sub, 1)}
    pool = {}
    for h in d_sub:
        pool[h["unit_id"]] = dict(h)
    for h in b_sub:
        if h["unit_id"] not in pool:
            pool[h["unit_id"]] = dict(h)
    uids = set(kd) | set(kb)
    # 排名与并列决胜直接从 dense_rank / bm25_rank 映射（与 _pool 的 r_b 枚举一致）
    br_map = {h["unit_id"]: r for r, h in enumerate(b_sub, 1)}
    scored = []
    for uid in uids:
        dr = next((i for i, h in enumerate(d_sub, 1) if h["unit_id"] == uid), None)
        br = br_map.get(uid)
        s = kd.get(uid, 0.0) + kb.get(uid, 0.0)
        scored.append((-s, min(dr or 10**12, br or 10**12), uid, s))
    scored.sort()
    return [(x[2], x[3]) for x in scored[:top_k]]


def _mk_hits(prefix, ids, with_score=True):
    out = []
    for i, uid in enumerate(ids, 1):
        row = {
            "unit_id": uid, "document_id": "doc1", "parent_id": f"p_{uid}",
            "body_text": f"text of {uid}", "page_numbers": [i],
        }
        if with_score:
            row["score"] = 10.0 / i
        out.append(row)
    return out


@pytest.mark.parametrize("seed", range(8))
def test_exp_decay_matches_offline_reference_exactly(seed):
    rng = random.Random(seed)
    all_ids = [f"u{i:03d}" for i in range(80)]
    d_ids = rng.sample(all_ids, 50)
    b_ids = rng.sample(all_ids, 50)
    d = _mk_hits("d", d_ids)
    b = _mk_hits("b", b_ids)
    top_k = rng.choice([5, 10, 20])
    candidate_k = rng.choice([30, 50])

    out = fuse_exp_decay(d, b, top_k=top_k, candidate_k=candidate_k)
    ref = _offline_reference_exp(d, b, top_k=top_k, candidate_k=candidate_k)
    assert [r["unit_id"] for r in out] == [u for u, _ in ref]
    for r, (_, expected_s) in zip(out, ref):
        assert r["rrf_score"] == pytest.approx(expected_s, rel=1e-12, abs=1e-15)
        assert r["rank"] == out.index(r) + 1


def test_exp_decay_single_stream_and_weights():
    b = _mk_hits("b", ["b1", "b2", "b3"])
    # dense_weight=0 时只剩 BM25 指数衰减顺序
    out = fuse_exp_decay([], b, top_k=3, dense_weight=0.0, bm25_weight=1.0)
    assert [r["unit_id"] for r in out] == ["b1", "b2", "b3"]
    assert out[0]["rrf_score"] == pytest.approx(1.0)
    assert out[1]["rrf_score"] == pytest.approx(math.exp(-1 / 5.0))


@pytest.mark.parametrize("kwargs", [
    {"tau_bm25": 0}, {"tau_bm25": -1}, {"tau_dense": 0}, {"tau_dense": float("inf")},
    {"tau_bm25": float("nan")}, {"candidate_k": 2, "top_k": 5},
    {"dense_weight": 0, "bm25_weight": 0}, {"dense_weight": -1},
])
def test_exp_decay_invalid_params_fail_closed(kwargs):
    with pytest.raises(ValueError):
        fuse_exp_decay([], [], **kwargs)


def _fake_local_dense_session():
    # 不触发真实 __init__（不读索引、不加载 SentenceTransformer），只测 search 分发逻辑
    sess = LocalDenseHybridSession.__new__(LocalDenseHybridSession)
    sess.embeddings = object()
    sess.embedding_unit_ids = ["d1", "d2"]
    sess.embedder = type("E", (), {"encode": lambda self, qs: [[0.1]]})()
    sess._materialize = lambda hit, mode="dense": {**hit, "body_text": hit.get("unit_id")}
    return sess


def test_local_dense_session_dispatches_kernel_and_default_is_rrf():
    sess = _fake_local_dense_session()
    fake_hits = _mk_hits("x", ["a", "b"])
    with patch("hybrid_retrieval.hybrid.search_dense", return_value=fake_hits), patch.object(
        LocalBm25Session, "search", return_value=fake_hits,
    ):
        r_default = sess.search("hello", top_k=2, candidate_k=5)
        assert all(r["mode"] == "hybrid_rrf" for r in r_default)
        r_exp = sess.search("hello", top_k=2, candidate_k=5, fusion_kernel="exp_decay")
        assert all(r["mode"] == "hybrid_exp_decay" for r in r_exp)
        with pytest.raises(ValueError):
            sess.search("hello", fusion_kernel="bogus_kernel")


def test_local_hybrid_task_session_freezes_kernel_and_validates():
    with patch.object(LocalDenseHybridSession, "__init__", return_value=None):
        s_default = LocalHybridTaskSession("dummy_dir")
        assert s_default.fusion_kernel == "rrf"
        s_exp = LocalHybridTaskSession("dummy_dir", fusion_kernel="exp_decay")
        assert s_exp.fusion_kernel == "exp_decay"
        assert (s_exp.exp_tau_bm25, s_exp.exp_tau_dense) == (5.0, 30.0)
        with pytest.raises(ValueError):
            LocalHybridTaskSession("dummy_dir", fusion_kernel="unknown")
        with pytest.raises(ValueError):
            LocalHybridTaskSession("dummy_dir", fusion_kernel="exp_decay", exp_tau_bm25=0)


def test_run_xiaorag_config_includes_kernel_and_default_rrf():
    script_path = Path(__file__).resolve().parents[1] / "scripts/eval/run_xiaorag.py"
    spec = importlib.util.spec_from_file_location("run_xiaorag_for_test", script_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    parser = mod.build_parser()
    base_argv = [
        "--tasks", "t.jsonl", "--task-manifest", "m.json", "--index", "idx",
        "--output-dir", "out", "--principal", "group:engineering",
    ]
    args_def = parser.parse_args(base_argv)
    cfg_def = mod._config(args_def)
    assert cfg_def["retrieval_fusion_kernel"] == "rrf"
    assert cfg_def["retrieval_exp_tau_bm25"] == 5.0
    assert cfg_def["retrieval_exp_tau_dense"] == 30.0

    args_exp = parser.parse_args(base_argv + ["--fusion-kernel", "exp_decay"])
    cfg_exp = mod._config(args_exp)
    assert cfg_exp["retrieval_fusion_kernel"] == "exp_decay"
    assert "rrf" in FUSION_KERNELS and "exp_decay" in FUSION_KERNELS
