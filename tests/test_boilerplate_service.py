from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from online.service import EvidenceTaskService


class _FakeSession:
    def __init__(self, units, pool):
        self.units_by_id = {unit["unit_id"]: unit for unit in units}
        self._pool = pool
        self.requested_top_k: list[int] = []

    def search(self, query, *, top_k=10, candidate_k=50, **kwargs):
        self.requested_top_k.append(top_k)
        return [dict(hit) for hit in self._pool[:top_k]]


def _unit(uid: str, page: int, text: str) -> dict:
    return {
        "schema_version": "retrieval-unit.v1",
        "unit_id": uid,
        "document_id": "doc1",
        "page_numbers": [page],
        "body_text": text,
        "quality_status": "unknown",
        "security": {"allowed_principals": ["group:engineering"]},
    }


def test_boilerplate_demotion_without_reranker_backfills_from_rerank_k_pool():
    footer = "Pew Research Center tracking survey repeated footer"
    units = []
    pool = []
    # 前 40 页各放一个纯样板页脚单元，其中 8 个占据检索排名前 8。
    for i in range(1, 41):
        unit = _unit(f"u_footer_{i}", i, footer)
        units.append(unit)
        pool.append(dict(unit))
    # 正文行放在第 50 页起，避免与页脚同页学习混淆；用纯新行文本避免覆盖样板行。
    for i in range(50, 90):
        text = f"Unique appendix table metric value {i}"
        unit = _unit(f"u_row_{i}", i, text)
        units.append(unit)
        pool.append(dict(unit))

    # 模拟真实检索池：前 8 名是页脚样板，第 9 名起全是正文表格行。
    pool = pool[:8] + [item for item in pool[8:] if item["unit_id"].startswith("u_row")]
    session = _FakeSession(units, pool)
    service = EvidenceTaskService(
        session, index_id="sha256:test", reranker=None, rerank_k=50,
        boilerplate_demotion=True, accepted_quality_statuses=("unknown",),
    )

    hits = service._search(
        "percentage gap between male and female groups",
        limits={"top_k": 10, "rrf_k": 60, "dense_weight": 1.0, "bm25_weight": 1.0},
        allowed=set(session.units_by_id), candidate_k=50, source="knowledge_units",
    )
    assert session.requested_top_k == [50], "开启降权且无 reranker 时必须先取回 rerank_k 候选池"
    assert len(hits) == 10
    assert all(hit["boilerplate_demoted"] is False for hit in hits)
    assert all(hit["unit_id"].startswith("u_row_") for hit in hits)
    # 只重排不删除：降权的页脚仍保留在完整候选池里，只是被挤到尾部。
    pool_result = service.sessions["knowledge_units"].units_by_id
    assert len(pool_result) == 80
