"""必要证据组检索、门禁、有限补检与 TaskContext 构造。

检索分数只负责排序；覆盖判断只看通过门禁的证据数量与独立来源数，
不把向量、BM25、RRF 或重排分数解释为答案正确概率。

routed 模式在多个单一来源索引之上做**组级来源路由**：每个证据组按任务类型或
显式字段选择 knowledge_units 或 facts，允许在"没找到"类缺口上回退一次。
权限、质量、依赖与预算缺口不触发回退；跨源命中同一原文时只计一次独立证据。
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import hashlib
import json
import re
from typing import Any, Iterable, Mapping, Sequence
from uuid import uuid4

from hybrid_retrieval.noise import demote_boilerplate_hits, learn_boilerplate_lines
from hybrid_retrieval.reranking import rerank_rrf_hits

from .conflicts import detect_conflicts
from .context_views import EVIDENCE_POOL_MODES, is_asset_card_row
from .page_hints import (
    PAGE_HINT_MODES, cover_intent, parse_page_hints, parse_page_hints_extended,
)
from .ledger import ledger_question_intent
from .planning import validate_query_plan
from .search_scope import (
    detect_search_scope, locate_figure_table_anchors, locate_section_anchors,
)


TASK_CONTEXT_SCHEMA = "task-context.v1"
EVIDENCE_SOURCES = {"knowledge_units", "facts", "routed"}
SESSION_SOURCES = {"knowledge_units", "facts"}
ROUTING_MODES = {"routed", "always_units", "always_facts", "random"}
_QUALITY_STATUSES = {"pass", "review", "fail", "unknown"}
_SOURCE_SCHEMAS = {
    "facts": {"retrieval-fact.v1"},
    "knowledge_units": {
        "retrieval-unit.v1", "retrieval-asset-search.v1", "retrieval-table-row.v1",
    },
}
_ENUM_PAGE_WHICH_RE = re.compile(
    r"^\s*which\s+(?:figures?|charts?|tables?|pages?|items?|courses?|companies|countries|titles|sections?)\b",
    re.IGNORECASE,
)


def enum_page_question_intent(question: str) -> str | None:
    """v6.7 专用整页扩展意图：仅作用于 List 清单枚举，不作用于 count 计数题。

    52 题子集实测：count 计数题在 v6.6「笔记本+20k 视图」下已达 70.37%，整页 40k 大视图
    引入大量无关数字反而使计数退化；List 题则在整页连续视图下 +9.80pp。故此处仅放行 list 与清单问句。
    """
    base = ledger_question_intent(question)
    if base is not None:
        return "list" if base == "list" else None
    if isinstance(question, str) and _ENUM_PAGE_WHICH_RE.search(question):
        return "list"
    return None


# task_type → (首选源, 是否允许回退)；None 表示继承前置组。
_ROUTE_TABLE = {
    "simple_fact": ("facts", True),
    "exact_field": ("facts", True),
    "semantic": ("knowledge_units", False),
    "table": ("knowledge_units", False),
    "comparison": ("knowledge_units", False),
    "multi_hop": (None, False),
    "generic": ("knowledge_units", False),
}
_RETRIEVAL_FIELDS = (
    "mode", "rank", "score", "cosine_distance", "rrf_score", "rrf_rank",
    "dense_rank", "dense_score", "dense_contribution",
    "bm25_rank", "bm25_score", "bm25_contribution", "matched_tokens",
    "rerank_rank", "rerank_score", "rerank_model",
    "full_scan_rank", "full_scan_kind",
    "opened_from",
)
# 资产清单记录（页码/类型/题注）只在计数或资产枚举类查询里参与竞争，
# 否则几百条派生记录会把普通正文单元挤出 top-k。
_COUNTING_QUERY = re.compile(
    r"(how\s+many|"
    # "least number of satellites" / "most number of ..." 是最值比较，不是计数题。
    r"(?<!least )(?<!smallest )(?<!fewest )(?<!lowest )(?<!minimum )"
    r"(?<!largest )(?<!greatest )(?<!highest )(?<!maximum )(?<!most )"
    r"number\s+of|"
    r"\bcount\b|counting|total\s+number|"
    r"多少|数量|几[个张份页]|总共有)",
    re.IGNORECASE,
)
_ASSET_QUERY = re.compile(
    r"(chart|table|figure|photo|image|map|diagram|picture|图表|图片|照片|地图)",
    re.IGNORECASE,
)
# 只有显式全量枚举词才算"资产枚举"；裸 what/which 不算
# （"What does the map show?" 是问图的内容，不是枚举资产）。
_ENUMERATION_QUERY = re.compile(
    r"(\b(all|list|enumerate|every|each)\b|所有|全部|列出|哪些|每个)",
    re.IGNORECASE,
)
ASSET_INVENTORY_SCOPES = {"counting_only", "always", "never"}
# 含视觉块的检索单元（正文包含图内 OCR 文本），计数时需随资产清单一起全量展开。
_VISUAL_CONTENT_KINDS = frozenset({"image", "chart", "table", "figure", "seal"})
FULL_SCAN_MODES = {"off", "counting"}


def inventory_query(query: str) -> bool:
    """判断查询是否需要资产清单（计数题或资产枚举题）。"""
    if not isinstance(query, str) or not query.strip():
        return False
    if _COUNTING_QUERY.search(query):
        return True
    return bool(_ASSET_QUERY.search(query) and _ENUMERATION_QUERY.search(query))


def _evidence_id(index_id: str, hit: Mapping[str, Any], text: str) -> str:
    payload = "\0".join((
        index_id, str(hit.get("document_id")), str(hit.get("unit_id")), text,
    ))
    return "ev_" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def _retrieval_audit(hit: Mapping[str, Any]) -> dict[str, Any]:
    return {key: deepcopy(hit[key]) for key in _RETRIEVAL_FIELDS if key in hit}


def _logical_keys(rows: list[Mapping[str, Any]]) -> set[tuple[str, str]]:
    """独立证据计数：同一原文的 unit 视图与 fact 视图只算一次。"""
    unit_ids = {row["unit_id"] for row in rows if row.get("record_type") != "fact"}
    keys: set[tuple[str, str]] = set()
    for row in rows:
        if row.get("record_type") == "fact":
            if row.get("source_unit_id") in unit_ids:
                continue
            keys.add(("fact", row["unit_id"]))
        else:
            keys.add(("record", row["unit_id"]))
    return keys


class EvidenceTaskService:
    """把现有混合检索会话包装为证据组服务；身份由可信运行时另行绑定。"""

    def __init__(
        self, session, *, index_id: str, reranker=None, rerank_k: int = 30,
        boilerplate_demotion: bool = False,
        accepted_quality_statuses: Iterable[str] = ("pass",),
        evidence_source: str = "knowledge_units",
        routing: Mapping[str, Any] | None = None,
    ) -> None:
        if not isinstance(index_id, str) or not index_id.strip():
            raise ValueError("online_index_id_required")
        if evidence_source not in EVIDENCE_SOURCES:
            raise ValueError("evidence_source_must_be_knowledge_units_facts_or_routed")
        if type(rerank_k) is not int or rerank_k < 1:
            raise ValueError("rerank_k_must_be_positive_integer")
        qualities = set(accepted_quality_statuses)
        if not qualities or not qualities <= _QUALITY_STATUSES or "fail" in qualities:
            raise ValueError("accepted_quality_statuses_must_be_nonempty_and_exclude_fail")

        sessions = self._normalize_sessions(session, evidence_source)
        for source, item in sessions.items():
            catalog = getattr(item, "units_by_id", None)
            if not isinstance(catalog, dict) or not catalog:
                raise ValueError("evidence_session_requires_nonempty_unit_catalog")
            manifest = getattr(item, "local_manifest", None)
            if isinstance(manifest, Mapping) and manifest.get(
                "evidence_source", "knowledge_units",
            ) != source:
                raise ValueError("evidence_source_does_not_match_index_manifest")
            if any(
                unit.get("schema_version") not in _SOURCE_SCHEMAS[source]
                for unit in catalog.values()
            ):
                raise ValueError("evidence_source_does_not_match_unit_catalog_schema")

        self.sessions = sessions
        self.session = next(iter(sessions.values()))
        # 页码线索是印刷页码，索引的 page_numbers 是物理页；偏移来自索引清单。
        self.page_number_offsets: dict[str, dict[str, int]] = {}
        # 纯内存缓存：最近一次 build_task_context 所有已通过 _accept 门禁的证据（含 20k 预算外溢行）。
        # 不写进 TaskContext JSON、不改变落盘 schema；仅供 candidate_pages 交付选页/锚点恢复按需读取。
        self._last_accepted_evidence: dict[str, dict[str, Any]] = {}
        for source, item in sessions.items():
            manifest = getattr(item, "local_manifest", None)
            raw = manifest.get("page_number_offsets") if isinstance(manifest, Mapping) else None
            self.page_number_offsets[source] = {
                key: value for key, value in raw.items()
                if isinstance(key, str) and type(value) is int
            } if isinstance(raw, Mapping) else {}
        self.index_id = index_id.strip()
        self.evidence_source = evidence_source
        self.index_ids = {
            source: (self.index_id if len(sessions) == 1 else f"{self.index_id}:{source}")
            for source in sessions
        }
        self.reranker = reranker
        self.rerank_k = rerank_k
        if type(boilerplate_demotion) is not bool:
            raise ValueError("boilerplate_demotion_must_be_boolean")
        self.boilerplate_demotion = boilerplate_demotion
        self.boilerplate_lines = {
            source: learn_boilerplate_lines(item.units_by_id.values())
            for source, item in sessions.items()
        } if boilerplate_demotion else {}
        self.accepted_quality_statuses = tuple(sorted(qualities))
        config = dict(routing or {})
        mode = config.get("mode", "routed" if evidence_source == "routed" else "single_source")
        if evidence_source != "routed":
            mode = "single_source"
        if mode != "single_source" and mode not in ROUTING_MODES:
            raise ValueError("routing_mode_must_be_routed_always_units_always_facts_or_random")
        allow_fallback = config.get("allow_fallback", True)
        if type(allow_fallback) is not bool:
            raise ValueError("routing_allow_fallback_must_be_boolean")
        seed = config.get("random_seed", 0)
        if type(seed) is not int:
            raise ValueError("routing_random_seed_must_be_integer")
        chapter_scope = config.get("chapter_scope", True)
        if type(chapter_scope) is not bool:
            raise ValueError("routing_chapter_scope_must_be_boolean")
        chapter_scope_fallback = config.get("chapter_scope_fallback", True)
        if type(chapter_scope_fallback) is not bool:
            raise ValueError("routing_chapter_scope_fallback_must_be_boolean")
        self.routing_mode = mode
        self.routing_allow_fallback = allow_fallback
        self.routing_seed = seed
        self.routing_chapter_scope = chapter_scope
        self.routing_chapter_scope_fallback = chapter_scope_fallback
        parent_expansion = config.get("parent_expansion", "fallback")
        if parent_expansion not in {"off", "fallback", "always"}:
            raise ValueError("routing_parent_expansion_must_be_off_fallback_or_always")
        neighbors = config.get("parent_expansion_neighbors", 1)
        if type(neighbors) is not int or neighbors < 0:
            raise ValueError("routing_parent_expansion_neighbors_must_be_nonnegative_integer")
        self.routing_parent_expansion = parent_expansion
        self.routing_expansion_neighbors = neighbors
        table_family = config.get("table_family_expansion", True)
        if type(table_family) is not bool:
            raise ValueError("routing_table_family_expansion_must_be_boolean")
        table_family_max_rows = config.get("table_family_max_rows", 40)
        if type(table_family_max_rows) is not int or table_family_max_rows < 1:
            raise ValueError("routing_table_family_max_rows_must_be_positive_integer")
        page_hint_filter = config.get("page_hint_filter", True)
        if type(page_hint_filter) is not bool:
            raise ValueError("routing_page_hint_filter_must_be_boolean")
        page_hint_mode = config.get("page_hint_mode", "hard")
        if page_hint_mode not in PAGE_HINT_MODES:
            raise ValueError("routing_page_hint_mode_invalid")
        page_direct_max_units = config.get("page_direct_max_units", 24)
        if type(page_direct_max_units) is not int or not 1 <= page_direct_max_units <= 60:
            raise ValueError("routing_page_direct_max_units_invalid")
        self.table_family_expansion = table_family
        self.table_family_max_rows = table_family_max_rows
        self.page_hint_filter = page_hint_filter
        self.page_hint_mode = page_hint_mode
        self.page_direct_max_units = page_direct_max_units
        inventory_scope = config.get("asset_inventory_scope", "always")
        if inventory_scope not in ASSET_INVENTORY_SCOPES:
            raise ValueError(
                "routing_asset_inventory_scope_must_be_counting_only_always_or_never"
            )
        self.asset_inventory_scope = inventory_scope
        # 计数/枚举类查询的确定性全量通道：不走 top_k 盲猜，按文档顺序枚举全部
        # 视觉资产清单（及含图内文本的单元）或按章节取每节代表单元，保证"完整清单"
        # 确实完整，避免模型以"证据没有完整清单"为由拒答计数题。
        full_scan_mode = config.get("full_scan", "counting")
        if full_scan_mode not in FULL_SCAN_MODES:
            raise ValueError("routing_full_scan_must_be_off_or_counting")
        full_scan_max_records = config.get("full_scan_max_records", 200)
        if type(full_scan_max_records) is not int or full_scan_max_records < 1:
            raise ValueError("routing_full_scan_max_records_must_be_positive_integer")
        self.full_scan_mode = full_scan_mode
        self.full_scan_max_records = full_scan_max_records
        context_pool_mode = config.get("context_pool_mode", "baseline")
        if context_pool_mode not in EVIDENCE_POOL_MODES:
            raise ValueError("routing_context_pool_mode_invalid")
        self.context_pool_mode = context_pool_mode
        self._priority_key = (
            self._evidence_priority if context_pool_mode == "baseline"
            else self._content_first_evidence_priority
        )
        neighbor_mode = config.get("neighbor_expansion", "off")
        if neighbor_mode not in {"off", "auto"}:
            raise ValueError("routing_neighbor_expansion_must_be_off_or_auto")
        neighbor_max_added = config.get("neighbor_max_added", 4)
        neighbor_max_pages = config.get("neighbor_max_pages", 2)
        if type(neighbor_max_added) is not int or neighbor_max_added < 1:
            raise ValueError("routing_neighbor_max_added_must_be_positive_integer")
        if type(neighbor_max_pages) is not int or neighbor_max_pages < 1:
            raise ValueError("routing_neighbor_max_pages_must_be_positive_integer")
        self.routing_neighbor_expansion = neighbor_mode
        self.neighbor_max_added = neighbor_max_added
        self.neighbor_max_pages = neighbor_max_pages
        enum_boost = config.get("retrieval_enumeration_boost", False)
        if not isinstance(enum_boost, bool):
            raise ValueError("routing_retrieval_enumeration_boost_must_be_bool")
        self.retrieval_enumeration_boost = enum_boost
        # v6.7：kNN 页序扩展 + 最终回答视图整页原子装填（独立开关，默认 off；不影响审稿过程）。
        enum_page_boost = config.get("enum_page_boost", False)
        if not isinstance(enum_page_boost, bool):
            raise ValueError("routing_enum_page_boost_must_be_bool")
        self.enum_page_boost = enum_page_boost
        # search_scope（AdaNav 式范围分类交付，065f185 引入）默认保持开启以兼容现状；
        # 传 False 时严格回退 ac04524（v68view-scope 70.51%）原生枚举整页分支。
        search_scope_boost = config.get("search_scope_boost", True)
        if not isinstance(search_scope_boost, bool):
            raise ValueError("routing_search_scope_boost_must_be_bool")
        self.search_scope_boost = search_scope_boost
        enum_page_view_chars = config.get("enum_page_view_chars", 40000)
        if type(enum_page_view_chars) is not int or enum_page_view_chars < 1000:
            raise ValueError("routing_enum_page_view_chars_invalid")
        self.enum_page_view_chars = enum_page_view_chars
        enum_page_max_pages = config.get("enum_page_max_pages", 80)
        if type(enum_page_max_pages) is not int or enum_page_max_pages < 1:
            raise ValueError("routing_enum_page_max_pages_invalid")
        self.enum_page_max_pages = enum_page_max_pages
        # v6.8 四个独立通用模块开关（全部默认 off，不改变 v6.6/v6.7 任何行为）：
        # 1) 题面显式页码锁定的整页候选（不拉范围外页）；
        # 2) 基于版面页脚块的真实 printed_page_numbers（替换全局线性偏移估算）；
        # 3) 关键整页（锁定页 / 视觉图注优先页）原图与整页文本同步交付给视觉回答器；
        # 4) 审稿候选纪律补充 + 回答器 unsure 候选原文线索卡。
        for key in (
            "v68_scope_page_lock", "v68_footer_page_labels",
            "v68_aligned_page_images", "v68_ledger_discipline",
        ):
            val = config.get(key, False)
            if not isinstance(val, bool):
                raise ValueError(f"routing_{key}_must_be_bool")
            setattr(self, key, val)
        v68_image_max_pages = config.get("v68_image_max_pages", 10)
        if type(v68_image_max_pages) is not int or v68_image_max_pages < 1:
            raise ValueError("routing_v68_image_max_pages_invalid")
        self.v68_image_max_pages = v68_image_max_pages
        self._enum_vec_norm_cache: dict[str, tuple[dict[str, int], Any, dict[str, list[str]]]] = {}
        self._sibling_cache: dict[str, dict[str, list[str]]] = {}
        self._inventory_cache: dict[str, set[str]] = {}
        self._scope_doc_units_cache: dict[str, dict[str, list[dict[str, Any]]]] = {}

    @staticmethod
    def _normalize_sessions(session, evidence_source: str) -> dict[str, Any]:
        if isinstance(session, Mapping):
            sessions = dict(session)
            if not sessions:
                raise ValueError("evidence_sessions_require_nonempty_mapping")
            for source in sessions:
                if source not in SESSION_SOURCES:
                    raise ValueError("evidence_session_source_must_be_knowledge_units_or_facts")
        else:
            if evidence_source not in SESSION_SOURCES:
                raise ValueError("routed_requires_session_mapping")
            sessions = {evidence_source: session}
        if evidence_source in SESSION_SOURCES:
            if evidence_source not in sessions:
                raise ValueError("evidence_source_session_missing")
            sessions = {evidence_source: sessions[evidence_source]}
        return sessions

    @staticmethod
    def _scope_paths(plan: Mapping[str, Any], group: Mapping[str, Any]) -> list[list[str]]:
        """组级章节范围优先，否则继承计划级；空表示不限制章节。"""
        group_paths = group.get("title_paths") or []
        return list(group_paths) if group_paths else list(plan.get("title_paths") or [])

    @staticmethod
    def _matches_scope(title_path: Any, scope_paths: list[list[str]]) -> bool:
        if not isinstance(title_path, list):
            return False
        return any(title_path[:len(path)] == path for path in scope_paths)

    def _eligible_ids(
        self, plan: Mapping[str, Any], group: Mapping[str, Any], principals: set[str],
        source: str, *, scoped: bool = True,
    ) -> set[str]:
        plan_documents = set(plan["document_ids"])
        group_documents = set(group["document_ids"])
        scope_paths = (
            self._scope_paths(plan, group)
            if scoped and self.routing_chapter_scope else []
        )
        result = set()
        for unit_id, unit in self.sessions[source].units_by_id.items():
            document_id = unit.get("document_id")
            if plan_documents and document_id not in plan_documents:
                continue
            if group_documents and document_id not in group_documents:
                continue
            if unit.get("quality_status", "unknown") not in self.accepted_quality_statuses:
                continue
            security = unit.get("security")
            if not isinstance(security, Mapping):
                continue
            allowed = security.get("allowed_principals")
            if not isinstance(allowed, list) or not principals.intersection(allowed):
                continue
            if scope_paths and not self._matches_scope(unit.get("title_path"), scope_paths):
                continue
            result.add(unit_id)
        return result

    def _search(
        self, query: str, *, limits: Mapping[str, Any], allowed: set[str],
        candidate_k: int, source: str, fill_budget: bool = False,
    ) -> list[dict[str, Any]]:
        top_k = limits["top_k"]
        # boilerplate_demotion 放在末端做稳定降权：即使不开 reranker，也必须先取回 rerank_k
        # 候选池再降权截断到 top_k；否则只在已截断的 top_k 条内部换位，第 11+ 名的有效证据补不进来。
        base_retrieval_k = (
            max(top_k, self.rerank_k)
            if (self.reranker is not None or self.boilerplate_demotion) else top_k
        )
        # fill_budget（枚举/计数题）：取回 candidate_k 上限的候选池交给 context_budget_chars 装填，
        # 避免 top_k=10 只装几千字、白白浪费 20k 预算并漏掉排在 11～50 名的目标证据。
        retrieval_k = max(base_retrieval_k, candidate_k) if fill_budget else base_retrieval_k
        candidate_k = max(candidate_k, retrieval_k)
        hits = self.sessions[source].search(
            query, top_k=retrieval_k, candidate_k=candidate_k,
            rrf_k=limits["rrf_k"], dense_weight=limits["dense_weight"],
            bm25_weight=limits["bm25_weight"], allowed_unit_ids=allowed,
        )
        if self.reranker is not None and hits:
            hits = rerank_rrf_hits(
                query, hits, reranker=self.reranker,
                top_k=retrieval_k if (self.boilerplate_demotion or fill_budget) else top_k,
            )
        if self.boilerplate_demotion and hits:
            # 放在 CE 后做最终稳定降权，否则 CE 会完全抵消 RRF 阶段的顺序变化。
            hits = demote_boilerplate_hits(
                query, hits, repeated=self.boilerplate_lines[source],
                top_k=retrieval_k if fill_budget else top_k,
            )
        observer = getattr(self.sessions[source], "observe_final_hits", None)
        if callable(observer):
            observer(hits)
        return hits

    def _accept(
        self, hit: Mapping[str, Any], allowed: set[str], source: str,
    ) -> tuple[dict[str, Any] | None, str | None]:
        unit_id = hit.get("unit_id")
        if not isinstance(unit_id, str) or unit_id not in allowed:
            # 后端越权返回属于链错误，不能静默过滤后继续声称门禁完整。
            raise ValueError("retrieval_returned_unit_outside_authorized_candidate_scope")
        catalog_unit = self.sessions[source].units_by_id.get(unit_id)
        if not isinstance(catalog_unit, Mapping):
            raise ValueError("retrieval_hit_missing_from_authorized_local_catalog")
        # pgvector 当前只存部分字段；证据事实以同一本地索引目录为准，命中只提供排序信息。
        # 同 ID 的持久化内容若不一致，说明后端与本地快照混版或被篡改，必须失败关闭。
        for identity_field in ("document_id", "parent_id"):
            if (
                hit.get(identity_field) is not None
                and catalog_unit.get(identity_field) is not None
                and hit[identity_field] != catalog_unit[identity_field]
            ):
                raise ValueError("retrieval_hit_catalog_identity_mismatch")
        for fact_field in (
            "body_text", "title_path", "clause_path", "source_refs", "page_numbers", "security",
        ):
            if (
                hit.get(fact_field) is not None
                and catalog_unit.get(fact_field) is not None
                and hit[fact_field] != catalog_unit[fact_field]
            ):
                raise ValueError(f"retrieval_hit_catalog_payload_mismatch:{fact_field}")
        if (
            hit.get("text") is not None
            and catalog_unit.get("embedding_text") is not None
            and hit["text"] != catalog_unit["embedding_text"]
        ):
            raise ValueError("retrieval_hit_catalog_payload_mismatch:embedding_text")
        # 目录字段覆盖同名命中字段；_retrieval_audit 仍保留 dense／BM25／RRF／重排轨迹。
        hit = {**hit, **catalog_unit}
        if "record_type" not in hit and catalog_unit.get("schema_version") == "retrieval-asset-search.v1":
            hit["record_type"] = "asset"
        if "record_type" not in hit and catalog_unit.get("schema_version") == "retrieval-table-row.v1":
            hit["record_type"] = "table_row"
        document_id = hit.get("document_id")
        if not isinstance(document_id, str) or not document_id:
            return None, "document_id_missing"
        refs = hit.get("source_refs")
        if not isinstance(refs, list) or not refs or any(not isinstance(ref, dict) for ref in refs):
            return None, "source_refs_missing"
        if not any(ref.get("block_id") or ref.get("source_block_id") for ref in refs):
            return None, "source_block_missing"
        pages = hit.get("page_numbers")
        if not isinstance(pages, list):
            return None, "page_numbers_invalid"
        if not pages and not any(ref.get("page_number") is not None for ref in refs):
            return None, "source_page_missing"
        is_asset = hit.get("record_type") == "asset"
        is_table_row = hit.get("record_type") == "table_row"
        is_fact = source == "facts"
        is_asset_inventory = False
        if is_fact:
            if (
                hit.get("fact_id") != unit_id
                or not isinstance(hit.get("source_unit_id"), str)
                or not hit.get("source_unit_id")
                or hit.get("derivation") != "derived_fact_text_not_original_body"
            ):
                return None, "fact_source_binding_missing"
            declared_units = hit.get("source_unit_ids")
            if declared_units is not None and (
                not isinstance(declared_units, list) or not declared_units
                or any(not isinstance(item, str) or not item for item in declared_units)
                or hit.get("source_unit_id") not in declared_units
            ):
                return None, "fact_source_unit_ids_invalid"
            declared_hashes = hit.get("source_unit_content_hashes")
            if declared_hashes is not None:
                if (
                    not isinstance(declared_hashes, dict)
                    or any(
                        not isinstance(key, str) or not isinstance(value, str)
                        for key, value in declared_hashes.items()
                    )
                ):
                    return None, "fact_source_unit_hashes_invalid"
                if declared_hashes.get(hit.get("source_unit_id")) != hit.get("source_unit_content_hash"):
                    return None, "fact_source_unit_hash_mismatch"
            source_evidence = hit.get("source_evidence")
            source_evidence_ids = hit.get("source_evidence_ids")
            if (
                not isinstance(source_evidence, list) or not source_evidence
                or not isinstance(source_evidence_ids, list) or not source_evidence_ids
                or len(source_evidence) != len(source_evidence_ids)
            ):
                return None, "fact_source_evidence_missing"
        if is_table_row:
            # 表格行是派生视图：必须带显式来源标记与单元格结构，且不得冒充原文。
            row_text = hit.get("search_text")
            table_row = hit.get("table_row")
            if (
                not isinstance(row_text, str) or not row_text.strip()
                or hit.get("search_text_origin") != "table_row_cells"
                or hit.get("derivation") != "derived_table_row_not_original_body"
            ):
                return None, "table_row_search_text_missing"
            if not isinstance(table_row, dict) or type(table_row.get("row_index")) is not int:
                return None, "table_row_structure_missing"
            cells = table_row.get("cells")
            if not isinstance(cells, list) or not cells or any(
                not isinstance(cell, dict) for cell in cells
            ):
                return None, "table_row_cells_missing"
            text = row_text.strip()
            body = ""
        elif is_asset:
            caption = hit.get("search_text")
            assets = hit.get("asset_refs")
            origin = hit.get("search_text_origin")
            if origin not in {"explicit_caption", "asset_inventory"}:
                return None, "asset_search_text_origin_invalid"
            if not isinstance(caption, str) or not caption.strip():
                return None, "asset_search_text_missing"
            if not isinstance(assets, list) or not any(
                isinstance(ref, dict) and isinstance(ref.get("file"), dict)
                and ref["file"].get("path") and ref["file"].get("sha256")
                for ref in assets
            ):
                return None, "asset_materialized_file_missing"
            text = caption.strip()
            is_asset_inventory = origin == "asset_inventory"
            # 资产清单是派生视图，不带原文正文，避免被当成逐字引用。
            body = "" if is_asset_inventory else hit.get("body_text", "")
            if not isinstance(body, str):
                return None, "asset_body_text_invalid"
        else:
            body = hit.get("body_text")
            if not isinstance(body, str) or not body.strip():
                return None, "body_text_missing"
            text = body
            if not hit.get("parent_id"):
                return None, "parent_id_missing"
        evidence = {
            "evidence_id": _evidence_id(self.index_ids[source], hit, text),
            "document_id": document_id,
            "unit_id": unit_id,
            "source_unit_id": hit.get("source_unit_id", unit_id),
            "parent_id": hit.get("parent_id"),
            "evidence_source": source,
            "record_type": (
                "asset" if is_asset
                else ("table_row" if is_table_row else ("fact" if is_fact else "text"))
            ),
            "evidence_origin": (
                "derived_fact_text" if is_fact
                else (
                    "derived_table_row_text" if is_table_row
                    else (
                        "derived_asset_inventory_text" if is_asset_inventory
                        else "original_document_text"
                    )
                )
            ),
            "body_text": body,
            "context_prefix": hit.get("context_prefix", ""),
            "title_path": deepcopy(hit.get("title_path") or []),
            "clause_path": deepcopy(hit.get("clause_path") or []),
            "page_numbers": deepcopy(pages),
            "source_refs": deepcopy(refs),
            "quality_status": hit.get("quality_status", "unknown"),
            "content_hash": hit.get("content_hash"),
            "asset_refs": deepcopy(hit.get("asset_refs") or []),
            "search_text": hit.get("search_text") if is_asset else None,
            "search_text_origin": hit.get("search_text_origin") if is_asset else None,
            "search_text_sources": deepcopy(hit.get("search_text_sources") or []) if is_asset else [],
            "derivation": (
                hit.get("derivation")
                if (is_fact or is_table_row or is_asset_inventory) else None
            ),
            "table_row": deepcopy(hit.get("table_row")) if is_table_row else None,
            "source_evidence_ids": deepcopy(hit.get("source_evidence_ids") or []) if is_fact else [],
            "source_unit_ids": (
                deepcopy(hit.get("source_unit_ids") or [hit.get("source_unit_id")])
                if is_fact else []
            ),
            "source_evidence": deepcopy(hit.get("source_evidence") or []) if is_fact else [],
            "extractor_id": hit.get("extractor_id") if is_fact else None,
            "profile_id": hit.get("profile_id") if is_fact else None,
            # 事实字段随证据保留，供冲突检测与后续对象／字段匹配使用。
            "fact_type": hit.get("fact_type") if is_fact else None,
            "subject": hit.get("subject") if is_fact else None,
            "predicate": hit.get("predicate") if is_fact else None,
            "object_text": hit.get("object_text") if is_fact else None,
            "value_raw": hit.get("value_raw") if is_fact else None,
            "value_normalized": deepcopy(hit.get("value_normalized")) if is_fact else None,
            "value_unit": hit.get("value_unit") if is_fact else None,
            "qualifiers": deepcopy(hit.get("qualifiers") or []) if is_fact else [],
            "retrieval": _retrieval_audit(hit),
            "security_checked": True,
            "source_verified": True,
        }
        if not isinstance(evidence["context_prefix"], str):
            return None, "context_prefix_invalid"
        return evidence, None

    @staticmethod
    def _covered(group: Mapping[str, Any], evidence: Iterable[Mapping[str, Any]]) -> bool:
        # 扩展上下文是补充材料，不参与覆盖计数：否则整节全文一进来就"覆盖"了。
        rows = [
            row for row in evidence
            if row.get("derivation") not in {
                "expanded_parent_context", "page_neighbor_expansion",
            }
        ]
        documents = {row["document_id"] for row in rows}
        return (
            len(_logical_keys(rows)) >= group["min_evidence_count"]
            and len(documents) >= group["min_document_count"]
        )

    def _record_allowed(
        self, plan: Mapping[str, Any], group: Mapping[str, Any], principals: set[str],
        record: Mapping[str, Any],
    ) -> bool:
        """扩展记录必须过与检索候选同一套门禁：文档范围、章节范围、质量、权限。"""
        document_id = record.get("document_id")
        if plan["document_ids"] and document_id not in set(plan["document_ids"]):
            return False
        if group["document_ids"] and document_id not in set(group["document_ids"]):
            return False
        if record.get("quality_status", "unknown") not in self.accepted_quality_statuses:
            return False
        security = record.get("security")
        if not isinstance(security, Mapping):
            return False
        allowed = security.get("allowed_principals")
        if not isinstance(allowed, list) or not principals.intersection(allowed):
            return False
        scope_paths = self._scope_paths(plan, group) if self.routing_chapter_scope else []
        if scope_paths and not self._matches_scope(record.get("title_path"), scope_paths):
            return False
        return True

    def _sibling_index(self, source: str) -> dict[str, list[str]]:
        cached = self._sibling_cache.get(source)
        if cached is not None:
            return cached
        session = self.sessions[source]
        parents = getattr(session, "parents_by_id", {}) or {}
        by_parent: dict[str, list[str]] = {}
        for unit_id, unit in session.units_by_id.items():
            parent_id = unit.get("parent_id")
            if isinstance(parent_id, str) and parent_id:
                by_parent.setdefault(parent_id, []).append(unit_id)
        for parent_id, ids in by_parent.items():
            declared = (parents.get(parent_id) or {}).get("child_ids")
            if isinstance(declared, list) and set(declared) == set(ids):
                order = {value: index for index, value in enumerate(declared)}
                ids.sort(key=lambda value: (order.get(value, len(order)), value))
            else:
                ids.sort()
        self._sibling_cache[source] = by_parent
        return by_parent

    def _needs_expansion(self, source: str, unit_id: str) -> bool:
        """原子单元（表格、列表项、条款、资产、派生视图）本来就不会被切断，不扩展。"""
        unit = self.sessions[source].units_by_id.get(unit_id)
        if not isinstance(unit, Mapping):
            return False
        if unit.get("schema_version") != "retrieval-unit.v1":
            return False
        reasons = unit.get("split_reasons") or []
        atomic = {"atomic_structural_unit", "atomic_list_item", "atomic_ir_block"}
        return not any(reason in atomic for reason in reasons if isinstance(reason, str))

    def _inventory_unit_ids(self, source: str) -> set[str]:
        """派生资产清单记录的 unit_id 集合（按来源缓存）。"""
        cached = self._inventory_cache.get(source)
        if cached is not None:
            return cached
        ids = {
            unit_id for unit_id, unit in self.sessions[source].units_by_id.items()
            if isinstance(unit, Mapping)
            and unit.get("search_text_origin") == "asset_inventory"
        }
        self._inventory_cache[source] = ids
        return ids

    @staticmethod
    def _full_scan_query(query: str) -> bool:
        """计数或资产枚举类问题走确定性全量枚举通道。"""
        if not isinstance(query, str) or not query.strip():
            return False
        return inventory_query(query)

    def _full_scan_ids(
        self, source: str, allowed: set[str], query: str,
    ) -> tuple[list[str], bool]:
        """返回 (确定性顺序的待枚举 unit_id 列表, 是否因上限被截断)。

        - 资产计数/枚举：枚举全部 asset_inventory 记录（每个视觉块恰好一条），
          以及正文含视觉块（图/表/图内 OCR 文本）的检索单元；
        - 其他计数：按 parent 分组取每节一个代表单元（最小 unit_id），
          让模型看到所有章节标题与内容概览，而不是 top_k 里的零散片段。
        全部按 (document_id, 首个页码, 首个 block_id, unit_id) 排序，结果可复现。
        """
        catalog = self.sessions[source].units_by_id
        visual_query = bool(_ASSET_QUERY.search(query))
        inventory_ids: list[str] = []
        visual_unit_ids: list[str] = []
        section_first: dict[str, tuple[str, str]] = {}
        for unit_id in allowed:
            unit = catalog.get(unit_id)
            if not isinstance(unit, Mapping):
                continue
            schema = unit.get("schema_version")
            if schema == "retrieval-asset-search.v1":
                if unit.get("search_text_origin") == "asset_inventory":
                    inventory_ids.append(unit_id)
                continue
            if schema != "retrieval-unit.v1":
                continue
            kinds = unit.get("content_kinds")
            kind_set = {
                str(kind).lower() for kind in kinds
            } if isinstance(kinds, list) else set()
            if kind_set & _VISUAL_CONTENT_KINDS:
                visual_unit_ids.append(unit_id)
                continue
            parent_id = unit.get("parent_id")
            if isinstance(parent_id, str) and parent_id:
                current = section_first.get(parent_id)
                if current is None or unit_id < current[0]:
                    section_first[parent_id] = (unit_id, unit_id)

        def sort_key(unit_id: str) -> tuple:
            unit = catalog.get(unit_id) or {}
            pages = unit.get("page_numbers")
            first_page = (
                min((page for page in pages if type(page) is int), default=10**9)
                if isinstance(pages, list) else 10**9
            )
            refs = unit.get("source_refs")
            block_id = ""
            if isinstance(refs, list) and refs and isinstance(refs[0], Mapping):
                block_id = str(refs[0].get("block_id") or refs[0].get("source_block_id") or "")
            return (str(unit.get("document_id") or ""), first_page, block_id, unit_id)

        if visual_query:
            selected = sorted(set(inventory_ids), key=sort_key) + sorted(
                set(visual_unit_ids), key=sort_key,
            )
        else:
            selected = sorted(
                (item[1] for item in section_first.values()), key=sort_key,
            )
        truncated = len(selected) > self.full_scan_max_records
        return selected[: self.full_scan_max_records], truncated

    def _full_scan_kind(self, source: str, unit_id: str) -> str:
        """全量记录的呈现层级：资产清单（紧凑）→ 普通检索命中 → 其他全量单元。"""
        unit = self.sessions[source].units_by_id.get(unit_id)
        if not isinstance(unit, Mapping):
            return "unknown"
        if unit.get("schema_version") == "retrieval-asset-search.v1":
            return "asset_inventory"
        kinds = unit.get("content_kinds")
        kind_set = {str(kind).lower() for kind in kinds} if isinstance(kinds, list) else set()
        if kind_set & _VISUAL_CONTENT_KINDS:
            return "visual_unit"
        return "section_unit"

    @staticmethod
    def _evidence_priority(row: Mapping[str, Any]) -> tuple[int, int, str]:
        """上下文预算分配顺序：资产清单 → 视觉全量单元 → 正常检索命中 → 章节全量单元。

        视觉计数题（图表/照片）的完整答案在视觉全量单元里，必须优先于普通 BM25 片段；
        非视觉计数题不抢在 BM25 命中之前，避免早期章节把真正相关的证据挤出预算；
        资产清单（每条约 50–80 字）永远最先完整保留，否则计数题无法统计。
        """
        retrieval = row.get("retrieval") if isinstance(row.get("retrieval"), Mapping) else {}
        unit_id = str(row.get("unit_id") or "")
        if retrieval.get("mode") == "opened":
            # 复核器点名打开的图块正文：与视觉全量单元同级，排在 BM25 命中之前。
            return (1, 0, unit_id)
        if retrieval.get("mode") == "full_scan":
            kind = retrieval.get("full_scan_kind")
            tier = {"asset_inventory": 0, "visual_unit": 1}.get(kind, 3)
            return (tier, retrieval.get("full_scan_rank", 10**12), unit_id)
        return (2, retrieval.get("rank", 10**12), unit_id)

    @staticmethod
    def _content_first_evidence_priority(row: Mapping[str, Any]) -> tuple[int, int, str]:
        """content_first 池顺序：正常检索正文/表格行 → 视觉与章节全量正文 → 资产清单卡片。

        资产清单卡片只是“页码＋类型＋题注”的索引代理，不允许排在含答案正文的语义命中之前；
        卡片仍排在最后保留，供真正的计数/枚举题按需补位或走视图层独立清单池。
        """
        retrieval = row.get("retrieval") if isinstance(row.get("retrieval"), Mapping) else {}
        unit_id = str(row.get("unit_id") or "")
        if is_asset_card_row(row):
            return (3, retrieval.get("full_scan_rank", 10**12), unit_id)
        if retrieval.get("mode") == "full_scan":
            tier = 1
            return (tier, retrieval.get("full_scan_rank", 10**12), unit_id)
        rank = retrieval.get("rank")
        return (0, rank if type(rank) is int else 10**12, unit_id)

    def _linked_visual_unit_ids(self, source: str, row: Mapping[str, Any]) -> list[str]:
        """把一条资产证据解析到它对应的图块正文单元 id（不猜，找不到返回空）。

        资产清单记录的 unit_id 形如 <unit>:assets:inventory，图块正文单元是去掉
        `:inventory` 与 `:assets` 后的 retrieval-unit.v1；对不上时按 source_refs 的
        block_id 在目录里找含该块的视觉单元兜底。"""
        unit_id = row.get("unit_id")
        if not isinstance(unit_id, str) or not unit_id:
            return []
        catalog = self.sessions[source].units_by_id
        base = unit_id
        while True:
            if base.endswith(":inventory"):
                base = base[: -len(":inventory")]
            elif base.endswith(":assets"):
                base = base[: -len(":assets")]
            else:
                break
        document_id = row.get("document_id")
        candidate = catalog.get(base)
        if (
            base != unit_id and isinstance(candidate, Mapping)
            and candidate.get("schema_version") == "retrieval-unit.v1"
            and candidate.get("document_id") == document_id
        ):
            return [base]
        block_ids = {
            ref.get("block_id") for ref in (row.get("source_refs") or [])
            if isinstance(ref, Mapping) and ref.get("block_id")
        }
        if not block_ids:
            return []
        for other_id, unit in catalog.items():
            if not isinstance(unit, Mapping):
                continue
            if unit.get("schema_version") != "retrieval-unit.v1":
                continue
            if unit.get("document_id") != document_id:
                continue
            kinds = {str(kind).lower() for kind in (unit.get("content_kinds") or [])}
            if not kinds & _VISUAL_CONTENT_KINDS:
                continue
            refs = unit.get("source_refs") or []
            if any(isinstance(ref, Mapping) and ref.get("block_id") in block_ids for ref in refs):
                return [str(other_id)]
        return []

    def _inject_opened_evidence(
        self, plan: Mapping[str, Any], groups: list[dict[str, Any]],
        states: dict[str, dict[str, Any]], decisions: Mapping[str, dict[str, Any]],
        caller: set[str], open_evidence: Iterable[Mapping[str, Any]],
    ) -> None:
        """复核器点名打开的资产记录 → 注入其关联图块正文单元（不过 BM25）。

        目标单元仍要过与检索候选同一套门禁（权限、质量、文档与章节范围）；不通过的
        静默跳过（不扩大权限，也不伪造原文）。打开的证据 retrieval.mode=opened，
        在预算分配里按视觉单元优先级保留。"""
        rows = [row for row in (open_evidence or ()) if isinstance(row, Mapping)]
        if not rows:
            return
        source = "knowledge_units"
        target_groups = [
            group for group in groups
            if decisions.get(group["group_id"], {}).get("source") == source
        ]
        if not target_groups:
            return
        allowed_by_group = {
            group["group_id"]: self._eligible_ids(plan, group, caller, source, scoped=True)
            for group in target_groups
        }
        for row in rows:
            if row.get("record_type") != "asset":
                continue
            for unit_id in self._linked_visual_unit_ids(source, row):
                for group in target_groups:
                    allowed = allowed_by_group[group["group_id"]]
                    if unit_id not in allowed:
                        continue
                    hit = {
                        "unit_id": unit_id, "mode": "opened",
                        "opened_from": row.get("evidence_id"),
                    }
                    evidence, rejection = self._accept(hit, allowed, source)
                    if rejection is not None or evidence is None:
                        continue
                    state = states[group["group_id"]]
                    if evidence["evidence_id"] not in state["evidence"]:
                        state["evidence"][evidence["evidence_id"]] = evidence
                    break

    def _unit_pages(self, source: str, unit_id: str) -> set[int]:
        unit = self.sessions[source].units_by_id.get(unit_id)
        if not isinstance(unit, Mapping):
            return set()
        pages = unit.get("page_numbers")
        if not isinstance(pages, list):
            return set()
        return {page for page in pages if type(page) is int}

    def _page_hint_matches(self, source: str, unit_id: str, hints: Sequence[int]) -> bool:
        """页码线索同时按物理页与印刷页码匹配。

        题面的 "page 9" 常是印刷页码（前置封面/目录页导致偏移），而索引 page_numbers
        是物理页。偏移缺失时退化为只比物理页，行为与以前一致。
        """
        pages = self._unit_pages(source, unit_id)
        if not pages:
            return False
        wanted = set(hints)
        if pages & wanted:
            return True
        unit = self.sessions[source].units_by_id.get(unit_id)
        document_id = unit.get("document_id") if isinstance(unit, Mapping) else None
        offset = self.page_number_offsets.get(source, {}).get(document_id)
        if type(offset) is not int:
            return False
        # 印刷页码 = 物理页 + offset  =>  物理页 = 印刷页码 - offset
        return bool(pages & {hint - offset for hint in wanted if hint - offset >= 1})

    def _page_direct_unit_ids(
        self, source: str, allowed: set[str], target_pages: set[int], *,
        offset_hints: Sequence[int] | None = None, include_front_window: bool = False,
    ) -> list[str]:
        """返回页码直取的非资产检索单元（按页分桶轮转，避免低页码单页吃光配额）。

        优先级桶：
        1. target_pages：题面原样页码对应的物理页（含序数 second page -> 物理页 2）；
        2. offset_hints 按每个单元自身文档的 offset 换算出的物理页（绝不借用索引里其他文档的偏移）；
        3. include_front_window 时的物理前 4 页窗口（封面/前置页兜底，排在显式目标页之后）。
        每个桶内按页轮转取单元，保证多目标页时每页都能分到名额而不是页码最小的一页独占。
        走 allowed（已授权组候选）且只取 retrieval-unit.v1 正文单元，后续仍逐一过 _accept 权限/质量门禁。
        """
        catalog = self.sessions[source].units_by_id
        offsets_by_doc = self.page_number_offsets.get(source, {})

        primary_pages = {p for p in target_pages if type(p) is int and p >= 1}
        offset_hint_values = (
            {h for h in offset_hints if type(h) is int and h >= 1}
            if offset_hints is not None else set()
        )
        front_pages = ({1, 2, 3, 4} if include_front_window else set()) - primary_pages

        primary_buckets: dict[int, list[str]] = {}
        offset_buckets: dict[int, list[str]] = {}
        front_buckets: dict[int, list[str]] = {}

        for uid in sorted(allowed):
            unit = catalog.get(uid)
            if not isinstance(unit, Mapping) or unit.get("schema_version") != "retrieval-unit.v1":
                continue
            pages = self._unit_pages(source, uid)
            if not pages:
                continue
            for p in sorted(pages & primary_pages):
                primary_buckets.setdefault(p, []).append(uid)

            doc_id = unit.get("document_id")
            off = offsets_by_doc.get(doc_id)
            if offset_hint_values and type(off) is int and off != 0:
                doc_offset_pages = {
                    h - off for h in offset_hint_values if h - off >= 1
                } - primary_pages
                for p in sorted(pages & doc_offset_pages):
                    offset_buckets.setdefault(p, []).append(uid)

            for p in sorted(pages & front_pages):
                front_buckets.setdefault(p, []).append(uid)

        # 把三类页合并成统一优先级页序（原页 -> 本文档偏移页 -> 前置窗口页），跨页统一轮转取单元，
        # 避免某一桶（如原页 9 有 30 条正文）把 page_direct_max_units 独占、偏移目标页分到 0 条。
        ordered_pages: list[int] = []
        for page_group in (sorted(primary_buckets), sorted(offset_buckets), sorted(front_buckets)):
            for p in page_group:
                if p not in ordered_pages:
                    ordered_pages.append(p)
        merged_buckets: dict[int, list[str]] = {}
        for p in ordered_pages:
            seen_on_page: set[str] = set()
            items: list[str] = []
            for bucket in (primary_buckets, offset_buckets, front_buckets):
                for uid in bucket.get(p, []):
                    if uid not in seen_on_page:
                        seen_on_page.add(uid)
                        items.append(uid)
            merged_buckets[p] = items

        max_len = max((len(items) for items in merged_buckets.values()), default=0)
        result: list[str] = []
        for idx in range(max_len):
            for p in ordered_pages:
                items = merged_buckets[p]
                if idx < len(items):
                    result.append(items[idx])
                    if len(result) >= self.page_direct_max_units:
                        return result
        return result

    def _table_family_ids(self, source: str, hit: Mapping[str, Any]) -> list[str]:
        """同一张表的全部行记录 + 承载该表的父单元。

        只命中表头行时，模型看不到数据行就无法做最值/求和这类整表比较；
        行记录与父单元仍要过同一套门禁（权限、质量、文档与章节范围）。
        """
        unit_id = hit.get("unit_id")
        catalog = self.sessions[source].units_by_id
        record = catalog.get(unit_id) if isinstance(unit_id, str) else None
        if not isinstance(record, Mapping) or record.get("schema_version") != "retrieval-table-row.v1":
            return []
        source_unit_id = record.get("source_unit_id")
        block_id = record.get("source_block_id")
        if not isinstance(source_unit_id, str) or not source_unit_id:
            return []
        ids: list[str] = []
        for other_id, other in catalog.items():
            if other.get("schema_version") != "retrieval-table-row.v1":
                continue
            if other.get("source_unit_id") != source_unit_id:
                continue
            if block_id is not None and other.get("source_block_id") != block_id:
                continue
            ids.append(other_id)
        ids = sorted(set(ids))[: self.table_family_max_rows]
        if source_unit_id in catalog:
            ids.append(source_unit_id)
        return ids

    def _expansion_candidates(
        self, plan: Mapping[str, Any], group: Mapping[str, Any], principals: set[str],
        evidence: Mapping[str, Any],
    ) -> list[tuple[str, Mapping[str, Any]]]:
        source = evidence.get("evidence_source")
        session = self.sessions.get(source)
        if session is None or not self._needs_expansion(source, evidence.get("unit_id", "")):
            return []
        parent_id = evidence.get("parent_id")
        if not isinstance(parent_id, str) or not parent_id:
            return []
        candidates: list[tuple[str, Mapping[str, Any]]] = []
        siblings = self._sibling_index(source).get(parent_id, [])
        if evidence["unit_id"] in siblings:
            position = siblings.index(evidence["unit_id"])
            for offset in range(1, self.routing_expansion_neighbors + 1):
                for index in (position - offset, position + offset):
                    if 0 <= index < len(siblings):
                        unit = session.units_by_id.get(siblings[index])
                        if isinstance(unit, Mapping) and self._record_allowed(
                            plan, group, principals, unit,
                        ):
                            candidates.append(("sibling", unit))
        parent = (getattr(session, "parents_by_id", {}) or {}).get(parent_id)
        if isinstance(parent, Mapping) and self._record_allowed(plan, group, principals, parent):
            candidates.append(("parent", parent))
        return candidates

    def _expanded_evidence(
        self, source: str, kind: str, record: Mapping[str, Any], origin: Mapping[str, Any],
    ) -> dict[str, Any] | None:
        body = record.get("body_text")
        if not isinstance(body, str) or not body.strip():
            return None
        refs = record.get("source_refs")
        pages = record.get("page_numbers")
        if not isinstance(refs, list) or not refs or not isinstance(pages, list):
            return None
        text = body
        unit_id = record.get("parent_id") if kind == "parent" else record.get("unit_id")
        if not isinstance(unit_id, str) or not unit_id:
            return None
        return {
            "evidence_id": _evidence_id(self.index_ids[source], {"unit_id": unit_id, "document_id": record.get("document_id")}, text),
            "document_id": record.get("document_id"),
            "unit_id": unit_id,
            "source_unit_id": unit_id,
            "parent_id": record.get("parent_id"),
            "evidence_source": source,
            "record_type": "text",
            "evidence_origin": "original_document_text",
            "body_text": body,
            "context_prefix": record.get("context_prefix", ""),
            "title_path": deepcopy(record.get("title_path") or []),
            "clause_path": deepcopy(record.get("clause_path") or []),
            "page_numbers": deepcopy(pages),
            "source_refs": deepcopy(refs),
            "quality_status": record.get("quality_status", "unknown"),
            "content_hash": record.get("content_hash"),
            "asset_refs": [],
            "search_text": None,
            "search_text_origin": None,
            "search_text_sources": [],
            "derivation": "expanded_parent_context",
            "expansion_kind": kind,
            "expanded_from": [origin["evidence_id"]],
            "table_row": None,
            "source_evidence_ids": [],
            "source_evidence": [],
            "source_unit_ids": [],
            "extractor_id": None,
            "profile_id": None,
            "fact_type": None, "subject": None, "predicate": None, "object_text": None,
            "value_raw": None, "value_normalized": None, "value_unit": None, "qualifiers": [],
            # 扩展材料没有检索排名，统一排在原始证据之后。
            "retrieval": {"mode": "expansion", "rank": 10**12},
            "security_checked": True,
            "source_verified": True,
        }

    @staticmethod
    def _ordered_groups(groups: list[dict[str, Any]]) -> list[dict[str, Any]]:
        by_id = {group["group_id"]: group for group in groups}
        ordered, visited = [], set()

        def visit(group_id: str) -> None:
            if group_id in visited:
                return
            for dependency in by_id[group_id]["depends_on"]:
                visit(dependency)
            visited.add(group_id)
            ordered.append(by_id[group_id])

        for group in groups:
            visit(group["group_id"])
        return ordered

    def _decide(
        self, plan: Mapping[str, Any], group: Mapping[str, Any], resolved: Mapping[str, str],
    ) -> dict[str, Any]:
        """决定该组的首选来源与是否允许回退；硬约束不随配置改变。"""
        task_type = plan["task_type"]
        requested = group.get("evidence_source", "auto")
        mode = self.routing_mode
        if mode == "always_units":
            primary, reason = "knowledge_units", "routing_mode_always_units"
        elif mode == "always_facts":
            primary, reason = "facts", "routing_mode_always_facts"
        elif mode == "random":
            digest = hashlib.sha256(
                f"{self.routing_seed}:{group['group_id']}".encode("utf-8")
            ).hexdigest()
            primary = "facts" if int(digest[:8], 16) % 2 else "knowledge_units"
            reason = "routing_mode_random"
        elif requested in SESSION_SOURCES:
            primary, reason = requested, "explicit_group_evidence_source"
        else:
            entry = _ROUTE_TABLE.get(task_type, ("knowledge_units", False))
            if entry[0] is None:
                dependency = next(
                    (resolved[item] for item in group["depends_on"] if item in resolved), None,
                )
                primary = dependency or "knowledge_units"
                reason = (
                    "inherited_from_dependency" if dependency
                    else "multi_hop_without_resolved_dependency"
                )
            else:
                primary, reason = entry[0], f"task_type_route:{task_type}"
        if task_type == "table" and primary == "facts":
            primary = "knowledge_units"
            reason += ";hard_constraint_table_requires_knowledge_units"
        if primary not in self.sessions:
            available = (
                "knowledge_units" if "knowledge_units" in self.sessions
                else next(iter(self.sessions))
            )
            reason += f";source_unavailable_use:{available}"
            primary = available
        fallback = None
        if (
            mode == "routed" and self.routing_allow_fallback
            and primary == "facts" and requested != "facts"
            and task_type in {"simple_fact", "exact_field"}
            and "knowledge_units" in self.sessions
        ):
            fallback = "knowledge_units"
        return {
            "source": primary, "fallback": fallback, "reason": reason,
            "fallback_used": False, "fallback_reason": None,
        }

    def build_task_context(
        self, plan: Mapping[str, Any], *, principals: Iterable[str],
        open_evidence: Iterable[Mapping[str, Any]] = (),
        question: str | None = None,
    ) -> dict[str, Any]:
        plan = validate_query_plan(plan)
        if question is not None and (not isinstance(question, str) or not question.strip()):
            raise ValueError("task_context_question_must_be_nonempty_string")
        if isinstance(principals, (str, bytes)):
            raise ValueError("caller_principals_requires_string_iterable_not_single_string")
        caller = {value.strip() for value in principals if isinstance(value, str) and value.strip()}
        groups = self._ordered_groups(plan["evidence_groups"])
        states = {
            group["group_id"]: {
                "evidence": {}, "attempts": [], "rejected": Counter(),
                "refill_rounds": 0, "dependency_blocked": False,
                "eligible_counts": {}, "unscoped_eligible": {}, "sources_used": [],
                "scope_paths": [], "scope_fallback_used": False,
                "scope_fallback_reason": None,
                "page_hints": None, "page_filter_applied": False,
                "page_filter_fallback_used": False,
            }
            for group in groups
        }
        decisions: dict[str, dict[str, Any]] = {}
        if not caller:
            return self._context(plan, groups, states, decisions, status="forbidden")
        enum_boost_active = bool(
            self.retrieval_enumeration_boost
            and ledger_question_intent(
                question if isinstance(question, str) and question.strip() else str(plan.get("query") or "")
            ) is not None
        )

        def execute(
            group: dict[str, Any], source: str, round_no: int, queries: list[str],
            candidate_k: int, scoped: bool = True, page_filter: bool = True,
        ) -> None:
            state = states[group["group_id"]]
            if any(not self._covered(
                next(item for item in groups if item["group_id"] == dependency),
                states[dependency]["evidence"].values(),
            ) for dependency in group["depends_on"]):
                state["dependency_blocked"] = True
                return
            state["dependency_blocked"] = False
            scope_paths = self._scope_paths(plan, group) if self.routing_chapter_scope else []
            if scope_paths:
                state["scope_paths"] = scope_paths
                state["unscoped_eligible"][source] = len(
                    self._eligible_ids(plan, group, caller, source, scoped=False)
                )
            allowed = self._eligible_ids(plan, group, caller, source, scoped=scoped)
            state["eligible_counts"][(source, scoped)] = len(allowed)
            if not allowed:
                return
            for query in queries:
                use_soft_page = self.page_hint_mode == "soft_union"
                hints = (
                    parse_page_hints_extended(query, include_ordinals=use_soft_page)
                    if (self.page_hint_filter and page_filter) else None
                )
                query_allowed = allowed
                soft_direct_pages: set[int] = set()
                soft_offset_hints: list[int] = []
                soft_front_window = False
                if hints and use_soft_page:
                    # soft_union：页码只做“直接页单元注入 + 记录线索”，绝不用 filtered 缩小语义检索集合，
                    # 避免题面 “map on Page 3” 把位于第 17 页的人口表/其他页证据硬排除。
                    # 注意：印刷页偏移换算在 _page_direct_unit_ids 内按单元所属文档自身的 offset 逐个计算，
                    # 不能拿全索引所有文档的 offset 混在一起换算（否则 page 17 会被算进别人的第 5 页）。
                    state["page_hints"] = hints
                    soft_direct_pages = {h for h in hints if h >= 1}
                    soft_offset_hints = parse_page_hints(query) or []
                    soft_front_window = min(hints) <= 4 or cover_intent(query)
                elif hints:
                    filtered = {
                        unit_id for unit_id in allowed
                        if self._page_hint_matches(source, unit_id, hints)
                    }
                    if filtered:
                        query_allowed = filtered
                        state["page_hints"] = hints
                        state["page_filter_applied"] = True
                inventory_allowed = self.asset_inventory_scope == "always" or (
                    self.asset_inventory_scope == "counting_only" and inventory_query(query)
                )
                if not inventory_allowed:
                    inventory_ids = self._inventory_unit_ids(source)
                    if inventory_ids:
                        narrowed = {
                            unit_id for unit_id in query_allowed
                            if unit_id not in inventory_ids
                        }
                        # 全是清单记录时保留原候选，避免把唯一可用证据过滤掉。
                        if narrowed:
                            query_allowed = narrowed
                hits = self._search(
                    query, limits=plan["limits"], allowed=query_allowed,
                    candidate_k=candidate_k, source=source,
                    fill_budget=enum_boost_active,
                )
                before = len(state["evidence"])
                processed_unit_ids: set[str] = set()
                for hit in hits:
                    evidence, rejection = self._accept(hit, allowed, source)
                    processed_unit_ids.add(hit.get("unit_id"))
                    if rejection is not None:
                        state["rejected"][rejection] += 1
                        continue
                    if evidence["unit_id"] not in {
                        item["unit_id"] for item in state["evidence"].values()
                    }:
                        state["evidence"][evidence["evidence_id"]] = evidence
                    if not self.table_family_expansion or evidence.get("record_type") != "table_row":
                        continue
                    # 命中表头行时把同表行与父单元一并纳入，避免只看到表头。
                    for family_id in self._table_family_ids(source, hit):
                        if family_id in processed_unit_ids or family_id not in allowed:
                            continue
                        processed_unit_ids.add(family_id)
                        family_evidence, family_rejection = self._accept(
                            {"unit_id": family_id}, allowed, source,
                        )
                        if family_rejection is not None:
                            state["rejected"][family_rejection] += 1
                            continue
                        if family_evidence["unit_id"] not in {
                            item["unit_id"] for item in state["evidence"].values()
                        }:
                            state["evidence"][family_evidence["evidence_id"]] = family_evidence
                full_scan_ids: list[str] = []
                full_scan_truncated = False
                if (
                    self.full_scan_mode != "off" and source == "knowledge_units"
                    and self._full_scan_query(query)
                ):
                    full_scan_ids, full_scan_truncated = self._full_scan_ids(
                        source, query_allowed, query,
                    )
                    full_scan_seen: set[str] = set()
                    for scan_rank, scan_id in enumerate(full_scan_ids, 1):
                        if scan_id in full_scan_seen:
                            continue
                        full_scan_seen.add(scan_id)
                        processed_unit_ids.add(scan_id)
                        scan_evidence, scan_rejection = self._accept(
                            {
                                "unit_id": scan_id, "mode": "full_scan",
                                "full_scan_rank": scan_rank,
                                "full_scan_kind": self._full_scan_kind(source, scan_id),
                                "score": 0.5,
                            },
                            allowed, source,
                        )
                        if scan_rejection is not None:
                            state["rejected"][scan_rejection] += 1
                            continue
                        # 即使某单元先被 hybrid_rrf 命中，它也属于本次全量枚举集合：统一覆写为带
                        # full_scan 标记的规范证据（state["evidence"] 以 evidence_id 为键，不产生重复行，
                        # 也不虚增 accepted_new_count），避免审稿把被 top-k 命中的清单行误判为“非全量、可能漏项”。
                        state["evidence"][scan_evidence["evidence_id"]] = scan_evidence
                page_direct_added = 0
                if use_soft_page and (soft_direct_pages or soft_front_window) and source == "knowledge_units":
                    existing_uids = {item["unit_id"] for item in state["evidence"].values()}
                    for direct_uid in self._page_direct_unit_ids(
                        source, allowed, soft_direct_pages,
                        offset_hints=soft_offset_hints,
                        include_front_window=soft_front_window,
                    ):
                        if direct_uid in processed_unit_ids or direct_uid in existing_uids:
                            continue
                        direct_ev, direct_rej = self._accept(
                            {
                                "unit_id": direct_uid, "mode": "page_direct",
                                "rank": 1, "score": 0.0,
                            },
                            allowed, source,
                        )
                        if direct_rej is not None:
                            state["rejected"][direct_rej] += 1
                            continue
                        if direct_ev["unit_id"] not in existing_uids:
                            state["evidence"][direct_ev["evidence_id"]] = direct_ev
                            existing_uids.add(direct_ev["unit_id"])
                            page_direct_added += 1

                attempt_record = {
                    "round": round_no, "source": source, "scoped": scoped,
                    "query": query, "candidate_k": candidate_k, "hit_count": len(hits),
                    "page_hints": hints, "allowed_count": len(query_allowed),
                    "asset_inventory_allowed": inventory_allowed,
                    "full_scan": {
                        "applied": bool(full_scan_ids),
                        "record_count": len(full_scan_ids),
                        "truncated": full_scan_truncated,
                    },
                    "accepted_new_count": len(state["evidence"]) - before,
                }
                if use_soft_page:
                    attempt_record["soft_page_union"] = True
                    attempt_record["page_direct_added"] = page_direct_added
                state["attempts"].append(attempt_record)
                state["refill_rounds"] = max(state["refill_rounds"], round_no)
                if source not in state["sources_used"]:
                    state["sources_used"].append(source)
                if self._covered(group, state["evidence"].values()):
                    break

        base_k = plan["limits"]["candidate_k"]
        max_refill = plan["limits"]["max_refill_rounds"]

        def required_covered() -> bool:
            return all(
                self._covered(group, states[group["group_id"]]["evidence"].values())
                for group in groups if group["required"]
            )

        # 拓扑顺序决定路由：多跳组要等前置组的来源确定后才能继承。
        resolved: dict[str, str] = {}
        for group in groups:
            decision = self._decide(plan, group, resolved)
            decisions[group["group_id"]] = decision
            resolved[group["group_id"]] = decision["source"]
            execute(group, decision["source"], 0, [group["query"]], base_k)

        for round_no in range(1, max_refill + 1):
            if required_covered():
                break
            for group in groups:
                if group["required"] and self._covered(group, states[group["group_id"]]["evidence"].values()):
                    continue
                if not group["required"]:
                    continue
                # 第 1 轮扩大同一查询候选；第 2 轮只使用计划明确给出的补检查询。
                queries = [group["query"]] if round_no == 1 else group["refill_queries"]
                if not queries:
                    continue
                execute(
                    group, decisions[group["group_id"]]["source"], round_no, queries,
                    base_k * (2 ** round_no),
                )

        # 页码线索回退：带页码过滤仍没覆盖时，退回不带过滤的检索，避免页码写错直接判无证据。
        if self.page_hint_filter:
            for group in groups:
                if not group["required"]:
                    continue
                group_id = group["group_id"]
                state = states[group_id]
                if not state["page_filter_applied"] or state["dependency_blocked"]:
                    continue
                if self._covered(group, state["evidence"].values()):
                    continue
                state["page_filter_fallback_used"] = True
                for round_no in range(0, max_refill + 1):
                    if self._covered(group, state["evidence"].values()):
                        break
                    queries = [group["query"]] if round_no <= 1 else group["refill_queries"]
                    if not queries:
                        continue
                    execute(
                        group, decisions[group_id]["source"], round_no, queries,
                        base_k * (2 ** round_no), scoped=False, page_filter=False,
                    )

        # 章节范围回退：范围把候选全排除时退回全局，只在同一来源内重试。
        for group in groups:
            if not group["required"]:
                continue
            group_id = group["group_id"]
            state, decision = states[group_id], decisions[group_id]
            if self._covered(group, state["evidence"].values()):
                continue
            if not state["scope_paths"] or not self.routing_chapter_scope_fallback:
                continue
            if state["dependency_blocked"]:
                continue
            if not state["unscoped_eligible"].get(decision["source"]):
                continue
            state["scope_fallback_used"] = True
            state["scope_fallback_reason"] = "chapter_scope_not_covered"
            for round_no in range(0, max_refill + 1):
                if self._covered(group, state["evidence"].values()):
                    break
                queries = [group["query"]] if round_no <= 1 else group["refill_queries"]
                if not queries:
                    continue
                execute(
                    group, decision["source"], round_no, queries,
                    base_k * (2 ** round_no), scoped=False,
                )

        # 回退：只对"没找到"类缺口换源，权限／质量、依赖与预算缺口不换源。
        for group in groups:
            if not group["required"]:
                continue
            group_id = group["group_id"]
            state, decision = states[group_id], decisions[group_id]
            if self._covered(group, state["evidence"].values()):
                continue
            if decision["fallback"] is None or state["dependency_blocked"]:
                continue
            primary_eligible = sum(
                value for (source, _), value in state["eligible_counts"].items()
                if source == decision["source"]
            )
            if not primary_eligible:
                continue
            decision["fallback_used"] = True
            decision["fallback_reason"] = "primary_source_not_covered"
            for round_no in range(0, max_refill + 1):
                if self._covered(group, state["evidence"].values()):
                    break
                queries = [group["query"]] if round_no <= 1 else group["refill_queries"]
                if not queries:
                    continue
                execute(
                    group, decision["fallback"], round_no, queries,
                    base_k * (2 ** round_no), scoped=False,
                )
        self._inject_opened_evidence(plan, groups, states, decisions, caller, open_evidence)
        ctx = self._context(
            plan, groups, states, decisions, principals=caller,
            original_question=question, enum_boost=enum_boost_active,
        )
        question_for_scope = (
            question if isinstance(question, str) and question.strip() else str(plan.get("query") or "")
        )
        if self.search_scope_boost:
            self._apply_search_scope_to_context(
                ctx, plan, groups, states, caller, question_for_scope,
            )
        else:
            # 回退 ac04524（v68view-scope 70.51%）原生枚举整页分支；不写 expansion["search_scope"]，
            # 使 chat.py 中所有 search_scope 读取点自然全部为空操作。
            enum_page_active = bool(
                self.enum_page_boost
                and caller
                and ctx.get("status") != "forbidden"
                and enum_page_question_intent(question_for_scope) is not None
            )
            if enum_page_active:
                payload = self._build_enum_page_payload(
                    plan, groups, states, caller, question=question_for_scope,
                )
                if payload["pages"]:
                    ctx.setdefault("expansion", {})["enum_page_boost"] = payload
        return ctx

    def _doc_main_units(self, source: str, doc_id: str) -> list[dict[str, Any]]:
        """按文档缓存 retrieval-unit.v1 主知识单元列表（纯内存只读，供章节/图表锚点定位复用）。"""
        by_doc = self._scope_doc_units_cache.get(source)
        if by_doc is None:
            by_doc = {}
            session = self.sessions.get(source)
            catalog = getattr(session, "units_by_id", {}) if session is not None else {}
            for u in catalog.values():
                if not isinstance(u, dict) or u.get("schema_version") != "retrieval-unit.v1":
                    continue
                d = u.get("document_id")
                if isinstance(d, str) and d:
                    by_doc.setdefault(d, []).append(u)
            self._scope_doc_units_cache[source] = by_doc
        return by_doc.get(doc_id, [])

    def _apply_search_scope_to_context(
        self, ctx: dict[str, Any], plan: Mapping[str, Any],
        groups: Sequence[Mapping[str, Any]], states: Mapping[str, Mapping[str, Any]],
        caller: set[str], question: str,
    ) -> None:
        """内建搜索范围交付层（无开关、0 额外 LLM、只读题面）：

        global/local/list 锚点题保持 v6.8 原有检索与整页包逻辑；只对 specific 非 list 题做
        局部锚点软优先 / 局部整页包（不硬删非锚点页基线行），无法定位锚点时回退基线。
        """
        scope_info = detect_search_scope(question)
        scope = scope_info["scope"]
        kind = scope_info["kind"]

        enum_page_active = bool(
            self.enum_page_boost
            and caller
            and ctx.get("status") != "forbidden"
            and enum_page_question_intent(question) is not None
        )

        def run_baseline_enum_page() -> None:
            if enum_page_active:
                payload = self._build_enum_page_payload(
                    plan, groups, states, caller, question=question,
                )
                if payload["pages"]:
                    ctx.setdefault("expansion", {})["enum_page_boost"] = payload

        # 1) global：零改动（不写 trace、不改视图与提示词）
        if scope == "global":
            run_baseline_enum_page()
            return

        # 2) local（无编号容器/描述性指代）：只写观测 trace，检索/装填/提示全保持基线
        if scope == "local":
            run_baseline_enum_page()
            ctx.setdefault("expansion", {})["search_scope"] = {
                "scope": scope, "kind": kind, "action": "keep_baseline",
                "scope_note": scope_info["scope_note"],
            }
            return

        # 3) specific + 显式页码
        if kind == "page_range":
            if enum_page_question_intent(question) == "list":
                run_baseline_enum_page()
                ctx.setdefault("expansion", {})["search_scope"] = {
                    "scope": scope, "kind": kind, "action": "baseline_list_page_lock",
                    "pages": list(scope_info["pages"]), "scope_note": scope_info["scope_note"],
                }
                return
            # 页码只是用来定位图/表/地图等载体（如 "map on Page 3 ... population"）时：
            # 数据可能在其它页，绝不做范围提醒或视图重排，100% 保持基线输入。
            if re.search(
                r"\b(?:map|figure|fig\.|table|chart|photo|image|picture|diagram|graph)s?\s+(?:on|in|at)\s+pages?\b",
                question, re.IGNORECASE,
            ):
                run_baseline_enum_page()
                ctx.setdefault("expansion", {})["search_scope"] = {
                    "scope": scope, "kind": kind, "action": "keep_baseline_object_locator_page",
                    "pages": list(scope_info["pages"]), "scope_note": scope_info["scope_note"],
                }
                return
            # count / 普通题：不开 40k 整页包、不硬删行、不插队挤掉基线视图行；
            # 只在审稿 ready 时把遗漏的目标页行 append-only 补到点名行之后，并给软提醒。
            offsets = self.page_number_offsets.get("knowledge_units", {})
            doc_ids = [d for d in (plan.get("document_ids") or []) if isinstance(d, str)]
            if not doc_ids:
                doc_ids = sorted({
                    r["document_id"] for r in (ctx.get("evidence") or [])
                    if isinstance(r, Mapping) and isinstance(r.get("document_id"), str)
                })
            target_phys_pages: set[int] = set()
            for p in scope_info["pages"]:
                if not doc_ids:
                    target_phys_pages.add(p)
                for d in doc_ids:
                    off = offsets.get(d, 0)
                    phys = p - (off if type(off) is int else 0)
                    if phys >= 1:
                        target_phys_pages.add(phys)
            priority_ids: list[str] = []
            for row in (ctx.get("evidence") or []):
                if not isinstance(row, Mapping):
                    continue
                pns = {pn for pn in (row.get("page_numbers") or []) if type(pn) is int}
                eid = row.get("evidence_id")
                if pns & target_phys_pages and isinstance(eid, str) and eid not in priority_ids:
                    priority_ids.append(eid)
                if len(priority_ids) >= 16:
                    break
            instruction = (
                "页码线索提醒：题面提到了页码（" + str(scope_info["scope_note"]) + "）。"
                "若本题是统计/列举这些页上的内容，请重点核对页脚/页眉标注对应页码的原文"
                "（注意印刷页码与 PDF 物理页序可能有偏移），避免把其他页的同类项误算进来；"
                "若题目还需要结合其他页的相关说明才能完整作答，可正常参考其他页证据，不要仅因跨页就拒答。"
            )
            ctx.setdefault("expansion", {})["search_scope"] = {
                "scope": scope, "kind": kind, "action": "page_range_soft_priority",
                "pages": list(scope_info["pages"]), "scope_note": scope_info["scope_note"],
                "priority_evidence_ids": priority_ids, "append_only": True,
                "instruction": instruction,
            }
            return

        # 4) specific + 编号章节/图表：list 保持基线全局枚举包；非 list 做锚点单元注入与局部整页包
        if kind not in ("section_unit", "figure_table"):
            run_baseline_enum_page()
            return
        if enum_page_question_intent(question) == "list" or not caller or ctx.get("status") == "forbidden":
            run_baseline_enum_page()
            ctx.setdefault("expansion", {})["search_scope"] = {
                "scope": scope, "kind": kind, "action": "keep_baseline_list_pack",
                "scope_note": scope_info["scope_note"],
            }
            return

        source = "knowledge_units"
        session = self.sessions.get(source)
        catalog = getattr(session, "units_by_id", {}) if session is not None else {}
        if not catalog:
            run_baseline_enum_page()
            return

        group_allowed: list[set[str]] = [
            self._eligible_ids(plan, g, caller, source, scoped=False) for g in groups
        ]
        union_allowed: set[str] = set().union(*group_allowed) if group_allowed else set()
        doc_ids = sorted({
            str(catalog[u]["document_id"])
            for u in union_allowed
            if u in catalog and isinstance(catalog[u].get("document_id"), str) and catalog[u]["document_id"]
        })

        ordered_uids: list[str] = []
        if scope_info["section_anchors"]:
            for d in doc_ids:
                loc = locate_section_anchors(self._doc_main_units(source, d), scope_info["section_anchors"])
                for uid in loc["unit_ids"]:
                    if uid not in ordered_uids:
                        ordered_uids.append(uid)
        if scope_info["figure_anchors"]:
            for d in doc_ids:
                loc = locate_figure_table_anchors(self._doc_main_units(source, d), scope_info["figure_anchors"])
                for uid in loc["unit_ids"]:
                    if uid not in ordered_uids:
                        ordered_uids.append(uid)

        pair_set: set[tuple[str, int]] = set()
        for uid in ordered_uids:
            rec = catalog.get(uid)
            if not isinstance(rec, Mapping):
                continue
            d = rec.get("document_id")
            if not isinstance(d, str):
                continue
            for p in (rec.get("page_numbers") or []):
                if type(p) is int and p > 0:
                    pair_set.add((d, p))
        anchor_pairs = sorted(pair_set)

        if not ordered_uids or not anchor_pairs:
            run_baseline_enum_page()
            ctx.setdefault("expansion", {})["search_scope"] = {
                "scope": scope, "kind": kind, "action": "fallback_baseline_anchor_unresolved",
                "fallback_reason": "anchor_not_found", "scope_note": scope_info["scope_note"],
            }
            return

        # 锚点单元软优先：已检索到的先排，未检索到且过权限/质量门禁的注入上下文（总数上限 24）
        anchor_uid_set = set(ordered_uids)
        existing_uids: set[str] = set()
        priority_eids: list[str] = []
        rows_out: list[Any] = list(ctx.get("evidence") or [])
        for row in rows_out:
            if isinstance(row, Mapping) and row.get("unit_id") in anchor_uid_set:
                existing_uids.add(row.get("unit_id"))
                eid = row.get("evidence_id")
                if isinstance(eid, str) and eid not in priority_eids:
                    priority_eids.append(eid)

        injected_count = 0
        for rank, uid in enumerate(ordered_uids, 1):
            if len(priority_eids) >= 24:
                break
            if uid in existing_uids or uid not in union_allowed:
                continue
            row, rejection = self._accept({"unit_id": uid}, union_allowed, source)
            if rejection is not None or row is None:
                continue
            ret = dict(row.get("retrieval") or {})
            ret.update({"mode": "scope_anchor_inject", "rank": rank})
            row["retrieval"] = ret
            existing_uids.add(uid)
            rows_out.append(row)
            self._last_accepted_evidence[row["evidence_id"]] = row
            if row["evidence_id"] not in priority_eids:
                priority_eids.append(row["evidence_id"])
            injected_count += 1
        if injected_count:
            ctx["evidence"] = rows_out

        action = "anchor_soft_priority_only"
        fallback_reason: str | None = None
        attach_images = False
        pack_page_keys: list[list[Any]] = []
        if len(anchor_pairs) <= 8 and self.enum_page_boost:
            payload = self._build_enum_page_payload(
                plan, groups, states, caller, question=question, restrict_pages=anchor_pairs,
            )
            if payload.get("pages"):
                ctx.setdefault("expansion", {})["enum_page_boost"] = payload
                action = "local_anchor_page_pack"
                pack_page_keys = [list(pg["page_key"]) for pg in payload["pages"][:4] if pg.get("page_key")]
                attach_images = (kind == "figure_table")
            else:
                fallback_reason = "local_page_pack_empty"
        else:
            fallback_reason = "anchor_pages_exceed_8"

        if kind == "section_unit":
            instruction = (
                "范围限定提醒：本题只问指定章节/单元（" + str(scope_info["scope_note"]) + "）内的内容。"
                "已优先放入该章节对应页及锚点证据；请只统计/依据该指定章节范围内的条目作答，"
                "不要把其他章节（Unit/Section/Chapter）或相邻页中属于其他章节的同类条目混进来。"
            )
        else:
            instruction = (
                "范围限定提醒：本题只问指定图表（" + str(scope_info["scope_note"]) + "）本身的内容。"
                "已优先放入该图表所在页及对应原图；请只针对该图表内的元素统计/作答，"
                "不要把正文其他插图、相邻图表或整页其他部分的对象算入。"
            )

        ctx.setdefault("expansion", {})["search_scope"] = {
            "scope": scope, "kind": kind, "action": action,
            "scope_note": scope_info["scope_note"],
            "anchor_unit_count": len(ordered_uids),
            "injected_unit_count": injected_count,
            "anchor_pages": sorted({p for (_, p) in anchor_pairs}),
            "priority_evidence_ids": priority_eids[:24],
            "attach_anchor_images": attach_images,
            "pack_page_keys": pack_page_keys,
            "fallback_reason": fallback_reason,
            "instruction": instruction,
        }

    def _enum_knn_unit_ids(
        self, source: str, doc_id: str, seed_unit_ids: Sequence[str], limit: int = 240,
    ) -> list[str]:
        """用本地已存 bge-m3 向量矩阵求种子块 max-sim 近邻块；无本地向量矩阵时安全降级为空。"""
        session = self.sessions.get(source)
        embeddings = getattr(session, "embeddings", None) if session is not None else None
        emb_ids = getattr(session, "embedding_unit_ids", None) if session is not None else None
        if embeddings is None or not isinstance(emb_ids, list) or not emb_ids:
            return []
        import numpy as np

        cached = self._enum_vec_norm_cache.get(source)
        if cached is None:
            mat = np.asarray(embeddings, dtype=np.float32)
            norms = np.linalg.norm(mat, axis=1, keepdims=True) + 1e-12
            mat = mat / norms
            row_of = {uid: idx for idx, uid in enumerate(emb_ids)}
            doc_map: dict[str, list[str]] = {}
            for uid in emb_ids:
                catalog_unit = session.units_by_id.get(uid)
                if not isinstance(catalog_unit, Mapping):
                    continue
                d = catalog_unit.get("document_id")
                if isinstance(d, str):
                    doc_map.setdefault(d, []).append(uid)
            cached = (row_of, mat, doc_map)
            self._enum_vec_norm_cache[source] = cached
        row_of, mat, doc_map = cached
        doc_uids = doc_map.get(doc_id) or []
        idxs = [row_of[u] for u in seed_unit_ids if u in row_of and u in set(doc_uids)]
        if not idxs or not doc_uids:
            return []
        seed_set = set(seed_unit_ids)
        sims = mat[[row_of[u] for u in doc_uids]] @ mat[idxs].T
        max_sims = sims.max(axis=1)
        order = np.argsort(-max_sims, kind="stable")
        out: list[str] = []
        for pos in order:
            uid = doc_uids[int(pos)]
            if uid in seed_set or uid in out:
                continue
            out.append(uid)
            if len(out) >= limit:
                break
        return out

    def _build_enum_page_payload(
        self, plan: Mapping[str, Any], groups: Sequence[Mapping[str, Any]],
        states: Mapping[str, Mapping[str, Any]], caller: set[str],
        question: str = "",
        *, restrict_pages: Sequence[tuple[str, int]] | None = None,
    ) -> dict[str, Any]:
        """为枚举意图题准备整页装填的页序与候选 evidence 行（全部过权限/质量/文档门禁）。"""
        source = "knowledge_units"
        session = self.sessions.get(source)
        if session is None:
            return {"active": False, "pages": [], "extra_evidence": []}
        catalog = session.units_by_id

        group_allowed: dict[str, set[str]] = {}
        for group in groups:
            gid = group["group_id"]
            if plan.get("evidence_groups") is None:
                continue
            group_allowed[gid] = self._eligible_ids(plan, group, caller, source, scoped=False)
        union_allowed = set().union(*group_allowed.values()) if group_allowed else set()

        # 基线种子单元：已接受证据中的主知识单元原文块（不含派生父块/资产代理），按优先级排序。
        base_uids: list[str] = []
        existing_rows: list[dict[str, Any]] = []
        for group in groups:
            for row in states[group["group_id"]]["evidence"].values():
                if isinstance(row, dict) and row.get("record_type") == "text" and not row.get("derivation"):
                    existing_rows.append(row)
        existing_rows.sort(key=self._priority_key)
        for row in existing_rows:
            uid = row.get("unit_id")
            if not isinstance(uid, str) or uid in base_uids:
                continue
            rec = catalog.get(uid)
            if isinstance(rec, Mapping) and rec.get("schema_version") == "retrieval-unit.v1":
                base_uids.append(uid)

        if not base_uids and not union_allowed:
            return {"active": False, "pages": [], "extra_evidence": []}

        doc_ids: list[str] = []
        for uid in base_uids:
            d = catalog[uid].get("document_id")
            if isinstance(d, str) and d not in doc_ids:
                doc_ids.append(d)
        for d in (plan.get("document_ids") or []):
            if isinstance(d, str) and d not in doc_ids:
                doc_ids.append(d)

        # 文档页序：基线命中页在前，随后是 kNN 语义近邻页首次出现顺序。
        expanded_uids = list(base_uids)
        for doc_id in doc_ids:
            seeds_in_doc = [u for u in base_uids if catalog[u].get("document_id") == doc_id]
            knn_uids = self._enum_knn_unit_ids(source, doc_id, seeds_in_doc, limit=300)
            for u in knn_uids:
                if u not in expanded_uids:
                    expanded_uids.append(u)

        ordered_pages: list[tuple[str, int]] = []
        for uid in expanded_uids:
            rec = catalog.get(uid)
            if not isinstance(rec, Mapping):
                continue
            pages = sorted({int(p) for p in (rec.get("page_numbers") or []) if type(p) is int and p > 0})
            if not pages:
                continue
            d = str(rec.get("document_id"))
            for p in pages:
                key = (d, p)
                if key not in ordered_pages:
                    ordered_pages.append(key)
            if len(ordered_pages) >= self.enum_page_max_pages:
                break

        # 同组文档范围优先选最贴合的组做 _accept（权限/质量/文档范围并集校验 + 标准 evidence_id）。
        accepted_by_unit: dict[str, dict[str, Any]] = {
            row["unit_id"]: row for row in existing_rows if isinstance(row.get("unit_id"), str)
        }
        # 也把非 text 的 evidence（若有）纳入复用映射，避免同 unit 不同标记重复。
        for group in groups:
            for row in states[group["group_id"]]["evidence"].values():
                if isinstance(row, dict) and isinstance(row.get("unit_id"), str):
                    accepted_by_unit.setdefault(row["unit_id"], row)

        # 预索引每页主知识单元 unit_id（按 unit_id 字典序，与离线回放页内拼接顺序一致）。
        page_main_units: dict[tuple[str, int], list[str]] = {}
        for uid, rec in catalog.items():
            if rec.get("schema_version") != "retrieval-unit.v1":
                continue
            d = rec.get("document_id")
            # 跨页块必须挂到其覆盖的每一页下，否则组装后一页整页时会漏掉跨页表格/段落。
            ps = sorted({int(p) for p in (rec.get("page_numbers") or []) if type(p) is int and p > 0})
            if not ps or not isinstance(d, str):
                continue
            for p in ps:
                page_main_units.setdefault((d, p), []).append(uid)
        for key in page_main_units:
            page_main_units[key].sort()

        # v6.8 页码锁定：题面显式限定页码（如 on pages 10 and 11）时，整页候选只取指定页本身，
        # 强制补齐基线/kNN 可能漏掉的指定页，不拉范围外页面稀释页码约束。
        scope_locked_pages: list[int] = []
        if getattr(self, "v68_scope_page_lock", False):
            from .page_labels import explicit_page_scope
            scope = explicit_page_scope(question)
            if scope:
                locked_pairs: list[tuple[str, int]] = []
                for p in scope:
                    for d in doc_ids:
                        if (d, p) in page_main_units and (d, p) not in locked_pairs:
                            locked_pairs.append((d, p))
                            scope_locked_pages.append(p)
                ordered_pages = locked_pairs[: self.enum_page_max_pages]
                if len(scope_locked_pages) > len(ordered_pages):
                    scope_locked_pages = [pn for (_, pn) in ordered_pages]

        if restrict_pages is not None:
            # 局部锚点页整页包：只取指定锚点页，但刻意不写 scope_locked_pages 硬锁字段，
            # 让 chat.py 的 build_enum_page_view 先原子装入锚点整页，再用剩余预算保留基线视图证据。
            scope_locked_pages = []
            ordered_pages = []
            for key in restrict_pages:
                if isinstance(key, (list, tuple)) and len(key) == 2:
                    pair = (str(key[0]), int(key[1]))
                    if pair not in ordered_pages:
                        ordered_pages.append(pair)
                if len(ordered_pages) >= self.enum_page_max_pages:
                    break

        pages_out: list[dict[str, Any]] = []
        all_rows_by_id: dict[str, dict[str, Any]] = {}
        for page_rank, (doc_id, page_no) in enumerate(ordered_pages, 1):
            candidates = page_main_units.get((doc_id, page_no), [])
            allowed_uids = [u for u in candidates if u in union_allowed]
            if not allowed_uids:
                continue
            # 每页合成一条连续整页原文行：避免每块重复 JSON 包装挤占预算，也避免跨块断句被拆碎。
            # 仅作审稿结束后的最终回答视图载体（不进入 _context 覆盖计数），全部源块均已在 union_allowed 内。
            parts = []
            refs: list[dict[str, Any]] = []
            ref_keys: set[str] = set()
            for u in allowed_uids:
                body = catalog[u].get("body_text")
                if isinstance(body, str) and body.strip():
                    parts.append(body.strip())
                for ref in (catalog[u].get("source_refs") or []):
                    if not isinstance(ref, dict):
                        continue
                    k = json.dumps(ref, ensure_ascii=False, sort_keys=True)
                    if k not in ref_keys:
                        ref_keys.add(k)
                        refs.append(deepcopy(ref))
            page_body = "\n".join(parts).strip()
            if not page_body or not refs:
                continue
            view_unit_id = f"pagepack:{doc_id}:{page_no}"
            first_rec = catalog[allowed_uids[0]]
            synth_row = {
                "evidence_id": _evidence_id(
                    self.index_ids[source],
                    {"document_id": doc_id, "unit_id": view_unit_id}, page_body,
                ),
                "document_id": doc_id,
                "unit_id": view_unit_id,
                "source_unit_id": allowed_uids[0],
                "parent_id": first_rec.get("parent_id") or f"pagepack_parent:{doc_id}:{page_no}",
                "evidence_source": source,
                "record_type": "text",
                "evidence_origin": "original_document_text",
                "body_text": page_body,
                "context_prefix": "",
                "title_path": [],
                "clause_path": [],
                "page_numbers": [page_no],
                "source_refs": refs,
                "quality_status": first_rec.get("quality_status", "unknown"),
                "content_hash": hashlib.sha256(page_body.encode("utf-8")).hexdigest(),
                "asset_refs": [],
                "search_text": None,
                "search_text_origin": None,
                "search_text_sources": [],
                "derivation": "enum_page_pack",
                "table_row": None,
                "source_evidence_ids": [],
                "source_evidence": [],
                "source_unit_ids": [],
                "extractor_id": None,
                "profile_id": None,
                "fact_type": None, "subject": None, "predicate": None, "object_text": None,
                "value_raw": None, "value_normalized": None, "value_unit": None, "qualifiers": [],
                "retrieval": {"mode": "enum_page_boost", "rank": page_rank},
                "security_checked": True,
                "source_verified": True,
                "packed_unit_ids": list(allowed_uids),
            }
            pages_out.append({
                "page_key": [doc_id, page_no],
                "evidence_ids": [synth_row["evidence_id"]],
                "unit_ids": list(allowed_uids),
            })
            all_rows_by_id[synth_row["evidence_id"]] = synth_row

        for row in all_rows_by_id.values():
            self._last_accepted_evidence[row["evidence_id"]] = row

        out_payload: dict[str, Any] = {
            "active": True,
            "pages": pages_out,
            "extra_evidence": list(all_rows_by_id.values()),
            "seed_unit_count": len(base_uids),
        }
        if scope_locked_pages:
            # 仅保留真正通过权限/质量门禁并进入 payload 的锁定页，与 pages 字段严格一致。
            actual_locked = [pg["page_key"][1] for pg in pages_out]
            if actual_locked:
                out_payload["scope_locked_pages"] = actual_locked
        return out_payload

    def _merge_parent_boost_rows(
        self, plan: Mapping[str, Any], group: Mapping[str, Any], principals: set[str],
        rows: list[dict[str, Any]], evidence_by_id: dict[str, dict[str, Any]],
        group_ids_by_evidence: dict[str, set[str]], *,
        max_parents: int = 8, max_parent_chars: int = 2400,
    ) -> tuple[list[dict[str, Any]], list[str]]:
        """把同父下比命中子块更完整的父块全文插在子块前，让 20k 预算优先装入完整父块。

        解决 OCR 换行/滑窗把列表项与短语切进相邻重叠子块、模型只拿到半截清单的问题；
        父块过短或长度与命中子块相当（无增量信息）时不注入，避免无效重复。
        """
        parents_info: dict[str, dict[str, Any]] = {}
        order_pids: list[str] = []
        for r in rows:
            if not isinstance(r, Mapping) or r.get("derivation"):
                continue
            pid = r.get("parent_id")
            if not isinstance(pid, str) or not pid:
                continue
            ctext = r.get("body_text") or r.get("search_text") or ""
            if pid not in parents_info:
                parents_info[pid] = {
                    "origin": r, "max_child_len": len(ctext), "min_child_len": len(ctext),
                    "sources": [r["evidence_id"]],
                    "source": r.get("evidence_source") or self.evidence_source,
                }
                order_pids.append(pid)
            else:
                info = parents_info[pid]
                info["max_child_len"] = max(info["max_child_len"], len(ctext))
                info["min_child_len"] = min(info["min_child_len"], len(ctext))
                if len(info["sources"]) < 8 and r["evidence_id"] not in info["sources"]:
                    info["sources"].append(r["evidence_id"])

        parent_rows: dict[str, dict[str, Any]] = {}
        for pid in order_pids:
            if len(parent_rows) >= max_parents:
                break
            info = parents_info[pid]
            source = info["source"]
            session = self.sessions.get(source)
            parent_rec = (
                (getattr(session, "parents_by_id", {}) or {}).get(pid)
                if session is not None else None
            )
            if not isinstance(parent_rec, Mapping) or not self._record_allowed(
                plan, group, principals, parent_rec,
            ):
                continue
            pbody = parent_rec.get("body_text")
            if not isinstance(pbody, str) or not pbody.strip():
                continue
            # 只为短碎片补父块（命中子块里有 <=240 字符的小碎片）；本就完整的大段不额外换大父块占预算。
            if info["min_child_len"] > 240:
                continue
            clean_len = len(pbody.strip())
            if clean_len > max_parent_chars or clean_len <= info["max_child_len"] + 24:
                continue
            origin = info["origin"]
            pev = self._expanded_evidence(source, "parent", parent_rec, origin)
            if pev is None:
                continue
            # 继承触发子块的检索 rank/mode，让 _priority_key 把父块排在同档而非末尾。
            origin_ret = origin.get("retrieval") if isinstance(origin.get("retrieval"), Mapping) else {}
            pev["retrieval"] = dict(origin_ret)
            pev["expanded_from"] = list(info["sources"])
            evidence_by_id[pev["evidence_id"]] = pev
            group_ids_by_evidence.setdefault(pev["evidence_id"], set()).add(group["group_id"])
            parent_rows[pid] = pev

        if not parent_rows:
            return list(rows), []
        out_rows: list[dict[str, Any]] = []
        emitted: set[str] = set()
        for r in rows:
            pid = r.get("parent_id") if isinstance(r, Mapping) else None
            pev = parent_rows.get(pid)
            if pev is not None and pev["evidence_id"] not in emitted:
                out_rows.append(pev)
                emitted.add(pev["evidence_id"])
            out_rows.append(r)
        return out_rows, [pev["evidence_id"] for pev in parent_rows.values()]

    def _context(
        self, plan: dict[str, Any], groups: list[dict[str, Any]],
        states: dict[str, dict[str, Any]], decisions: Mapping[str, dict[str, Any]],
        *, status: str | None = None, principals: set[str] | None = None,
        original_question: str | None = None, enum_boost: bool = False,
    ) -> dict[str, Any]:
        group_order = {group["group_id"]: index for index, group in enumerate(groups)}
        evidence_by_id: dict[str, dict[str, Any]] = {}
        group_ids_by_evidence: dict[str, set[str]] = {}
        for group in groups:
            for evidence_id, evidence in states[group["group_id"]]["evidence"].items():
                evidence_by_id.setdefault(evidence_id, evidence)
                group_ids_by_evidence.setdefault(evidence_id, set()).add(group["group_id"])
        self._last_accepted_evidence = dict(evidence_by_id)

        retrieved_coverage = {
            group["group_id"]: self._covered(group, states[group["group_id"]]["evidence"].values())
            for group in groups
        }
        enum_parent_candidates: list[str] = []
        if status == "forbidden":
            retained_ids, retained_by_group, used_chars = set(), {group["group_id"]: set() for group in groups}, 0
            budget_excluded = {group["group_id"]: [] for group in groups}
        else:
            retained_ids, used_chars = set(), 0
            retained_by_group = {group["group_id"]: set() for group in groups}
            budget_excluded = {group["group_id"]: [] for group in groups}
            budget = plan["limits"]["context_budget_chars"]
            top_k_limit = plan["limits"]["top_k"]

            def is_base_row(row: Mapping[str, Any]) -> bool:
                ret = row.get("retrieval") if isinstance(row.get("retrieval"), Mapping) else {}
                if ret.get("mode") in ("full_scan", "page_direct", "opened"):
                    return True
                rank = ret.get("rank")
                return rank is None or type(rank) is not int or rank <= top_k_limit

            ordered_evidence = {}
            ordered_extra = {}
            for group in groups:
                all_rows = sorted(
                    states[group["group_id"]]["evidence"].values(),
                    key=self._priority_key,
                )
                # 严格超集原则：先按原 top_k 规则保留全部基线证据（含 full_scan 全量清单），
                # 第 top_k 名之后的额外检索候选只参与第二步“剩余空位填充”，绝不挤掉基线与全量清单。
                ordered_evidence[group["group_id"]] = [r for r in all_rows if is_base_row(r)]
                ordered_extra[group["group_id"]] = [r for r in all_rows if not is_base_row(r)]

            # 组间轮转，避免高分组耗尽预算后，其他必选组一条也没有进入 Context。
            max_rows = max((len(rows) for rows in ordered_evidence.values()), default=0)
            allocation_groups = [group for group in groups if group["required"]] + [
                group for group in groups if not group["required"]
            ]
            for row_index in range(max_rows):
                for group in allocation_groups:
                    rows = ordered_evidence[group["group_id"]]
                    if row_index >= len(rows):
                        continue
                    evidence = rows[row_index]
                    evidence_id = evidence["evidence_id"]
                    if evidence_id in retained_ids:
                        retained_by_group[group["group_id"]].add(evidence_id)
                        continue
                    text = evidence["body_text"] or evidence["search_text"] or ""
                    cost = len(evidence["context_prefix"]) + len(text)
                    if used_chars + cost > budget:
                        budget_excluded[group["group_id"]].append(evidence_id)
                        continue
                    retained_ids.add(evidence_id)
                    retained_by_group[group["group_id"]].add(evidence_id)
                    used_chars += cost

            enum_baseline_order: list[str] = []
            enum_extra_fill: list[str] = []
            if enum_boost:
                # 按基线排序键记录基线保留顺序，供视图层优先保住基线核心证据。
                base_kept_all = [evidence_by_id[eid] for eid in retained_ids]
                base_kept_all.sort(key=self._priority_key)
                enum_baseline_order = [r["evidence_id"] for r in base_kept_all]

            if enum_boost and principals and used_chars < budget:
                # 第二步 A：只为“基线已保留的子块”补全完整父块，填剩余空位（父块先于额外检索行）。
                parent_fill_groups: dict[str, list[dict[str, Any]]] = {}
                for group in allocation_groups:
                    gid = group["group_id"]
                    kept_base = [
                        evidence_by_id[eid] for eid in retained_ids
                        if eid in retained_by_group[gid] and evidence_by_id[eid].get("derivation") is None
                    ]
                    kept_base.sort(key=self._priority_key)
                    _, pids_added = self._merge_parent_boost_rows(
                        plan, group, principals, kept_base, evidence_by_id, group_ids_by_evidence,
                    )
                    parent_fill_groups[gid] = [
                        evidence_by_id[e] for e in pids_added if e in evidence_by_id
                    ]
                    for eid in pids_added:
                        if eid not in enum_parent_candidates:
                            enum_parent_candidates.append(eid)
                for fill_map in (parent_fill_groups, ordered_extra):
                    fill_max = max((len(v) for v in fill_map.values()), default=0)
                    for row_index in range(fill_max):
                        for group in allocation_groups:
                            gid = group["group_id"]
                            rows = fill_map[gid]
                            if row_index >= len(rows) or used_chars >= budget:
                                continue
                            evidence = rows[row_index]
                            evidence_id = evidence["evidence_id"]
                            if evidence_id in retained_ids:
                                retained_by_group[gid].add(evidence_id)
                                continue
                            text = evidence["body_text"] or evidence["search_text"] or ""
                            cost = len(evidence.get("context_prefix") or "") + len(text)
                            if used_chars + cost > budget:
                                if evidence_id not in budget_excluded[gid]:
                                    budget_excluded[gid].append(evidence_id)
                                continue
                            retained_ids.add(evidence_id)
                            retained_by_group[gid].add(evidence_id)
                            used_chars += cost
                            if fill_map is ordered_extra and evidence_id not in enum_extra_fill:
                                enum_extra_fill.append(evidence_id)
                for gid in budget_excluded:
                    budget_excluded[gid] = [e for e in budget_excluded[gid] if e not in retained_ids]

        context_coverage = {
            group["group_id"]: self._covered(
                group,
                [evidence_by_id[evidence_id] for evidence_id in retained_by_group[group["group_id"]]],
            )
            for group in groups
        }
        # MAGE-Lite：固定预算内做一对一邻页置换，不用邻页凑检索覆盖数。
        neighbor_added_by_group: dict[str, set[str]] = {
            group["group_id"]: set() for group in groups
        }
        neighbor_trace: dict[str, Any] = {
            "mode": self.routing_neighbor_expansion,
            "added_count": 0, "replaced_count": 0,
            "added_evidence_ids": [], "replaced_evidence_ids": [],
            "skipped_budget": 0, "skipped_coverage_guard": 0,
        }
        if (
            status != "forbidden" and self.routing_neighbor_expansion == "auto"
            and principals
        ):
            from .neighbor_expansion import collect_neighbor_candidates

            candidates, neighbor_trace = collect_neighbor_candidates(
                question=original_question or plan["query"], plan=plan, groups=groups, states=states,
                retained_ids=retained_ids, evidence_by_id=evidence_by_id,
                retained_by_group=retained_by_group, service=self,
                principals=principals,
            )
            neighbor_trace.update({
                "mode": self.routing_neighbor_expansion,
                "added_count": 0, "replaced_count": 0,
                "added_evidence_ids": [], "replaced_evidence_ids": [],
                "skipped_budget": 0, "skipped_coverage_guard": 0,
            })
            anchor_ids = set(neighbor_trace.get("anchor_ids") or [])
            base_pages = {
                (row.get("document_id"), page)
                for row in evidence_by_id.values() if row.get("evidence_id") in retained_ids
                for page in (row.get("page_numbers") or []) if type(page) is int
            }
            added_pages: set[tuple[str, int]] = set()
            groups_by_id = {group["group_id"]: group for group in groups}

            def group_rows(group_id: str) -> list[Mapping[str, Any]]:
                return [
                    evidence_by_id[evidence_id]
                    for evidence_id in retained_by_group[group_id]
                    if evidence_id in evidence_by_id
                ]

            def context_cost(row: Mapping[str, Any]) -> int:
                text = row.get("body_text") or row.get("search_text") or ""
                return len(row.get("context_prefix") or "") + len(text)

            for candidate in candidates:
                group_id = candidate["group_id"]
                page_key = (candidate["document_id"], candidate["page_number"])
                if len(neighbor_trace["added_evidence_ids"]) >= self.neighbor_max_added:
                    break
                if (
                    page_key not in base_pages and page_key not in added_pages
                    and len(added_pages) >= self.neighbor_max_pages
                ):
                    continue
                # 只从同组、非锚点、非派生且不被其他组共享的尾部置换，避免跨组误删。
                tails = [
                    item for item in retained_by_group[group_id]
                    if item in evidence_by_id and item not in anchor_ids
                    and item not in neighbor_added_by_group[group_id]
                    and not evidence_by_id[item].get("derivation")
                    and group_ids_by_evidence.get(item, {group_id}) <= {group_id}
                ]
                tails.sort(key=lambda item: self._priority_key(evidence_by_id[item]), reverse=True)
                expanded = deepcopy(candidate["evidence"])
                expanded.update({
                    "derivation": "page_neighbor_expansion",
                    "expansion_kind": "page_neighbor",
                    "expanded_from": sorted(candidate["anchor_ids"]),
                    "neighbor_page_number": candidate["page_number"],
                })
                retrieval = dict(expanded.get("retrieval") or {})
                retrieval["mode"] = "neighbor_expansion"
                expanded["retrieval"] = retrieval
                cost = context_cost(expanded)
                replacement = next((
                    tail for tail in tails
                    if used_chars - context_cost(evidence_by_id[tail]) + cost
                    <= plan["limits"]["context_budget_chars"]
                ), None)
                if replacement is None:
                    neighbor_trace["skipped_budget"] += 1
                    continue
                group = groups_by_id.get(group_id)
                if group is not None and self._covered(group, group_rows(group_id)):
                    # 邻页证据按设计不计入覆盖（_covered 排除 page_neighbor_expansion），
                    # 所以置换只会减少覆盖：已满足的必需组一旦被换掉就会 sufficient→insufficient，
                    # 缺口理由还会被误写成 context_budget。已覆盖的组必须先试算再决定换不换。
                    trial_rows = [
                        evidence_by_id[item]
                        for item in (retained_by_group[group_id] - {replacement})
                        if item in evidence_by_id
                    ] + [expanded]
                    if not self._covered(group, trial_rows):
                        neighbor_trace["skipped_coverage_guard"] = (
                            neighbor_trace.get("skipped_coverage_guard", 0) + 1
                        )
                        continue
                old_cost = context_cost(evidence_by_id[replacement])
                retained_ids.remove(replacement)
                retained_by_group[group_id].discard(replacement)
                used_chars -= old_cost
                evidence_id = expanded["evidence_id"]
                evidence_by_id[evidence_id] = expanded
                retained_ids.add(evidence_id)
                retained_by_group[group_id].add(evidence_id)
                neighbor_added_by_group[group_id].add(evidence_id)
                group_ids_by_evidence.setdefault(evidence_id, set()).add(group_id)
                used_chars += cost
                if page_key not in base_pages:
                    added_pages.add(page_key)
                neighbor_trace["added_evidence_ids"].append(evidence_id)
                neighbor_trace["replaced_evidence_ids"].append(replacement)

            neighbor_trace["added_count"] = len(neighbor_trace["added_evidence_ids"])
            neighbor_trace["replaced_count"] = len(neighbor_trace["replaced_evidence_ids"])
            # 置换可能移除原组的多余保留项；按原始非派生证据重新核算上下文覆盖。
            context_coverage = {
                group["group_id"]: self._covered(
                    group,
                    [
                        evidence_by_id[evidence_id]
                        for evidence_id in retained_by_group[group["group_id"]]
                        if evidence_id in evidence_by_id
                    ],
                )
                for group in groups
            }

        # 覆盖满足之后，用剩余预算按"同父相邻 → parent 全文"阶梯补充上下文；
        # 扩展记录不参与覆盖计数，也不会挤掉必选组的原始证据。
        expansion_added: dict[str, list[str]] = {group["group_id"]: [] for group in groups}
        expansion_chars = 0
        if status != "forbidden" and self.routing_parent_expansion != "off" and principals:
            budget_limit = plan["limits"]["context_budget_chars"]
            for group in allocation_groups:
                group_id = group["group_id"]
                if self.routing_parent_expansion == "fallback" and context_coverage[group_id]:
                    continue
                for evidence_id in list(retained_by_group[group_id]):
                    origin = evidence_by_id[evidence_id]
                    if origin.get("derivation"):
                        continue
                    for kind, record in self._expansion_candidates(
                        plan, group, principals, origin,
                    ):
                        expanded = self._expanded_evidence(
                            origin.get("evidence_source"), kind, record, origin,
                        )
                        if expanded is None:
                            continue
                        new_id = expanded["evidence_id"]
                        if new_id in retained_ids:
                            continue
                        cost = len(expanded["context_prefix"]) + len(expanded["body_text"])
                        if used_chars + cost > budget_limit:
                            continue
                        used_chars += cost
                        expansion_chars += cost
                        evidence_by_id[new_id] = expanded
                        retained_ids.add(new_id)
                        retained_by_group[group_id].add(new_id)
                        group_ids_by_evidence.setdefault(new_id, set()).add(group_id)
                        expansion_added[group_id].append(new_id)

        required = [group for group in groups if group["required"]]
        retrieved_count = sum(retrieved_coverage[group["group_id"]] for group in required)
        context_count = sum(context_coverage[group["group_id"]] for group in required)
        if status is None:
            if context_count == len(required):
                status = "sufficient"
            elif context_count:
                status = "partial"
            else:
                status = "insufficient"

        gaps = []
        group_results = []
        for group in groups:
            group_id = group["group_id"]
            state = states[group_id]
            eligible_total = sum(state["eligible_counts"].values())
            scoped_total = sum(
                value for (_, scoped), value in state["eligible_counts"].items() if scoped
            )
            unscoped_total = sum(state["unscoped_eligible"].values())
            scope_excluded_all = (
                bool(state["scope_paths"]) and scoped_total == 0 and unscoped_total > 0
            )
            if group["required"] and not retrieved_coverage[group_id]:
                if status == "forbidden":
                    reason = "caller_principals_required"
                elif state["dependency_blocked"]:
                    reason = "dependency_evidence_group_not_covered"
                elif scope_excluded_all:
                    reason = "chapter_scope_excluded_all_candidates"
                elif not eligible_total:
                    reason = "no_permission_and_quality_eligible_candidates"
                else:
                    reason = "required_evidence_group_not_covered"
                gaps.append({
                    "group_id": group_id, "type": "retrieval_coverage", "reason": reason,
                    "missing_evidence_count": max(
                        0, group["min_evidence_count"] - len(_logical_keys(list(state["evidence"].values()))),
                    ),
                    "missing_document_count": max(
                        0, group["min_document_count"] - len({
                            row["document_id"] for row in state["evidence"].values()
                        }),
                    ),
                })
            elif group["required"] and not context_coverage[group_id]:
                gaps.append({
                    "group_id": group_id, "type": "context_budget",
                    "reason": "required_evidence_not_retained_within_context_budget",
                })
            decision = decisions.get(group_id, {})
            group_results.append({
                "group_id": group_id,
                "required": group["required"],
                "depends_on": list(group["depends_on"]),
                "min_evidence_count": group["min_evidence_count"],
                "min_document_count": group["min_document_count"],
                "accepted_evidence_count": len(state["evidence"]),
                "accepted_document_count": len({row["document_id"] for row in state["evidence"].values()}),
                "retrieval_covered": retrieved_coverage[group_id],
                "context_covered": context_coverage[group_id],
                "evidence_ids": list(state["evidence"]),
                "context_evidence_ids": list(dict.fromkeys([
                    evidence_id for evidence_id in state["evidence"]
                    if evidence_id in retained_by_group[group_id]
                ] + sorted(neighbor_added_by_group[group_id]))),
                "neighbor_expanded_evidence_ids": sorted(neighbor_added_by_group[group_id]),
                "budget_excluded_evidence_ids": budget_excluded[group_id],
                "refill_rounds": state["refill_rounds"],
                "search_attempts": state["attempts"],
                "rejected_candidate_reasons": dict(sorted(state["rejected"].items())),
                "routing": {
                    "source": decision.get("source"),
                    "fallback": decision.get("fallback"),
                    "reason": decision.get("reason"),
                    "fallback_used": decision.get("fallback_used", False),
                    "fallback_reason": decision.get("fallback_reason"),
                    "sources_used": list(state["sources_used"]),
                    "chapter_scope": {
                        "title_paths": list(state["scope_paths"]),
                        "fallback_used": state["scope_fallback_used"],
                        "fallback_reason": state["scope_fallback_reason"],
                    },
                },
                "expanded_evidence_ids": expansion_added[group_id],
                "page_hints": state["page_hints"],
                "page_filter": {
                    "applied": state["page_filter_applied"],
                    "fallback_used": state["page_filter_fallback_used"],
                    **({"mode": self.page_hint_mode} if self.page_hint_mode != "hard" else {}),
                },
            })

        evidence_rows = []
        for evidence_id, evidence in evidence_by_id.items():
            if evidence_id not in retained_ids:
                continue
            evidence_rows.append({
                **deepcopy(evidence),
                "group_ids": sorted(group_ids_by_evidence[evidence_id], key=group_order.get),
            })
        evidence_rows.sort(key=lambda row: (*self._priority_key(row), row["evidence_id"]))
        # 跨源标注：同一原文的 unit 视图与 fact 视图互相指向，避免被当成两条独立佐证。
        unit_rows_by_id: dict[str, list[str]] = {}
        fact_rows_by_source: dict[str, list[str]] = {}
        for row in evidence_rows:
            if row.get("record_type") == "fact":
                fact_rows_by_source.setdefault(str(row.get("source_unit_id")), []).append(row["evidence_id"])
            else:
                unit_rows_by_id.setdefault(row["unit_id"], []).append(row["evidence_id"])
        for row in evidence_rows:
            if row.get("record_type") == "fact":
                row["same_source_unit_as"] = sorted(
                    unit_rows_by_id.get(str(row.get("source_unit_id")), [])
                )
            else:
                row["same_source_unit_as"] = sorted(fact_rows_by_source.get(row["unit_id"], []))
        # 冲突只在已保留证据上检测：调用方看到什么，就报告什么。
        conflict_result = detect_conflicts(evidence_rows, evidence_source=self.evidence_source)
        conflicts = conflict_result["conflicts"]
        if status != "sufficient":
            answer_policy = "insufficient_evidence_do_not_conclude"
        elif conflicts:
            answer_policy = "answer_with_conflict_notice_do_not_silently_choose"
        else:
            answer_policy = "answer_from_task_context_evidence_only"
        return {
            "schema_version": TASK_CONTEXT_SCHEMA,
            "task_id": "task_" + uuid4().hex,
            "index_id": self.index_id,
            "index_ids": dict(self.index_ids),
            "evidence_source": self.evidence_source,
            "evidence_sources": sorted({row["evidence_source"] for row in evidence_rows}),
            "routing": {
                "mode": self.routing_mode,
                "allow_fallback": self.routing_allow_fallback,
                "random_seed": self.routing_seed,
                "chapter_scope": self.routing_chapter_scope,
                "chapter_scope_fallback": self.routing_chapter_scope_fallback,
                "parent_expansion": self.routing_parent_expansion,
                "parent_expansion_neighbors": self.routing_expansion_neighbors,
                "neighbor_expansion": self.routing_neighbor_expansion,
                "available_sources": sorted(self.sessions),
            },
            "neighbor_expansion": neighbor_trace,
            "expansion": {
                "mode": self.routing_parent_expansion,
                "added_count": sum(len(value) for value in expansion_added.values()),
                "added_chars": expansion_chars,
                "enum_parent_boost": {
                    "active": bool(enum_boost),
                    "candidate_ids": (
                        list(dict.fromkeys(enum_parent_candidates)) if enum_boost else []
                    ),
                    "retained_ids": (
                        [e for e in enum_parent_candidates if e in retained_ids]
                        if enum_boost else []
                    ),
                    "baseline_order_ids": enum_baseline_order if enum_boost else [],
                    "extra_fill_ids": enum_extra_fill if enum_boost else [],
                },
            },
            "status": status,
            "query_plan": deepcopy(plan),
            "evidence": evidence_rows,
            "evidence_groups": group_results,
            "coverage": {
                "required_group_count": len(required),
                "retrieval_covered_group_count": retrieved_count,
                "context_covered_group_count": context_count,
                "retained_evidence_count": len(evidence_rows),
            },
            "conflicts": conflicts,
            "conflict_detection": conflict_result["conflict_detection"],
            "conflict_policy": conflict_result["conflict_policy"],
            "conflict_limitations": conflict_result["conflict_limitations"],
            "gaps": gaps,
            "refill_rounds": max((state["refill_rounds"] for state in states.values()), default=0),
            "context_budget": {
                "metric": "unicode_characters_of_context_prefix_and_body_or_caption",
                "limit_chars": plan["limits"]["context_budget_chars"],
                "used_chars": used_chars,
            },
            "quality_policy": {
                "accepted_statuses": list(self.accepted_quality_statuses),
                "fail_always_rejected": True,
            },
            "security_policy": "allowed_principals_intersection_before_ranking;default_deny",
            "answer_policy": answer_policy,
            "validation": "coverage_is_not_answer_correctness; scores_are_ranking_signals_only",
        }
