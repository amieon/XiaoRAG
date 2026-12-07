"""必要证据组检索、门禁、有限补检与 TaskContext 构造。

检索分数只负责排序；覆盖判断只看通过门禁的证据数量与独立来源数，
不把向量、BM25、RRF 或重排分数解释为答案正确概率。
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import hashlib
from typing import Any, Iterable, Mapping
from uuid import uuid4

from hybrid_retrieval.reranking import rerank_rrf_hits

from .conflicts import detect_conflicts
from .planning import validate_query_plan


TASK_CONTEXT_SCHEMA = "task-context.v1"
EVIDENCE_SOURCES = {"knowledge_units", "facts"}
_QUALITY_STATUSES = {"pass", "review", "fail", "unknown"}
_RETRIEVAL_FIELDS = (
    "mode", "rank", "score", "cosine_distance", "rrf_score", "rrf_rank",
    "dense_rank", "dense_score", "dense_contribution",
    "bm25_rank", "bm25_score", "bm25_contribution", "matched_tokens",
    "rerank_rank", "rerank_score", "rerank_model",
)


def _evidence_id(index_id: str, hit: Mapping[str, Any], text: str) -> str:
    payload = "\0".join((
        index_id, str(hit.get("document_id")), str(hit.get("unit_id")), text,
    ))
    return "ev_" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def _retrieval_audit(hit: Mapping[str, Any]) -> dict[str, Any]:
    return {key: deepcopy(hit[key]) for key in _RETRIEVAL_FIELDS if key in hit}


class EvidenceTaskService:
    """把现有混合检索会话包装为证据组服务；身份由可信运行时另行绑定。"""

    def __init__(
        self, session, *, index_id: str, reranker=None, rerank_k: int = 30,
        accepted_quality_statuses: Iterable[str] = ("pass",),
        evidence_source: str = "knowledge_units",
    ) -> None:
        if not isinstance(index_id, str) or not index_id.strip():
            raise ValueError("online_index_id_required")
        if evidence_source not in EVIDENCE_SOURCES:
            raise ValueError("evidence_source_must_be_knowledge_units_or_facts")
        catalog = getattr(session, "units_by_id", None)
        if not isinstance(catalog, dict) or not catalog:
            raise ValueError("evidence_session_requires_nonempty_unit_catalog")
        manifest = getattr(session, "local_manifest", None)
        if isinstance(manifest, Mapping) and manifest.get(
            "evidence_source", "knowledge_units",
        ) != evidence_source:
            raise ValueError("evidence_source_does_not_match_index_manifest")
        expected_schemas = (
            {"retrieval-fact.v1"} if evidence_source == "facts"
            else {"retrieval-unit.v1", "retrieval-asset-search.v1", "retrieval-table-row.v1"}
        )
        if any(unit.get("schema_version") not in expected_schemas for unit in catalog.values()):
            raise ValueError("evidence_source_does_not_match_unit_catalog_schema")
        if type(rerank_k) is not int or rerank_k < 1:
            raise ValueError("rerank_k_must_be_positive_integer")
        qualities = set(accepted_quality_statuses)
        if not qualities or not qualities <= _QUALITY_STATUSES or "fail" in qualities:
            raise ValueError("accepted_quality_statuses_must_be_nonempty_and_exclude_fail")
        self.session = session
        self.index_id = index_id.strip()
        self.evidence_source = evidence_source
        self.reranker = reranker
        self.rerank_k = rerank_k
        self.accepted_quality_statuses = tuple(sorted(qualities))

    def _eligible_ids(self, plan: Mapping[str, Any], group: Mapping[str, Any], principals: set[str]) -> set[str]:
        plan_documents = set(plan["document_ids"])
        group_documents = set(group["document_ids"])
        result = set()
        for unit_id, unit in self.session.units_by_id.items():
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
            result.add(unit_id)
        return result

    def _search(
        self, query: str, *, limits: Mapping[str, Any], allowed: set[str],
        candidate_k: int,
    ) -> list[dict[str, Any]]:
        top_k = limits["top_k"]
        retrieval_k = max(top_k, self.rerank_k) if self.reranker is not None else top_k
        candidate_k = max(candidate_k, retrieval_k)
        hits = self.session.search(
            query, top_k=retrieval_k, candidate_k=candidate_k,
            rrf_k=limits["rrf_k"], dense_weight=limits["dense_weight"],
            bm25_weight=limits["bm25_weight"], allowed_unit_ids=allowed,
        )
        if self.reranker is not None and hits:
            hits = rerank_rrf_hits(
                query, hits, reranker=self.reranker, top_k=top_k,
            )
        return hits

    def _accept(self, hit: Mapping[str, Any], allowed: set[str]) -> tuple[dict[str, Any] | None, str | None]:
        unit_id = hit.get("unit_id")
        if not isinstance(unit_id, str) or unit_id not in allowed:
            # 后端越权返回属于链错误，不能静默过滤后继续声称门禁完整。
            raise ValueError("retrieval_returned_unit_outside_authorized_candidate_scope")
        catalog_unit = self.session.units_by_id.get(unit_id)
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
        is_fact = self.evidence_source == "facts"
        if is_fact:
            if (
                hit.get("fact_id") != unit_id
                or not isinstance(hit.get("source_unit_id"), str)
                or not hit.get("source_unit_id")
                or hit.get("derivation") != "derived_fact_text_not_original_body"
            ):
                return None, "fact_source_binding_missing"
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
            if not isinstance(caption, str) or not caption.strip() or hit.get("search_text_origin") != "explicit_caption":
                return None, "asset_explicit_caption_missing"
            if not isinstance(assets, list) or not any(
                isinstance(ref, dict) and isinstance(ref.get("file"), dict)
                and ref["file"].get("path") and ref["file"].get("sha256")
                for ref in assets
            ):
                return None, "asset_materialized_file_missing"
            text = caption.strip()
            body = hit.get("body_text", "")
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
            "evidence_id": _evidence_id(self.index_id, hit, text),
            "document_id": document_id,
            "unit_id": unit_id,
            "source_unit_id": hit.get("source_unit_id", unit_id),
            "parent_id": hit.get("parent_id"),
            "record_type": (
                "asset" if is_asset
                else ("table_row" if is_table_row else ("fact" if is_fact else "text"))
            ),
            "evidence_origin": (
                "derived_fact_text" if is_fact
                else ("derived_table_row_text" if is_table_row else "original_document_text")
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
            "derivation": hit.get("derivation") if (is_fact or is_table_row) else None,
            "table_row": deepcopy(hit.get("table_row")) if is_table_row else None,
            "source_evidence_ids": deepcopy(hit.get("source_evidence_ids") or []) if is_fact else [],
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
        rows = list(evidence)
        documents = {row["document_id"] for row in rows}
        return (
            len(rows) >= group["min_evidence_count"]
            and len(documents) >= group["min_document_count"]
        )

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

    def build_task_context(
        self, plan: Mapping[str, Any], *, principals: Iterable[str],
    ) -> dict[str, Any]:
        plan = validate_query_plan(plan)
        if isinstance(principals, (str, bytes)):
            raise ValueError("caller_principals_requires_string_iterable_not_single_string")
        caller = {value.strip() for value in principals if isinstance(value, str) and value.strip()}
        groups = self._ordered_groups(plan["evidence_groups"])
        states = {
            group["group_id"]: {
                "evidence": {}, "attempts": [], "rejected": Counter(),
                "refill_rounds": 0, "dependency_blocked": False, "eligible_count": 0,
            }
            for group in groups
        }
        if not caller:
            return self._context(plan, groups, states, status="forbidden")

        def execute(group: dict[str, Any], round_no: int, queries: list[str], candidate_k: int) -> None:
            state = states[group["group_id"]]
            if any(not self._covered(
                next(item for item in groups if item["group_id"] == dependency),
                states[dependency]["evidence"].values(),
            ) for dependency in group["depends_on"]):
                state["dependency_blocked"] = True
                return
            state["dependency_blocked"] = False
            allowed = self._eligible_ids(plan, group, caller)
            state["eligible_count"] = len(allowed)
            if not allowed:
                return
            for query in queries:
                hits = self._search(
                    query, limits=plan["limits"], allowed=allowed, candidate_k=candidate_k,
                )
                before = len(state["evidence"])
                for hit in hits:
                    evidence, rejection = self._accept(hit, allowed)
                    if rejection is not None:
                        state["rejected"][rejection] += 1
                        continue
                    if evidence["unit_id"] not in {
                        item["unit_id"] for item in state["evidence"].values()
                    }:
                        state["evidence"][evidence["evidence_id"]] = evidence
                state["attempts"].append({
                    "round": round_no, "query": query, "candidate_k": candidate_k,
                    "hit_count": len(hits), "accepted_new_count": len(state["evidence"]) - before,
                })
                state["refill_rounds"] = max(state["refill_rounds"], round_no)
                if self._covered(group, state["evidence"].values()):
                    break

        # 第 0 轮按拓扑顺序执行，多跳组只能消费已经覆盖的前置组。
        for group in groups:
            execute(group, 0, [group["query"]], plan["limits"]["candidate_k"])

        def required_covered() -> bool:
            return all(
                self._covered(group, states[group["group_id"]]["evidence"].values())
                for group in groups if group["required"]
            )

        max_refill = plan["limits"]["max_refill_rounds"]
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
                candidate_k = plan["limits"]["candidate_k"] * (2 ** round_no)
                execute(group, round_no, queries, candidate_k)
        return self._context(plan, groups, states)

    def _context(
        self, plan: dict[str, Any], groups: list[dict[str, Any]],
        states: dict[str, dict[str, Any]], *, status: str | None = None,
    ) -> dict[str, Any]:
        group_order = {group["group_id"]: index for index, group in enumerate(groups)}
        evidence_by_id: dict[str, dict[str, Any]] = {}
        group_ids_by_evidence: dict[str, set[str]] = {}
        for group in groups:
            for evidence_id, evidence in states[group["group_id"]]["evidence"].items():
                evidence_by_id.setdefault(evidence_id, evidence)
                group_ids_by_evidence.setdefault(evidence_id, set()).add(group["group_id"])

        retrieved_coverage = {
            group["group_id"]: self._covered(group, states[group["group_id"]]["evidence"].values())
            for group in groups
        }
        if status == "forbidden":
            retained_ids, retained_by_group, used_chars = set(), {group["group_id"]: set() for group in groups}, 0
            budget_excluded = {group["group_id"]: [] for group in groups}
        else:
            retained_ids, used_chars = set(), 0
            retained_by_group = {group["group_id"]: set() for group in groups}
            budget_excluded = {group["group_id"]: [] for group in groups}
            budget = plan["limits"]["context_budget_chars"]
            ordered_evidence = {}
            for group in groups:
                ordered_evidence[group["group_id"]] = sorted(
                    states[group["group_id"]]["evidence"].values(),
                    key=lambda row: (row["retrieval"].get("rank", 10**12), row["unit_id"]),
                )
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

        context_coverage = {
            group["group_id"]: self._covered(
                group,
                [evidence_by_id[evidence_id] for evidence_id in retained_by_group[group["group_id"]]],
            )
            for group in groups
        }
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
            if group["required"] and not retrieved_coverage[group_id]:
                if status == "forbidden":
                    reason = "caller_principals_required"
                elif state["dependency_blocked"]:
                    reason = "dependency_evidence_group_not_covered"
                elif not state["eligible_count"]:
                    reason = "no_permission_and_quality_eligible_candidates"
                else:
                    reason = "required_evidence_group_not_covered"
                gaps.append({
                    "group_id": group_id, "type": "retrieval_coverage", "reason": reason,
                    "missing_evidence_count": max(
                        0, group["min_evidence_count"] - len(state["evidence"]),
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
                "context_evidence_ids": [
                    evidence_id for evidence_id in state["evidence"]
                    if evidence_id in retained_by_group[group_id]
                ],
                "budget_excluded_evidence_ids": budget_excluded[group_id],
                "refill_rounds": state["refill_rounds"],
                "search_attempts": state["attempts"],
                "rejected_candidate_reasons": dict(sorted(state["rejected"].items())),
            })

        evidence_rows = []
        for evidence_id, evidence in evidence_by_id.items():
            if evidence_id not in retained_ids:
                continue
            evidence_rows.append({
                **deepcopy(evidence),
                "group_ids": sorted(group_ids_by_evidence[evidence_id], key=group_order.get),
            })
        evidence_rows.sort(key=lambda row: (row["retrieval"].get("rank", 10**12), row["evidence_id"]))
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
            "evidence_source": self.evidence_source,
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
