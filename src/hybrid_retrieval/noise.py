"""检索末端样板脚注降权：只调整顺序，不删除任何证据。"""
from __future__ import annotations

import re
from collections import defaultdict
from typing import Any, Iterable, Mapping


_SOURCE_QUERY = re.compile(r"\b(source|sources|citation|footnote|bibliography)\b|来源|出处|引用|脚注|参考文献", re.I)
_FOOTNOTE_KINDS = {"vision_footnote", "footnote", "footer", "header", "page_number"}
_STOPWORDS = {"the", "and", "for", "with", "from", "this", "that", "are", "was", "were"}


def _query_mentions_footer(query: str, matched: list[str]) -> bool:
    """问题点名报告名／来源时，重复脚注是定位证据而非可降权噪声。"""
    normalized_query = _line(query)
    query_tokens = set(re.findall(r"[a-z0-9]+", normalized_query)) - _STOPWORDS
    for raw in matched:
        line = _line(raw)
        if len(line) >= 8 and line in normalized_query:
            return True
        tokens = {
            token for token in re.findall(r"[a-z0-9]+", line)
            if len(token) >= 3 and token not in _STOPWORDS
        }
        if len(tokens) >= 4 and len(tokens & query_tokens) / len(tokens) >= 0.5:
            return True
    return False


def _line(value: str) -> str:
    return " ".join(value.casefold().split())


def learn_boilerplate_lines(
    units: Iterable[Mapping[str, Any]], *, min_pages: int = 2,
    min_chars: int = 12,
) -> dict[str, set[str]]:
    """学习同一文档中跨页重复的正文行，按文档隔离，不跨文档误伤。"""
    if type(min_pages) is not int or min_pages < 2:
        raise ValueError("boilerplate_min_pages_must_be_integer_at_least_2")
    occurrences: dict[tuple[str, str], set[int]] = defaultdict(set)
    for unit in units:
        if unit.get("schema_version") != "retrieval-unit.v1":
            continue
        document_id = unit.get("document_id")
        body = unit.get("body_text")
        pages = [page for page in (unit.get("page_numbers") or []) if type(page) is int]
        if not isinstance(document_id, str) or not isinstance(body, str) or len(set(pages)) != 1:
            # 跨页合并单元会给自身每一行虚构“多页重复”，不能用于学习样板。
            continue
        for raw_line in body.splitlines():
            line = _line(raw_line)
            if len(line) < min_chars:
                continue
            for page in pages:
                occurrences[(document_id, line)].add(page)
    result: dict[str, set[str]] = defaultdict(set)
    for (document_id, line), pages in occurrences.items():
        if len(pages) >= min_pages:
            result[document_id].add(line)
    return dict(result)


def matched_boilerplate_lines(
    hit: Mapping[str, Any], repeated: Mapping[str, set[str]],
) -> tuple[list[str], float]:
    document_id = hit.get("document_id")
    lines = repeated.get(document_id, set()) if isinstance(document_id, str) else set()
    body = hit.get("body_text") or hit.get("search_text") or hit.get("text") or ""
    if not lines or not isinstance(body, str):
        return [], 0.0
    raw_lines = [raw for raw in body.splitlines() if _line(raw)]
    if not raw_lines:
        return [], 0.0
    matched = [raw.strip() for raw in raw_lines if _line(raw) in lines]
    total = sum(len(_line(raw)) for raw in raw_lines)
    covered = sum(len(_line(raw)) for raw in raw_lines if _line(raw) in lines)
    coverage = covered / total if total else 0.0
    kinds = {str(kind).casefold() for kind in (hit.get("content_kinds") or [])}
    is_pure_note = bool(kinds) and kinds <= _FOOTNOTE_KINDS
    # 正文大部分由跨页重复行组成，或整块就是命中的页脚，才降权；正文里仅
    # 带一条 Source: 的表格不会被误判为纯样板。
    if coverage < 0.6 and not (is_pure_note and matched):
        return [], coverage
    return matched[:3], coverage


def demote_boilerplate_hits(
    query: str, hits: Iterable[Mapping[str, Any]], *,
    repeated: Mapping[str, set[str]], top_k: int | None = None,
) -> list[dict[str, Any]]:
    """CE／RRF 排序后稳定降权，保留 rrf_rank、rerank_rank 与 final_rank 审计。"""
    if top_k is not None and (type(top_k) is not int or top_k < 1):
        raise ValueError("boilerplate_top_k_must_be_positive_integer")
    original = [dict(hit) for hit in hits]
    if _SOURCE_QUERY.search(query):
        result = original
    else:
        normal: list[tuple[dict[str, Any], list[str], float]] = []
        demoted: list[tuple[dict[str, Any], list[str], float]] = []
        for hit in original:
            matched, coverage = matched_boilerplate_lines(hit, repeated)
            if matched and _query_mentions_footer(query, matched):
                matched = []
            hit["boilerplate_demoted"] = bool(matched)
            hit["boilerplate_coverage"] = round(coverage, 6)
            hit["boilerplate_lines"] = [line[:160] for line in matched]
            (demoted if matched else normal).append((hit, matched, coverage))
        result = [item[0] for item in [*normal, *demoted]]
    for rank, hit in enumerate(result, 1):
        hit.setdefault("rrf_rank", hit.get("rank", rank))
        hit["pre_demotion_rank"] = hit.get("rerank_rank", hit.get("rank", rank))
        hit["final_rank"] = rank
        hit["rank"] = rank
        hit.setdefault("boilerplate_demoted", False)
        hit.setdefault("boilerplate_lines", [])
        hit.setdefault("boilerplate_coverage", 0.0)
    if top_k is not None:
        result = result[:top_k]
    return result
