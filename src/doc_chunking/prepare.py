"""可单独运行的切块前处理链，不生成知识单元或父子块。"""
from __future__ import annotations

from copy import deepcopy
from typing import Any

from .cross_page_paragraphs import propose_cross_page_paragraph_relations
from .formats import format_groups
from .model import normalize_document
from .preprocess import preprocess_document
from .relations import propose_cross_page_table_relations


DEFAULT_CONFIG = {
    "preprocess": {
        "strip_furniture": True,
        "strip_toc": True,
        "merge_cross_page": True,
        # 跨页自动接受策略：表格默认接受（提案本身就要求显式续表标记或完全相同的
        # 重复表头）；段落默认不合并，按置信档位显式开启。
        "cross_page_auto_accept": {"table": True, "paragraph": "no"},
    },
    "formats": {
        "slide_merge_below_chars": 0,
        "slide_merge_max_chars": 800,
        "excel_rows_per_group": 10,
        "excel_header_mode": "first_candidate",
    },
}


def _config(config: dict[str, Any] | None) -> dict[str, Any]:
    if config is None:
        return deepcopy(DEFAULT_CONFIG)
    if not isinstance(config, dict):
        raise ValueError("chunk_preprocess_config_requires_object")
    result = deepcopy(config)
    for section in ("preprocess", "formats"):
        value = result.get(section)
        if value is None:
            result[section] = deepcopy(DEFAULT_CONFIG[section])
        elif not isinstance(value, dict):
            raise ValueError(f"chunk_preprocess_{section}_requires_object")
    return result


_PARAGRAPH_TIERS = {"no": set(), "high": {"high"}, "medium": {"high", "medium"}}


def _cross_page_policy(settings: dict[str, Any]) -> dict[str, Any]:
    """读取并校验跨页自动接受策略；缺省时使用 DEFAULT_CONFIG 的保守默认值。"""
    policy = settings.get("cross_page_auto_accept")
    if policy is None:
        policy = deepcopy(DEFAULT_CONFIG["preprocess"]["cross_page_auto_accept"])
    if not isinstance(policy, dict):
        raise ValueError("cross_page_auto_accept_requires_object")
    table = policy.get("table", True)
    if type(table) is not bool:
        raise ValueError("cross_page_auto_accept_table_must_be_boolean")
    paragraph = policy.get("paragraph", "no")
    if paragraph not in _PARAGRAPH_TIERS:
        raise ValueError("cross_page_auto_accept_paragraph_must_be_no_high_or_medium")
    return {"table": table, "paragraph": paragraph}


def _apply_auto_accept(
    proposals: list[dict[str, Any]], *, kind: str, policy: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """按策略把候选标成已接受，并返回逐条决策记录。

    接受只是把关系标成 accepted；真正合并仍由 preprocess_document 的门禁执行，
    依赖、页码连续性与类型一致性等检查一条都不会少。
    """
    relations: list[dict[str, Any]] = []
    decisions: list[dict[str, Any]] = []
    for proposal in proposals:
        metadata = proposal.get("metadata") if isinstance(proposal.get("metadata"), dict) else {}
        tier = metadata.get("confidence_tier")
        if kind == "table":
            accept = policy["table"]
            rule = "table_default_auto_accept" if accept else "table_policy_disabled"
        else:
            accept = tier in _PARAGRAPH_TIERS[policy["paragraph"]]
            rule = f"paragraph_policy:{policy['paragraph']}"
        decisions.append({
            "relation_id": proposal.get("relation_id"),
            "relation_type": proposal.get("relation_type"),
            "source_id": proposal.get("source_id"),
            "target_id": proposal.get("target_id"),
            "confidence_tier": tier,
            "evidence": deepcopy(proposal.get("evidence") or []),
            "policy": rule,
            "accepted": accept,
        })
        relation = deepcopy(proposal)
        if accept:
            relation["accepted"] = True
            relation["decision"] = "accepted"
            relation["status"] = "accepted"
            accepted_metadata = deepcopy(metadata)
            accepted_metadata.update({
                "accepted": True, "decision": "accepted", "status": "accepted",
                "acceptance": {"mode": "auto", "policy": rule},
            })
            relation["metadata"] = accepted_metadata
        relations.append(relation)
    return relations, decisions


def prepare_document(
    ir: dict[str, Any],
    native: dict[str, Any] | None = None,
    source_manifest: dict[str, Any] | None = None,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """执行 normalize → preprocess → format_groups，返回未切块的中间结果。

    profiles 不在这里消费。format_result 为 None 表示普通文档；为字典时仅表示
    已识别 PPT/Excel 自然单元，不代表已经生成父块或子块。
    """
    settings = _config(config)
    native = {} if native is None else native
    source_manifest = {} if source_manifest is None else source_manifest
    if not isinstance(native, dict) or not isinstance(source_manifest, dict):
        raise ValueError("native_and_manifest_require_objects")
    blocks = normalize_document(ir)
    proposed_relations = propose_cross_page_table_relations(
        blocks, ir.get("relations", []) or [], native=native,
    )
    proposed_paragraph_relations = propose_cross_page_paragraph_relations(
        blocks, ir.get("relations", []) or [], ir=ir,
    )
    policy = _cross_page_policy(settings["preprocess"])
    table_relations, table_decisions = _apply_auto_accept(
        proposed_relations, kind="table", policy=policy,
    )
    paragraph_relations, paragraph_decisions = _apply_auto_accept(
        proposed_paragraph_relations, kind="paragraph", policy=policy,
    )
    cross_page_decisions = [*table_decisions, *paragraph_decisions]
    relation_ir = {
        **ir, "relations": (
            list(ir.get("relations", []) or [])
            + table_relations
            + paragraph_relations
        ),
    }
    cleaned = preprocess_document(blocks, relation_ir, native, settings)
    # 与学长实现一致：格式通道读取原始清单，PPT 备注可从显式排除区按规则恢复；
    # 普通文档后续只消费 cleaned["blocks"]，不会把页眉页脚带回去。
    formatted = format_groups(
        blocks, ir, native, source_manifest, settings,
    )
    warnings = list(dict.fromkeys(
        cleaned["warnings"] + (formatted.get("warnings", []) if formatted else []),
    ))
    return {
        "schema_version": "chunk-preprocess.v1",
        "document_id": ir["document_id"],
        "blocks": cleaned["blocks"],
        "excluded": cleaned["excluded"],
        "merges": cleaned["merges"],
        "proposed_relations": proposed_relations,
        "proposed_paragraph_relations": proposed_paragraph_relations,
        "cross_page_policy": policy,
        "cross_page_decisions": cross_page_decisions,
        "warnings": warnings,
        "format_result": formatted,
        "config": settings,
    }
