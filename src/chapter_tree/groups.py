"""把任意深度章节树变成现有两层父子分块可消费的 flat groups。"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from typing import Any, Sequence


CHAPTER_GROUPS_SCHEMA = "chapter-groups.v1"
STRUCTURE_STRATEGIES = frozenset({"native_fixed", "chapter_tree"})


def chapter_tree_to_groups(
    tree: dict[str, Any], blocks: Sequence[dict[str, Any]], *,
    strategy: str = "chapter_tree",
) -> list[dict[str, Any]]:
    if tree.get("schema_version") != "chapter-tree.v1":
        raise ValueError("groups_require_chapter-tree.v1")
    if strategy not in STRUCTURE_STRATEGIES:
        raise ValueError("unknown_structure_strategy")
    block_map = {block["block_id"]: block for block in blocks}
    nodes = {node["section_id"]: node for node in tree["nodes"]}
    root_id = tree["root_section_id"]
    if root_id not in nodes or len(block_map) != len(blocks):
        raise ValueError("invalid_tree_root_or_duplicate_blocks")
    groups: list[dict[str, Any]] = []
    heading_ids = {
        item["block_id"] for item in tree.get("block_decisions", [])
        if item.get("is_heading") is True
    }

    def emit(
        node: dict[str, Any], block_ids: list[str], *, kind: str,
        inherited: list[str],
    ) -> None:
        if not block_ids:
            return
        group_index = len(groups)
        heading_block_id = node.get("heading_block_id")
        selected = []
        for block_id in block_ids:
            block = dict(block_map[block_id])
            block["metadata"] = dict(block.get("metadata") or {})
            block["metadata"]["chapter_tree"] = {
                "section_id": node["section_id"],
                "title_path": list(node["title_path"]),
                "heading_source": node.get("heading_source"),
                "is_section_heading": block_id == heading_block_id,
            }
            selected.append(block)
        groups.append({
            "group_id": f"{tree['document_id']}:g{group_index:06d}",
            "group_index": group_index,
            "parent_chunk_index": group_index,
            "kind": kind,
            "clause_path": [],
            "title_path": list(node["title_path"]),
            "blocks": selected,
            "atomic": False,
            "strategy": strategy,
            "source_block_ids": list(block_ids),
            "context": {
                "section_id": node["section_id"],
                "section_kind": node["kind"],
                "section_level": node["level"],
                "section_depth": node["depth"],
                "boundary_rule": "first_contentful_descendant_inherits_empty_ancestors",
                "inherited_heading_block_ids": inherited,
                "heading_only_group": all(block_id in heading_ids for block_id in block_ids),
            },
        })

    def visit(node_id: str, inherited_ids: list[str]) -> list[str]:
        node = nodes[node_id]
        direct_ids = list(node["block_ids"])
        content_ids = list(node.get("content_block_ids", []))
        pending = inherited_ids + direct_ids
        if node_id == root_id:
            if content_ids:
                emit(node, direct_ids, kind="flat" if tree["stats"]["flat_document"] else "preamble", inherited=[])
                pending = []
            for child_id in node["child_section_ids"]:
                pending = visit(child_id, [])
            if pending:
                raise ValueError("root_preamble_coverage_failure")
            return []
        if content_ids:
            emit(node, pending, kind="section", inherited=inherited_ids)
            pending = []
        for child_id in node["child_section_ids"]:
            pending = visit(child_id, pending)
        if pending:
            # 标题后没有任何正文也不能静默丢失；明确保留 heading-only group。
            emit(node, pending, kind="section", inherited=inherited_ids)
            pending = []
        return pending

    visit(root_id, [])
    covered = [block_id for group in groups for block_id in group["source_block_ids"]]
    expected = [block["block_id"] for block in blocks]
    if covered != expected:
        counts = Counter(covered)
        missing = sorted(set(expected) - set(covered))
        duplicated = sorted(block_id for block_id, count in counts.items() if count > 1)
        raise ValueError(f"group_source_coverage:missing={missing[:3]},duplicated={duplicated[:3]}")
    return groups


def build_chapter_groups(
    document_id: str,
    groups: Sequence[dict[str, Any]],
    *,
    input_blocks: Sequence[dict[str, Any]],
    strategy: str,
    format_channel: str = "document",
    required_block_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """冻结所有结构策略的唯一切块输入；来源块必须完整且不重复覆盖。

    required_block_ids 用于 PPT/Excel：格式通道可以从原始 IR 恢复显式备注，
    但共享前处理声明的正文块仍必须全部出现。普通文档不传该参数，等价于
    对 input_blocks 做严格、有序、恰好一次覆盖。
    """
    if not isinstance(document_id, str) or not document_id:
        raise ValueError("chapter_groups_document_id_required")
    if not isinstance(strategy, str) or not strategy:
        raise ValueError("chapter_groups_strategy_required")
    allowed = [block["block_id"] for block in input_blocks]
    if len(set(allowed)) != len(allowed):
        raise ValueError("chapter_groups_duplicate_input_block_ids")
    allowed_set = set(allowed)
    expected = list(allowed if required_block_ids is None else required_block_ids)
    if len(set(expected)) != len(expected) or not set(expected) <= allowed_set:
        raise ValueError("chapter_groups_invalid_required_block_ids")

    normalized = []
    covered = []
    for index, raw in enumerate(groups):
        if not isinstance(raw, dict) or not isinstance(raw.get("blocks"), list):
            raise ValueError("chapter_group_requires_block_list")
        group = deepcopy(raw)
        selected = group["blocks"]
        block_ids = []
        for block in selected:
            if not isinstance(block, dict) or not isinstance(block.get("block_id"), str):
                raise ValueError("chapter_group_invalid_block")
            block_ids.append(block["block_id"])
        if len(set(block_ids)) != len(block_ids):
            raise ValueError(f"chapter_group_duplicate_block:{index}")
        unknown = sorted(set(block_ids) - allowed_set)
        if unknown:
            raise ValueError(f"chapter_group_unknown_blocks:{unknown[:3]}")
        for key in ("title_path", "clause_path"):
            value = group.get(key, [])
            if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
                raise ValueError(f"chapter_group_{key}_requires_string_list")
            group[key] = list(value)
        if not isinstance(group.get("context", {}), dict):
            raise ValueError("chapter_group_context_requires_object")
        if not isinstance(group.get("native_refs", []), list):
            raise ValueError("chapter_group_native_refs_requires_list")
        if group.get("text_override") is not None and not isinstance(group.get("text_override"), str):
            raise ValueError("chapter_group_text_override_requires_string_or_null")
        group.update({
            "group_id": f"{document_id}:g{index:06d}",
            "group_index": index,
            "parent_chunk_index": index,
            "source_block_ids": block_ids,
            "strategy": strategy,
            "atomic": bool(group.get("atomic", False)),
        })
        group.setdefault("kind", "body")
        group.setdefault("native_refs", [])
        group.setdefault("context", {})
        group.setdefault("text_override", None)
        normalized.append(group)
        covered.extend(block_ids)

    counts = Counter(covered)
    duplicated = sorted(block_id for block_id, count in counts.items() if count > 1)
    missing = sorted(set(expected) - set(covered))
    if duplicated or missing:
        raise ValueError(f"chapter_groups_source_coverage:missing={missing[:3]},duplicated={duplicated[:3]}")
    if required_block_ids is None and covered != expected:
        raise ValueError("chapter_groups_reading_order_changed")
    return {
        "schema_version": CHAPTER_GROUPS_SCHEMA,
        "document_id": document_id,
        "strategy": strategy,
        "format_channel": format_channel,
        "group_order": "physical_reading_order",
        "parent_child_depth": 2,
        "groups": normalized,
        "self_check": {
            "status": "passed",
            "input_block_count": len(expected),
            "represented_block_count": sum(block_id in set(expected) for block_id in covered),
            "group_count": len(normalized),
            "missing_block_count": 0,
            "duplicate_block_count": 0,
            "heading_only_group_count": sum(
                bool(group["context"].get("heading_only_group")) for group in normalized
            ),
        },
    }


def chapter_groups_document(
    tree: dict[str, Any], blocks: Sequence[dict[str, Any]], *,
    strategy: str = "chapter_tree",
) -> dict[str, Any]:
    if strategy not in STRUCTURE_STRATEGIES:
        raise ValueError("unknown_structure_strategy")
    groups = chapter_tree_to_groups(tree, blocks, strategy=strategy)
    return build_chapter_groups(
        tree["document_id"], groups, input_blocks=blocks, strategy=strategy,
    )


def format_groups_document(
    document_id: str,
    formatted: dict[str, Any],
    *,
    input_blocks: Sequence[dict[str, Any]],
    required_blocks: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """PPT/Excel 自然单元也遵守同一 chapter-groups.v1 交换契约。"""
    return build_chapter_groups(
        document_id,
        formatted.get("groups", []),
        input_blocks=input_blocks,
        required_block_ids=[block["block_id"] for block in required_blocks],
        strategy=formatted["strategy"],
        format_channel=formatted["channel"],
    )
