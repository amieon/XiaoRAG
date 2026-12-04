"""供 ecall 等 OpenAI 兼容 Agent 使用的只读文档证据工具 ABI。

模型可以描述证据需求，但不能传入身份、DSN、索引路径或突破运行时预算。
"""
from __future__ import annotations

import json
from typing import Any, Iterable, Mapping

from .planning import TASK_TYPES, build_query_plan
from .service import EvidenceTaskService


DOCUMENT_CONTEXT_TOOL_NAME = "get_document_context"
DOCUMENT_CONTEXT_TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": DOCUMENT_CONTEXT_TOOL_NAME,
        "description": (
            "按必要证据组获取可追溯文档上下文。比较简单任务必须给对称证据组；"
            "多跳任务用 depends_on 声明依赖。返回不足或缺口时不得编造确定性结论。"
        ),
        "parameters": {
            "type": "object", "additionalProperties": False,
            "properties": {
                "query": {"type": "string", "description": "原始用户问题"},
                "task_type": {"type": "string", "enum": sorted(TASK_TYPES), "default": "semantic"},
                "document_ids": {
                    "type": "array", "items": {"type": "string"}, "default": [],
                    "description": "可选文档范围；最终仍受调用方权限约束",
                },
                "evidence_groups": {
                    "type": "array",
                    "description": "语义任务可省略；其他任务必须显式描述必要证据组",
                    "items": {
                        "type": "object", "additionalProperties": False,
                        "properties": {
                            "group_id": {"type": "string"},
                            "query": {"type": "string"},
                            "required": {"type": "boolean", "default": True},
                            "document_ids": {"type": "array", "items": {"type": "string"}},
                            "depends_on": {"type": "array", "items": {"type": "string"}},
                            "min_evidence_count": {"type": "integer", "minimum": 1, "default": 1},
                            "min_document_count": {"type": "integer", "minimum": 1, "default": 1},
                            "refill_queries": {
                                "type": "array", "items": {"type": "string"}, "maxItems": 4,
                            },
                        },
                        "required": ["query"],
                    },
                },
                "top_k": {"type": "integer", "minimum": 1, "default": 10},
                "candidate_k": {"type": "integer", "minimum": 1, "default": 50},
                "context_budget_chars": {"type": "integer", "minimum": 1, "default": 12000},
                "max_refill_rounds": {"type": "integer", "minimum": 0, "maximum": 2, "default": 2},
            },
            "required": ["query"],
        },
    },
}


def execute_document_context_tool(
    arguments: str | Mapping[str, Any], *, service: EvidenceTaskService,
    principals: Iterable[str], max_top_k: int = 20, max_candidate_k: int = 200,
    max_context_budget_chars: int = 30000,
) -> str:
    """执行一次受控工具调用；principals 只能由运行时绑定，不能来自 arguments。"""
    if isinstance(arguments, str):
        try:
            value = json.loads(arguments)
        except json.JSONDecodeError as exc:
            raise ValueError("document_context_tool_arguments_must_be_json_object") from exc
    elif isinstance(arguments, Mapping):
        value = dict(arguments)
    else:
        raise ValueError("document_context_tool_arguments_must_be_json_object")
    if not isinstance(value, dict):
        raise ValueError("document_context_tool_arguments_must_be_json_object")
    allowed = {
        "query", "task_type", "document_ids", "evidence_groups",
        "top_k", "candidate_k", "context_budget_chars", "max_refill_rounds",
    }
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise ValueError(f"document_context_tool_unknown_fields:{','.join(unknown)}")
    limits = {
        key: value[key] for key in (
            "top_k", "candidate_k", "context_budget_chars", "max_refill_rounds",
        ) if key in value
    }
    plan = build_query_plan(
        value.get("query"), task_type=value.get("task_type", "semantic"),
        evidence_groups=value.get("evidence_groups"),
        document_ids=value.get("document_ids", []), limits=limits,
    )
    actual = plan["limits"]
    if actual["top_k"] > max_top_k or actual["candidate_k"] > max_candidate_k:
        raise ValueError("document_context_tool_retrieval_budget_exceeded")
    if actual["context_budget_chars"] > max_context_budget_chars:
        raise ValueError("document_context_tool_context_budget_exceeded")
    result = service.build_task_context(plan, principals=principals)
    return json.dumps(result, ensure_ascii=False, allow_nan=False)
