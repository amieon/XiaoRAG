"""规划 LLM 与证据复核 LLM；两者都只能提出计划，由运行时决定是否执行。"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from .context_views import context_review_view, model_evidence_view
from .ledger import LEDGER_REVIEWER_EXTRA, sanitize_ledger_notes
from .model_client import ModelCallBudget, OpenAICompatibleChatClient, complete_json
from .planning import TASK_TYPES, canonical_plan_json, validate_query_plan
from .prompt_guards import UNTRUSTED_INPUT_NOTICE
from .query_cleaning import QueryRejectedError, sanitize_query_text


EVIDENCE_REVIEW_SCHEMA = "evidence-review.v1"
REVIEW_STATUSES = {"ready", "need_more", "clarify", "impossible"}


@dataclass(frozen=True)
class PlanGuardrails:
    max_groups: int = 8
    max_top_k: int = 20
    max_candidate_k: int = 200
    max_context_budget_chars: int = 12000
    max_refill_rounds: int = 2
    allowed_document_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in (
            "max_groups", "max_top_k", "max_candidate_k", "max_context_budget_chars",
        ):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"plan_guardrail_{name}_must_be_positive_integer")
        if type(self.max_refill_rounds) is not int or not 0 <= self.max_refill_rounds <= 2:
            raise ValueError("plan_guardrail_max_refill_rounds_must_be_0_1_or_2")
        if self.max_candidate_k < self.max_top_k:
            raise ValueError("plan_guardrail_max_candidate_k_must_cover_max_top_k")
        documents = self.allowed_document_ids
        if (
            not isinstance(documents, (list, tuple))
            or any(not isinstance(item, str) or not item.strip() for item in documents)
            or len(set(documents)) != len(documents)
        ):
            raise ValueError("plan_guardrail_allowed_document_ids_require_unique_string_list")
        object.__setattr__(self, "allowed_document_ids", tuple(item.strip() for item in documents))

    def constrain(self, value: Mapping[str, Any]) -> dict[str, Any]:
        plan = validate_query_plan(value)
        if len(plan["evidence_groups"]) > self.max_groups:
            raise ValueError("query_plan_evidence_group_budget_exceeded")
        if self.allowed_document_ids:
            allowed = set(self.allowed_document_ids)
            if plan["document_ids"] and not set(plan["document_ids"]).issubset(allowed):
                raise ValueError("query_plan_document_scope_escapes_runtime_scope")
            if not plan["document_ids"]:
                plan["document_ids"] = list(self.allowed_document_ids)
                # 规范化后的组级空范围表示继承计划范围，无需逐组复制。
            plan = validate_query_plan(plan)
        limits = plan["limits"]
        if limits["top_k"] > self.max_top_k or limits["candidate_k"] > self.max_candidate_k:
            raise ValueError("query_plan_retrieval_budget_exceeded_runtime_guardrail")
        if limits["context_budget_chars"] > self.max_context_budget_chars:
            raise ValueError("query_plan_context_budget_exceeded_runtime_guardrail")
        if limits["max_refill_rounds"] > self.max_refill_rounds:
            raise ValueError("query_plan_refill_budget_exceeded_runtime_guardrail")
        return plan


def _group_may_fallback(plan: Mapping[str, Any], group: Mapping[str, Any]) -> bool:
    """routed 模式下可能跨源回退的组：精确类任务且首选 facts。"""
    if plan.get("task_type") not in {"simple_fact", "exact_field"}:
        return False
    return group.get("evidence_source", "auto") in {"auto", "facts"}


def retrieval_call_upper_bound(
    plan: Mapping[str, Any], *, allow_source_fallback: bool = True,
    allow_scope_fallback: bool = True,
) -> int:
    """执行前计算最坏检索调用数，供跨重规划轮次的硬预算准入。

    可能跨源回退的组按两倍计：这是保守上界，always_units 等消融模式会略高估，
    但绝不会低估而让检索预算被悄悄突破。
    """
    refill_rounds = plan["limits"]["max_refill_rounds"]
    total = 0
    for group in plan["evidence_groups"]:
        group_total = 1  # 第 0 轮
        if group["required"] and refill_rounds >= 1:
            group_total += 1
        if group["required"] and refill_rounds >= 2:
            group_total += len(group["refill_queries"])
        multiplier = 1
        if allow_source_fallback and _group_may_fallback(plan, group):
            multiplier *= 2
        if allow_scope_fallback and (
            group.get("title_paths") or plan.get("title_paths")
        ):
            multiplier *= 2
        total += group_total * multiplier
    return total


def plan_signature(plan: Mapping[str, Any]) -> str:
    return canonical_plan_json(plan)


def query_signature(plan: Mapping[str, Any]) -> set[tuple[str, tuple[str, ...]]]:
    return {
        (group["query"], tuple(group["document_ids"] or plan["document_ids"]))
        for group in plan["evidence_groups"]
    }


PLANNER_SYSTEM_PROMPT = (
    """你是文档证据规划器，不是回答器。
根据最新用户问题和有限对话历史，把指代改写为独立问题，并输出 query-plan.v1 JSON。
固定的是协议，不是任务内容：证据组数量和查询可按需组合。无法归类时 task_type 使用 generic，并显式给证据组。
比较任务至少两个 required 对称组；多跳任务用 depends_on 表示新计划内部依赖。
只描述需要从文档获取的证据，不描述计算、写作或其他工具步骤。
历史摘要只用于理解对话，不是事实证据。不要输出 principals、凭证、索引路径或额外字段。
所有证据组必须真实必要，不为了凑数拆分。
检索查询语言必须跟随文档/问题语言：英文问题用英文检索词，中文问题用中文检索词，不要把中文疑问词混进英文查询。
计数或枚举类问题（how many／多少／列出全部/all charts 等）的查询要保留被数对象与计数词（如 how many charts／all tables／how many organisations），运行时会据此执行确定性全量扫描。
可选字段 evidence_source（knowledge_units／facts／auto）用于指定该组从哪类索引取证据；不确定时写 auto，由运行时按任务类型路由。表格任务不得写 facts，比较任务的各组必须写同一个值。
可选字段 title_paths 是章节范围：数组的数组，每条路径是标题层级序列（如 [["第一章","1.2 范围"]]），命中时包含该章节及其全部子章节。
只在问题明确指向某个章节时填写；不确定就留空，范围过窄时运行时会回退到全局。
只输出 JSON 对象，不要输出 Markdown 代码围栏或解释。
输出对象必须严格采用以下字段形状；示例中的查询文字按实际问题替换，schema_version 必须逐字等于 query-plan.v1：
{
  "schema_version": "query-plan.v1",
  "query": "独立检索问题",
  "task_type": "generic",
  "document_ids": [],
  "evidence_groups": [
    {
      "group_id": "g1",
      "query": "独立检索问题",
      "required": true,
      "document_ids": [],
      "depends_on": [],
      "min_evidence_count": 1,
      "min_document_count": 1,
      "refill_queries": []
    }
  ],
  "limits": {
    "top_k": 10,
    "candidate_k": 50,
    "rrf_k": 60,
    "dense_weight": 1.0,
    "bm25_weight": 1.0,
    "max_refill_rounds": 2,
    "context_budget_chars": 12000
  }
}
task_type 只能是 generic、simple_fact、semantic、exact_field、table、comparison、multi_hop。
不得省略或改写 schema_version，不得把 query-plan.v1 放进其他字段。"""
    + "\n"
    + UNTRUSTED_INPUT_NOTICE
)


class QueryPlanner:
    def __init__(
        self, client: OpenAICompatibleChatClient, *, guardrails: PlanGuardrails,
        max_tokens: int = 2400, response_format: bool = True,
    ) -> None:
        self.client = client
        self.guardrails = guardrails
        self.max_tokens = max_tokens
        self.response_format = response_format
        self.system_prompt = PLANNER_SYSTEM_PROMPT + (
            "\n运行时硬上限（输出必须满足，不能指望事后修正）："
            f"evidence_groups 数量 ≤ {guardrails.max_groups}；"
            f"limits.top_k ≤ {guardrails.max_top_k}；"
            f"limits.candidate_k ≤ {guardrails.max_candidate_k}；"
            f"limits.context_budget_chars ≤ {guardrails.max_context_budget_chars}；"
            f"limits.max_refill_rounds ≤ {guardrails.max_refill_rounds}。"
            "比较任务仍必须至少两个 required 对称证据组。"
        )

    def plan(
        self, question: str, history: Mapping[str, Any], *, budget: ModelCallBudget,
        disable_thinking: bool | None = None,
    ) -> dict[str, Any]:
        if not isinstance(question, str) or not question.strip():
            raise ValueError("chat_question_requires_nonempty_string")
        try:
            cleaned = sanitize_query_text(question, name="chat_question")
        except QueryRejectedError as exc:
            raise ValueError(str(exc)) from exc
        return complete_json(
            self.client, system_prompt=self.system_prompt,
            payload={"latest_question": cleaned, "history": deepcopy(history)},
            validator=self.guardrails.constrain, budget=budget,
            max_tokens=self.max_tokens, response_format=self.response_format,
            disable_thinking=disable_thinking,
        )


def _review_text(value: Any, name: str, *, allow_empty: bool = True) -> str:
    if not isinstance(value, str) or (not allow_empty and not value.strip()):
        raise ValueError(f"evidence_review_{name}_requires_string")
    return " ".join(value.split())


def _review_ids(value: Any, name: str, limit: int = 64) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{name}_requires_string_list")
    result: list[str] = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"{name}_item_requires_nonempty_string")
        result.append(item.strip())
    if len(set(result)) != len(result):
        raise ValueError(f"{name}_must_be_unique")
    if len(result) > limit:
        raise ValueError(f"{name}_limited_to_{limit}")
    return result


def sanitize_condition_checks(value: Any, *, limit: int = 10) -> list[dict[str, str]]:
    """宽松清洗 condition_checks：格式瑕疵静默归一，绝不抛 ValueError 触发额外纠错调用。"""
    if not isinstance(value, list):
        return []
    out: list[dict[str, str]] = []
    for item in value:
        if len(out) >= limit:
            break
        if not isinstance(item, Mapping):
            continue
        cond = item.get("condition")
        if not isinstance(cond, str) or not cond.strip():
            continue
        raw_status = str(item.get("status") or "").strip().lower()
        status = "supported" if raw_status == "supported" else "missing"
        raw_span = item.get("evidence_span")
        span = raw_span.strip()[:400] if isinstance(raw_span, str) else ""
        out.append({
            "condition": cond.strip()[:200],
            "status": status,
            "evidence_span": span if status == "supported" else "",
        })
    return out


def validate_evidence_review(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError("evidence_review_requires_object")
    allowed = {
        "schema_version", "status", "reason", "clarification", "query", "task_type",
        "document_ids", "new_evidence_groups", "limits",
        "answer_evidence_ids", "open_evidence_ids", "ledger_notes",
        "condition_checks",
    }
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise ValueError(f"evidence_review_unknown_fields:{','.join(unknown)}")
    if value.get("schema_version") != EVIDENCE_REVIEW_SCHEMA:
        raise ValueError("unsupported_evidence_review_schema")
    status = value.get("status")
    if status not in REVIEW_STATUSES:
        raise ValueError("unsupported_evidence_review_status")
    task_type = value.get("task_type", "generic")
    if task_type not in TASK_TYPES:
        raise ValueError("unsupported_evidence_review_task_type")
    groups = value.get("new_evidence_groups", [])
    if not isinstance(groups, list):
        raise ValueError("evidence_review_new_groups_require_list")
    documents = value.get("document_ids", [])
    if not isinstance(documents, list) or any(not isinstance(item, str) or not item.strip() for item in documents):
        raise ValueError("evidence_review_document_ids_require_string_list")
    if len(set(documents)) != len(documents):
        raise ValueError("evidence_review_document_ids_must_be_unique")
    limits = value.get("limits", {})
    if not isinstance(limits, Mapping):
        raise ValueError("evidence_review_limits_require_object")
    answer_evidence_ids = _review_ids(
        value.get("answer_evidence_ids"), "evidence_review_answer_evidence_ids",
    )
    open_evidence_ids = _review_ids(
        value.get("open_evidence_ids"), "evidence_review_open_evidence_ids", limit=4,
    )
    result = {
        "schema_version": EVIDENCE_REVIEW_SCHEMA,
        "status": status,
        "reason": _review_text(value.get("reason"), "reason", allow_empty=False),
        "clarification": _review_text(value.get("clarification", ""), "clarification"),
        "query": _review_text(value.get("query", ""), "query"),
        "task_type": task_type,
        "document_ids": list(documents),
        "new_evidence_groups": deepcopy(groups),
        "answer_evidence_ids": answer_evidence_ids,
        "open_evidence_ids": open_evidence_ids,
        "limits": deepcopy(dict(limits)),
    }
    if status == "need_more":
        if not result["query"] or not groups:
            raise ValueError("evidence_review_need_more_requires_query_and_new_groups")
    else:
        if groups:
            raise ValueError("evidence_review_terminal_status_cannot_add_groups")
    if status == "clarify" and not result["clarification"]:
        raise ValueError("evidence_review_clarify_requires_clarification")
    # 可选字段：仅当审稿模型显式输出时保留并宽松清洗；未输出时不新增键，保证旧契约与旧测试完全一致。
    # 宽松清洗绝不抛 ValueError，避免笔记本笔记格式小瑕疵触发 complete_json 额外纠错调用。
    if "ledger_notes" in value:
        result["ledger_notes"] = sanitize_ledger_notes(value.get("ledger_notes"))
    # 可选条件槽位字段：与 ledger_notes 同样仅在模型显式输出时保留并宽松清洗，未输出不新增键。
    if "condition_checks" in value:
        result["condition_checks"] = sanitize_condition_checks(value.get("condition_checks"))
    return result


REVIEWER_SYSTEM_PROMPT = (
    """你是证据复核器，不是最终回答器。
阅读所有已保留证据、各轮覆盖和缺口，判断当前证据能否支持用户问题。
record_type=fact 的内容是源知识单元的派生事实而非逐字原文；复核时不得把它当作额外的独立原文佐证。
status 只能是 ready、need_more、clarify、impossible：
ready=可以回答；need_more=仍需新文档证据；clarify=必须先向用户澄清；impossible=在现有范围内无法继续。
reason 必填。need_more 时必须给独立 query 和 new_evidence_groups，task_type 可用 generic。
比较完整性：问题要求最大、最小、最多、最高、最早、排名、唯一候选或完整比较（包括 which/who/most/best/least/first 等表述）时，ready 前必须确认证据覆盖了全部需要比较的候选对象或完整对比表／清单；只看到某一个或部分候选的数值，不得以“已见证据中的最大值”判 ready，应判 need_more 并要求补检完整对比表或全部候选对象。
补检查询语言必须跟随文档语言：英文文档用英文查询词，中文文档用中文查询词。
补检查询必须紧扣原问题的对象、指标与比较维度：不得把原问题的指标替换成文档里相近的其他指标，也不得把问题改写为另一个统计口径；ready 时证据必须直接对应原问题的对象、指标和时间范围。
clarify 只在问题缺少无法从证据恢复的关键指代（如未指明对象且证据无法唯一确定）时使用。问题表述有字面多义但其中一种最自然、能由现有证据支撑时，按最自然口径直接作答并在 reason 说明所采口径，不得要求用户澄清。
问题要求取某个具体取值（URL、编号、日期、名称等）时，只要证据中已出现与问题描述直接对应的取值（例如同页唯一的短链接），即可判 ready；不得仅因同页某条 asset 记录没有图题或 OCR 文本而判 need_more。
计数或枚举类问题（how many／多少／列出全部）若证据里仍有 retrieval_mode=full_scan 的全量枚举记录（record_type=asset 的资产清单，或 full_scan_kind 为 visual_unit／section_unit 的全量单元），应直接依据这些全量记录统计，不得在清单之外追加“逐条属性注记必须齐全”之类的要求；仅在清单明显缺页或确属其他口径时才判 need_more，且补检查询需保留 how many／all 与被数对象。
新组是新计划内部的证据需求，不得依赖旧计划 group_id；不得重复已有查询，不得根据检索分数判断正确性。
answer_evidence_ids：status=ready 时必填，从证据视图里挑出最终回答所依据的 evidence_id（至少 1 个，只能引用视图中出现过的 id；计数或枚举题把被统计的清单条目都列出）。非 ready 时用空数组。
open_evidence_ids：若某条 record_type=asset 的资产清单记录（正文为空、只有 caption）看起来藏着答案，而且它的图块正文不在证据视图里，就把它在证据视图里的 evidence_id 填进来；status=need_more 时系统下一轮会注入该图块的识别正文，status=ready 或已没有下一轮时系统会把对应真实图片直接交给最终回答器（若运行时已启用视觉）。最多 4 个；need_more 仍照常给出 query 与 new_evidence_groups，没有这种请求时用空数组。
ready、impossible 不需要 new_evidence_groups；clarify 必须给 clarification。
不要输出自然语言答案、principals、凭证、索引路径、decision 或额外字段。只输出 JSON 对象，不要输出 Markdown 代码围栏或解释。
schema_version 必须逐字等于 evidence-review.v1。ready 或 impossible 时严格采用以下字段形状：
{
  "schema_version": "evidence-review.v1",
  "status": "ready",
  "reason": "证据是否充分的理由",
  "clarification": "",
  "query": "",
  "task_type": "generic",
  "document_ids": [],
  "new_evidence_groups": [],
  "answer_evidence_ids": ["ev_在证据视图中出现的id"],
  "open_evidence_ids": [],
  "limits": {}
}
clarify 时使用相同字段形状，把 status 改为 clarify，并在 clarification 填写必须向用户提出的问题；new_evidence_groups 仍为空数组。
need_more 时严格采用以下字段形状，查询文字和证据组按实际缺口替换：
{
  "schema_version": "evidence-review.v1",
  "status": "need_more",
  "reason": "仍缺少什么证据",
  "clarification": "",
  "query": "新的独立检索问题",
  "task_type": "generic",
  "document_ids": [],
  "new_evidence_groups": [
    {
      "group_id": "g1",
      "query": "新的独立检索问题",
      "required": true,
      "document_ids": [],
      "depends_on": [],
      "min_evidence_count": 1,
      "min_document_count": 1,
      "refill_queries": []
    }
  ],
  "answer_evidence_ids": [],
  "open_evidence_ids": [],
  "limits": {
    "top_k": 10,
    "candidate_k": 50,
    "rrf_k": 60,
    "dense_weight": 1.0,
    "bm25_weight": 1.0,
    "max_refill_rounds": 2,
    "context_budget_chars": 12000
  }
}
不得省略或改写 schema_version，不得用 decision 替代 status。"""
    + "\n"
    + UNTRUSTED_INPUT_NOTICE
)


REVIEWER_REFILL_QUERY_V2_EXTRA = (
    "补充补检改写规则（need_more 时遵守）："
    "1）把缺口拆成 2~4 个简短、各自只查一个事实的 new_evidence_groups 并行子查询（每个 query 尽量控制在 5~18 个英文词"
    "或短中文关键词组合，聚焦专名/指标/年份/图表名），不要写堆砌整题背景的长复合句；"
    "2）不要把定位图片/地图/章节位置的页码数字（如 page 3、page 6）当作数据所在页的硬过滤条件写进每个补检 query，"
    "数据表/人口/数值可能在其他页，独立成组检索更容易命中。"
    "3）条件忠实边界：题面中的页码（如 map on Page 3 的 Page 3）常只是图/表的位置参照，不是数据取值条件，"
    "允许跨页检索关联表格或数值所在页；但题面明确写出的年份/期间、人群对象（如年龄组）和机构/公司/产品主体"
    "不可擅自替换成其他年份、其他人群或其他公司主体（例如问 Apple Inc. 时不得拿文档主体的其他公司工厂数据顶替判 ready）。"
    "4）缺失不等于零、禁止借相邻实体凑数：表格/清单未列出某实体时，不得直接推断其数值为 0"
    "（除非原文明确写出 0，或题面问的就是该清单内某类条目的个数）；比较/求差时若其中一方实体未出现，"
    "判 need_more（补检后仍无则 impossible），不得拿相邻列其他实体（如把 Airbus 当 Boeing）的数值代入计算。"
    "题面问某页的图或图标题时，若该页只有章节文字或标题、没有对应图或图题，不得拿章节标题或其他页标题顶替判 ready。"
    "5）全量资产清单与页码口径：retrieval_mode=full_scan 且 full_scan_kind=asset_inventory 的 asset inventory 记录"
    "是对当前文档索引内全部资产的完整枚举，其 text 中的 page N 与 page_numbers 均为 PDF 物理页码；"
    "目录（Table of Contents）里的页码数字常是原书印刷页码。节选/分册 PDF 的物理页数可能远小于目录印刷页码，"
    "判“清单缺页”前须先核对是否混用了两套页码口径，不得仅因目录印刷页码大于资产清单最大物理页码就认定清单缺页而判 need_more。"
)


REVIEW_CONDITION_GATE_EXTRA = (
    "补充审稿契约（条件槽位核验与按需开图；仅在本补充段存在时生效，且优先于前文冲突表述）："
    "1）open_evidence_ids 通用化为「请求查看证据原图」动作（不限于 record_type=asset 的空卡片）："
    "当题目答案依赖文本/OCR 未完整保留的视觉信息（如颜色与字体样式、图形内细节与计数、空间布局、"
    "界面或图片外观等，类型不限），而当前文本证据不足以确认时，把证据视图里最相关的 evidence_id"
    "（可以是该页的文本行、表格行或资产卡片 ID）填进 open_evidence_ids（最多 4 个）。"
    "特别注意：当你因文本缺少视觉细节而准备判 impossible 时，若原图可能含有答案，仍要判 impossible"
    "（answer_evidence_ids 按规则留空数组），同时把这些相关证据 ID 填进 open_evidence_ids——"
    "系统会把这些原图交给最终回答器查看后再决定作答还是拒答；确实无需看图时才留空 open_evidence_ids。"
    "2）每次复核在原有 JSON 字段之外必须额外输出顶层字段 condition_checks（JSON 数组；"
    "所有 status 都输出，确实没有显式限定条件时输出 []；不改动 schema_version 与其他原有字段规则）。"
    "从题面提取回答本题必须满足的显式限定条件（时间/年份/日期、人群/对象/机构/产品型号、地点区域、"
    "指标口径、颜色样式等，类型不限），一般 1~5 个最关键条件（最多 8 个，不要罗列无关背景信息）。"
    "注意：题面中的页码/图号若只是告诉你在哪里找图或找表的位置参照，不是数据取值条件，不得因跨页找到"
    "对应图表内容就把它判 missing；只有题目明确要求在该条件下的事实数据或内容时才列为条件槽位。"
    "每项格式严格为：{\"condition\": \"题面条件原话短句\", \"status\": \"supported\" 或 \"missing\", "
    "\"evidence_span\": \"证据原文片段或空字符串\"}："
    "a) supported：当前文本证据中有直接满足该条件的事实数据，evidence_span 必须逐字照抄某条 evidence 的 "
    "text 字段里的一段连续原文（含足够上下文、总长至少 4 个字符以上，约 5~40 个英文词；不得翻译、改写、"
    "拼接两句或加省略号，也不要只写一个孤零零的单数字）；"
    "b) missing：证据里没有该条件本身的数据，只有相邻年份、其他对象、其他人群或其他指标等替代数据，"
    "evidence_span 写 \"\"；"
    "c) 合法等价表述算 supported（如 FY18 对应 2018 财年、表头 2017-2019 区间明确涵盖所问年份、"
    "上下文明确指代该年的表述、同义称谓），此时照抄包含该等价表述的原句作为 evidence_span。"
    "3）状态联动规则：只要 condition_checks 中存在任一 missing 条件，不得判 ready："
    "若仍有补检机会且缺失的是文本可检索的数据，判 need_more 并给出针对该缺失条件本身的补检 query 与 "
    "new_evidence_groups；若补检后仍无或确认当前范围不含该条件，判 impossible 并在 reason 写明缺少哪项条件"
    "（若需核对原图同时填 open_evidence_ids）。若所有条件均 supported，再按原有证据充分性规则判断 status。"
    "4）条件粒度防误伤补充（优先于前文“最自然口径”与“未列出不得推断为 0”等相关表述）："
    "a) 计数零值不属条件缺失：题面问数量/个数（how many / 多少等）且当前证据已完整枚举题面指定的范围（如全文、指定页码或完整清单）时，"
    "该范围内未出现被问对象属于有效计数 0，不应把被问对象名本身勾成 missing；请把题面指定的范围条件核验为 supported"
    "（span 照抄体现该范围已枚举清单或覆盖范围的原文），按正常规则判 ready，把具体计数交由回答器计算；"
    "只有范围本身未覆盖完整、或时间/主体等范围条件本身不符时才勾 missing。"
    "b) 显式专有主体不得按“最自然口径”替换：题面明确写出的机构、公司、型号、产品、人名等专有主体名称若在证据中未出现，"
    "只出现拼写相近或同领域的另一主体名称时，即便你认为二者最可能指同一对象或题面存在笔误，也必须把该主体条件勾为 missing（evidence_span 留空），"
    "严禁拿另一主体的原文片段冒充 supported，也不得援引“按最自然口径作答”而判 ready。"
)


class EvidenceReviewer:
    def __init__(
        self, client: OpenAICompatibleChatClient, *, max_tokens: int = 2400,
        response_format: bool = True, guardrails: PlanGuardrails | None = None,
        extra_system_rules: str = "",
    ) -> None:
        self.client = client
        self.max_tokens = max_tokens
        self.response_format = response_format
        self.guardrails = guardrails
        if not isinstance(extra_system_rules, str):
            raise ValueError("reviewer_extra_system_rules_requires_string")
        self.extra_system_rules = extra_system_rules.strip()
        self.system_prompt = REVIEWER_SYSTEM_PROMPT + (
            "\n运行时检索预算（need_more 补检会按此执行，仍须输出 limits 字段）："
            f"top_k={guardrails.max_top_k}，candidate_k={guardrails.max_candidate_k}，"
            f"context_budget_chars={guardrails.max_context_budget_chars}。"
            if guardrails is not None else ""
        ) + ("\n" + self.extra_system_rules if self.extra_system_rules else "")

    def review(
        self, question: str, contexts: Sequence[Mapping[str, Any]],
        evidence_view: Mapping[str, Any], previous_reviews: Sequence[Mapping[str, Any]],
        *, budget: ModelCallBudget, disable_thinking: bool | None = None,
        ledger_active: bool = False, ledger_context: Mapping[str, Any] | None = None,
        ledger_extra: str = "", conversation_context: str = "",
    ) -> dict[str, Any]:
        system_prompt = self.system_prompt
        prev_reviews = deepcopy(list(previous_reviews))
        payload: dict[str, Any] = {
            "question": question,
            "contexts": context_review_view(contexts),
            "evidence": model_evidence_view(evidence_view),
            "previous_reviews": prev_reviews,
        }
        if isinstance(conversation_context, str) and conversation_context.strip():
            system_prompt = system_prompt + (
                "\nconversation_context 是多轮对话的历史背景（早期摘要与近期问答），仅用于理解当前 question 中的代词、"
                "省略与指代对象；它不是文档证据，具体事实与数值仍须来自 evidence 文本。"
            )
            payload["conversation_context"] = conversation_context.strip()[:4000]
        if ledger_active:
            system_prompt = system_prompt + "\n" + LEDGER_REVIEWER_EXTRA
            if ledger_extra:
                system_prompt = system_prompt + "\n" + str(ledger_extra)
            payload["candidate_ledger"] = deepcopy(dict(ledger_context)) if isinstance(
                ledger_context, Mapping
            ) else {"schema": "candidate-ledger-view.v1", "include_count": 0, "items": []}
            # 合并后的 candidate_ledger 已包含各轮笔记，previous_reviews 不再重复携带原始 ledger_notes 以省 token。
            for item in prev_reviews:
                if isinstance(item, dict):
                    item.pop("ledger_notes", None)
        review = complete_json(
            self.client, system_prompt=system_prompt,
            payload=payload,
            validator=validate_evidence_review, budget=budget,
            max_tokens=self.max_tokens, response_format=self.response_format,
            disable_thinking=disable_thinking,
        )
        if self.guardrails is not None and review["status"] == "need_more":
            # 补检是为了找回上一轮漏掉的证据；固定用满运行时检索预算，
            # 避免模型沿用提示词示例里的 top_k=10 / context=12000 再次漏检。
            limits = dict(review.get("limits") or {})
            top_k = self.guardrails.max_top_k
            limits.update({
                "top_k": top_k,
                "candidate_k": min(
                    max(top_k, limits.get("candidate_k") or 0, 50),
                    self.guardrails.max_candidate_k,
                ),
                "context_budget_chars": self.guardrails.max_context_budget_chars,
            })
            review["limits"] = limits
        return review


def plan_from_review(review: Mapping[str, Any], original_question: str) -> dict[str, Any]:
    review = validate_evidence_review(review)
    if review["status"] != "need_more":
        raise ValueError("evidence_review_is_not_replan_request")
    return validate_query_plan({
        "schema_version": "query-plan.v1",
        "query": review["query"] or original_question,
        "task_type": review["task_type"],
        "document_ids": review["document_ids"],
        "evidence_groups": review["new_evidence_groups"],
        "limits": review["limits"],
    })
