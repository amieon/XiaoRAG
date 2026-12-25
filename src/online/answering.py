"""回答 LLM 只消费本轮保留证据，并绑定可校验的 evidence_id 引用。"""
from __future__ import annotations

import re
from typing import Any, Mapping, Sequence

from .context_views import model_evidence_view
from .model_client import ModelCallBudget, OpenAICompatibleChatClient, complete_json
from .prompt_guards import UNTRUSTED_INPUT_NOTICE


CHAT_ANSWER_SCHEMA = "chat-answer.v1"


VISION_IMAGE_COUNTING_PROMPT = (
    "\n多图计数与去重规则：当问题要求统计人物或物体的数量时，先按每张独立照片分别计数并在内部汇总，"
    "整页图只用于发现独立裁块未覆盖的对象和核对完整性。同一人物或物体同时出现在整页图与裁块、或出现在不同裁块中时，"
    "只能计数一次；source_type=crop 是局部放大，source_type=page 是整页图。逐图判断但不要重复累计，"
    "最终 answer 仍只给简洁答案与必要引用。"
)


# 通用输出契约：只约束语言、粒度与拒答一致性，不引用任何评测金标字段。
ANSWER_CONTRACT_PROMPT = (
    "回答输出契约（所有问题通用）："
    "1）语言跟随问题：用问题的语言作答（英文问题必须用英文回答），引用文档术语保留原文，不要把英文原文短语翻译成中文作答。"
    "2）列表短粒度序列化：问题要求列出多个条目时，answer 主体使用干净的 JSON 字符串数组，"
    "每个元素只写一个原文短标签、名称或数值（如 yellow、5.3%），严禁在元素内附加解释句、职责说明或括号注释，"
    "也不得把多个独立条目合并成区间或长句；数组元素数量与问题要求的对象个数对齐。"
    "3）禁止自矛盾脏拒答：能给出问题要求的完整答案就直接给结论，绝不先说“证据不足/无法确定/cannot be determined”再列出完整答案；"
    "只有核心对象或指标确实不在证据中时才拒答，且拒答只简短指出缺失项，不顺带罗列邻近百分比、数值或替代名单。"
)


ANSWER_SYSTEM_PROMPT = (
    """你是基于文档证据的回答器。
只能依据输入 evidence 中的正文、派生事实、显式图题，以及随消息附带且标明 evidence_id 的真实图片回答；历史摘要和检索分数都不是事实来源。图片内容只能引用其标明的 evidence_id。
record_type=fact 且 evidence_origin=derived_fact_text 时，文本是从源知识单元派生的事实而非原文；只能按该实验证据作答，不得把它表述为逐字原文。
record_type=table_row 时，text 是该表格行单元格按“表头：值”整理出的结构化文本（非逐字段落原文），row_index 与 table_row_count 分别是行号与全表行数，可据此按行核对与计数。
回答用户实际问题，保留条件、时间、版本、单位和例外，不补全文档没有的信息。
answer_mode=answered 时正常回答。answer_mode=partial 只表示 reviewer 在文本证据阶段曾认为证据不完整，不代表本题必然无法回答：先结合当前全部证据与随消息附带的图片判断用户所问核心对象、数值或名单能否完整回答。能完整回答时必须直接给出答案并将 status 设为 answered，严禁以“证据不足”“无法确定”等拒答措辞开头或收尾；只有核心问题确实无法从现有证据与图片回答时才保持 status=partial，并干净说明具体缺少哪项证据，不要额外罗列容易误导的邻近数值、百分比或候选名单。
随消息附带的 Final Open 图片是 reviewer 尚未评估的新证据。answer_mode=partial 且附带图片时，必须结合图片重新判断原缺口，不得仅因 reviewer 曾说“缺少图像内容”就继续声称证据不足；若图片和其他证据已经足以完整回答用户问题，status 应改为 answered 并直接给出答案，仍有实质缺口时才保持 partial。
仅当输入 conflicts 中与当前问题所问对象、属性和口径直接相关、且会改变本题答案时，才必须在 answer 中说明不同取值并标注对应 evidence_id；不得静默选择其中一个，也不得自行判定哪个取值正确。与问题无关的冲突，以及不影响所问取值的其他时间、预测或口径信息，不得写入 answer，也不要展开解释。
在 answer 中用 [evidence_id] 标注支持相关陈述的证据，并在 evidence_ids 数组列出实际使用的 ID。
只能使用输入中存在的 evidence_id，至少引用一条。不要输出 QueryPlan、权限信息、凭证或额外字段。
只输出 JSON 对象，不要输出 Markdown 代码围栏或解释。严格采用以下字段形状：
{
  "schema_version": "chat-answer.v1",
  "status": "answered",
  "answer": "基于证据的回答 [ev_example]",
  "evidence_ids": ["ev_example"]
}
schema_version 必须逐字等于 chat-answer.v1；answer_mode=answered 时 status 必须为 answered；answer_mode=partial 时遵循上述 Final Open 规则，证据或图片已补足核心问题答案时为 answered，核心问题仍无依据时为 partial。
把 ev_example 替换为输入 evidence 中真实存在的 evidence_id，不得照抄示例 ID，不得增加其他字段。"""
    + "\n"
    + ANSWER_CONTRACT_PROMPT
    + "\n"
    + UNTRUSTED_INPUT_NOTICE
)


def validate_chat_answer(value: Any, *, allowed_evidence_ids: set[str]) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError("chat_answer_requires_object")
    allowed = {"schema_version", "status", "answer", "evidence_ids"}
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise ValueError(f"chat_answer_unknown_fields:{','.join(unknown)}")
    if value.get("schema_version") != CHAT_ANSWER_SCHEMA:
        raise ValueError("unsupported_chat_answer_schema")
    if value.get("status") not in {"answered", "partial"}:
        raise ValueError("unsupported_chat_answer_status")
    answer = value.get("answer")
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("chat_answer_requires_nonempty_answer")
    ids = value.get("evidence_ids")
    if not isinstance(ids, list) or not ids or any(not isinstance(item, str) or not item for item in ids):
        raise ValueError("chat_answer_requires_nonempty_evidence_id_list")
    if len(set(ids)) != len(ids):
        raise ValueError("chat_answer_evidence_ids_must_be_unique")
    if not set(ids).issubset(allowed_evidence_ids):
        raise ValueError("chat_answer_references_evidence_outside_current_context")
    # 数组与正文必须表达同一组引用；正文额外伪造或漏报 evidence_id 也不能通过。
    cited_ids = set(re.findall(r"\[(ev_[A-Za-z0-9_-]+)\]", answer))
    if cited_ids != set(ids):
        raise ValueError("chat_answer_body_and_evidence_id_list_must_match")
    return {
        "schema_version": CHAT_ANSWER_SCHEMA,
        "status": value["status"],
        "answer": answer.strip(),
        "evidence_ids": list(ids),
    }


class EvidenceAnswerer:
    def __init__(
        self, client: OpenAICompatibleChatClient, *, max_tokens: int = 3200,
        response_format: bool = True, output_instruction: str = "",
    ) -> None:
        self.client = client
        self.max_tokens = max_tokens
        self.response_format = response_format
        if not isinstance(output_instruction, str):
            raise ValueError("answer_output_instruction_requires_string")
        self.output_instruction = output_instruction.strip()

    def answer(
        self, question: str, evidence_view: Mapping[str, Any], *,
        answer_mode: str, gaps: Sequence[Mapping[str, Any]], budget: ModelCallBudget,
        images: Sequence[Mapping[str, Any]] = (), disable_thinking: bool | None = None,
    ) -> dict[str, Any]:
        if answer_mode not in {"answered", "partial"}:
            raise ValueError("answer_mode_must_be_answered_or_partial")
        evidence = evidence_view.get("evidence") or []
        if not evidence:
            raise ValueError("answerer_requires_retained_evidence")
        allowed_ids = {row["evidence_id"] for row in evidence}
        synthesis = evidence_view.get("evidence_synthesis")
        synthesis_prompt = ""
        if isinstance(synthesis, Mapping):
            synthesis_prompt = (
                "\nevidence_synthesis 是程序对当前证据做去重和原文定位后的结构化记录，不是额外事实来源。"
                "每条记录必须回查其 quote 和 evidence_id；conflict 非空或记录标为 conflict 时，不得静默选择冲突值。"
                "calculation_results 中给出了通过数值与单位检查的确定性计算，只有其输入记录确实对应问题所问对象、平台、期间和口径时才采用；"
                "quote_source=page_image 的记录来自程序核验后附带的整页图，quote 不要求能在 OCR 文本中找到，可用于补足或纠正该页 OCR 缺漏／错配。"
                "source_mode=verified_page_images 时，records 为空是正常的：直接阅读随消息附带的整页图和 target_scope，以图中明确印出的数值为准；"
                "但答案只能引用当前 evidence 中的真实 evidence_id，且不得把表中不存在的对象写入答案。"
            )
        delivery = evidence_view.get("answer_context_page_delivery")
        delivery_prompt = ""
        if isinstance(delivery, Mapping):
            delivery_prompt = (
                "\nanswer_context_page_delivery 说明随消息附带的候选整页图来自哪些证据页。"
                "它们用于核对原文与跨页信息，不是独立的新事实来源；只采用符合问题目标平台、期间、对象和指标的图内内容，"
                "不要因附带整页而强行使用无关信息。答案仍只能引用当前 evidence 中真实存在的 evidence_id。"
            )
        evidence_prompt = {
            key: value for key, value in model_evidence_view(evidence_view).items()
            if key not in {"evidence_synthesis", "answer_context_page_delivery"}
        }
        payload: dict[str, Any] = {
            "question": question, "answer_mode": answer_mode,
            "evidence": evidence_prompt, "gaps": list(gaps),
        }
        if synthesis_prompt:
            payload["evidence_synthesis"] = synthesis
        if delivery_prompt:
            payload["answer_context_page_delivery"] = delivery
        return complete_json(
            self.client, system_prompt=(
                ANSWER_SYSTEM_PROMPT
                + (VISION_IMAGE_COUNTING_PROMPT if images else "")
                + synthesis_prompt
                + delivery_prompt
                + ("\n" + self.output_instruction if self.output_instruction else "")
            ),
            payload=payload,
            validator=lambda value: validate_chat_answer(value, allowed_evidence_ids=allowed_ids),
            budget=budget, max_tokens=self.max_tokens, response_format=self.response_format,
            images=images, use_reserved=True, disable_thinking=disable_thinking,
        )
