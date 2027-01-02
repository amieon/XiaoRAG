"""回答 LLM 只消费本轮保留证据，并绑定可校验的 evidence_id 引用。"""
from __future__ import annotations

from copy import deepcopy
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


# 默认自然语言对话 prompt（面向人类用户）：干净、自然、直接，不强行套用 benchmark 的字符串数组格式。
ANSWER_SYSTEM_PROMPT = (
    """你是基于文档证据的回答器，用用户的语言把答案清楚、自然地告诉对方。
只能依据输入 evidence 中的正文、派生事实、显式图题，以及随消息附带且标明 evidence_id 的真实图片回答；历史摘要和检索分数都不是事实来源。图片内容只能引用其标明的 evidence_id。
record_type=fact 且 evidence_origin=derived_fact_text 时，文本是源知识单元派生的事实而非逐字原文，不得把它表述为逐字引用；record_type=table_row 时，text 是该行单元格按“表头：值”整理的结构化文本（row_index、table_row_count 为行号与总行数），可据此核对行列。
回答用户实际问题，保留必要的条件、时间、版本、单位和例外，不补全文档没有的信息；能直接给出完整答案就给结论，不要先否认再给出答案。
answer_mode=answered 时正常回答。answer_mode=partial 只表示 reviewer 在文本阶段曾认为证据不完整，不等于本题答不了：先结合当前证据与附带图片重新判断核心问题能否回答；能完整回答时直接把 status 设为 answered 并给出答案，确实仍缺关键证据时才保持 status=partial，用一两句话清楚说明缺什么、不要顺带堆砌无关数值或候选名单。
随消息附带的 Final Open 图片是 reviewer 尚未评估的新证据。answer_mode=partial 且附带图片时，必须结合图片重新判断原缺口，不得仅因 reviewer 曾说“缺少图像内容”就继续声称证据不足；若图片和其他证据已经足以完整回答用户问题，status 应改为 answered 并直接给出答案，仍有实质缺口时才保持 partial。
仅当输入 conflicts 中与当前问题所问对象、属性和口径直接相关、且会改变本题答案时，才必须在 answer 中说明不同取值并标注对应 evidence_id；不得静默选择其中一个，也不得自行判定哪个取值正确。与问题无关的冲突，以及不影响所问取值的其他时间、预测或口径信息，不得写入 answer，也不要展开解释。
在 answer 中用 [evidence_id] 标注支持相关陈述的证据，并在 evidence_ids 数组列出实际使用的 ID。只能使用输入中存在的 evidence_id，至少引用一条。不要输出 QueryPlan、权限信息、凭证或额外字段。
只输出 JSON 对象，不要输出 Markdown 代码围栏或解释。严格采用以下字段形状：
{
  "schema_version": "chat-answer.v1",
  "status": "answered",
  "answer": "基于证据的回答 [ev_example]",
  "evidence_ids": ["ev_example"]
}
schema_version 必须逐字等于 chat-answer.v1，其余 status 取值遵循前文 answer_mode 与 Final Open 规则。把 ev_example 替换为输入 evidence 中真实存在的 evidence_id，不得照抄示例 ID，不得增加其他字段。"""
    + "\n"
    + UNTRUSTED_INPUT_NOTICE
)


# 评测专用输出契约：只在评测开启 --concise-answers 时经 output_instruction 注入，
# 不进入默认自然语言对话的 ANSWER_SYSTEM_PROMPT；不引用任何金标字段。
EVAL_ANSWER_CONTRACT_PROMPT = (
    "评测输出契约："
    "1）语言与数值：英文问题必须用英文短答案作答，优先照抄原文短语与术语，禁止整句翻译成中文；"
    "整数和数值不要加千分位逗号（写 4257 不写 4,257）。"
    "2）多条目列表：答案主体写 JSON 字符串数组字面量（如 [\"yellow\", \"black and white\"]），"
    "每个元素只是一个原文短标签、名称或数值（如 yellow、5.3%）；禁止输出对象/字典数组，禁止在元素内写解释句、职责说明、括号注释或把问题的时间状语抄进元素，"
    "不得把多个独立条目合并成区间或长句，元素数量与问题要求的对象个数对齐。"
    "3）主体纯净：直接写答案本体，不加选项字母或序号前缀（如 B —、A.）、不加“答案是”或“平台占比为”等解释性前缀；"
    "问某一层级的名称时只给该层级的原文名称，不附带上级归属或下级部门/科室后缀。"
    "4）拒答干净：核心问题能回答就直接给结论，禁止先说“证据不足/无法确定”再列出完整答案；"
    "确实无法回答时只用简短拒答句说明缺失项，不附带邻近数值、百分比或候选名单。"
)


CITATION_REPAIR_MODES = ("off", "id_sync")


def normalize_chat_answer_citations(
    value: Any, *, allowed_evidence_ids: set[str],
) -> Any:
    """纯代码对齐正文 [ev_...] 与 evidence_ids 数组，绝不改动答案语义或编造证据 ID。

    - 只保留并同步当前允许集合内的真实 ID；清除正文里不在允许集合中的伪造 [ev_...] 标记；
    - 正文有合法引用但数组漏写/多写时：以正文实际引用为准重写数组（正文是用户与抽取器读取的内容）；
    - 正文完全没写合法引用、但 evidence_ids 给了合法 ID 时：把该 ID 的 [ev_...] 追加到正文末尾；
    - 两边都没有合法 ID 时原样交回 validate_chat_answer 走标准失败路径（不凭空补引用）。
    """
    if not isinstance(value, Mapping) or not isinstance(value.get("answer"), str):
        return value
    answer = value["answer"]
    if not answer.strip():
        return value
    allowed = set(allowed_evidence_ids)

    body_tokens = re.findall(r"\[(ev_[A-Za-z0-9_-]+)\]", answer)
    invalid_tokens = {t for t in body_tokens if t not in allowed}
    cleaned = answer
    for token in sorted(invalid_tokens):
        cleaned = cleaned.replace(f"[{token}]", "")
    if invalid_tokens:
        cleaned = re.sub(r"[^\S\n]{2,}", " ", cleaned).strip()
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)

    valid_body: list[str] = []
    for token in body_tokens:
        if token in allowed and token not in valid_body:
            valid_body.append(token)

    raw_ids = value.get("evidence_ids")
    valid_ids: list[str] = []
    if isinstance(raw_ids, list):
        for item in raw_ids:
            if isinstance(item, str) and item in allowed and item not in valid_ids:
                valid_ids.append(item)

    if valid_body:
        new_answer = cleaned.strip()
        new_ids = valid_body
    elif valid_ids:
        base = cleaned.strip()
        citations = "".join(f"[{item}]" for item in valid_ids)
        new_answer = f"{base} {citations}" if base else citations
        new_ids = valid_ids
    else:
        new_answer = cleaned.strip()
        new_ids = list(raw_ids) if isinstance(raw_ids, list) else value.get("evidence_ids")

    out = dict(value)
    out["answer"] = new_answer
    out["evidence_ids"] = new_ids
    return out


# 评测契约 v2 补充段：仅在显式开启 --eval-contract-v2 且 --concise-answers 时追加，不进日常 ANSWER_SYSTEM_PROMPT。
EVAL_ANSWER_CONTRACT_V2_EXTRA = (
    "补充契约 v2（优先于前文冲突表述）："
    "A）纯数字输出：数值、百分比以及两个百分比的差值（百分点）一律优先写纯数字（如写 35，不写 35 percentage points、"
    "35 个百分点或带百分号的英文长句），禁止在数字后写 percentage points 等英文单词，保证纯数字可被直接解析。"
    "B）短标签零加工：问术语、技术、名称、缩写或标签时只写原文核心短语本身，不加原文没有的后缀"
    "（原文是 4G 就只写 4G，不写 4G connectivity），不写 Just after...、After approximately...、about... 等修饰从句"
    "或括号补充估值；需要给出的就是答案本体本身，不把解释句接在答案主体里。"
    "C）多并列项强制数组：题面要求 List、Enumerate、列出多个对象（章节名、图表标题、公司、课程、国家、页码等）"
    "或答案确含两个及以上并列项时，答案主体必须写成 JSON 字符串数组字面量（如 [\"a\", \"b\"]），"
    "每个元素只放原文短标签/短语/数字；页码列表在题面示例为 [\"p1\",\"p2\"] 时写 [\"p4\",\"p7\"] 形式短字符串，"
    "优先按证据字段 printed_page_numbers（原文印刷页码）而非 page_numbers（物理页码）书写；"
    "禁止把多个并列项揉成一段流程长散文或单个长句。"
    "D）百分比与百分点口径忠于原文：若原文图表/表格给出的是百分比（%），题目询问差值、高多少、低多少或变化多少时，"
    "按原文百分比的差值或数值直接作答（写纯数字如 35），在题面未明确要求按样本基数换算绝对人数时，"
    "不要自行寻找样本基数换算成人数或四舍五入估算人数；问的是原文日期短语就按题面指定格式（如 YYYY-MM）写纯日期。"
    "E）数量写法：问数量（how many / 多少）时答案主体只写整数本身，数字后不接破折号、括号年份注释或解释句；"
    "若原文枚举口径完整且可确认所问对象计数确为 0，直接写纯数字 0，不要写成“未提及/未给出数量”的陈述句。"
)

# 评测契约 v3（仅 --eval-contract-v3 时替代 v2 段注入；不读取 answer_spec，示例均为通用抽象占位）。
# 相对 v2 的差异：C 区分「求总和单值」与「分别求各类数量二元数组」；D 明确人数题按分母 n 换算；
# 新增 F 禁否定头给数值、G 指令型短动词短语用短句点明、H 原文标点空格照抄不美化。
EVAL_ANSWER_CONTRACT_V3_EXTRA = (
    "补充契约 v3（优先于前文冲突表述）："
    "A）纯数字输出：数值、百分比以及两个百分比的差值（百分点）一律优先写纯数字（如写 35，不写 35 percentage points、"
    "35 个百分点或带百分号的英文长句），禁止在数字后写 percentage points 等英文单词，保证纯数字可被直接解析。"
    "B）短标签零加工：问术语、技术、名称、缩写或标签时只写原文核心短语本身，不加原文没有的后缀"
    "（原文是 4G 就只写 4G，不写 4G connectivity），不写 Just after...、After approximately...、about... 等修饰从句"
    "或括号补充估值；需要给出的就是答案本体本身，不把解释句接在答案主体里。"
    "C）并列项与合计数区分：题面要求 List、Enumerate、列出多个对象（章节名、图表标题、公司、课程、国家、页码等）"
    "或答案确含两个及以上并列项时，答案主体必须写成 JSON 字符串数组字面量（如 [\"a\", \"b\"]），"
    "每个元素只放原文短标签/短语/数字；页码列表在题面示例要求带 p 前缀时写短字符串，"
    "优先按证据字段 printed_page_numbers（原文印刷页码）而非 page_numbers（物理页码）书写。"
    "问数量时区分求总和与分别计数：题面含 in total、collectively、combined、altogether 或明确问合计值时，只写单个整数；"
    "若题面分别问两个并列类别的各自数量（如问 A 和 B 各被提及多少次/各有多少项，且无合计词），必须写成含两个元素的数组，"
    "按题面先后顺序各放对应整数，即使某项数值为 0 也保留其位置，绝不合并成单个数字。"
    "C2）题面格式示例优先于原标签粒度：当题面明确给出目标元素的格式示例时，列表元素按示例形式规范化；"
    "若原文标签为区间形式（如短横线连接的起止年份）或附带括号修饰注释，按示例元素粒度拆分展开并去除注释"
    "（如示例要求四位年份独立元素时，把起止区间展开为完整起、止两个四位年份），不整段照抄区间串。"
    "D）百分比、百分点与绝对人数口径：题面问百分比/占比（percentage / proportion / in percent）或问百分点差值时，"
    "直接按原文数值写纯数字（不带百分号）；但题面明确问绝对人数（如 how many people / how many persons 或问某人群数量的差值）"
    "而原文图表只给出百分比时，属于明确要求换算成人数：必须找到该百分比所属人群对应的样本量 n（表注中的 n=... 或样本总数），"
    "严格核对分母人群与题面人群一致后计算 百分比 × n 并四舍五入取整，答案主体写换算后的整数，不能只写百分比数值；"
    "问的是原文日期短语就按题面指定格式（如 YYYY-MM）写纯日期。"
    "E）数量写法：问数量（how many / 多少）且非上款数组情形时，答案主体默认写整数本身，数字后不接破折号、括号年份注释或解释句；"
    "但若原文数值本身以数量级单位标注（如 million、billion、thousand），必须保留该数量级后缀（如写成“数值 + million”的形式），不得省略单位只写裸数字；"
    "按 D 条由百分比换算所得的人数仍写整数。若整体只问单一对象的计数、原文枚举口径完整且可确认确为 0，直接写纯数字 0，不要写成“未提及/未给出数量”的陈述句；"
    "若属 C 条分别问两个并列类别的各自数量，即使计数全为 0 也按 C 条写两元素数组。"
    "F）答案本体开头、禁止否定头：只要你能给出数值或短语答案，答案第一个词就必须是答案本体（数字或原文短语），"
    "严禁在答案本体前写 It was not...、It is not...、No — 等否定或转折头；若计算出的差值方向与题面措辞相反，"
    "直接写差值数字本身，方向说明放在数字之后或省略。只有确实给不出答案数值的诚实拒答句才允许说明缺少哪项数据，且不附带替代数值。"
    "G）指令型短动词短语点明：当答案本身是英文动作短语、按钮文字或界面操作指令（以动词开头）时，"
    "用最小短句点明它是原文文字再写出原文（句式为 The text is 后接原文短语），不要孤零零写一个动词短语；"
    "普通名词短语、地名、人名与数值仍直接写答案本体。"
    "H）原文排版照抄：照抄原文名称、标题、人名、地址或长句时保留原文标点与空格原貌"
    "（原文逗号或缩写点后无空格就不补空格），不自行增删标点或空格。"
)


def _coerce_list_answer_to_text(value: Any) -> Any:
    """兼容模型对 List 题把 answer 输出为 JSON 数组的情况：非空标量数组转为换行分隔文本。

    转换后交由 citation_repair / validate_chat_answer 走原有引用对齐与校验，不放宽严格校验；
    空数组、嵌套非标量元素保持原样交回标准报错路径。
    """
    if not isinstance(value, Mapping):
        return value
    answer = value.get("answer")
    if not isinstance(answer, list) or not answer:
        return value
    lines: list[str] = []
    for item in answer:
        if isinstance(item, bool) or not isinstance(item, (str, int, float)):
            return value
        text = str(item).strip()
        if not text:
            return value
        lines.append(text)
    return {**value, "answer": "\n".join(lines)}


# 评测精简模式下，数值答案后紧跟的括号辩解或裸方向词（如 "... (lower, not higher, ...)"、
# "... 155.98 lower"）会让官方 LLM 抽取器把已算对的数值误抽成 Not answerable。官方规则清洗
# get_clean_string 本就会删除 (...)，故在校验前把“纯数值开头 + 仅由括号注释或末尾 higher/lower
# 组成的尾巴 + 可选 [ev_...] 引用”收敛为数值本体与原样引用；保留数值正负号，绝不触碰其他句式。
_NUMERIC_HEAD_PATTERN = r"-?\d+(?:[.,]\d+)*(?:\s*%|\s*(?:million|billion|thousand))?"
_TAIL_PAREN_ANSWER_RE = re.compile(
    r"(?P<head>" + _NUMERIC_HEAD_PATTERN + r")"
    r"(?:[ \t]*(?:\([^()\n]*\)|（[^（）\n]*）|[ \t]+(?:higher|lower)(?![A-Za-z])))*"
    r"(?P<cites>(?:\s*\[ev_[A-Za-z0-9_-]+\])*)",
    flags=re.IGNORECASE,
)


def _strip_numeric_tail_parentheticals(text: Any) -> Any:
    """剥除纯数值答案末尾的括号注释或裸 higher/lower 方向词，保留数值本体与全部 [ev_...] 引用不变。"""
    if not isinstance(text, str):
        return text
    s = text.strip()
    if len(s) > 300:
        return text
    if "(" not in s and "（" not in s:
        body_only = re.sub(r"\[ev_[A-Za-z0-9_-]+\]", "", s).strip()
        if not body_only.lower().endswith((" lower", " higher")):
            return text
    m = _TAIL_PAREN_ANSWER_RE.fullmatch(s)
    if m is None:
        return text
    head = m.group("head").strip()
    cites = " ".join(re.findall(r"\[ev_[A-Za-z0-9_-]+\]", m.group("cites")))
    return head + (" " + cites if cites else "")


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
        raise ValueError(
            "chat_answer_body_and_evidence_id_list_must_match"
            "（正文中的 [ev_...] 引用与 evidence_ids 数组必须完全相同、一个不多一个不少）"
        )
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
        system_prompt_extra: str = "", citation_repair: str = "off",
    ) -> None:
        self.client = client
        self.max_tokens = max_tokens
        self.response_format = response_format
        if not isinstance(output_instruction, str):
            raise ValueError("answer_output_instruction_requires_string")
        if not isinstance(system_prompt_extra, str):
            raise ValueError("answer_system_prompt_extra_requires_string")
        if citation_repair not in CITATION_REPAIR_MODES:
            raise ValueError("citation_repair_mode_invalid")
        self.citation_repair = citation_repair
        # 仅用于运行审计落盘：记录最近一次模型返回的原始候选 JSON，绝不回传给模型或进入 prompt。
        self.last_raw_candidate: Any = None
        self.output_instruction = output_instruction.strip()
        self.system_prompt_extra = system_prompt_extra.strip()
        self.system_prompt = ANSWER_SYSTEM_PROMPT + (
            "\n" + self.system_prompt_extra if self.system_prompt_extra else ""
        )

    def answer(
        self, question: str, evidence_view: Mapping[str, Any], *,
        answer_mode: str, gaps: Sequence[Mapping[str, Any]], budget: ModelCallBudget,
        images: Sequence[Mapping[str, Any]] = (), disable_thinking: bool | None = None,
        extra_instruction: str = "",
    ) -> dict[str, Any]:
        if answer_mode not in {"answered", "partial"}:
            raise ValueError("answer_mode_must_be_answered_or_partial")
        self.last_raw_candidate = None
        evidence = evidence_view.get("evidence") or []
        if not evidence:
            raise ValueError("answerer_requires_retained_evidence")
        allowed_ids = {row["evidence_id"] for row in evidence}
        delivery = evidence_view.get("answer_context_page_delivery")
        delivery_prompt = ""
        if isinstance(delivery, Mapping):
            delivery_prompt = (
                "\nanswer_context_page_delivery 说明随消息附带的候选整页图来自哪些证据页。"
                "它们用于核对原文与跨页信息，不是独立的新事实来源；只采用符合问题目标平台、期间、对象和指标的图内内容，"
                "不要因附带整页而强行使用无关信息。答案仍只能引用当前 evidence 中真实存在的 evidence_id。"
            )
        handoff = evidence_view.get("review_handoff")
        handoff_prompt = ""
        if isinstance(handoff, Mapping) and str(handoff.get("note") or "").strip():
            review_status = str(handoff.get("review_status") or "")
            handoff_prompt = (
                "\nreview_handoff 是检索审稿环节对证据覆盖情况的核对备注（只是审稿意见，不是标准答案，也不是更权威的事实来源）。"
                "审稿器只负责判断证据够不够，并不掌握最终作答口径：备注里若出现它自己推算的数值、百分比、差值或计算结论，"
                "一律只当作定位线索，严禁直接照抄为答案；具体数值、单位与形式必须由你回到 evidence 原文与附图，按题面所问对象、人群、年份和口径独立核算。"
            )
            if review_status == "need_more":
                handoff_prompt += (
                    "备注状态为 need_more 只代表审稿人希望继续补全或核对，不代表材料里没有答案。"
                    "请结合 evidence 原文与随附图片独立判断：若原文或图中确有题目所问对象、年份/期间、人群与指标对应的数据，"
                    "就直接按题面要求给出答案本体（数值或原文短语）与真实引用，不要因为审稿人追求完整枚举而把已知答案改写成“无法确定”；"
                    "只有当你自己确认所问特定对象、年份、人群或指标本身在材料与附图中确实不存在"
                    "（只有其他年份、其他型号、其他人群或相邻指标）时，才简短说明缺少哪项条件数据，且不得拿替代数据冒充原问答案。"
                )
            elif review_status == "impossible":
                handoff_prompt += (
                    "备注状态为 impossible 代表审稿人已核对并认为文档无法支撑作答。请最后核对一次原文与附图："
                    "若结合原文与随附原图仍未找到题目要求的特定对象、年份、人群或指标本身，answer 正文直接写简短拒答句说明未提供该项数据"
                    "（不要写成数值答案，括号里也不要附带猜测的替代候选），不得拿同页其他位置或其他对象的相近内容顶替；"
                    "尤其不要因为题面问 how many 就把缺失信息当作计数 0 硬凑答案——但反之，若你核对后能确认题面指定的完整范围"
                    "（如全文、指定页或完整清单）确已完整枚举且范围内确无该类对象，计数 0 是有效计数结果，"
                    "应直接写纯数字 0 而不是写否定式拒答句（本款优先于“原文写明数字才可答 0”的旧限制）。"
                )
            else:
                handoff_prompt += (
                    "若备注明确指出缺少题目要求的特定年份、人群、指标或机构主体，"
                    "而现有文字证据只有相邻年份、其他人群、其他指标或其他主体的替代数据，不得拿替代数据冒充原问答案；"
                    "若随附整页图中也未明确提供原问条件的数据，请用简短自然语言说明缺少哪项条件数据（句中不要夹带替代数值）并保持 status 为 partial。"
                    "若审稿备注建议用另一相近主体替代题面指定的专有机构/公司主体作答，但题面原指定主体名称在原文与附图中并不存在，"
                    "仍应说明未提供该指定主体的数据，不要在括号里夹带替代主体的名称。"
                )
        evidence_prompt = {
            key: value for key, value in model_evidence_view(evidence_view).items()
            if key != "answer_context_page_delivery"
        }
        payload: dict[str, Any] = {
            "question": question, "answer_mode": answer_mode,
            "evidence": evidence_prompt, "gaps": list(gaps),
        }
        if delivery_prompt:
            payload["answer_context_page_delivery"] = delivery
        if handoff_prompt:
            payload["review_handoff"] = {
                "review_status": handoff.get("review_status"),
                "note": str(handoff["note"])[:1200],
            }
        # 注：门控已改为「未放行上浮时降级运行时 status 为 partial 但保留 answer 原文」，不再因 status=answered 记 error，
        # 因此不再注入“无图 partial 必须保持 partial/只写缺失项”的提示，避免诱导回答器把可答数值改写成拒答句。
        def _validate_candidate(value: Any) -> dict[str, Any]:
            self.last_raw_candidate = deepcopy(value) if isinstance(value, Mapping) else value
            prepared = _coerce_list_answer_to_text(value)
            # 仅在评测精简契约（output_instruction 非空）启用时剥离纯数值尾部括号注释；
            # 日常对话（output_instruction=""）完全保持模型原句，不删用户场景的解释信息。
            if self.output_instruction and isinstance(prepared, Mapping):
                cleaned_answer = _strip_numeric_tail_parentheticals(prepared.get("answer"))
                if cleaned_answer != prepared.get("answer"):
                    prepared = {**prepared, "answer": cleaned_answer}
            candidate = (
                normalize_chat_answer_citations(prepared, allowed_evidence_ids=allowed_ids)
                if self.citation_repair == "id_sync" else prepared
            )
            return validate_chat_answer(candidate, allowed_evidence_ids=allowed_ids)

        return complete_json(
            self.client, system_prompt=(
                self.system_prompt
                + (VISION_IMAGE_COUNTING_PROMPT if images else "")
                + delivery_prompt
                + handoff_prompt
                + ("\n" + self.output_instruction if self.output_instruction else "")
                + ("\n" + extra_instruction if extra_instruction else "")
            ),
            payload=payload,
            validator=_validate_candidate,
            budget=budget, max_tokens=self.max_tokens, response_format=self.response_format,
            images=images, use_reserved=True, disable_thinking=disable_thinking,
        )
