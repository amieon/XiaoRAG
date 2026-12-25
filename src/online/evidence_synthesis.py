"""SLIDERS-Lite：结构化抽取、作用域绑定、数值调和与保守计算。

模型只抽取带来源的原始记录和目标作用域；数值解析、作用域核验、去重、
冲突标记和四则运算由程序完成。文本证据不足或跨页间接作用域需要核验时，
调用方可以附最多两张目标整页图做一次视觉复核，不做默认双跑。
"""
from __future__ import annotations

from decimal import Decimal, InvalidOperation
import re
from typing import Any, Mapping

from .model_client import ModelBudgetExceeded, ModelCallBudget, complete_json
from .prompt_guards import UNTRUSTED_INPUT_NOTICE
from .visual_count import visual_count_intent


EVIDENCE_SYNTHESIS_SCHEMA = "evidence-synthesis.v2"
EVIDENCE_SYNTHESIS_MODES = {"off", "auto"}

_BASE_NUMERIC_FIELDS = {
    "kind", "entity", "period", "metric", "value_raw", "unit", "scope",
    "quote", "evidence_id", "page_number",
}
_NUMERIC_FIELDS = _BASE_NUMERIC_FIELDS | {"platform", "table_label"}
_LIST_FIELDS = {
    "kind", "item", "category", "list_id", "quote", "evidence_id", "page_number",
}
_SCOPE_FIELDS = {"platforms", "sections", "resolution_evidence"}
_LINK_FIELDS = {"platform", "constraint", "evidence_id", "page_number", "quote"}

_NUMERIC_OPERATIONS = {"difference", "ratio", "percentage", "sum", "mean", "max", "min"}

_COMMON_PROMPT_RULES = (
    "数值记录中：对 difference/ratio/percentage 等二元运算，rows 按问题问句的操作数顺序排列（被减数/分子在前）。entity 写具体行/类别/对象（如 College graduate），metric 写可合并的共同指标维度"
    "（如 Education 或 Income），同一组求和项的 metric、unit、scope 必须一致；不要把这些求和项写成互不相同的指标名。"
    "period 写年份或期间，未知留空；unit 只写单位，不要把单位重复塞进 value_raw。"
    "scope 写合并、母公司、实测/预测等口径，未知留空。"
    "platform 写该行数据所属平台，且必须在对应 evidence 的本节标题或 quote 中可核验；table_label 写该表自身的 Table/Tab 编号，未知留空。"
    "quote 必须逐字摘自该 evidence_id 对应的 text 或 context_prefix（可以合并多余空白），并包含所抽数值；"
    "page_number 必须属于该证据页码。列表记录只抽同一语义清单中的 item。"
    "不要照抄示例值，只输出 JSON。"
)


_SYNTHESIS_PROMPT = """你是证据记录抽取器，不直接回答用户问题。
只从输入 evidence 中抽取与问题直接相关的记录。宁可少抽，也不要补全、推断或编造。
先在 scope 中给出问题要求的目标作用域：
- platforms 是目标平台列表。问题直接写出的平台可放入；若平台由条件间接指定（例如某工具出现在哪个平台的测量工具页），只能放入能通过 resolution_evidence 证明的平台的名称。
- sections 只写问题中逐字出现的章节标题约束，没有就空列表，不要猜。
- resolution_evidence 每项给出 platform、constraint（必须是问题中逐字出现的条件词/短语）、evidence_id、page_number、quote。
  quote 必须同时包含 constraint 和目标平台关系所在的原文片段，并逐字来自该 evidence；该平台也必须出现在该证据本节标题或 quote 中。
没有证据能把间接条件绑定到平台时，不要猜平台，platforms 和 resolution_evidence 留空。
""" + _COMMON_PROMPT_RULES + """
schema_version 必须逐字等于 evidence-synthesis.v2，顶层只能有 schema_version、scope、rows。
scope 形状：{"platforms":[],"sections":[],"resolution_evidence":[{"platform":"...","constraint":"...","evidence_id":"ev_...","page_number":1,"quote":"..."}]}
数值行形状：
{"kind":"numeric","entity":"类别或对象","period":"","metric":"共同指标维度","value_raw":"45.0%","unit":"%","scope":"","platform":"所属平台","table_label":"","quote":"原文片段","evidence_id":"ev_...","page_number":1}
列表行把字段改为：{"kind":"list","item":"条目","category":"可空","list_id":"所属清单","quote":"原文片段","evidence_id":"ev_...","page_number":1}
""" + UNTRUSTED_INPUT_NOTICE


_VISUAL_SYNTHESIS_PROMPT = """你是数值图表的视觉记录抽取器，不直接回答用户问题。
输入附带的是已核验的整页图，image 提示中给出对应 evidence_id、page_number。直接阅读图片中明确印出的标题、分组标题、类别标签和数值；不要按柱长、扇区面积估计，不要沿用 OCR 文本里可能错配的数值。
只抽问题目标作用域和目标指标所需的记录。平台写本页标题所表明的平台；同一求和组的 metric 写成相同的维度名（如 Education 或 Income），entity 写具体类别，quote 写成图片中逐字可见的“类别/标签＋数值”短句。
scope 不在输出中重复；每行 page_number 和 evidence_id 必须对应所附图片。只抽明确印出的数值，宁缺毋滥。
""" + _COMMON_PROMPT_RULES.split("quote 必须逐字摘自")[0] + """
schema_version 必须逐字等于 evidence-synthesis.v2，顶层只能有 schema_version、rows，不要输出 scope。
数值行形状：
{"kind":"numeric","entity":"类别","period":"","metric":"Education","value_raw":"50%","unit":"%","scope":"","platform":"本页平台","table_label":"","quote":"图中可见标签与数值","evidence_id":"ev_...","page_number":20}
""" + UNTRUSTED_INPUT_NOTICE


def evidence_synthesis_intent(question: str, evidence_view: Mapping[str, Any]) -> dict[str, Any]:
    """判断证据表是否可能帮上忙；只返回通用操作意图，不读取答案或金标。"""
    evidence = evidence_view.get("evidence") or []
    if visual_count_intent(question).get("supported"):
        return {"trigger": False, "reason": "visual_count_handled_elsewhere"}
    if len(evidence) < 2:
        return {"trigger": False, "reason": "fewer_than_two_evidence_items"}
    text = question.casefold()

    operation: str | None = None
    if re.search(r"\b(?:average|mean)\b|平均", text):
        operation = "mean"
    elif re.search(r"\b(?:total|sum|altogether|combined|in\s+total)\b|总计|合计|求和", text):
        if not re.search(r"\bhow\s+many\b", text):
            operation = "sum"
    elif re.search(r"\b(?:percentage\s+change|percent\s+change|what\s+percentage)\b|百分比变化|变化率", text):
        operation = "percentage"
    elif re.search(r"\b(?:ratio|proportion)\b|比例", text):
        operation = "ratio"
    elif re.search(
        r"\b(?:difference|gap|how\s+much\s+(?:more|less|higher|lower)|how\s+many\s+more|"
        r"higher\s+by|lower\s+by|increase\s+by|decrease\s+by)\b|相差|差多少|多多少|少多少",
        text,
    ) or re.search(r"\bgap\b|差距", text):
        operation = "difference"
    elif re.search(r"\b(?:highest|maximum|max|largest)\b|最高|最大", text):
        operation = "max"
    elif re.search(r"\b(?:lowest|minimum|min|smallest)\b|最低|最小", text):
        operation = "min"
    elif re.search(r"\bcompare\b|\bcomparison\b|\bwhich\b.*\b(?:higher|lower|greater|more|less)\b|比较|对比", text):
        operation = "comparison"

    if operation is not None:
        return {
            "trigger": True, "record_kind": "numeric", "operation": operation,
            "reason": "numeric_operation_intent",
        }
    if re.search(
        r"\b(?:list\s+(?:all|the)|name\s+all|enumerate)\b|列出全部|逐一列出|枚举",
        question, re.IGNORECASE,
    ):
        return {
            "trigger": True, "record_kind": "list", "operation": "list_consolidate",
            "reason": "explicit_list_consolidation_intent",
        }
    return {"trigger": False, "reason": "no_supported_synthesis_intent"}


def _text(value: Any, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str):
        raise ValueError("synthesis_field_must_be_string")
    normalized = " ".join(value.split())
    if not normalized and not allow_empty:
        raise ValueError("synthesis_text_field_requires_value")
    if len(normalized) > 1000:
        raise ValueError("synthesis_text_field_too_long")
    return normalized


def _quote_key(value: str) -> str:
    return " ".join(value.split())


def _norm(value: Any) -> str:
    return " ".join(str(value or "").split()).casefold()


def _compact(value: Any) -> str:
    return re.sub(r"[^\w]+", "", _norm(value), flags=re.UNICODE)


def _contains(value: Any, needle: Any) -> bool:
    target = _compact(needle)
    return bool(target) and target in _compact(value)


def _table_key(value: Any) -> str:
    text = _norm(value)
    text = re.sub(r"\btab\.?\s*(?=\d)", "table ", text)
    text = re.sub(r"表\s*(?=\d)", "table ", text)
    return _compact(text)


def _table_anchors(question: str) -> list[str]:
    anchors: list[str] = []
    for match in re.finditer(
        r"\b(?:table|tab)\.?\s*\d+(?:\.\d+)?|表\s*\d+(?:\.\d+)?",
        question, flags=re.IGNORECASE,
    ):
        label = match.group(0).strip()
        key = _table_key(label)
        if key and all(_table_key(item) != key for item in anchors):
            anchors.append(label)
    return anchors[:4]


def _row_pages(row: Mapping[str, Any]) -> set[int]:
    pages = {item for item in (row.get("page_numbers") or []) if type(item) is int}
    pages.update(
        ref["page_number"] for ref in (row.get("source_refs") or [])
        if isinstance(ref, Mapping) and type(ref.get("page_number")) is int
    )
    return pages


def _local_section(evidence: Mapping[str, Any]) -> str:
    titles = [str(item).strip() for item in (evidence.get("title_path") or []) if str(item).strip()]
    if titles:
        return titles[-1]
    prefix = str(evidence.get("context_prefix") or "")
    return prefix.split(">")[-1].strip()


def _platform_context(evidence: Mapping[str, Any]) -> str:
    # 使用本节标题而不是整份文档的大标题，避免父标题“Twitter”污染“LinkedIn …”小节。
    return _local_section(evidence)


def _table_id(evidence: Mapping[str, Any]) -> str:
    if evidence.get("record_type") != "table_row":
        return ""
    unit_id = str(evidence.get("unit_id") or "")
    match = re.search(r":table:([^:]+):row\d+(?:$|:)", unit_id)
    block_id = match.group(1) if match else ""
    if not block_id:
        for ref in evidence.get("source_refs") or []:
            if isinstance(ref, Mapping) and isinstance(ref.get("block_id"), str):
                block_id = ref["block_id"]
                break
    document_id = str(evidence.get("document_id") or "")
    return f"{document_id}:{block_id}" if block_id else ""


def _string_list(value: Any, field: str, *, max_items: int) -> list[str]:
    if not isinstance(value, list) or len(value) > max_items:
        raise ValueError(f"synthesis_{field}_requires_bounded_list")
    result: list[str] = []
    for item in value:
        clean = _text(item)
        if clean not in result:
            result.append(clean)
    return result


def _validator_for(allowed_ids: set[str], expected_kind: str, *, include_scope: bool):
    def validate(value: Any) -> dict[str, Any]:
        expected_top = {"schema_version", "rows"} | ({"scope"} if include_scope else set())
        if not isinstance(value, Mapping) or set(value) != expected_top:
            raise ValueError("synthesis_output_unknown_or_missing_top_level_fields")
        if value["schema_version"] != EVIDENCE_SYNTHESIS_SCHEMA:
            raise ValueError("unsupported_evidence_synthesis_schema")
        raw_rows = value["rows"]
        if not isinstance(raw_rows, list) or len(raw_rows) > 80:
            raise ValueError("synthesis_rows_requires_list_at_most_80")
        result: list[dict[str, Any]] = []
        for item in raw_rows:
            if not isinstance(item, Mapping) or item.get("kind") != expected_kind:
                raise ValueError("synthesis_row_kind_mismatch")
            allowed_fields = _NUMERIC_FIELDS if expected_kind == "numeric" else _LIST_FIELDS
            required_fields = _BASE_NUMERIC_FIELDS if expected_kind == "numeric" else _LIST_FIELDS
            if not required_fields.issubset(set(item)) or not set(item).issubset(allowed_fields):
                raise ValueError("synthesis_row_unknown_or_missing_fields")
            evidence_id = item.get("evidence_id")
            if not isinstance(evidence_id, str) or evidence_id not in allowed_ids:
                raise ValueError("synthesis_row_evidence_id_not_allowed")
            page = item.get("page_number")
            if type(page) is not int or page < 1:
                raise ValueError("synthesis_row_page_number_invalid")
            clean: dict[str, Any] = {
                "kind": expected_kind, "quote": _text(item.get("quote")),
                "evidence_id": evidence_id, "page_number": page,
            }
            if expected_kind == "numeric":
                for key in ("entity", "metric", "value_raw"):
                    clean[key] = _text(item.get(key))
                for key in ("period", "unit", "scope", "platform", "table_label"):
                    clean[key] = _text(item.get(key, ""), allow_empty=True)
            else:
                clean["item"] = _text(item.get("item"))
                for key in ("category", "list_id"):
                    clean[key] = _text(item.get(key), allow_empty=True)
            result.append(clean)

        output: dict[str, Any] = {
            "schema_version": EVIDENCE_SYNTHESIS_SCHEMA, "rows": result,
        }
        if include_scope:
            raw_scope = value["scope"]
            if not isinstance(raw_scope, Mapping) or set(raw_scope) != _SCOPE_FIELDS:
                raise ValueError("synthesis_scope_requires_exact_fields")
            raw_links = raw_scope["resolution_evidence"]
            if not isinstance(raw_links, list) or len(raw_links) > 8:
                raise ValueError("synthesis_resolution_evidence_requires_bounded_list")
            links = []
            for link in raw_links:
                if not isinstance(link, Mapping) or set(link) != _LINK_FIELDS:
                    raise ValueError("synthesis_resolution_link_invalid_fields")
                link_id = link.get("evidence_id")
                if not isinstance(link_id, str) or link_id not in allowed_ids:
                    raise ValueError("synthesis_resolution_evidence_id_not_allowed")
                page = link.get("page_number")
                if type(page) is not int or page < 1:
                    raise ValueError("synthesis_resolution_page_invalid")
                links.append({
                    "platform": _text(link.get("platform")),
                    "constraint": _text(link.get("constraint")),
                    "evidence_id": link_id, "page_number": page,
                    "quote": _text(link.get("quote")),
                })
            output["scope"] = {
                "platforms": _string_list(raw_scope["platforms"], "platforms", max_items=4),
                "sections": _string_list(raw_scope["sections"], "sections", max_items=4),
                "resolution_evidence": links,
            }
        return output

    return validate


def _parse_numeric(value_raw: str, unit_raw: str) -> tuple[Decimal, str, str, str] | None:
    raw = value_raw.strip()
    matches = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", raw)
    if len(matches) != 1:
        return None
    number_text = matches[0].replace(",", "")
    try:
        number = Decimal(number_text)
    except InvalidOperation:
        return None
    if not number.is_finite():
        return None
    if raw.startswith("(") and raw.endswith(")"):
        number = -abs(number)
    lowered = f"{raw} {unit_raw}".casefold()
    unit = unit_raw.strip()
    scale_label = ""
    for word in ("trillion", "billion", "million", "thousand"):
        if word in lowered:
            scale_label = word
            unit = re.sub(rf"\b{word}\b", "", unit, flags=re.IGNORECASE).strip() or unit
            break
    percent = "%" in raw or unit.casefold() in {"%", "percent", "percentage", "百分比"}
    if percent:
        unit = "%"
        scale_label = ""
    display_unit = " ".join(part for part in (scale_label, unit) if part).strip()
    unit_key = display_unit.casefold()
    return number, format(number, "f"), unit_key, display_unit


def _number_in_text(value: Decimal, text: str) -> bool:
    for match in re.finditer(
        r"\(\s*[-+]?\d[\d,]*(?:\.\d+)?\s*\)|[-+]?\d[\d,]*(?:\.\d+)?", text,
    ):
        parsed = _parse_numeric(match.group(0), "")
        if parsed is not None and parsed[0] == value:
            return True
    return False


def _explicit_platform_candidates(
    question: str, evidence_by_id: Mapping[str, Mapping[str, Any]],
) -> list[str]:
    """解析 “<name> platform” 显式句式，并要求候选名也出现在证据小节标题中。"""
    candidates: list[str] = []
    for match in re.finditer(
        r"([A-Za-z][A-Za-z0-9&+_-]*(?:\s+[A-Za-z][A-Za-z0-9&+_-]*){0,2})\s+platform\b",
        question, flags=re.IGNORECASE,
    ):
        words = match.group(1).split()
        while words and words[0].casefold() in {"the", "for", "on", "in", "of"}:
            words = words[1:]
        if not words:
            continue
        candidate = " ".join(words)
        if any(_contains(_platform_context(evidence), candidate) for evidence in evidence_by_id.values()):
            if candidate not in candidates:
                candidates.append(candidate)
    return candidates[:4]


def _clean_scope(
    raw_scope: Mapping[str, Any] | None, *, question: str,
    evidence_by_id: Mapping[str, Mapping[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    raw_scope = raw_scope if isinstance(raw_scope, Mapping) else {}
    rejected: list[dict[str, Any]] = []
    raw_links = raw_scope.get("resolution_evidence") or []
    links = raw_links if isinstance(raw_links, list) else []
    raw_platforms = raw_scope.get("platforms") or []
    platforms_raw = list(raw_platforms) if isinstance(raw_platforms, list) else []
    for explicit in _explicit_platform_candidates(question, evidence_by_id):
        if all(not isinstance(item, str) or _norm(item) != _norm(explicit) for item in platforms_raw):
            platforms_raw.append(explicit)
    raw_sections = raw_scope.get("sections") or []
    sections_raw = raw_sections if isinstance(raw_sections, list) else []

    valid_platforms: list[str] = []
    indirect_platforms: list[str] = []
    valid_links: list[dict[str, Any]] = []
    for raw_platform in platforms_raw:
        if not isinstance(raw_platform, str) or not raw_platform.strip():
            continue
        platform = " ".join(raw_platform.split())
        if _contains(question, platform):
            if platform not in valid_platforms:
                valid_platforms.append(platform)
            continue
        linked = None
        for link in links:
            if not isinstance(link, Mapping) or _norm(link.get("platform")) != _norm(platform):
                continue
            eid = link.get("evidence_id")
            evidence = evidence_by_id.get(eid) if isinstance(eid, str) else None
            page = link.get("page_number")
            constraint = link.get("constraint")
            quote = link.get("quote")
            reason = None
            if evidence is None:
                reason = "scope_link_evidence_not_found"
            elif type(page) is not int or page not in _row_pages(evidence):
                reason = "scope_link_page_not_in_evidence"
            elif not isinstance(constraint, str) or not _contains(question, constraint):
                reason = "scope_link_constraint_not_in_question"
            elif not isinstance(quote, str) or _quote_key(quote) not in _quote_key(
                f"{evidence.get('context_prefix') or ''}\n{evidence.get('text') or evidence.get('body_text') or ''}"
            ):
                reason = "scope_link_quote_not_grounded"
            elif not _contains(quote, constraint):
                reason = "scope_link_quote_missing_constraint"
            elif not (_contains(_platform_context(evidence), platform) or _contains(quote, platform)):
                reason = "scope_link_platform_not_grounded"
            if reason is None:
                linked = link
                break
            rejected.append({"scope_item": platform, "reason": reason})
        if linked is not None:
            if platform not in valid_platforms:
                valid_platforms.append(platform)
            if platform not in indirect_platforms:
                indirect_platforms.append(platform)
            link_clean = {
                "platform": platform, "constraint": " ".join(linked["constraint"].split()),
                "evidence_id": linked["evidence_id"], "page_number": linked["page_number"],
                "quote": " ".join(linked["quote"].split()),
            }
            if link_clean not in valid_links:
                valid_links.append(link_clean)
        else:
            rejected.append({"scope_item": platform, "reason": "indirect_platform_without_valid_resolution"})

    valid_sections: list[str] = []
    for section in sections_raw:
        if not isinstance(section, str) or not section.strip():
            continue
        clean = " ".join(section.split())
        if _contains(question, clean):
            valid_sections.append(clean)
        else:
            rejected.append({"scope_item": clean, "reason": "section_not_verbatim_in_question"})

    scope = {
        "platforms": valid_platforms, "sections": valid_sections,
        "table_anchors": _table_anchors(question), "indirect_platforms": indirect_platforms,
        "resolution_evidence": valid_links,
    }
    return scope, rejected


def _platform_for_row(
    row: Mapping[str, Any], evidence: Mapping[str, Any], scope: Mapping[str, Any],
) -> tuple[str | None, str | None]:
    targets = scope.get("platforms") or []
    raw_platform = _norm(row.get("platform"))
    if not targets:
        return (raw_platform or ""), None
    matches = [target for target in targets if _norm(target) == raw_platform]
    if raw_platform and not matches:
        return None, "row_platform_mismatch_with_question_scope"
    chosen = matches[0] if matches else (targets[0] if len(targets) == 1 else None)
    if chosen is None:
        return None, "row_platform_unspecified_for_scoped_question"
    # 本节标题与 quote 都不支持该归属时，不允许模型凭相邻上下文猜平台。
    if not (_contains(_platform_context(evidence), chosen) or _contains(row.get("quote"), chosen)):
        return None, "row_platform_not_grounded_in_local_source"
    return chosen, None


def _section_matches(evidence: Mapping[str, Any], scope: Mapping[str, Any]) -> bool:
    sections = scope.get("sections") or []
    if not sections:
        return True
    context = " > ".join(
        [str(item) for item in (evidence.get("title_path") or [])]
        + [str(evidence.get("context_prefix") or "")]
    )
    return all(_contains(context, section) for section in sections)


def _table_matches(
    row: Mapping[str, Any], evidence: Mapping[str, Any], scope: Mapping[str, Any],
    *, visual: bool,
) -> bool:
    anchors = scope.get("table_anchors") or []
    if not anchors:
        return True
    label = row.get("table_label") or ""
    label_key = _table_key(label)
    if not label_key or not any(label_key == _table_key(anchor) for anchor in anchors):
        return False
    source = f"{evidence.get('context_prefix') or ''}\n{evidence.get('text') or ''}\n{row.get('quote') or ''}"
    if label_key in _table_key(source):
        return True
    # 视觉复核中标签可能只印在图片里；仍要求模型把表号写进 quote，不能只在字段里自报。
    return bool(visual and label_key in _table_key(row.get("quote") or ""))


def _calculate(
    operation: str, rows: list[Mapping[str, Any]],
) -> tuple[dict[str, Any] | None, str | None]:
    usable = [row for row in rows if not row.get("conflict")]
    if not usable:
        return None, "numeric_conflict_present"

    def same(key: str, items: list[Mapping[str, Any]]) -> bool:
        return len({_norm(item.get(key)) for item in items}) == 1

    if operation in {"difference", "ratio", "percentage"} and len(usable) != 2:
        return None, "operation_requires_exactly_two_nonconflicting_rows"
    if operation == "sum" and len(usable) < 1:
        return None, "sum_requires_nonconflicting_rows"
    if operation == "mean" and len(usable) < 2:
        return None, "operation_requires_at_least_two_nonconflicting_rows"
    if operation in {"max", "min"} and len(usable) < 2:
        return None, "operation_requires_at_least_two_nonconflicting_rows"

    if operation in _NUMERIC_OPERATIONS and not (
        same("unit_key", usable) and same("metric", usable)
    ):
        return None, "metric_or_unit_mismatch"

    if operation == "difference":
        first, second = usable
        if not same("scope", usable):
            return None, "scope_mismatch"
        differing = sum(
            _norm(first[key]) != _norm(second[key])
            for key in ("entity", "period", "platform")
        )
        if differing != 1:
            return None, "difference_operands_must_differ_in_exactly_one_scope_dimension"
        value = Decimal(first["value_decimal"]) - Decimal(second["value_decimal"])
        formula = f"{first['value_raw']} - {second['value_raw']}"
    elif operation == "sum":
        if not same("scope", usable):
            return None, "scope_mismatch"
        value = sum((Decimal(row["value_decimal"]) for row in usable), Decimal(0))
        formula = " + ".join(row["value_raw"] for row in usable)
    elif operation == "mean":
        if not same("scope", usable):
            return None, "scope_mismatch"
        value = sum((Decimal(row["value_decimal"]) for row in usable), Decimal(0)) / len(usable)
        formula = f"({ ' + '.join(row['value_raw'] for row in usable) }) / {len(usable)}"
    elif operation in {"max", "min"}:
        if not same("scope", usable):
            return None, "scope_mismatch"
        chosen = (max if operation == "max" else min)(
            usable, key=lambda row: Decimal(row["value_decimal"]),
        )
        value = Decimal(chosen["value_decimal"])
        formula = f"{operation}({', '.join(row['value_raw'] for row in usable)})"
    else:
        denominator = Decimal(usable[1]["value_decimal"])
        if denominator == 0:
            return None, "division_by_zero"
        value = Decimal(usable[0]["value_decimal"]) / denominator
        formula = f"{usable[0]['value_raw']} / {usable[1]['value_raw']}"
        if operation == "percentage":
            value *= Decimal(100)
            formula = f"({formula}) * 100%"

    evidence_ids = sorted({item for row in usable for item in row["evidence_ids"]})
    unit = "%" if operation == "percentage" else usable[0]["display_unit"]
    value_text = format(value, "f")
    return {
        "operation": operation, "value": value_text, "unit": unit,
        "formula": formula, "evidence_ids": evidence_ids,
        "source_values": [row["value_raw"] for row in usable],
        "input_platforms": sorted({_norm(row.get("platform")) for row in usable if row.get("platform")}),
        "note": "deterministic_result_from_validated_scope_and_quotes",
    }, None


def reconcile_synthesis_rows(
    raw_rows: list[Mapping[str, Any]], *, evidence_by_id: Mapping[str, Mapping[str, Any]],
    record_kind: str, operation: str, question: str = "",
    scope: Mapping[str, Any] | None = None,
    visual_pages: Mapping[str, set[int]] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    clean_scope, scope_rejected = _clean_scope(
        scope, question=question, evidence_by_id=evidence_by_id,
    ) if scope is not None or question else (
        {"platforms": [], "sections": [], "table_anchors": [], "indirect_platforms": [], "resolution_evidence": []},
        [],
    )
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    pre_scope_grounded = 0
    visual = visual_pages is not None
    for index, raw in enumerate(raw_rows):
        evidence = evidence_by_id.get(raw["evidence_id"])
        reason = None
        if evidence is None:
            reason = "evidence_id_not_found"
        elif raw["page_number"] not in _row_pages(evidence):
            reason = "page_number_not_in_source_evidence"
        elif visual and raw["page_number"] not in visual_pages.get(raw["evidence_id"], set()):
            reason = "page_number_not_in_attached_visual_pages"
        else:
            source_text = f"{evidence.get('context_prefix') or ''}\n{evidence.get('text') or evidence.get('body_text') or ''}"
            if not visual and _quote_key(raw["quote"]) not in _quote_key(source_text):
                reason = "quote_not_grounded_in_evidence"
        if reason is not None:
            rejected.append({"row_index": index, "reason": reason})
            continue
        pre_scope_grounded += 1

        if record_kind == "numeric":
            platform, platform_reason = _platform_for_row(raw, evidence, clean_scope)
            if platform_reason is not None:
                rejected.append({"row_index": index, "reason": platform_reason})
                continue
            if not _section_matches(evidence, clean_scope):
                rejected.append({"row_index": index, "reason": "section_scope_mismatch"})
                continue
            if not _table_matches(raw, evidence, clean_scope, visual=visual):
                rejected.append({"row_index": index, "reason": "table_scope_mismatch"})
                continue
            parsed = _parse_numeric(raw["value_raw"], raw["unit"])
            if parsed is None:
                rejected.append({"row_index": index, "reason": "numeric_value_parse_failed"})
                continue
            number, value_decimal, unit_key, display_unit = parsed
            if visual and not _number_in_text(number, raw["quote"]):
                rejected.append({"row_index": index, "reason": "visual_value_not_present_in_quote"})
                continue
            item = dict(raw)
            item["platform"] = platform or ""
            item["table_id"] = _table_id(evidence)
            item["section"] = _local_section(evidence)
            item.update({
                "value_decimal": value_decimal, "unit_key": unit_key,
                "display_unit": display_unit, "evidence_ids": [raw["evidence_id"]],
            })
            accepted.append(item)
        else:
            accepted.append(dict(raw))

    conflicts: list[dict[str, Any]] = []
    reconciled: list[dict[str, Any]] = []
    if record_kind == "numeric":
        grouped: dict[tuple[str, ...], list[dict[str, Any]]] = {}
        for row in accepted:
            key = (
                _norm(row.get("platform")), _norm(row["entity"]), _norm(row["period"]),
                _norm(row["metric"]), row["unit_key"], _norm(row["scope"]),
            )
            grouped.setdefault(key, []).append(row)
        for key, items in sorted(grouped.items()):
            by_value: dict[str, list[dict[str, Any]]] = {}
            for item in items:
                by_value.setdefault(item["value_decimal"], []).append(item)
            for item in items:
                item["conflict"] = len(by_value) > 1
            for value_items in by_value.values():
                first = value_items[0]
                reconciled.append({
                    "kind": "numeric", "platform": first.get("platform") or "",
                    "entity": first["entity"], "period": first["period"],
                    "metric": first["metric"], "value": first["value_decimal"],
                    "value_raw": first["value_raw"], "unit": first["display_unit"],
                    "scope": first["scope"], "table_id": first.get("table_id") or "",
                    "section": first.get("section") or "", "quote": first["quote"],
                    "quote_source": "page_image" if visual else "evidence_text",
                    "evidence_ids": sorted({item["evidence_id"] for item in value_items}),
                    "page_numbers": sorted({item["page_number"] for item in value_items}),
                    "conflict": len(by_value) > 1,
                    "duplicate_occurrences": len(value_items),
                })
            if len(by_value) > 1:
                conflicts.append({
                    "platform": key[0], "entity": key[1], "period": key[2],
                    "metric": key[3], "unit": items[0]["display_unit"], "scope": key[5],
                    "distinct_values": sorted(by_value),
                    "evidence_ids": sorted({item["evidence_id"] for item in items}),
                    "resolution": "retain_all_no_silent_selection",
                })
    else:
        by_item: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for row in accepted:
            item_key = _norm(row["item"])
            list_key = _norm(row["list_id"])
            key = (list_key, item_key) if list_key else (f"source:{row['evidence_id']}", item_key)
            by_item.setdefault(key, []).append(row)
        for items in by_item.values():
            first = items[0]
            reconciled.append({
                "kind": "list", "item": first["item"],
                "category": first["category"], "list_id": first["list_id"],
                "quote": first["quote"], "quote_source": "page_image" if visual else "evidence_text",
                "evidence_ids": sorted({item["evidence_id"] for item in items}),
                "page_numbers": sorted({item["page_number"] for item in items}),
                "duplicate_occurrences": len(items),
            })

    calculation = None
    calculation_reason = None
    if record_kind == "numeric" and operation not in {"comparison", "list_consolidate"}:
        calculation, calculation_reason = _calculate(operation, accepted)

    prompt_payload = {
        "schema_version": EVIDENCE_SYNTHESIS_SCHEMA,
        "operation": operation,
        "source_mode": "verified_page_images" if visual else "evidence_text",
        "target_scope": clean_scope,
        "records": reconciled[:64],
        "conflicts": conflicts,
        "calculation_results": [calculation] if calculation is not None else [],
        "usage_rules": [
            "records 是从当前证据抽取并经平台/表格/章节筛选的中间表；仍须结合 quote 与原文上下文核对。",
            "conflict 为 true 或 conflicts 非空时不得静默选择冲突值。",
            "calculation_results 只在输入记录对应目标作用域时采用；答案引用其 evidence_ids，不把未入表的相邻对象并入。",
        ],
    }
    trace = {
        "raw_row_count": len(raw_rows), "pre_scope_grounded_row_count": pre_scope_grounded,
        "grounded_row_count": len(accepted), "reconciled_row_count": len(reconciled),
        "rejected_rows": rejected, "scope_rejected": scope_rejected,
        "scope": clean_scope, "accepted_evidence_ids": sorted({row["evidence_id"] for row in accepted}),
        "conflicts": conflicts, "calculation": calculation,
        "calculation_not_performed_reason": calculation_reason,
    }
    return prompt_payload, trace


def _visual_candidates(
    question: str, evidence_rows: list[Mapping[str, Any]], scope: Mapping[str, Any],
    preferred_ids: list[str] | None = None,
) -> list[str]:
    """选评分最高的一个目标页并各取一条授权证据；优先计算行，其次指标词重叠。"""
    platforms = scope.get("platforms") or []
    if not platforms:
        return []
    preferred = list(preferred_ids or [])
    stop = {
        "what", "which", "with", "that", "this", "from", "into", "their", "there",
        "percentage", "total", "platform", "whose", "include", "includes", "the", "for",
        "and", "are", "was", "were", "has", "have", "how", "much", "many", "than",
    }
    query_tokens = {
        token for token in re.findall(r"[a-z0-9][a-z0-9+.-]{2,}", question.casefold())
        if token not in stop
    }

    def score(item: tuple[int, Mapping[str, Any]]) -> tuple[int, int]:
        position, row = item
        context = f"{row.get('context_prefix') or ''}\n{row.get('text') or ''}"
        text_score = sum(2 for token in query_tokens if token in context.casefold())
        preferred_score = 100 if row.get("evidence_id") in preferred else 0
        numeric_score = 3 if re.search(r"\d", str(row.get("text") or "")) else 0
        return -(preferred_score + text_score + numeric_score), position

    indexed = list(enumerate(evidence_rows))
    candidates: list[str] = []
    seen_pages: set[tuple[str, int]] = set()
    for _, row in sorted(indexed, key=score):
        local = _platform_context(row)
        if not any(_contains(local, platform) or _contains(row.get("text"), platform) for platform in platforms):
            continue
        pages = sorted(page for page in _row_pages(row) if type(page) is int)
        if not pages:
            continue
        page_key = (str(row.get("document_id") or ""), pages[0])
        if page_key in seen_pages:
            continue
        seen_pages.add(page_key)
        candidates.append(row["evidence_id"])
        break
    return candidates


def _visual_request(
    *, question: str, kind: str, operation: str, evidence_rows: list[Mapping[str, Any]],
    trace: Mapping[str, Any],
) -> dict[str, Any]:
    if kind != "numeric" or operation not in _NUMERIC_OPERATIONS:
        return {"needed": False, "reason": "operation_does_not_use_numeric_scope_check"}
    scope = trace.get("scope") or {}
    if not scope.get("platforms"):
        return {"needed": False, "reason": "no_verified_target_platform_scope"}
    preferred = trace.get("accepted_evidence_ids") or []
    candidates = _visual_candidates(question, evidence_rows, scope, preferred)
    if trace.get("calculation") is not None and scope.get("indirect_platforms"):
        return {
            "needed": True, "reason": "indirect_platform_calculation_requires_visual_check",
            "evidence_ids": candidates, "discard_text_if_unresolved": True,
        }
    if trace.get("calculation") is None:
        return {
            "needed": True, "reason": "scoped_text_calculation_incomplete",
            "evidence_ids": candidates, "discard_text_if_unresolved": True,
        }
    return {"needed": False, "reason": "scoped_text_result_sufficient", "evidence_ids": []}


def _fill_visual_request(
    *, question: str, kind: str, operation: str, evidence_rows: list[Mapping[str, Any]],
    trace: dict[str, Any],
) -> None:
    trace["visual_check_request"] = _visual_request(
        question=question, kind=kind, operation=operation,
        evidence_rows=evidence_rows, trace=trace,
    )


def run_evidence_synthesis(
    *, question: str, evidence_view: Mapping[str, Any], intent: Mapping[str, Any],
    client: Any, budget: ModelCallBudget, max_tokens: int = 1600,
    response_format: bool = True,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """执行一次文本抽取并调和；任何失败均返回 (None, trace)。"""
    evidence_rows = evidence_view.get("evidence") or []
    evidence_by_id = {row["evidence_id"]: row for row in evidence_rows}
    allowed_ids = set(evidence_by_id)
    kind = intent["record_kind"]
    before = budget.snapshot()
    trace: dict[str, Any] = {
        "mode": "auto", "stage": "text", "status": "not_run",
        "trigger_reason": intent.get("reason"), "operation": intent.get("operation"),
        "record_kind": kind, "tokens_before": before["used_tokens"],
        "calls_before": before["used_calls"],
    }
    if client is None:
        trace.update({"status": "fallback", "reason": "synthesis_client_unavailable"})
        return None, trace
    if budget.calls + 2 > budget.max_calls:
        trace.update({"status": "fallback", "reason": "insufficient_call_budget_for_answerer"})
        return None, trace
    try:
        extracted = complete_json(
            client, system_prompt=_SYNTHESIS_PROMPT,
            payload={
                "question": question, "record_kind": kind,
                "operation": intent.get("operation"), "evidence": evidence_view,
            },
            validator=_validator_for(allowed_ids, kind, include_scope=True), budget=budget,
            max_tokens=max_tokens, response_format=response_format, max_corrections=0,
            use_reserved=False,
        )
    except ModelBudgetExceeded as exc:
        trace.update({
            "status": "fallback", "reason": f"budget_exceeded:{exc}",
            "tokens_after": budget.snapshot()["used_tokens"],
            "calls_after": budget.snapshot()["used_calls"],
            "visual_check_request": {"needed": False, "reason": "text_extraction_failed"},
        })
        return None, trace
    except (ValueError, RuntimeError) as exc:
        message = str(exc)
        trace.update({
            "status": "fallback",
            "reason": message[:200] if len(message) <= 200 and "\n" not in message else type(exc).__name__,
            "tokens_after": budget.snapshot()["used_tokens"],
            "calls_after": budget.snapshot()["used_calls"],
            "visual_check_request": {"needed": False, "reason": "text_extraction_failed"},
        })
        return None, trace

    prompt_payload, reconcile_trace = reconcile_synthesis_rows(
        extracted["rows"], evidence_by_id=evidence_by_id,
        record_kind=kind, operation=intent["operation"], question=question,
        scope=extracted.get("scope"),
    )
    trace.update(reconcile_trace)
    trace["tokens_after"] = budget.snapshot()["used_tokens"]
    trace["calls_after"] = budget.snapshot()["used_calls"]
    _fill_visual_request(
        question=question, kind=kind, operation=intent["operation"],
        evidence_rows=evidence_rows, trace=trace,
    )
    if not prompt_payload["records"]:
        trace.update({"status": "fallback", "reason": "no_grounded_records_in_question_scope"})
        return None, trace
    if intent["operation"] in _NUMERIC_OPERATIONS and trace["calculation"] is None and not trace["visual_check_request"]["needed"]:
        trace.update({"status": "fallback", "reason": trace["calculation_not_performed_reason"]})
        return None, trace
    trace.update({"status": "applied", "reason": None})
    return prompt_payload, trace


def run_visual_evidence_synthesis(
    *, question: str, evidence_view: Mapping[str, Any], intent: Mapping[str, Any],
    scope: Mapping[str, Any], images: list[dict[str, Any]], client: Any,
    budget: ModelCallBudget, max_tokens: int = 1600, response_format: bool = True,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """只消费已核验整页图做一次视觉数值复核，不读取未授权路径。"""
    evidence_rows = evidence_view.get("evidence") or []
    evidence_by_id = {row["evidence_id"]: row for row in evidence_rows}
    allowed_ids = set(evidence_by_id)
    kind = intent["record_kind"]
    before = budget.snapshot()
    trace: dict[str, Any] = {
        "mode": "auto", "stage": "visual_scope_check", "status": "not_run",
        "operation": intent.get("operation"), "record_kind": kind,
        "tokens_before": before["used_tokens"], "calls_before": before["used_calls"],
        "scope": scope, "image_count": len(images),
    }
    if client is None or not images:
        trace.update({"status": "fallback", "reason": "visual_synthesis_client_or_images_missing"})
        return None, trace
    if budget.calls + 2 > budget.max_calls:
        trace.update({"status": "fallback", "reason": "insufficient_call_budget_for_answerer"})
        return None, trace

    visual_pages: dict[str, set[int]] = {}
    image_audit: list[dict[str, Any]] = []
    try:
        for image in images:
            audit = image.get("audit") if isinstance(image, Mapping) else None
            if not isinstance(audit, Mapping):
                raise ValueError("visual_synthesis_image_audit_missing")
            eid = audit.get("evidence_id")
            page = audit.get("page_number")
            if eid not in allowed_ids or type(page) is not int:
                raise ValueError("visual_synthesis_image_evidence_not_allowed")
            if audit.get("source_type") != "page":
                raise ValueError("visual_synthesis_requires_verified_full_pages")
            visual_pages.setdefault(eid, set()).add(page)
            image_audit.append({key: audit.get(key) for key in ("evidence_id", "page_number", "block_id", "source_type", "sha256")})
        extracted = complete_json(
            client, system_prompt=_VISUAL_SYNTHESIS_PROMPT,
            payload={
                "question": question, "record_kind": kind,
                "operation": intent.get("operation"), "target_scope": scope,
                "instruction": "只依据所附整页图抽取目标平台与目标指标的明确数值。",
            },
            validator=_validator_for(allowed_ids, kind, include_scope=False), budget=budget,
            max_tokens=max_tokens, response_format=response_format, max_corrections=0,
            use_reserved=False, images=images,
        )
    except ModelBudgetExceeded as exc:
        trace.update({
            "status": "fallback", "reason": f"budget_exceeded:{exc}",
            "tokens_after": budget.snapshot()["used_tokens"],
            "calls_after": budget.snapshot()["used_calls"], "images": image_audit,
        })
        return None, trace
    except (ValueError, RuntimeError) as exc:
        message = str(exc)
        trace.update({
            "status": "fallback",
            "reason": message[:200] if len(message) <= 200 and "\n" not in message else type(exc).__name__,
            "tokens_after": budget.snapshot()["used_tokens"],
            "calls_after": budget.snapshot()["used_calls"], "images": image_audit,
        })
        return None, trace

    prompt_payload, reconcile_trace = reconcile_synthesis_rows(
        extracted["rows"], evidence_by_id=evidence_by_id,
        record_kind=kind, operation=intent["operation"], question=question,
        scope=scope, visual_pages=visual_pages,
    )
    trace.update(reconcile_trace)
    trace["images"] = image_audit
    trace["tokens_after"] = budget.snapshot()["used_tokens"]
    trace["calls_after"] = budget.snapshot()["used_calls"]
    if not prompt_payload["records"]:
        trace.update({"status": "fallback", "reason": "no_grounded_records_in_visual_scope"})
        return None, trace
    if intent["operation"] in _NUMERIC_OPERATIONS and trace["calculation"] is None:
        trace.update({"status": "fallback", "reason": trace["calculation_not_performed_reason"]})
        return None, trace
    trace.update({"status": "applied", "reason": None})
    return prompt_payload, trace
