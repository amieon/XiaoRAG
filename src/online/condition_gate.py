"""审稿条件槽位核验门控（Condition Gate）：模型负责语义抽取，程序只做通用原文 span 核验与状态约束。

只读取题面条件（由审稿模型输出在 condition_checks 里）与当前证据视图，绝不读取金标或 answer_spec，
不写任何特定年份/地名/颜色/形状的名词正则：
1. 通用原文核验：condition_checks 中声明 supported 的条件，其 evidence_span 必须能在当前证据视图的
   「模型可见文本」（与审稿器输入完全同源的 model_evidence_row 渲染文本，含 table_row 表头值渲染与 OTSL 清洗）
   中按词序列匹配到（忽略大小写/标点/空白差异，非数字词允许 click/clicking 等词形前缀，纯数字严格相等防年份串号）；
   找不到或 span 过短/单词（防止单数字如 "4" 乱匹配）一律降为未核验通过；
2. 通用状态规则：reviewer 判 ready 时若存在未核验通过的条件槽位，改判契约合法的 impossible，
   保留审稿器请求的 open_evidence_ids（让回答器仍能看到被请求的原图并二次核对），并换用点名缺失条件
   但不夹带替代数值的自然语言理由，交由现有 review_handoff + 回答器按文本与原图最终判定。
0 额外 LLM 调用。默认 mode="off" 完全保持原行为。
"""
from __future__ import annotations

import re
from typing import Any, Mapping

from .context_views import model_evidence_row
from .planner import sanitize_condition_checks, validate_evidence_review


REVIEW_CONDITION_GATE_MODES = ("off", "on")
MIN_SPAN_CHARS = 4
MIN_SPAN_TOKENS = 2


def _norm_ws(text: Any) -> str:
    return " ".join(str(text or "").split())


def _tokens(text: Any) -> list[str]:
    return re.findall(r"\w+", str(text or "").lower(), flags=re.UNICODE)


def _token_seq_in(span_toks: list[str], text_toks: list[str]) -> bool:
    """词序列滑动窗口匹配：纯数字严格相等（防 2003 匹配 20030 或跨年份），非数字词允许短词形前缀（click/clicking）。"""
    n = len(span_toks)
    if n < MIN_SPAN_TOKENS or len(text_toks) < n:
        return False
    for i in range(len(text_toks) - n + 1):
        ok = True
        for j, st in enumerate(span_toks):
            tt = text_toks[i + j]
            if st.isdigit() or tt.isdigit():
                if st != tt:
                    ok = False
                    break
            elif st != tt and not (
                min(len(st), len(tt)) >= 3 and (st.startswith(tt) or tt.startswith(st))
            ):
                ok = False
                break
        if ok:
            return True
    return False


def apply_review_condition_gate(
    review: Mapping[str, Any], *, evidence_view: Mapping[str, Any], mode: str = "off",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """非变异入口：返回 (处理后的审稿 dict, 审计 trace)。原 review 不被就地修改。"""
    if mode not in REVIEW_CONDITION_GATE_MODES:
        raise ValueError("review_condition_gate_mode_invalid")
    if not isinstance(review, Mapping):
        raise ValueError("review_condition_gate_review_requires_mapping")
    if mode == "off":
        return dict(review), {"mode": mode, "triggered": False}

    checks = sanitize_condition_checks(review.get("condition_checks"), limit=10)
    rows = evidence_view.get("evidence") if isinstance(evidence_view, Mapping) else []
    row_texts: list[tuple[str, list[str]]] = []
    for row in rows or []:
        if isinstance(row, Mapping) and isinstance(row.get("evidence_id"), str):
            # 关键：审稿器看到的是 model_evidence_view 渲染后的 text（含 table_row 表头值与 OTSL 清洗），
            # 必须与 model_evidence_row 输出同源比对，不能拿未渲染的原始 row['text'] 去卡审稿器照抄的 span。
            model_txt = model_evidence_row(row).get("text") or ""
            toks = _tokens(model_txt)
            if toks:
                row_texts.append((row["evidence_id"], toks))

    evaluated: list[dict[str, Any]] = []
    missing_items: list[dict[str, str]] = []
    span_unverified_count = 0
    for c in checks:
        declared = c["status"]
        span_norm = _norm_ws(c["evidence_span"])
        span_toks = _tokens(span_norm)
        matched_eids: list[str] = []
        if declared == "supported" and len(span_norm) >= MIN_SPAN_CHARS and len(span_toks) >= MIN_SPAN_TOKENS:
            for eid, ttoks in row_texts:
                if _token_seq_in(span_toks, ttoks) and eid not in matched_eids:
                    matched_eids.append(eid)
                    if len(matched_eids) >= 4:
                        break
        span_found = bool(matched_eids)
        verified_supported = declared == "supported" and span_found
        if declared == "supported" and not span_found:
            miss_reason = "span_unverified"
            span_unverified_count += 1
        else:
            miss_reason = "marked_missing" if not verified_supported else None
        evaluated.append({
            "condition": c["condition"],
            "declared_status": declared,
            "verified_supported": verified_supported,
            "span": span_norm[:120],
            "matched_evidence_ids": matched_eids,
        })
        if not verified_supported:
            missing_items.append({"condition": c["condition"], "reason": str(miss_reason)})

    trace: dict[str, Any] = {
        "mode": mode,
        "triggered": False,
        "condition_count": len(evaluated),
        "supported_verified_count": len(evaluated) - len(missing_items),
        "missing_condition_count": len(missing_items),
        "span_unverified_count": span_unverified_count,
        "missing_conditions": [m["condition"][:100] for m in missing_items[:6]],
        "checked_conditions": evaluated,
    }

    if review.get("status") == "ready" and missing_items:
        missing_labels = "；".join(m["condition"][:80] for m in missing_items[:4])
        kept_open = list(review.get("open_evidence_ids") or [])
        clean_reason = (
            f"审稿条件槽位核验未通过：题面部分限定条件未在当前文本证据中确认到原文支持（未确认条件：{missing_labels}）。"
            "不得拿相邻年份、其他对象或其他口径的替代数据冒充原问条件。"
            + (
                "已随附审稿请求打开的原图，若图中明确提供上述条件的数据可据此作答；若图中也未明确提供，请简短说明缺少哪项条件数据。"
                if kept_open else
                "若现有证据中确无上述条件本身的数据，请用简短自然语言说明缺少哪项条件数据（句中不要夹带替代数值）。"
            )
        )
        guarded = validate_evidence_review({
            **dict(review),
            "condition_checks": checks,
            "status": "impossible",
            "reason": clean_reason,
            "answer_evidence_ids": [],
            "new_evidence_groups": [],
        })
        trace["triggered"] = True
        trace["original_review_status"] = "ready"
        trace["original_reason"] = str(review.get("reason") or "")[:400]
        trace["open_evidence_ids_kept"] = kept_open
        return guarded, trace

    return dict(review), trace
