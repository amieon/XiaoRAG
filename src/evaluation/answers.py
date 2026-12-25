"""确定性答案评分；不把模糊文本相似度冒充人工语义判定。"""
from __future__ import annotations

import ast
import math
import re
import unicodedata
from typing import Any, Mapping


ANSWER_SCORE_SCHEMA = "eval-answer-score.v1"
_CITATION_RE = re.compile(r"\[ev_[0-9a-f]{24}\]")
_PREFIX_RE = re.compile(
    r"^(?:the\s+answer\s+is|answer\s*[:：]?|答案是|答案为|结果\s*[:：]?|"
    r"approximately|about|roughly|around|nearly|almost|"
    r"约|大约|大概|接近)\s*[:：]?\s*",
    re.IGNORECASE,
)
_NUMBER_RE = re.compile(
    r"^(?P<number>[+-]?(?:\d+(?:\.\d*)?|\.\d+))"
    r"(?:\s*(?P<suffix>%|percent|percentage|percentage\s+points?|million|billion|thousand|miles?|usd))?$",
    re.IGNORECASE,
)
_UNANSWERABLE_MARKERS = (
    "not answerable", "unanswerable", "cannot be answered", "can not be answered",
    "not enough information", "insufficient information", "no relevant information",
    "not mentioned in the document", "not specified in the document",
    "无法回答", "无法从文档", "文档无法回答", "信息不足", "没有足够信息",
    "文档未提及", "文档没有提及", "文中未提及", "未在文档中说明", "无法确定",
)


def _strip_prediction(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    text = _CITATION_RE.sub("", value).strip()
    # 前缀可能叠加（"答案约为 18.3%"），最多剥两轮。
    for _ in range(2):
        stripped = _PREFIX_RE.sub("", text).strip()
        if stripped == text:
            break
        text = stripped
    return text.rstrip("。；; ").strip()


def normalize_text(value: Any) -> str:
    text = unicodedata.normalize("NFKC", _strip_prediction(value)).casefold()
    text = " ".join(text.split())
    # 弯引号左右是不同字符（“...”／‘...’），不能只比较首尾字符是否相等。
    quote_pairs = {('"', '"'), ("'", "'"), ("“", "”"), ("‘", "’")}
    for _ in range(2):
        if len(text) >= 2 and (text[0], text[-1]) in quote_pairs:
            text = text[1:-1].strip().rstrip("。；; ").strip()
        else:
            break
    return text


def _levenshtein(left: str, right: str) -> int:
    if len(left) > len(right):
        left, right = right, left
    previous = list(range(len(left) + 1))
    for right_index, right_char in enumerate(right, 1):
        current = [right_index]
        for left_index, left_char in enumerate(left, 1):
            current.append(min(
                current[-1] + 1,
                previous[left_index] + 1,
                previous[left_index - 1] + (left_char != right_char),
            ))
        previous = current
    return previous[-1]


def anls(gold: str, prediction: str, threshold: float = 0.5) -> float:
    length = max(len(gold), len(prediction))
    if not length:
        return 1.0
    similarity = 1.0 - _levenshtein(gold, prediction) / length
    return similarity if similarity > threshold else 0.0


def _parse_number(value: Any) -> tuple[float, bool] | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number = float(value)
        return (number, False) if math.isfinite(number) else None
    text = _strip_prediction(value).replace(",", "")
    if text.startswith(("$", "£", "€", "¥")):
        text = text[1:].strip()
    match = _NUMBER_RE.fullmatch(text)
    if not match:
        return None
    try:
        number = float(match.group("number"))
    except ValueError:
        return None
    if not math.isfinite(number):
        return None
    suffix = (match.group("suffix") or "").casefold()
    return number, suffix in {"%", "percent", "percentage", "percentage point", "percentage points"}


def _close(gold: float, prediction: float, spec: Mapping[str, Any]) -> bool:
    return math.isclose(
        gold, prediction,
        abs_tol=float(spec.get("absolute_tolerance", 0.0)),
        rel_tol=float(spec.get("relative_tolerance", 0.0)),
    )


def _number_candidates(spec: Mapping[str, Any], prediction_percent: bool) -> list[float]:
    gold = float(spec["value"])
    candidates = [gold]
    if spec.get("unit") == "percent" and not prediction_percent:
        candidates.append(gold / 100.0)
    return candidates


def _number_score(spec: Mapping[str, Any], prediction: Any) -> tuple[float, bool, str]:
    parsed = _parse_number(prediction)
    if parsed is None:
        return 0.0, False, "number_parse_failed"
    value, prediction_percent = parsed
    matched = any(
        _close(candidate, value, spec)
        for candidate in _number_candidates(spec, prediction_percent)
    )
    return (1.0 if matched else 0.0), matched, "number_with_explicit_tolerance"


def number_within_rounding(spec: Mapping[str, Any], prediction: Any) -> bool:
    """确定性命中容差外、但落在"四舍五入可达"范围内的数值答案。

    例：gold=18.29 (unit=percent, rel_tol=0.01)，预测 "约18%" 与 gold 差 0.29，
    超过 1% 容差但正是保留整数/一位小数后的合理舍入。此类边界不直接判错，
    交给语义裁判按"普通舍入"口径裁决，避免评测口径误杀正确作答。
    """
    if spec.get("type") not in {"number", "integer"}:
        return False
    parsed = _parse_number(prediction)
    if parsed is None:
        return False
    value, prediction_percent = parsed
    if not math.isfinite(value):
        return False
    for candidate in _number_candidates(spec, prediction_percent):
        # 允许半个单位（保留整数）或 5% 相对误差内的舍入差异；超出则维持判错。
        if abs(value - candidate) <= max(0.5, abs(candidate) * 0.05):
            return True
    return False


def _integer_score(spec: Mapping[str, Any], prediction: Any) -> tuple[float, bool, str]:
    parsed = _parse_number(prediction)
    if parsed is None:
        return 0.0, False, "integer_parse_failed"
    value, percent = parsed
    matched = not percent and math.isfinite(value) and value.is_integer() and int(value) == spec["value"]
    return (1.0 if matched else 0.0), matched, "integer_exact"


def _parse_list(prediction: Any) -> list[Any] | None:
    if isinstance(prediction, list):
        return prediction
    text = _strip_prediction(prediction)
    if not text.startswith("[") or not text.endswith("]"):
        return None
    try:
        value = ast.literal_eval(text)
        if isinstance(value, (list, tuple)):
            return list(value)
        if isinstance(value, (str, int, float)) and not isinstance(value, bool):
            return [value]
        return None
    except (SyntaxError, ValueError):
        inner = text[1:-1].strip()
        if not inner:
            return []
        # 上游短答案偶尔省略引号；只按简单逗号拆分，不执行任何表达式。
        return [item.strip().strip("'\"") for item in inner.split(",")]


def _item_exact(gold: Any, prediction: Any) -> bool:
    if isinstance(gold, str):
        return isinstance(prediction, str) and normalize_text(gold) == normalize_text(prediction)
    parsed = _parse_number(prediction)
    return bool(parsed and not parsed[1] and parsed[0] == float(gold))


def _item_similarity(gold: Any, prediction: Any) -> float:
    if _item_exact(gold, prediction):
        return 1.0
    if isinstance(gold, str) and isinstance(prediction, str):
        return anls(normalize_text(gold), normalize_text(prediction))
    return 0.0


def _ordered_list_score(gold: list[Any], prediction: list[Any]) -> tuple[float, bool]:
    if len(gold) != len(prediction):
        return 0.0, False
    exact = all(_item_exact(g, p) for g, p in zip(gold, prediction))
    if not gold:
        return 1.0, True
    score = sum(_item_similarity(g, p) for g, p in zip(gold, prediction)) / len(gold)
    return score, exact


def _unordered_list_score(gold: list[Any], prediction: list[Any]) -> tuple[float, bool]:
    if len(gold) != len(prediction):
        return 0.0, False
    if not gold:
        return 1.0, True
    remaining = set(range(len(prediction)))
    exact = True
    for gold_item in gold:
        match = next((i for i in remaining if _item_exact(gold_item, prediction[i])), None)
        if match is None:
            exact = False
            break
        remaining.remove(match)
    pairs = sorted(
        (
            (_item_similarity(gold_item, prediction_item), gold_index, prediction_index)
            for gold_index, gold_item in enumerate(gold)
            for prediction_index, prediction_item in enumerate(prediction)
        ),
        reverse=True,
    )
    used_gold: set[int] = set()
    used_prediction: set[int] = set()
    similarities = []
    for similarity, gold_index, prediction_index in pairs:
        if gold_index in used_gold or prediction_index in used_prediction:
            continue
        used_gold.add(gold_index)
        used_prediction.add(prediction_index)
        similarities.append(similarity)
    return sum(similarities) / len(gold), exact


def _result(
    score: float | None,
    correct: bool | None,
    method: str,
    *,
    human_review: bool = False,
    reason: str = "",
) -> dict[str, Any]:
    return {
        "schema_version": ANSWER_SCORE_SCHEMA,
        "status": "human_review_required" if human_review else "scored",
        "score": None if score is None else float(score),
        "correct": correct,
        "method": method,
        "needs_human_review": human_review,
        "reason": reason,
    }


def score_answer(spec: Mapping[str, Any], prediction: Any, *, status: str | None = None) -> dict[str, Any]:
    if status == "error":
        return _result(
            0.0, False, "run_error",
            reason="execution_error_is_not_a_substantive_answer",
        )
    kind = spec.get("type")
    if kind == "unanswerable":
        normalized = normalize_text(prediction)
        refused = status == "impossible" or any(marker in normalized for marker in _UNANSWERABLE_MARKERS)
        return _result(1.0 if refused else 0.0, refused, "deterministic_unanswerable")
    if kind == "claims":
        return _result(
            None, None, "required_claims_human_review", human_review=True,
            reason="claims_require_source_grounded_human_review",
        )
    if kind == "text":
        normalized = normalize_text(prediction)
        references = [spec["value"], *spec.get("aliases", [])]
        normalized_references = [normalize_text(item) for item in references]
        exact = normalized in normalized_references
        score = 1.0 if exact else max((anls(ref, normalized) for ref in normalized_references), default=0.0)
        return _result(
            score, exact, "normalized_exact_with_anls_diagnostic",
            human_review=not exact and bool(normalized),
            reason="" if exact else "non_exact_text_requires_human_confirmation",
        )
    if kind == "integer":
        score, correct, method = _integer_score(spec, prediction)
    elif kind == "number":
        score, correct, method = _number_score(spec, prediction)
    elif kind == "list":
        parsed = _parse_list(prediction)
        if parsed is None:
            score, correct, method = 0.0, False, "list_parse_failed"
        else:
            method = "ordered_list" if spec.get("ordered") else "unordered_list"
            score, correct = (
                _ordered_list_score(spec["value"], parsed)
                if spec.get("ordered") else _unordered_list_score(spec["value"], parsed)
            )
    else:
        raise ValueError("unsupported_answer_type")
    nonempty = bool(_strip_prediction(prediction)) or isinstance(prediction, list)
    return _result(
        score, correct, method,
        human_review=not correct and nonempty,
        reason="" if correct else "non_exact_answer_can_be_reviewed_without_rerunning_model",
    )
