"""v8.2 稳定错题最小修复单测（全部 0 API）：
1) 纯数值末尾裸 higher/lower 方向词剥离（消除模型照 F 条写 "155.98 lower" 后被抽取器判拒答的问题）；
2) 契约 E 条与 C 条在「两并列类别计数均为 0」情形下的优先级消解。
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "eval"))

from online.answering import (  # noqa: E402
    EVAL_ANSWER_CONTRACT_V3_EXTRA, EvidenceAnswerer, _strip_numeric_tail_parentheticals,
)
from online.model_client import ModelCallBudget  # noqa: E402
from evaluation.runner import prediction_without_citations  # noqa: E402
from test_online_chat import fake_client, model_response, QueueTransport  # noqa: E402
from test_p0_view_and_answer_clean import _run_answerer  # noqa: E402


def test_strip_trailing_bare_direction_words():
    # 000373 型：裸数值 + 方向词 + 引用，收敛为数值与引用，不把方向词喂给抽取器
    assert _strip_numeric_tail_parentheticals("155.98 lower [ev_423fc]") == "155.98 [ev_423fc]"
    assert _strip_numeric_tail_parentheticals("155.98 Higher") == "155.98"
    # 负号保留，绝不把 -12.5 改成 12.5
    assert _strip_numeric_tail_parentheticals("-12.5 lower [ev_x]") == "-12.5 [ev_x]"
    # 括号注释与方向词混合尾也能收敛
    assert _strip_numeric_tail_parentheticals("155.98 (not higher) lower [ev_a]") == "155.98 [ev_a]"
    assert _strip_numeric_tail_parentheticals("62% higher (vs last year)") == "62%"


def test_strip_direction_words_conservative_no_false_positive():
    untouched = [
        # 方向词后还有正文解释 -> 不动
        "155.98 lower than the 2001 figure",
        # 数值不是完整主体开头 -> 不动
        "The difference was 155.98 lower",
        # 区间不是单一数值 -> 不动
        "1981-82 lower",
        # 非 higher/lower 的其他英文单词 -> 不动
        "42 people",
        "42 million higher than expected",
        # 既有测试中的防误伤样本回归确认
        "1981-82 (EST)",
        "400 (approx) to 500",
        "15:04 (UTC)",
    ]
    for s in untouched:
        assert _strip_numeric_tail_parentheticals(s) == s


def test_answerer_direction_strip_only_under_eval_output_instruction():
    raw = "155.98 lower [ev_a]"
    out_eval, ans_eval = _run_answerer(raw, eids=["ev_a"], output_instruction="评测输出契约：简短作答")
    assert out_eval["answer"] == "155.98 [ev_a]"
    assert out_eval["evidence_ids"] == ["ev_a"]
    assert prediction_without_citations(out_eval["answer"]) == "155.98"
    assert ans_eval.last_raw_candidate["answer"] == raw

    # 日常对话（无评测契约）：保持模型原句不动
    out_chat, _ = _run_answerer(raw, eids=["ev_a"], output_instruction="")
    assert out_chat["answer"] == raw


def test_contract_e_clause_disambiguates_zero_array_from_single_zero():
    v3 = EVAL_ANSWER_CONTRACT_V3_EXTRA
    assert "直接写纯数字 0" in v3
    assert "若整体只问单一对象的计数" in v3
    assert "即使计数全为 0 也按 C 条写两元素数组" in v3
    # C 条原有「即使某项数值为 0 也保留其位置」仍在，二者不再冲突
    assert "即使某项数值为 0 也保留其位置" in v3
    # 防金标字面泄漏断言
    for forbidden in ("strengths", "Appendix E", "155.98", "Florida", "000373", "000397"):
        assert forbidden.lower() not in v3.lower()
