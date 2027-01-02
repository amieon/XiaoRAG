"""v8.1 契约防误伤补丁（零计数不属条件缺失 / 禁最自然口径替换主体 / handoff 允许完整枚举 0 拒猜测）测试（全部 0 API）。"""
from __future__ import annotations

from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "eval"))

import online.answering as answering_module  # noqa: E402
from online.answering import ANSWER_SYSTEM_PROMPT, EvidenceAnswerer  # noqa: E402
from online.model_client import ModelCallBudget  # noqa: E402
from online.planner import (  # noqa: E402
    REVIEW_CONDITION_GATE_EXTRA, REVIEWER_SYSTEM_PROMPT, EvidenceReviewer,
)
import run_v81_verify_slice as vslice  # noqa: E402


def test_review_condition_gate_extra_has_v81_clauses_and_no_gold_literals():
    extra = REVIEW_CONDITION_GATE_EXTRA
    assert "4）条件粒度防误伤补充" in extra
    assert "计数零值不属条件缺失" in extra
    assert "有效计数 0" in extra
    assert "显式专有主体不得按“最自然口径”替换" in extra
    assert "严禁拿另一主体的原文片段冒充 supported" in extra
    # 防数据集特化：不得写入本次复盘的具体题面字面或金标字面
    for bad in ("GPT-4o", "Florida", "Science", "Health", "Start new search", "399"):
        assert bad not in extra
    # 基础审稿契约常量本身保持不动（只通过 extra_system_rules 追加）
    assert "条件粒度防误伤补充" not in REVIEWER_SYSTEM_PROMPT


def test_reviewer_system_prompt_only_includes_v81_clause_when_extra_passed(monkeypatch):
    captured = {}

    class _DummyClient:
        pass

    def fake_complete_json(client, *, system_prompt, payload, **kwargs):
        captured["system"] = system_prompt
        return {
            "schema_version": "evidence-review.v1", "status": "ready", "reason": "ok",
            "clarification": "", "query": "", "task_type": "generic", "document_ids": [],
            "new_evidence_groups": [], "answer_evidence_ids": ["ev_a"], "open_evidence_ids": [],
            "limits": {}, "condition_checks": [],
        }

    import online.planner as planner_module
    monkeypatch.setattr(planner_module, "complete_json", fake_complete_json)

    rev_off = EvidenceReviewer(_DummyClient(), extra_system_rules="", max_tokens=512)
    rev_off.review("q", [], {"evidence": [{"evidence_id": "ev_a", "text": "abc"}]}, [], budget=ModelCallBudget())
    assert "条件粒度防误伤补充" not in captured["system"]

    rev_on = EvidenceReviewer(_DummyClient(), extra_system_rules=REVIEW_CONDITION_GATE_EXTRA, max_tokens=512)
    rev_on.review("q", [], {"evidence": [{"evidence_id": "ev_a", "text": "abc"}]}, [], budget=ModelCallBudget())
    assert "条件粒度防误伤补充" in captured["system"] and "计数零值不属条件缺失" in captured["system"]


@pytest.mark.parametrize("status,expect_in,expect_not_in", [
    (
        "impossible",
        [
            "备注状态为 impossible", "把缺失信息当作计数 0",  # 旧测试保留子串
            "计数 0 是有效计数结果", "直接写纯数字 0",  # 新增：完整枚举 0 写数字 0
            "不得拿同页其他位置或其他对象的相近内容顶替",  # 新增：禁邻近猜测顶替
        ],
        ["句中不要夹带替代数值", "status 必须保持 partial", "need_more 只代表"],
    ),
    (
        "ready",
        [
            "若备注明确指出缺少题目要求的特定年份", "句中不要夹带替代数值",  # 旧测试保留子串
            "若审稿备注建议用另一相近主体替代题面指定的专有机构/公司主体作答",
        ],
        ["备注状态为 impossible", "need_more 只代表"],
    ),
])
def test_handoff_prompt_v81_patches_compatible(monkeypatch, status, expect_in, expect_not_in):
    captured = {}

    def fake_complete_json(
        client, *, system_prompt, payload, validator, budget, max_tokens,
        response_format=True, images=(), use_reserved=False, disable_thinking=None,
    ):
        captured["system"] = system_prompt
        return {"schema_version": "chat-answer.v1", "status": "answered", "answer": "0 [ev_a]", "evidence_ids": ["ev_a"]}

    monkeypatch.setattr(answering_module, "complete_json", fake_complete_json)
    answerer = EvidenceAnswerer(object(), max_tokens=512)
    view = {
        "evidence": [{"evidence_id": "ev_a", "text": "x", "record_type": "fact"}],
        "review_handoff": {"review_status": status, "note": "审稿备注内容"},
    }
    answerer.answer("q", view, answer_mode="partial", gaps=[], budget=ModelCallBudget())
    for s in expect_in:
        assert s in captured["system"]
    for s in expect_not_in:
        assert s not in captured["system"]

    # 日常对话默认 review_handoff 不在视图中时，ANSWER_SYSTEM_PROMPT 不受影响
    assert "计数 0 是有效计数结果" not in ANSWER_SYSTEM_PROMPT


def test_v81_slice_input_preparation_and_cmd_dry_run(capsys):
    # 切片 15 题：7 跌 + 8 涨对照，生成 manifest 哈希与官方一致
    from run_v7_exp116 import preset_116_paths
    p = preset_116_paths()
    out_dir = ROOT / "outputs" / "eval" / "v81-verify-slice15-test-inputs"
    tp, mp, sub = vslice.prepare_slice_inputs(p["tasks"], p["manifest"], out_dir)
    assert len(sub) == 15 and tp.is_file() and mp.is_file()
    assert len(vslice.LOSS_SUFFIXES) == 7 and len(vslice.WIN_KEEP_SUFFIXES) == 8
    assert set(vslice.LOSS_SUFFIXES).isdisjoint(set(vslice.WIN_KEEP_SUFFIXES))

    import sys as _sys
    old_argv = _sys.argv
    try:
        _sys.argv = ["run_v81_verify_slice.py", "--dry-run"]
        assert vslice.main() == 0
    finally:
        _sys.argv = old_argv
    out = capsys.readouterr().out
    assert "--dry-run 预检全部通过" in out
    assert "v7 基线" in out and "v8 基线" in out
    # 子进程主跑参数须与 v8 一致（含 --review-condition-gate on 与 cap 1）
    assert "--review-condition-gate on" in out
