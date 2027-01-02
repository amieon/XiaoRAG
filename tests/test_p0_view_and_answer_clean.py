"""P0-1（回答视图非点名补位纯预算填充）与 P0-2（数值尾括号注释剥离）单元测试（全部 0 API）。"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "eval"))

from online.answering import (  # noqa: E402
    EvidenceAnswerer, _strip_numeric_tail_parentheticals,
)
from online.context_views import build_reviewer_answer_view, model_evidence_view  # noqa: E402
from online.model_client import ModelCallBudget  # noqa: E402
from evaluation.runner import prediction_without_citations  # noqa: E402
from test_online_chat import fake_client, model_response, QueueTransport  # noqa: E402
from run_v7_exp116 import build_v7_run_cmd  # noqa: E402


def _run_answerer(raw_answer: str, *, eids: list[str], output_instruction: str) -> tuple[dict, EvidenceAnswerer]:
    raw = {
        "schema_version": "chat-answer.v1", "status": "answered",
        "answer": raw_answer, "evidence_ids": eids,
    }
    transport = QueueTransport(model_response(raw))
    answerer = EvidenceAnswerer(
        fake_client(transport), output_instruction=output_instruction, citation_repair="id_sync",
    )
    view = {"evidence": [{"evidence_id": e, "text": "evidence text"} for e in eids]}
    out = answerer.answer(
        "Q", view, answer_mode="answered", gaps=[], budget=ModelCallBudget(),
    )
    return out, answerer


def test_strip_numeric_tail_parentheticals_pure_and_preserves_citations():
    # 典型误杀案例：数值正确但括号里含 not 导致抽取器误判拒答
    got = _strip_numeric_tail_parentheticals(
        "155.98 (proposed dividend for 2002-2003 was lower, not higher, than for 2001-2002) "
        "[ev_aaa][ev_bbb]"
    )
    assert got == "155.98 [ev_aaa] [ev_bbb]"
    # 多段括号、中文全角括号、百分比、千分位与 million 单位均支持
    assert _strip_numeric_tail_parentheticals("62% (approx.) (Table 3)") == "62%"
    assert _strip_numeric_tail_parentheticals("1,526（样本量） [ev_x]") == "1,526 [ev_x]"
    assert _strip_numeric_tail_parentheticals("399 million (estimated) [ev_m]") == "399 million [ev_m]"
    # 末尾无引用也允许
    assert _strip_numeric_tail_parentheticals("42 (the answer)") == "42"


def test_strip_numeric_tail_parentheticals_conservative_no_false_positive():
    # 年份区间、非数值开头、括号后仍有正文、嵌套括号、非纯括号元素一律不动
    untouched = [
        "1981-82 (EST)",
        "Andheri (Mumbai)",
        '["Andheri (Mumbai)", "Guldhar (Ghaziabad)"]',
        "400 (approx) to 500",
        "155.98 (lower, not higher) because the 2003 figure is missing",
        "155.98 (see (note 2) for details)",
        "Not answerable (missing 2003 data)",
        "15:04 (UTC)",
    ]
    for s in untouched:
        assert _strip_numeric_tail_parentheticals(s) == s


def test_answerer_p0_strip_only_when_output_instruction_present():
    raw = "155.98 (dividend was lower, not higher) [ev_a][ev_b]"
    out_eval, ans_eval = _run_answerer(raw, eids=["ev_a", "ev_b"], output_instruction="评测输出契约：简短作答")
    assert out_eval["answer"] == "155.98 [ev_a] [ev_b]"
    assert out_eval["evidence_ids"] == ["ev_a", "ev_b"]
    assert prediction_without_citations(out_eval["answer"]) == "155.98"
    # 审计字段仍记录模型原始返回，不被改写
    assert ans_eval.last_raw_candidate["answer"] == raw

    # 默认日常对话（无 output_instruction）：保留模型原始解释句，不做删除
    out_chat, _ = _run_answerer(raw, eids=["ev_a", "ev_b"], output_instruction="")
    assert out_chat["answer"] == raw


def test_answer_view_max_extra_50_lets_budget_fill_denominator_row():
    # 构造：p4 正文含 71% 与 11%（审稿点名这 2 行），另有 12 个不同页的普通正文行排在前面，
    # p16 分母行排在第 12 位之后（在 max_extra=8 白名单之外），字符预算远未用满。
    rows = [
        {"evidence_id": "ev_pct1", "document_id": "d1", "record_type": "text",
         "body_text": "Go online every day: 71% [group]", "page_numbers": [4],
         "retrieval": {"mode": "hybrid"}},
        {"evidence_id": "ev_pct2", "document_id": "d1", "record_type": "text",
         "body_text": "Go online 3-5 times per week: 11% [group]", "page_numbers": [4],
         "retrieval": {"mode": "hybrid"}},
    ]
    for i in range(12):
        rows.append({
            "evidence_id": f"ev_filler_{i:02d}", "document_id": "d1", "record_type": "text",
            "body_text": f"Section {i} narrative summary about survey methodology and background context " + ("x" * 120),
            "page_numbers": [20 + i], "retrieval": {"mode": "hybrid"},
        })
    rows.append({
        "evidence_id": "ev_denom", "document_id": "d1", "record_type": "text",
        "body_text": "Total for all 65+ (n=1,526) | 59% | 71% | 11%", "page_numbers": [16],
        "retrieval": {"mode": "neighbor_expansion"},
    })
    ctxs = [{"evidence": rows}]
    review = {"status": "ready", "answer_evidence_ids": ["ev_pct1", "ev_pct2"]}

    v8, only8, _c8, _vt8, ft8 = build_reviewer_answer_view(
        ctxs, view_chars=20000, latest_review=review, has_vision_assets=False,
        filter_mode="conservative_append", max_extra_items=8, pool_mode="content_first",
    )
    ids8 = [r["evidence_id"] for r in v8["evidence"]]
    assert "ev_denom" not in ids8 and "ev_denom" not in (only8 or [])
    assert ft8["extra_requested_count"] == 8

    v50, only50, _c50, _vt50, ft50 = build_reviewer_answer_view(
        ctxs, view_chars=20000, latest_review=review, has_vision_assets=False,
        filter_mode="conservative_append", max_extra_items=50, pool_mode="content_first",
    )
    ids50 = [r["evidence_id"] for r in v50["evidence"]]
    assert "ev_denom" in ids50 and "ev_denom" in (only50 or [])
    # 点名证据仍然排在最前、不受补位影响；used_chars 不超过预算
    assert ids50[:2] == ["ev_pct1", "ev_pct2"]
    assert v50["used_chars"] <= 20000
    assert ft50["extra_requested_count"] >= 13
    # 模型可见紧凑视图也包含分母行文本
    model_ids = [r["evidence_id"] for r in model_evidence_view(v50)["evidence"]]
    assert "ev_denom" in model_ids


def test_run_v7_exp116_max_extra_cli_override_and_preset_safety():
    kw = dict(
        tasks=Path("t.jsonl"), task_manifest=Path("m.json"), index_dir=Path("idx"),
        run_dir=Path("out"), vision_page_root=Path("vp"), base_url="https://api.deepseek.com/v1",
        model="deepseek-flash", api_key_env="XIAORAG_LLM_API_KEY",
    )
    # 默认 8：保持与历史 v7 完全相同的参数列表（不额外追加覆盖参数）
    cmd_default = build_v7_run_cmd(**kw)
    positions = [i for i, a in enumerate(cmd_default) if a == "--answer-view-filter-max-extra"]
    assert len(positions) == 1 and cmd_default[positions[0] + 1] == "8"

    # 50：覆盖为最后一次出现的 50
    cmd_50 = build_v7_run_cmd(**kw, answer_view_filter_max_extra=50)
    positions50 = [i for i, a in enumerate(cmd_50) if a == "--answer-view-filter-max-extra"]
    assert cmd_50[positions50[-1] + 1] == "50"

    for bad in (-1, 51):
        with pytest.raises(ValueError, match="answer_view_filter_max_extra_invalid"):
            build_v7_run_cmd(**kw, answer_view_filter_max_extra=bad)

    # 真实 run_xiaorag 参数解析器验证“同名参数取最后一次出现”覆盖为 50
    import run_xiaorag as rx
    ns = rx.build_parser().parse_args(cmd_50[2:])
    assert ns.answer_view_filter_max_extra == 50


def test_run_v7_exp116_preset_v71_uses_separate_dirs_and_dry_run(monkeypatch, capsys):
    import run_v7_exp116 as v7

    monkeypatch.setattr(sys, "argv", ["run_v7_exp116.py", "--preset", "v71", "--dry-run"])
    assert v7.main() == 0
    out71 = capsys.readouterr().out
    assert "v71-full-exp116-run" in out71 and "v71-full-exp116-official-flash" in out71
    assert "max_extra=50" in out71
    assert "--answer-view-filter-max-extra 50" in out71
    # 主跑输出目录绝不能指向历史 v7 目录（防止 --resume 混淆或覆盖历史成绩）
    main_lines = [ln for ln in out71.splitlines() if ln.startswith("[主跑]")]
    assert len(main_lines) == 1
    assert "--output-dir" in main_lines[0]
    assert "outputs\\eval\\v71-full-exp116-run" in main_lines[0] or "outputs/eval/v71-full-exp116-run" in main_lines[0]

    monkeypatch.setattr(sys, "argv", ["run_v7_exp116.py", "--dry-run"])
    assert v7.main() == 0
    out7 = capsys.readouterr().out
    assert "max_extra=8" in out7
    assert "--answer-view-filter-max-extra 50" not in out7
    assert "v71-full-exp116" not in out7


def test_run_v7_exp116_preset_v8_enables_condition_gate_and_keeps_v7_max_extra(monkeypatch, capsys):
    import run_v7_exp116 as r7

    monkeypatch.setattr(sys, "argv", ["run_v7_exp116.py", "--preset", "v8", "--dry-run"])
    assert r7.main() == 0
    out8 = capsys.readouterr().out
    assert "v8-full-exp116-run" in out8 and "v8-full-exp116-official-flash" in out8
    assert "review_condition_gate=on" in out8
    main_lines = [l for l in out8.splitlines() if l.startswith("[主跑]")]
    assert len(main_lines) == 1
    assert "--review-condition-gate on" in main_lines[0]
    assert "--context-view-content-page-cap 1" in main_lines[0]
    assert "--fusion-kernel quantile_linear" in main_lines[0]
    # max_extra 保持 v7 的 8（不启用 v71 的 50 覆盖参数）
    assert "--answer-view-filter-max-extra 50" not in main_lines[0]

    # v8 显式 --review-condition-gate off 可做单臂消融
    monkeypatch.setattr(sys, "argv", ["run_v7_exp116.py", "--preset", "v8", "--review-condition-gate", "off", "--dry-run"])
    assert r7.main() == 0
    out8_off = capsys.readouterr().out
    assert "review_condition_gate=off" in out8_off
    assert "--review-condition-gate on" not in [
        l for l in out8_off.splitlines() if l.startswith("[主跑]")
    ][0]

    # 原 v7 默认仍不开启条件门控
    monkeypatch.setattr(sys, "argv", ["run_v7_exp116.py", "--preset", "v7", "--dry-run"])
    assert r7.main() == 0
    out7 = capsys.readouterr().out
    assert "review_condition_gate=off" in out7
    assert "--review-condition-gate on" not in [
        l for l in out7.splitlines() if l.startswith("[主跑]")
    ][0]
