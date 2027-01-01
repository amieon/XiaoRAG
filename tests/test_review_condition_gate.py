"""审稿条件槽位门控（review_condition_gate）与 16 题诊断切片脚本单元测试（全部 0 API）。"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "scripts" / "eval"))

from evaluation.io import jsonl_bytes  # noqa: E402
from evaluation.tasks import validate_eval_tasks  # noqa: E402
from online.condition_gate import apply_review_condition_gate  # noqa: E402
from online.model_client import ModelCallBudget  # noqa: E402
from online.planner import (  # noqa: E402
    REVIEW_CONDITION_GATE_EXTRA, sanitize_condition_checks, validate_evidence_review,
)
from test_online_chat import (  # noqa: E402
    FakeSession, StubAnswerer, StubPlanner, StubReviewer, make_engine, make_plan, review, text_unit,
)
import run_xiaorag as rx  # noqa: E402
import run_review_gate_probe16 as probe  # noqa: E402


def _ev_view():
    return {
        "evidence": [
            {"evidence_id": "ev_1", "text": "Dividend for 2001-2002 was 155.98 lacs and for 2002-2003 was 318.01 lacs."},
            {"evidence_id": "ev_2", "text": "Version 1.3 Revised May 2016\nProduced by: Florida Department of Health."},
        ]
    }


def _ready_with_checks(checks):
    r = review("ready", answer_ids=["ev_1"], reason="证据充分")
    r["condition_checks"] = checks
    return r


def test_validate_evidence_review_condition_checks_optional_and_lenient():
    # 未输出时不新增键，旧契约完全不变
    r_old = review("ready", answer_ids=["ev_1"])
    assert "condition_checks" not in r_old
    assert validate_evidence_review(r_old) == r_old

    # 显式输出时宽松清洗：垃圾项跳过、非 supported 状态归一为 missing 且清空 span，绝不抛 ValueError
    raw = {**r_old, "condition_checks": [
        "not a dict",
        {"condition": "", "status": "supported", "evidence_span": "abc"},
        {"condition": "Year 2018", "status": "supported", "evidence_span": "  2018  data  "},
        {"condition": "Year 2019", "status": "weird", "evidence_span": "2019"},
        123,
    ]}
    v = validate_evidence_review(raw)
    assert v["condition_checks"] == [
        {"condition": "Year 2018", "status": "supported", "evidence_span": "2018  data"},
        {"condition": "Year 2019", "status": "missing", "evidence_span": ""},
    ]
    # 非列表输入也不抛错
    assert sanitize_condition_checks("bad") == []
    # 其它未知字段仍严格拒绝
    with pytest.raises(ValueError, match="evidence_review_unknown_fields"):
        validate_evidence_review({**r_old, "unexpected_field": 1})


def test_condition_gate_pure_logic():
    ev = _ev_view()
    # off 模式完全不动
    r_in = _ready_with_checks([{"condition": "2018", "status": "missing", "evidence_span": ""}])
    out_off, tr_off = apply_review_condition_gate(r_in, evidence_view=ev, mode="off")
    assert out_off == r_in and tr_off["triggered"] is False

    # 全部 supported 且 span 在证据中真实存在（含空白折叠容错）→ 不触发
    r_ok = _ready_with_checks([
        {"condition": "2001-2002 dividend", "status": "supported",
         "evidence_span": "Dividend   for 2001-2002 was 155.98"},
    ])
    out_ok, tr_ok = apply_review_condition_gate(r_ok, evidence_view=ev, mode="on")
    assert tr_ok["triggered"] is False and tr_ok["missing_condition_count"] == 0
    assert out_ok["status"] == "ready" and out_ok["answer_evidence_ids"] == ["ev_1"]

    # ready 但含 missing 条件 → 翻转 impossible、清 answer_evidence_ids、保留 open_evidence_ids、不改原字典
    r_miss = _ready_with_checks([
        {"condition": "May 2018 version", "status": "missing", "evidence_span": ""},
        {"condition": "Produced by org", "status": "supported",
         "evidence_span": "Produced by: Florida Department of Health"},
    ])
    r_miss["open_evidence_ids"] = ["ev_2"]
    snapshot = json.dumps(r_miss, ensure_ascii=False, sort_keys=True)
    out_m, tr_m = apply_review_condition_gate(r_miss, evidence_view=ev, mode="on")
    assert json.dumps(r_miss, ensure_ascii=False, sort_keys=True) == snapshot  # 非变异
    assert out_m["status"] == "impossible"
    assert out_m["answer_evidence_ids"] == []
    assert out_m["open_evidence_ids"] == ["ev_2"]  # 原图请求保留给回答器看
    assert "May 2018 version" in out_m["reason"]
    assert out_m["schema_version"] == "evidence-review.v1"
    assert tr_m["triggered"] is True and tr_m["missing_condition_count"] == 1 and tr_m["supported_verified_count"] == 1

    # 声称 supported 但 span 是编造的（原文找不到）或太短（单数字）→ 程序判 span_unverified 并翻转
    r_fake = _ready_with_checks([
        {"condition": "May 2018 version", "status": "supported", "evidence_span": "Revised in May 2018 by WHO"},
        {"condition": "Count", "status": "supported", "evidence_span": "4"},
    ])
    out_f, tr_f = apply_review_condition_gate(r_fake, evidence_view=ev, mode="on")
    assert out_f["status"] == "impossible"
    assert tr_f["span_unverified_count"] == 2 and tr_f["triggered"] is True

    # 数字严格相等防串年份：2003 绝不匹配 20030 / 12003 / 31.3.2002 里的 2002
    r_year2 = _ready_with_checks([
        {"condition": "in 2003", "status": "supported", "evidence_span": "year 2003"},
    ])
    # "year 2003" 两个词，文本里只有 "12003" 时不能误匹配
    num_ev = {"evidence": [{"evidence_id": "ev_n", "text": "code 12003 and 20030 only"}]}
    _, tr_y = apply_review_condition_gate(r_year2, evidence_view=num_ev, mode="on")
    assert tr_y["span_unverified_count"] == 1
    # 年份不同（2003 vs 2002）即使其余词完全相同也拒绝
    diff_year_ev = {"evidence": [{"evidence_id": "ev_n", "text": "For the year ended 31.3.2002 dividend"}]}
    _, tr_dy = apply_review_condition_gate(_ready_with_checks([
        {"condition": "2003", "status": "supported", "evidence_span": "For the year ended 31.3.2003 dividend"},
    ]), evidence_view=diff_year_ev, mode="on")
    assert tr_dy["span_unverified_count"] == 1

    # 空 condition_checks 或缺字段时不强杀 ready（防模型漏填字段导致全局误拒答）
    for empty_c in ([], None):
        rr = review("ready", answer_ids=["ev_1"])
        if empty_c is not None:
            rr["condition_checks"] = empty_c
        out_e, tr_e = apply_review_condition_gate(rr, evidence_view=ev, mode="on")
        assert tr_e["triggered"] is False and out_e["status"] == "ready"

    # need_more 状态不强行改成 impossible（让审稿器先去补检缺失条件）
    r_nm = review("need_more", query="May 2018 report", groups=[{
        "group_id": "g1", "query": "May 2018 report", "required": True,
        "document_ids": [], "depends_on": [], "min_evidence_count": 1, "min_document_count": 1, "refill_queries": [],
    }])
    r_nm["condition_checks"] = [{"condition": "May 2018", "status": "missing", "evidence_span": ""}]
    out_nm, _ = apply_review_condition_gate(r_nm, evidence_view=ev, mode="on")
    assert out_nm["status"] == "need_more"


def test_condition_gate_uses_model_visible_rendered_text_and_inflections():
    # table_row 经 model_evidence_row 渲染成“表头：值 / 第N列：值”，与审稿器看到的文本完全一致
    tr_row = {
        "evidence_id": "ev_tr", "record_type": "table_row", "text": "raw unrendered body",
        "table_row": {
            "headers": [],
            "cells": [{"col_index": 1, "text": "2013"}, {"col_index": 2, "text": "2014"}],
            "row_index": 2, "table_row_count": 5,
        },
    }
    ev_tr = {"evidence": [tr_row]}
    r = _ready_with_checks([
        {"condition": "in 2013 and 2014", "status": "supported", "evidence_span": "第2列：2013；第3列：2014"},
    ])
    out, tr = apply_review_condition_gate(r, evidence_view=ev_tr, mode="on")
    assert tr["span_unverified_count"] == 0 and tr["triggered"] is False and out["status"] == "ready"

    # 词形微变（click ↔ clicking）与大小写差异允许通过
    ev_click = {"evidence": [{
        "evidence_id": "ev_c",
        "text": "Start the name-licensing process by clicking the orange Start new search button.",
    }]}
    r_click = _ready_with_checks([
        {"condition": "Orange box", "status": "supported", "evidence_span": "click the orange Start new search button"},
    ])
    _, tr_c = apply_review_condition_gate(r_click, evidence_view=ev_click, mode="on")
    assert tr_c["span_unverified_count"] == 0 and tr_c["triggered"] is False


def test_engine_integration_condition_gate_end_to_end():
    u1 = text_unit("u1", "Version 1.3 Revised May 2016. Produced by: Florida Department of Health.")
    # 先用正常流程获取真实 evidence_id
    probe_session = FakeSession([u1])
    e_probe = make_engine(
        probe_session, StubPlanner(make_plan("Q")),
        StubReviewer(review("ready", answer_ids=["placeholder"])), StubAnswerer(),
    )
    # StubReviewer 不校验 answer_ids 是否在视图里（chat.py 只用其构建视图），直接看 answer_view_evidence_ids
    r_probe = e_probe.run_turn("Q", {}, budget=ModelCallBudget())
    real_eid = r_probe["answer_view_evidence_ids"][0]

    # 1) 默认 off：审稿 ready + missing 槽位原样放行，无 gate 事件
    s_off = FakeSession([u1])
    rev_off = review("ready", answer_ids=[real_eid])
    rev_off["condition_checks"] = [{"condition": "May 2018", "status": "missing", "evidence_span": ""}]
    e_off = make_engine(s_off, StubPlanner(make_plan("Q")), StubReviewer(rev_off), StubAnswerer())
    res_off = e_off.run_turn("In May 2018, who produced it?", {}, budget=ModelCallBudget())
    assert res_off["stop_reason"] == "ready" and res_off["status"] == "answered"
    assert "review_condition_gate_events" not in res_off
    assert res_off["reviews"][-1]["status"] == "ready"

    # 2) on：审稿 ready + missing 槽位被改判 impossible，open_evidence_ids 保留，回答器仍被调用且答案文本不被抹掉
    s_on = FakeSession([u1])
    rev_on = review("ready", answer_ids=[real_eid], open_ids=[real_eid])
    rev_on["condition_checks"] = [{"condition": "May 2018", "status": "missing", "evidence_span": ""}]
    ans_stub = StubAnswerer({
        "schema_version": "chat-answer.v1", "status": "partial",
        "answer": f"Not answerable, only May 2016 is provided [{real_eid}]", "evidence_ids": [real_eid],
    })
    e_on = make_engine(
        s_on, StubPlanner(make_plan("Q")), StubReviewer(rev_on), ans_stub,
        review_condition_gate="on", review_handoff="on",
    )
    res_on = e_on.run_turn("In May 2018, who produced it?", {}, budget=ModelCallBudget())
    assert res_on["reviews"][-1]["status"] == "impossible"
    assert res_on["reviews"][-1]["open_evidence_ids"] == [real_eid]
    assert res_on["stop_reason"] == "reviewer_impossible"
    assert res_on["review_condition_gate_events"][0]["triggered"] is True
    assert len(ans_stub.calls) == 1  # 回答器仍拿到文本与原图做最终判断
    assert ans_stub.calls[0][1] == "partial"  # answer_mode = partial
    # answerer 返回的 answer 原文保留在 result["answer"]（官方 prediction 取它）
    assert "Not answerable, only May 2016" in res_on["answer"]

    # 3) 参数非法拒绝
    with pytest.raises(ValueError, match="review_condition_gate_invalid"):
        make_engine(FakeSession([u1]), StubPlanner(make_plan("Q")), StubReviewer(), review_condition_gate="bad")


def test_run_xiaorag_config_default_unchanged_and_probe_cmd_parse(tmp_path):
    base_argv = [
        "--tasks", "t.jsonl", "--task-manifest", "m.json", "--index", "idx",
        "--output-dir", "out", "--principal", "group:engineering",
        "--base-url", "https://api.deepseek.com/v1", "--model", "deepseek-flash",
    ]
    p = rx.build_parser()
    ns_def = p.parse_args(base_argv)
    cfg_def = rx._config(ns_def)
    assert "review_condition_gate" not in cfg_def

    ns_on = p.parse_args(base_argv + ["--review-condition-gate", "on"])
    assert rx._config(ns_on)["review_condition_gate"] == "on"

    # 切片输入生成与哈希校验
    tp, mp, sub = probe.prepare_probe_inputs(
        probe.preset_116_paths()["tasks"], probe.preset_116_paths()["manifest"], tmp_path / "slice",
    )
    assert len(sub) == 16 and len(tp.read_text(encoding="utf-8").splitlines()) == 16
    loaded = [json.loads(l) for l in tp.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert validate_eval_tasks(loaded)
    man = json.loads(mp.read_text(encoding="utf-8"))
    assert man["task_count"] == 16 and man["task_set_sha256"] == hashlib.sha256(jsonl_bytes(loaded)).hexdigest()
    assert [t["task_id"][-6:] for t in sub] == list(probe.ALL_SUFFIXES)

    # 生成的命令能被 run_xiaorag 真实解析器接受，且开关正确透传
    cmd = probe.build_probe_run_cmd(
        tasks=tp, task_manifest=mp, index_dir=Path("idx"), run_dir=tmp_path / "r",
        vision_page_root=Path("vp"), base_url="https://api.deepseek.com/v1", model="deepseek-flash",
        api_key_env="XIAORAG_LLM_API_KEY", review_condition_gate=True,
    )
    ns = p.parse_args(cmd[2:])
    rx.validate_vision_cascade_args(ns, p)
    assert ns.review_condition_gate == "on" and rx._config(ns)["review_condition_gate"] == "on"

    cmd_off = probe.build_probe_run_cmd(
        tasks=tp, task_manifest=mp, index_dir=Path("idx"), run_dir=tmp_path / "r2",
        vision_page_root=Path("vp"), base_url="https://api.deepseek.com/v1", model="deepseek-flash",
        api_key_env="XIAORAG_LLM_API_KEY", review_condition_gate=False,
    )
    ns_off2 = p.parse_args(cmd_off[2:])
    assert "review_condition_gate" not in rx._config(ns_off2)


def test_print_probe_summary_runs_on_synthetic_artifacts(tmp_path, capsys):
    # 构造 16 题的最小合成 runs/turns/official_scores，确保跑后汇总函数零报错且统计逻辑正确
    src_tasks = [json.loads(l) for l in probe.preset_116_paths()["tasks"].read_text(encoding="utf-8").splitlines() if l.strip()]
    tid_by_short = {t["task_id"][-6:]: t["task_id"] for t in src_tasks}
    task_ids = [tid_by_short[s] for s in probe.ALL_SUFFIXES]

    run_dir = tmp_path / "run"
    off_dir = tmp_path / "off"
    v7_dir = tmp_path / "v7off"
    (run_dir / "turns").mkdir(parents=True)
    off_dir.mkdir(parents=True)
    v7_dir.mkdir(parents=True)

    v7_rows = []
    cur_rows = []
    runs_rows = []
    for tid in task_ids:
        is_una = tid[-6:] in probe.UNA_TRAP_SUFFIXES
        is_ctrl = tid[-6:] in probe.CONTROL_SUFFIXES
        s7 = 1.0 if is_ctrl else 0.0
        sc = 1.0 if is_ctrl else (1.0 if tid.endswith("000384") else 0.0)
        if tid.endswith("000366"):
            sc = 0.0  # 人为构造 1 道对照下跌 + 门控触发
        v7_rows.append({"task_id": tid, "status": "scored", "score": s7, "answer": "Not answerable" if is_una else "x"})
        cur_rows.append({"task_id": tid, "status": "scored", "score": sc, "answer": "Not answerable" if is_una else "x"})
        runs_rows.append({"task_id": tid, "status": "answered", "prediction": "ans [ev_x]"})
        res = {
            "reviews": [{"status": "ready", "open_evidence_ids": ["ev_x"]}],
            "vision_final_open": {"image_count": 1},
            "review_condition_gate_events": ([{"triggered": True, "condition_count": 2, "supported_verified_count": 1,
                                               "missing_condition_count": 1, "span_unverified_count": 0,
                                               "missing_conditions": ["2018"]}] if (is_una or tid.endswith("000366")) else []),
        }
        (run_dir / "turns" / f"{tid[-6:]}.json").write_text(
            json.dumps({"task_id": tid, "result": res}), encoding="utf-8",
        )

    (v7_dir / "official_scores.jsonl").write_text("\n".join(json.dumps(r) for r in v7_rows) + "\n", encoding="utf-8")
    (off_dir / "official_scores.jsonl").write_text("\n".join(json.dumps(r) for r in cur_rows) + "\n", encoding="utf-8")
    (run_dir / "runs.jsonl").write_text("\n".join(json.dumps(r) for r in runs_rows) + "\n", encoding="utf-8")

    out = probe.print_probe_summary(run_dir, off_dir, v7_dir / "official_scores.jsonl", task_ids)
    assert out["cg_flips_on_una"] == 6
    assert out["cg_flips_on_control"] == 1
    assert out["score_drops_on_control"] == 1
    printed = capsys.readouterr().out
    assert "关键结论指标速读" in printed and "000384" in printed


def test_evidence_reviewer_prompt_and_complete_json_roundtrip():
    from online.planner import EvidenceReviewer, REVIEWER_SYSTEM_PROMPT
    from test_online_chat import fake_client, model_response, QueueTransport

    # 默认审稿器提示词完全不含新契约段，原 REVIEWER_SYSTEM_PROMPT 不动
    rev_default = EvidenceReviewer(fake_client(QueueTransport()))
    assert "condition_checks" not in rev_default.system_prompt
    assert "condition_checks" not in REVIEWER_SYSTEM_PROMPT

    # 开启开关后（与 runner 相同的拼接方式）提示词包含通用开图与 condition_checks 规则
    extra = REVIEW_CONDITION_GATE_EXTRA
    payload_back = {
        "schema_version": "evidence-review.v1", "status": "ready",
        "reason": "两个条件均在证据中找到", "clarification": "", "query": "", "task_type": "generic",
        "document_ids": [], "new_evidence_groups": [],
        "answer_evidence_ids": ["ev_1"], "open_evidence_ids": [],
        "limits": {},
        "condition_checks": [
            {"condition": "Year 2001-2002", "status": "supported",
             "evidence_span": "Dividend for 2001-2002 was 155.98 lacs"},
        ],
    }
    t = QueueTransport(model_response(payload_back))
    rev_on = EvidenceReviewer(fake_client(t), extra_system_rules=extra, max_tokens=4000)
    assert "condition_checks" in rev_on.system_prompt and "open_evidence_ids" in rev_on.system_prompt
    out = rev_on.review(
        "How much dividend in 2001-2002?",
        [], _ev_view(), [], budget=ModelCallBudget(),
    )
    assert out["status"] == "ready"
    assert out["condition_checks"][0]["condition"] == "Year 2001-2002"
    # 门控函数接棒核验 span（evidence_span 与 _ev_view 中的文本完全一致）→ 不触发翻转
    guarded, tr = apply_review_condition_gate(out, evidence_view=_ev_view(), mode="on")
    assert guarded["status"] == "ready" and tr["triggered"] is False and tr["supported_verified_count"] == 1
