"""官方 MMLongBench-Doc 抽取与规则评分测试：全程假客户端，零网络调用。"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from evaluation.io import write_jsonl
from evaluation.official_mmlong import (
    align_upstream_samples,
    build_official_extraction_cache,
    load_official_scorer,
    parse_extraction_response,
    run_official_extraction,
    score_official_extractions,
)


OFFICIAL_EVAL_PY = ROOT / "datasets/MMLongBench-Doc/eval/eval_score.py"
OFFICIAL_PROMPT_MD = ROOT / "datasets/MMLongBench-Doc/eval/prompt_for_answer_extraction.md"


class FakeClient:
    def __init__(self, responses: list):
        self.responses = list(responses)
        self.calls: list[dict] = []

    def complete(self, messages, *, budget, max_tokens, response_format=True, disable_thinking=None):
        self.calls.append({
            "messages": messages, "max_tokens": max_tokens,
            "response_format": response_format, "disable_thinking": disable_thinking,
        })
        budget.calls += 1
        item = self.responses.pop(0)
        if isinstance(item, BaseException):
            raise item
        budget.tokens += 123
        return item


def _fixtures():
    tasks = [
        {"task_id": "t1", "question": "Q int?", "source_metadata": {"source_row_index": 0}},
        {"task_id": "t2", "question": "Q una?", "source_metadata": {"source_row_index": 1}},
        {"task_id": "t3", "question": "Q list?", "source_metadata": {"source_row_index": 2}},
        {"task_id": "t4", "question": "Q str?", "source_metadata": {"source_row_index": 3}},
    ]
    upstream = [
        {"question": "Q int?", "answer": "1358000", "answer_format": "Int",
         "evidence_pages": "[3]", "evidence_sources": "['Table']", "doc_type": "Financial report"},
        {"question": "Q una?", "answer": "Not answerable", "answer_format": "None",
         "evidence_pages": "[]", "evidence_sources": "[]", "doc_type": "Financial report"},
        {"question": "Q list?", "answer": "['a', 'b']", "answer_format": "List",
         "evidence_pages": "[2, 5]", "evidence_sources": "['Pure-text (Plain-text)']", "doc_type": "Guidebook"},
        {"question": "Q str?", "answer": "Butterfly", "answer_format": "Str",
         "evidence_pages": "[4]", "evidence_sources": "['Figure']", "doc_type": "Guidebook"},
    ]
    return tasks, upstream


def test_parse_extraction_strict_and_list():
    text = "Extracted answer: ['5.3%', '5.2%']\nAnswer format: List"
    assert parse_extraction_response(text) == ("['5.3%', '5.2%']", "List")
    assert parse_extraction_response("Extracted answer: Not answerable\nAnswer format: String") == ("Not answerable", "String")
    with pytest.raises(ValueError):
        parse_extraction_response("The answer is 10.")  # 没有 Extracted answer: 前缀不静默猜
    with pytest.raises(ValueError):
        parse_extraction_response("Extracted answer: \nAnswer format: String")


def test_official_scorer_math_matches_official_code():
    if not OFFICIAL_EVAL_PY.exists():
        pytest.skip("local official repo not present")
    scorer = load_official_scorer(OFFICIAL_EVAL_PY)
    # Int 官方实现 int(float(pred)) 不去逗号：1,358,000 输给 1358000（V2 论文点名的案例）
    assert scorer("1358000", "1358000", "Int") == 1.0
    assert scorer("1358000", "1,358,000", "Int") == 0.0
    # Float 支持百分号与千分位外的 1% 相对容差
    assert scorer("18.29%", "18.3%", "Float") == 1.0
    assert scorer("18.29%", "18.29", "Float") == 1.0
    # None（不可回答）走字符串 ANLS：必须抽出字面 Not answerable 才接近满分
    assert scorer("Not answerable", "Not answerable", "None") == 1.0
    assert scorer("Not answerable", "The evidence cannot provide this figure for 2022", "None") == 0.0
    # List 长度不等直接 0 分（哪怕裁判语义判对）
    assert scorer("['a', 'b']", "['a', 'b', 'c']", "List") == 0.0
    assert scorer("['a', 'b']", "['b', 'a']", "List") == 1.0
    # List 以 [ 开头但混入中文尾巴导致 eval 抛错时，按 VLMEvalKit 记 0 而不是让整个评测崩溃
    assert scorer("['a']", '["a"] 附加说明；出错', "List") == 0.0


def test_extraction_and_scoring_end_to_end_offline_fake_client():
    tasks, upstream = _fixtures()
    upstream_map = align_upstream_samples(tasks, upstream)
    runs = [
        {"task_id": "t1", "status": "answered", "prediction": "The total is 1,358,000 units [ev_123456789012345678901234]."},
        {"task_id": "t2", "status": "answered", "prediction": "The evidence does not mention Florida Department of Science."},
        {"task_id": "t3", "status": "answered", "prediction": "第一季度 5.3%，第二季度 5.2%"},
        {"task_id": "t4", "status": "error", "prediction": "", "error": "ConnectionResetError"},
    ]
    client = FakeClient([
        "Extracted answer: 1,358,000\nAnswer format: Integer",
        "Extracted answer: Not answerable\nAnswer format: String",
        # t3 第一次抽取返回坏格式 -> 记 error 不进缓存
        "我觉得答案是 a 和 b",
    ])
    rows, ext_summary = run_official_extraction(
        tasks, runs, upstream_map,
        client=client, extractor_model="deepseek-flash", base_url="https://api.deepseek.com/v1",
        prompt_text="PROMPT", max_tokens=256, disable_thinking=True,
    )
    assert len(client.calls) == 3  # t4 run_error 不调用抽取器
    assert ext_summary["extracted_count"] == 2
    assert ext_summary["extraction_error_count"] == 1
    assert ext_summary["run_error_count"] == 1
    assert all(c["max_tokens"] == 256 and c["disable_thinking"] is True and c["response_format"] is False for c in client.calls)
    # 抽取器只能看到 question + prediction，看不到 gold（防金标泄漏断言）
    first_prompt = client.calls[0]["messages"][0]["content"]
    assert "1358000" not in first_prompt and "Not answerable\nAnswer format: List" not in first_prompt

    scorer = load_official_scorer(OFFICIAL_EVAL_PY) if OFFICIAL_EVAL_PY.exists() else (lambda gt, p, f: 1.0 if gt == p else 0.0)
    # 允许 partial：t3 抽取失败按 0 分显式记录
    scored, summary = score_official_extractions(tasks, rows, upstream_map, scorer, allow_partial=True)
    assert summary["question_number"] == 4
    assert summary["non_extracted_scored_as_zero"] == 2  # t3 抽取 error + t4 run_error
    assert summary["unanswerable"]["question_number"] == 1

    # --resume：只补跑非缓存行（t3），t1/t2 命中缓存不重复调用
    cache = build_official_extraction_cache(rows)
    retry_client = FakeClient(["Extracted answer: ['a', 'b']\nAnswer format: List"])
    rows2, ext_summary2 = run_official_extraction(
        tasks, runs, upstream_map,
        client=retry_client, extractor_model="deepseek-flash", base_url="https://api.deepseek.com/v1",
        prompt_text="PROMPT", max_tokens=256, disable_thinking=True,
        cache=cache, allow_partial=True,
    )
    assert len(retry_client.calls) == 1
    assert ext_summary2["extraction_error_count"] == 0
    scored2, summary2 = score_official_extractions(tasks, rows2, upstream_map, scorer, allow_partial=False)
    if OFFICIAL_EVAL_PY.exists():
        # t1: Int 带逗号得 0；t2: UNA 对得 1；t3: List 对得 1；t4: run_error 得 0 -> Acc = 0.5
        assert summary2["overall_acc"] == pytest.approx(0.5)
        # answerable = t1,t3,t4 共 3 题，sum(score on answerable)=1 -> recall=1/3
        # pred != 'Not answerable' 的行：t1('1,358,000')、t3("['a','b']")、t4('') 共 3 行 -> precision=1/3
        assert summary2["overall_f1"] == pytest.approx(1.0 / 3.0)
        assert summary2["overall_strict_full_score_rate"] == pytest.approx(0.5)


def test_extraction_streams_rows_and_stops_at_api_call_cap():
    tasks, upstream = _fixtures()
    upstream_map = align_upstream_samples(tasks, upstream)
    # t1..t4 全部非 error，但 max_api_calls=2 只允许真实调用 2 次
    runs = [{"task_id": t["task_id"], "status": "answered", "prediction": "x"} for t in tasks]
    streamed = []
    client = FakeClient([
        "Extracted answer: 1\nAnswer format: Integer",
        "Extracted answer: Not answerable\nAnswer format: String",
        "Extracted answer: ['a']\nAnswer format: List",
    ])
    rows, summary = run_official_extraction(
        tasks, runs, upstream_map,
        client=client, extractor_model="deepseek-flash", base_url="https://api.deepseek.com/v1",
        prompt_text="P", max_tokens=256, max_api_calls=2,
        on_row=lambda row: streamed.append(dict(row)),
    )
    assert len(client.calls) == 2
    assert len(streamed) == 4  # 每一行（含被预算上限跳过的行）都实时回调
    assert summary["api_calls_this_run"] == 2
    assert sum(1 for r in rows if r["status"] == "skipped_budget_cap") == 2
    # 跳过的不算成功缓存，下一轮 --resume 可继续补跑
    cache = build_official_extraction_cache(rows)
    assert len(cache) == 2

    # 模拟中途 KeyboardInterrupt（不被 except Exception 吞掉）：已完成的回调行已经可用
    streamed_crash = []
    crash_client = FakeClient([
        "Extracted answer: 1\nAnswer format: Integer",
        KeyboardInterrupt(),
    ])
    with pytest.raises(KeyboardInterrupt):
        run_official_extraction(
            tasks, runs, upstream_map,
            client=crash_client, extractor_model="deepseek-flash", base_url="https://api.deepseek.com/v1",
            prompt_text="P", max_tokens=256,
            on_row=lambda row: streamed_crash.append(dict(row)),
        )
    assert len(streamed_crash) == 1 and streamed_crash[0]["status"] == "extracted"


def test_align_upstream_rejects_question_mismatch():
    tasks, upstream = _fixtures()
    bad = [dict(tasks[0], question="different question")]
    with pytest.raises(ValueError, match="official_alignment_question_mismatch"):
        align_upstream_samples(bad, upstream)


def test_cli_offline_rescore_from_requires_no_api_key(tmp_path, monkeypatch):
    monkeypatch.delenv("XIAORAG_LLM_API_KEY", raising=False)
    monkeypatch.delenv("XIAORAG_LLM_BASE_URL", raising=False)
    monkeypatch.delenv("XIAORAG_LLM_MODEL", raising=False)
    tasks, upstream = _fixtures()
    tasks_path = tmp_path / "tasks.jsonl"
    upstream_path = tmp_path / "samples.json"
    ext_path = tmp_path / "extracted.jsonl"
    write_jsonl(tasks_path, tasks)
    upstream_path.write_text(json.dumps(upstream), encoding="utf-8")
    write_jsonl(ext_path, [
        {"task_id": "t1", "status": "extracted", "pred": "1358000", "pred_format": "Integer", "extracted_res": "Extracted answer: 1358000"},
        {"task_id": "t2", "status": "extracted", "pred": "Not answerable", "pred_format": "String", "extracted_res": "Extracted answer: Not answerable"},
        {"task_id": "t3", "status": "extracted", "pred": "['a', 'b']", "pred_format": "List", "extracted_res": "Extracted answer: ['a', 'b']"},
        {"task_id": "t4", "status": "run_error", "pred": None, "prediction": ""},
    ])
    out_dir = tmp_path / "out"
    proc = subprocess.run(
        [
            sys.executable, str(ROOT / "scripts/eval/score_official_mmlong.py"),
            "--tasks", str(tasks_path), "--runs", str(tasks_path),
            "--output-dir", str(out_dir), "--samples", str(upstream_path),
            "--official-eval-dir", str(ROOT / "datasets/MMLongBench-Doc/eval"),
            "--rescore-from", str(ext_path),
        ],
        cwd=ROOT, capture_output=True, text=True, timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    summary = json.loads((out_dir / "official_summary.json").read_text(encoding="utf-8"))
    assert summary["question_number"] == 4
    assert summary["scored_status_counts"] == {"run_error": 1, "scored": 3}
    assert (out_dir / "summary.txt").exists()
    if OFFICIAL_EVAL_PY.exists():
        # t1 Int 对(1)、t2 UNA 对(1)、t3 List 对(1)、t4 run_error(0) -> Acc=0.75
        assert summary["overall_acc"] == pytest.approx(0.75)
