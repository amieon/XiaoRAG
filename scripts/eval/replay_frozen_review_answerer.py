#!/usr/bin/env python3
"""冻结审稿轨迹、只重放回答阶段的多臂对照回放脚本。

设计要点（解决“离线手写回放漏分支”与“线上跑审稿 API 漂移”两类失真）：
1. 直接调用线上原装 AdaptiveChatEngine.run_turn：检索、账本更新、枚举整页装填、页脚回填、
   范围守卫、图片交付、review_handoff、promotion 门控、账本核对全部走各版本真实代码。
2. 审稿器 engine.reviewer.review 替换为“复读机”：第 k 次调用返回源 trace reviews[k] 的深拷贝，
   审稿环节 0 次 LLM 调用，审稿轨迹 100% 锁死。review_guard 已在原跑时作用于 recorded review，
   回放时跳过二次触发（幂等性不做假设），账本 ledger_notes 仍按原装流程逐轮更新一次。
3. 每个臂在独立子进程中运行，并把对应版本的完整 src/ 放在 sys.path[0]：
   - Arm A：git 归档 e0b0615 的完整 src/（v6.8 跑批原装代码）；
   - Arm B：当前工作区 src/（当前工作区代码原样运行，不做任何内存补丁）。
4. 默认顺序 A,B：
   - A 先跑，校验首轮视图 ID 与源 v6.8 trace 的一致度（回放台自证）；
   - B 与 A 配对 = 当前工作区回答阶段相对 v6.8 原装的差异（现已恢复 v6.8 回答视图口径，差异应只剩范围守卫）；
   - A 与源 v6.8 已出分结果配对 = 视图相同时纯模型/抽取器抽卡的噪声地板。
5. 断点续跑：逐题原子写 turns/*.json 并重建 runs.jsonl；同目录配置指纹（replay_session.json）不一致时拒绝混跑。
   dry-run 自动使用带 -dry 后缀的独立目录，假答案永远不会污染正式续跑缓存。
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from copy import deepcopy
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import time
from typing import Any, Mapping
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = Path(__file__).resolve()

DEFAULT_SOURCE_TRACE = ROOT / "outputs/eval/mmlong-holdout-v68-p0-run"
DEFAULT_MODEL = "deepseek-flash"
DEFAULT_BASE_URL = "https://api.deepseek.com/v1"

ARM_LABELS = {
    "A": "v6.8 原装代码（e0b0615）",
    "B": "当前工作区代码（原样运行）",
}


# ---------------------------------------------------------------------------
# 通用小工具
# ---------------------------------------------------------------------------

def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def write_jsonl_atomic(path: Path, rows: list[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_source_turns(source_trace: Path) -> dict[str, dict[str, Any]]:
    turns: dict[str, dict[str, Any]] = {}
    for p in sorted((source_trace / "turns").glob("*.json")):
        try:
            data = read_json(p)
        except (OSError, json.JSONDecodeError):
            continue
        tid = data.get("task_id")
        if isinstance(tid, str) and isinstance(data.get("result"), dict):
            turns[tid] = data["result"]
    return turns


def context_round_evidence_sets(contexts: list[Mapping[str, Any]], plan_count: int) -> list[list[str]]:
    """前 plan_count 个 context 对应真实检索轮次（后续原地 append 的是补全/图片附加 context）。"""
    out: list[list[str]] = []
    for c in contexts[:plan_count]:
        ids = sorted({
            r["evidence_id"] for r in (c.get("evidence") or [])
            if isinstance(r, Mapping) and isinstance(r.get("evidence_id"), str)
        })
        out.append(ids)
    return out


def turn_filename(index: int, task_id: str) -> str:
    import hashlib
    return f"{index:06d}-{hashlib.sha256(task_id.encode()).hexdigest()[:12]}.json"


# ---------------------------------------------------------------------------
# 提取历史 commit 的完整 src/（只读 git，不动工作区与 git 状态）
# ---------------------------------------------------------------------------

def ensure_commit_src(commit: str, cache_root: Path) -> Path:
    target_root = cache_root / commit
    src_dir = target_root / "src"
    marker = target_root / ".archive_complete"
    if marker.is_file() and (src_dir / "online" / "chat.py").is_file():
        return src_dir.resolve()

    rev = subprocess.run(
        ["git", "rev-parse", "--verify", f"{commit}^{{commit}}"],
        cwd=str(ROOT), capture_output=True, text=True, check=True,
    ).stdout.strip()
    if rev.startswith(commit) is False and commit != rev:
        raise RuntimeError(f"commit_resolve_mismatch:{commit}:{rev}")
    archive_bytes = subprocess.run(
        ["git", "archive", "--format=tar", rev, "src"],
        cwd=str(ROOT), capture_output=True, check=True,
    ).stdout
    target_root.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(archive_bytes), mode="r:") as tf:
        try:
            tf.extractall(path=target_root, filter="data")
        except TypeError:
            tf.extractall(path=target_root)
    if not (src_dir / "online" / "chat.py").is_file():
        raise RuntimeError(f"archive_missing_online_chat:{target_root}")
    marker.write_text(rev + "\n", encoding="utf-8")
    return src_dir.resolve()


# ---------------------------------------------------------------------------
# Worker 子进程：加载指定代码树跑原装 engine.run_turn
# ---------------------------------------------------------------------------

@contextmanager
def patched_attrs(target: Any, mapping: Mapping[str, Any]):
    old = {k: getattr(target, k) for k in mapping}
    for k, v in mapping.items():
        setattr(target, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(target, k, v)


def _messages_prompt_tokens(messages: list[Mapping[str, Any]]) -> int:
    from online.model_client import ModelCallBudget
    return ModelCallBudget.estimate_messages([dict(m) for m in messages])


def _fake_answer_transport(payload: Mapping[str, Any], call_log: list[dict[str, Any]]) -> dict[str, Any]:
    """dry-run 专用离线传输：0 网络，返回能过 validate_chat_answer 的假答案 JSON，并记录真实 prompt 估算量。"""
    messages = list(payload.get("messages") or [])
    prompt_tokens = _messages_prompt_tokens(messages)
    text_chars = 0
    image_blocks = 0
    for m in messages:
        content = m.get("content") or ""
        if isinstance(content, str):
            text_chars += len(content)
        elif isinstance(content, list):
            for block in content:
                if isinstance(block, Mapping):
                    if block.get("type") in ("text", "input_text"):
                        text_chars += len(str(block.get("text") or ""))
                    elif block.get("type") == "image_url":
                        image_blocks += 1

    kind = "other"
    fake_obj: dict[str, Any] = {
        "schema_version": "chat-answer.v1", "status": "partial",
        "answer": "dry-run [ev_dry_run]", "evidence_ids": ["ev_dry_run"],
    }
    payload_dict: dict[str, Any] = {}
    for m in messages:
        if m.get("role") != "user":
            continue
        content = m.get("content")
        # complete_json 把 payload JSON 放在第一个 text 块，后续 text 块是图片说明或纠错提示，不能拼在一起解析
        if isinstance(content, str):
            texts = [content]
        elif isinstance(content, list):
            texts = [
                str(b.get("text") or "") for b in content
                if isinstance(b, Mapping) and b.get("type") in ("text", "input_text")
            ]
        else:
            texts = []
        for text in texts:
            try:
                candidate = json.loads(text)
            except (ValueError, TypeError):
                continue
            if isinstance(candidate, dict) and isinstance(candidate.get("evidence"), dict) and "answer_mode" in candidate:
                payload_dict = candidate
                kind = "answerer"
                break
        if kind == "answerer":
            break

    if kind == "answerer":
        rows = payload_dict.get("evidence", {}).get("evidence") or []
        eid = next(
            (r["evidence_id"] for r in rows if isinstance(r, Mapping) and isinstance(r.get("evidence_id"), str)),
            None,
        )
        if eid is None:
            # 交给 validate_chat_answer 走正常报错重试也能测试重试路径；尽量给一个常见占位
            eid = "ev_missing"
        answer_mode = payload_dict.get("answer_mode")
        fake_obj = {
            "schema_version": "chat-answer.v1",
            "status": "answered" if answer_mode == "answered" else "partial",
            "answer": f"DryRunPlaceholder [{eid}]",
            "evidence_ids": [eid],
        }
    else:
        sys_prompt = str(messages[0].get("content") or "")[:120] if messages else ""
        kind = f"unexpected_non_answerer:{sys_prompt[:60]}"

    content_str = json.dumps(fake_obj, ensure_ascii=False)
    completion_tokens = max(1, len(content_str) // 3)
    call_log.append({
        "kind": kind,
        "prompt_tokens_est": prompt_tokens,
        "completion_tokens_est": completion_tokens,
        "text_chars": text_chars,
        "image_blocks": image_blocks,
        "max_tokens": payload.get("max_tokens"),
    })
    return {
        "choices": [{"message": {"role": "assistant", "content": content_str}, "finish_reason": "stop"}],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


def run_worker(args: argparse.Namespace) -> int:
    code_src = Path(args.code_src).resolve()
    root_src = (ROOT / "src").resolve()
    # 防止工作区 src 抢先于历史版本 src 被导入
    sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != root_src]
    sys.path.insert(0, str(code_src))

    import online
    if not Path(online.__file__).resolve().is_relative_to(code_src):
        raise RuntimeError(f"wrong_online_module_tree:{online.__file__}!expected_under:{code_src}")

    from evaluation.runner import (  # noqa: E402
        LocalHybridTaskSession, _engine_for_task, _preflight_eligible_candidate,
        empty_history, run_from_chat_result,
    )
    from online import EvidenceTaskService, fingerprint_index  # noqa: E402
    import online.context_views as context_views_mod  # noqa: E402
    import online.review_guard as review_guard_mod  # noqa: E402
    from online.model_client import OpenAICompatibleChatClient  # noqa: E402

    # 记录的 review 在原跑中已经过 review_guard；回放跳过二次套 guard，避免非幂等变换叠加
    review_guard_mod.apply_review_self_consistency_guard = (
        lambda question, review, mode="on": (deepcopy(review), {"triggered": False, "skipped_frozen_replay": True})
    )

    model_evidence_view_fn = context_views_mod.model_evidence_view
    model_answer_view_fn = getattr(context_views_mod, "model_answer_evidence_view", None)

    run_manifest = read_json(Path(args.source_trace) / "run-manifest.json")
    frozen = dict(run_manifest["frozen"])
    frozen["model"] = args.model
    frozen["base_url"] = args.base_url

    index_dir = Path(args.index_dir)
    session = LocalHybridTaskSession(
        index_dir,
        device=frozen.get("embedding_device") or "cpu",
        batch_size=int(frozen.get("embedding_batch_size") or 16),
        rrf_k=int(frozen.get("retrieval_rrf_k") or 60),
        dense_weight=float(frozen.get("retrieval_dense_weight", 1.0)),
        bm25_weight=float(frozen.get("retrieval_bm25_weight", 1.0)),
    )
    service = EvidenceTaskService(
        session, index_id=fingerprint_index(index_dir),
        accepted_quality_statuses=tuple(frozen["accepted_quality_statuses"]),
        evidence_source="knowledge_units",
        routing={
            "neighbor_expansion": frozen.get("neighbor_expansion", "off"),
            "context_pool_mode": frozen.get("evidence_pool_mode", "baseline"),
            "page_hint_mode": frozen.get("page_hint_mode", "hard"),
            "page_direct_max_units": frozen.get("page_direct_max_units", 24),
            "retrieval_enumeration_boost": bool(frozen.get("retrieval_enumeration_boost", False)),
            "enum_page_boost": bool(frozen.get("enum_page_boost", False)),
            "enum_page_view_chars": int(frozen.get("enum_page_view_chars", 40000)),
            "enum_page_max_pages": int(frozen.get("enum_page_max_pages", 80)),
            "v68_scope_page_lock": bool(frozen.get("v68_scope_page_lock", False)),
            "v68_footer_page_labels": bool(frozen.get("v68_footer_page_labels", False)),
            "v68_aligned_page_images": bool(frozen.get("v68_aligned_page_images", False)),
            "v68_ledger_discipline": bool(frozen.get("v68_ledger_discipline", False)),
            "v68_image_max_pages": int(frozen.get("v68_image_max_pages", 10)),
        },
    )

    transport_calls: list[dict[str, Any]] = []
    transport_fn = None
    if args.dry_run:
        def transport_fn(payload: dict[str, Any]) -> dict[str, Any]:
            return _fake_answer_transport(payload, transport_calls)

        def _forbid_network(*a: Any, **kw: Any) -> Any:
            raise RuntimeError("dry_run_network_forbidden")

        urllib.request.urlopen = _forbid_network  # type: ignore[assignment]

    client = OpenAICompatibleChatClient(
        base_url=args.base_url, model=args.model, api_key_env="XIAORAG_LLM_API_KEY",
        timeout=float(frozen.get("timeout") or 120.0), require_api_key=not args.dry_run,
        disable_thinking=bool(frozen.get("disable_thinking", False)),
        transport=transport_fn,
    )

    from evaluation.io import read_jsonl  # noqa: E402
    from evaluation.evidence import EVAL_RUN_SCHEMA, validate_eval_run  # noqa: E402

    tasks = read_jsonl(Path(args.tasks))
    task_by_id = {t["task_id"]: (idx, t) for idx, t in enumerate(tasks)}
    source_turns = load_source_turns(Path(args.source_trace))

    run_dir = Path(args.run_dir)
    turns_dir = run_dir / "turns"
    turns_dir.mkdir(parents=True, exist_ok=True)

    completed_turns: dict[str, dict[str, Any]] = {}
    for p in sorted(turns_dir.glob("*.json")):
        try:
            data = read_json(p)
        except (OSError, json.JSONDecodeError):
            continue
        tid = data.get("task_id")
        if isinstance(tid, str) and isinstance(data.get("result"), dict) and isinstance(data.get("replay_audit"), dict):
            completed_turns[tid] = data

    selected_ids = list(args.selected_task_ids)
    t_start_all = time.perf_counter()

    for pos, tid in enumerate(selected_ids, 1):
        if tid in completed_turns:
            print(f"[{args.arm}] ({pos}/{len(selected_ids)}) {tid} 已有落盘结果，跳过（断点续跑）", flush=True)
            continue
        if tid not in task_by_id:
            raise RuntimeError(f"selected_task_not_in_tasks_file:{tid}")
        if tid not in source_turns:
            raise RuntimeError(f"source_trace_missing_task_result:{tid}")
        idx, task = task_by_id[tid]
        src_result = source_turns[tid]
        recorded_reviews = deepcopy(src_result.get("reviews") or [])
        review_state = {"calls": 0, "overrun": 0}
        answer_calls: list[dict[str, Any]] = []

        def fake_review(question, contexts, evidence_view, reviews, _state=review_state, _rec=recorded_reviews, **kwargs):
            i = _state["calls"]
            _state["calls"] += 1
            if not _rec:
                _state["overrun"] += 1
                return {
                    "status": "impossible", "clarification": "", "query": "",
                    "reason": "frozen_replay_no_recorded_review",
                    "answer_evidence_ids": [], "open_evidence_ids": [], "ledger_notes": [],
                }
            if i >= len(_rec):
                _state["overrun"] += 1
                return deepcopy(_rec[-1])
            return deepcopy(_rec[i])

        transport_before = len(transport_calls)
        t0 = time.perf_counter()
        try:
            session.reset_observations()
            engine = _engine_for_task(service=service, client=client, task=task, config=frozen)
            engine.reviewer.review = fake_review  # type: ignore[method-assign]
            orig_answer = engine.answerer.answer

            def recording_answer(question, evidence_view, _orig=orig_answer, **kwargs):
                rows = evidence_view.get("evidence") or []
                ids = [
                    r["evidence_id"] for r in rows
                    if isinstance(r, Mapping) and isinstance(r.get("evidence_id"), str)
                ]
                full_chars = len(json.dumps(model_evidence_view_fn(evidence_view), ensure_ascii=False))
                ans_chars = (
                    len(json.dumps(model_answer_view_fn(evidence_view), ensure_ascii=False))
                    if model_answer_view_fn is not None else None
                )
                answer_calls.append({
                    "evidence_ids": list(ids),
                    "row_count": len(rows),
                    "model_evidence_view_chars": full_chars,
                    "model_answer_view_chars": ans_chars,
                    "extra_instruction_chars": len(kwargs.get("extra_instruction") or ""),
                    "image_count": len(kwargs.get("images") or []),
                    "answer_mode": kwargs.get("answer_mode"),
                })
                return _orig(question, evidence_view, **kwargs)

            engine.answerer.answer = recording_answer  # type: ignore[method-assign]
            _preflight_eligible_candidate(session, task, frozen)
            result = engine.run_turn(task["question"], empty_history())
            run = run_from_chat_result(task, result, session.observations)
            turn_payload: dict[str, Any] = {"task_id": tid, "result": result}
            err_info = None
        except (ValueError, RuntimeError, OSError, KeyError) as exc:
            result = None
            run = validate_eval_run({
                "schema_version": EVAL_RUN_SCHEMA, "task_id": tid,
                "prediction": "", "status": "error", "retrieved": session.observations,
                "context_evidence": [], "error": f"{type(exc).__name__}: {exc}",
            }, task)
            turn_payload = {"task_id": tid, "error": {"error_type": type(exc).__name__, "error": str(exc)}}
            err_info = f"{type(exc).__name__}: {exc}"

        elapsed = time.perf_counter() - t0
        src_plans = src_result.get("plans") or []
        src_contexts = src_result.get("task_contexts") or []
        src_round_ids = context_round_evidence_sets(src_contexts, len(src_plans))
        src_view_ids = list(src_result.get("answer_view_evidence_ids") or [])
        first_call_ids = list(answer_calls[0]["evidence_ids"]) if answer_calls else list(result.get("answer_view_evidence_ids") or []) if result else []

        audit = {
            "arm": args.arm,
            "dry_run": bool(args.dry_run),
            "elapsed_seconds": round(elapsed, 3),
            "source_reviews_count": len(recorded_reviews),
            "fake_review_calls": review_state["calls"],
            "review_overrun_count": review_state["overrun"],
            "plan_count": len(result.get("plans") or []) if result else 0,
            "source_plan_count": len(src_plans),
            "plans_match_source": (result.get("plans") == src_plans) if result else False,
            "retrieval_round_evidence_ids": (
                context_round_evidence_sets(result.get("task_contexts") or [], len(result.get("plans") or []))
                if result else []
            ),
            "retrieval_contexts_match_source": (
                result is not None
                and len(result.get("plans") or []) == len(src_plans)
                and context_round_evidence_sets(result.get("task_contexts") or [], len(result.get("plans") or [])) == src_round_ids
            ),
            "answer_calls_count": len(answer_calls),
            "answer_calls": answer_calls,
            "first_answer_view_ids": first_call_ids,
            "first_answer_view_set_matches_source": set(first_call_ids) == set(src_view_ids) and bool(first_call_ids or src_view_ids),
            "first_answer_view_ordered_matches_source": bool(answer_calls) and first_call_ids == src_view_ids,
            "final_result_view_ids": list(result.get("answer_view_evidence_ids") or []) if result else [],
            "status": result.get("status") if result else "error",
            "stop_reason": result.get("stop_reason") if result else None,
            "answer": result.get("answer") if result else "",
            "model_usage": result.get("model_usage") if result else {},
            "model_usage_detail": result.get("model_usage_detail") if result else {},
            "transport_calls": transport_calls[transport_before:],
            "error": err_info,
        }
        turn_payload["replay_audit"] = audit
        turn_payload["run"] = run
        write_json_atomic(turns_dir / turn_filename(idx, tid), turn_payload)
        completed_turns[tid] = turn_payload

        # 每次落盘后按任务原始顺序重建 runs.jsonl，保证续跑与评分读取顺序稳定
        ordered_runs = [
            completed_turns[t["task_id"]]["run"] for t in tasks
            if t["task_id"] in completed_turns and isinstance(completed_turns[t["task_id"]].get("run"), dict)
        ]
        write_jsonl_atomic(run_dir / "runs.jsonl", ordered_runs)

        mu = audit["model_usage"] or {}
        first_chars = answer_calls[0]["model_evidence_view_chars"] if answer_calls else 0
        print(
            f"[{args.arm}] ({pos}/{len(selected_ids)}) {tid[-6:]} status={run['status']} "
            f"view_match_src={audit['first_answer_view_set_matches_source']} "
            f"retrieval_match_src={audit['retrieval_contexts_match_source']} "
            f"view_ids={len(first_call_ids)} full_chars={first_chars} "
            f"calls={mu.get('used_calls')} tokens={mu.get('used_tokens')} ({elapsed:.1f}s)",
            flush=True,
        )

    # 汇总 run-manifest.json 供现成报告函数读取统计口径
    done_selected = [tid for tid in selected_ids if tid in completed_turns]
    write_json_atomic(run_dir / "run-manifest.json", {
        "schema_version": "eval-run-manifest.v1",
        "status": "completed" if len(done_selected) == len(selected_ids) else "running",
        "task_count": len(selected_ids),
        "completed_tasks": len(done_selected),
        "error_count": sum(
            1 for tid in done_selected
            if (completed_turns[tid].get("run") or {}).get("status") == "error"
        ),
        "replay_meta": {
            "source_trace": str(Path(args.source_trace).resolve()),
            "arm": args.arm, "code_src": str(code_src),
            "dry_run": bool(args.dry_run),
            "model": args.model,
        },
    })
    print(f"[{args.arm}] worker 完成，耗时 {time.perf_counter() - t_start_all:.1f}s，目录：{run_dir}", flush=True)
    return 0


# ---------------------------------------------------------------------------
# 结果汇总、视图/轨迹一致性分析与报告
# ---------------------------------------------------------------------------

def collect_arm_turns(run_dir: Path, task_ids: list[str]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for p in sorted((run_dir / "turns").glob("*.json")):
        try:
            d = read_json(p)
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(d.get("replay_audit"), dict) and d.get("task_id") in task_ids:
            out[d["task_id"]] = d
    return out


def build_cross_arm_diagnostics(
    turns_by_arm: Mapping[str, dict[str, dict[str, Any]]],
    task_ids: list[str],
    source_official_dir: Path | None,
    source_turns: Mapping[str, dict[str, Any]],
    official_by_arm: Mapping[str, dict[str, dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    diag: dict[str, Any] = {"per_arm": {}, "pairs": {}, "noise_floor": {}}

    for arm, turns in turns_by_arm.items():
        present = [t for t in task_ids if t in turns]
        audits = [turns[t]["replay_audit"] for t in present]
        n = len(audits)
        non_answerer = []
        dry_prompt_tokens = 0
        dry_completion_tokens = 0
        for a in audits:
            for c in a.get("transport_calls") or []:
                dry_prompt_tokens += int(c.get("prompt_tokens_est") or 0)
                dry_completion_tokens += int(c.get("completion_tokens_est") or 0)
                if not str(c.get("kind", "")).startswith("answerer"):
                    non_answerer.append(c.get("kind"))
        diag["per_arm"][arm] = {
            "completed": n,
            "plans_match_source": sum(1 for a in audits if a["plans_match_source"]),
            "retrieval_contexts_match_source": sum(1 for a in audits if a["retrieval_contexts_match_source"]),
            "review_overrun_tasks": sum(1 for a in audits if a["review_overrun_count"] > 0),
            "first_view_set_matches_source": sum(1 for a in audits if a["first_answer_view_set_matches_source"]),
            "first_view_ordered_matches_source": sum(1 for a in audits if a["first_answer_view_ordered_matches_source"]),
            "mean_first_view_rows": round(sum(a["answer_calls"][0]["row_count"] for a in audits if a["answer_calls"]) / max(1, sum(1 for a in audits if a["answer_calls"])), 2),
            "mean_first_view_full_chars": round(sum(a["answer_calls"][0]["model_evidence_view_chars"] for a in audits if a["answer_calls"]) / max(1, sum(1 for a in audits if a["answer_calls"])), 1),
            "real_reported_used_tokens": sum(int((a.get("model_usage") or {}).get("used_tokens") or 0) for a in audits),
            "real_reported_used_calls": sum(int((a.get("model_usage") or {}).get("used_calls") or 0) for a in audits),
            "dry_est_prompt_tokens": dry_prompt_tokens,
            "dry_est_completion_tokens": dry_completion_tokens,
            "unexpected_model_calls": len(non_answerer),
            "unexpected_model_call_kinds": sorted(set(non_answerer))[:10],
        }

    arms = list(turns_by_arm.keys())
    for i, a1 in enumerate(arms):
        for a2 in arms[i + 1:]:
            common = [t for t in task_ids if t in turns_by_arm[a1] and t in turns_by_arm[a2]]
            same_view_set = 0
            same_view_ordered = 0
            retrieval_diff = 0
            extra_instr_diff = 0
            added_rows_total = 0
            removed_rows_total = 0
            diff_ids: list[str] = []
            for t in common:
                c1 = turns_by_arm[a1][t]["replay_audit"]
                c2 = turns_by_arm[a2][t]["replay_audit"]
                if c1["retrieval_round_evidence_ids"] != c2["retrieval_round_evidence_ids"]:
                    retrieval_diff += 1
                s1, s2 = set(c1["first_answer_view_ids"]), set(c2["first_answer_view_ids"])
                if s1 == s2:
                    same_view_set += 1
                else:
                    added_rows_total += len(s2 - s1)
                    removed_rows_total += len(s1 - s2)
                    diff_ids.append(t[-6:])
                if c1["first_answer_view_ids"] == c2["first_answer_view_ids"]:
                    same_view_ordered += 1
                e1 = c1["answer_calls"][0]["extra_instruction_chars"] if c1["answer_calls"] else -1
                e2 = c2["answer_calls"][0]["extra_instruction_chars"] if c2["answer_calls"] else -1
                if e1 != e2:
                    extra_instr_diff += 1
            diag["pairs"][f"{a2}_vs_{a1}"] = {
                "common_tasks": len(common),
                "retrieval_contexts_diff_tasks": retrieval_diff,
                "answer_view_same_set": same_view_set,
                "answer_view_same_ordered": same_view_ordered,
                "answer_view_diff_task_count": len(diff_ids),
                "answer_view_diff_task_suffixes": diff_ids,
                "extra_instruction_diff_tasks": extra_instr_diff,
                "avg_added_rows_on_diff_tasks": round(added_rows_total / max(1, len(diff_ids)), 2),
                "avg_removed_rows_on_diff_tasks": round(removed_rows_total / max(1, len(diff_ids)), 2),
            }

    # 噪声地板：视图集合与源 trace 相同的题上，重放结果与原跑官方分/原答的波动
    if source_official_dir is not None and (source_official_dir / "official_scores.jsonl").is_file():
        src_scores = {
            r["task_id"]: r for r in read_jsonl(source_official_dir / "official_scores.jsonl")
        }
        for arm in arms:
            turns = turns_by_arm[arm]
            same_view_tasks = [
                t for t in task_ids
                if t in turns and t in src_scores and turns[t]["replay_audit"]["first_answer_view_set_matches_source"]
            ]
            entry: dict[str, Any] = {
                "same_view_task_count": len(same_view_tasks),
            }
            if arm in (official_by_arm or {}):
                arm_scores = official_by_arm[arm]
                scored = [t for t in same_view_tasks if t in arm_scores]
                if scored:
                    s_src = sum(float(src_scores[t].get("score") or 0.0) for t in scored) / len(scored)
                    s_new = sum(float(arm_scores[t].get("score") or 0.0) for t in scored) / len(scored)
                    diff_score = [t for t in scored if abs(float(arm_scores[t].get("score") or 0) - float(src_scores[t].get("score") or 0)) > 1e-6]
                    diff_raw = [
                        t for t in scored
                        if str(arm_scores[t].get("prediction") or "").strip() != str(src_scores[t].get("prediction") or "").strip()
                    ]
                    entry.update({
                        "scored_same_view_tasks": len(scored),
                        "source_official_mean_acc": round(s_src, 4),
                        "replay_official_mean_acc": round(s_new, 4),
                        "score_changed_tasks": len(diff_score),
                        "raw_answer_text_changed_tasks": len(diff_raw),
                        "score_changed_task_suffixes": [t[-6:] for t in diff_score],
                    })
            diag["noise_floor"][arm] = entry
    return diag


def write_pair_with_raw_report(
    pair_dir: Path, label: str, new_official: Path, base_official: Path,
    turns_new: Mapping[str, dict[str, Any]], turns_base: Mapping[str, dict[str, Any]],
) -> dict[str, Any]:
    new_rows = {r["task_id"]: r for r in read_jsonl(new_official / "official_scores.jsonl")}
    base_rows = {r["task_id"]: r for r in read_jsonl(base_official / "official_scores.jsonl")}
    common = sorted(set(new_rows) & set(base_rows))

    def view_ids_of(turns: Mapping[str, dict[str, Any]], tid: str) -> set[str]:
        if tid not in turns:
            return set()
        return set(turns[tid]["replay_audit"].get("first_answer_view_ids") or [])

    def full_chars_of(turns: Mapping[str, dict[str, Any]], tid: str) -> int:
        if tid not in turns or not turns[tid]["replay_audit"]["answer_calls"]:
            return 0
        return int(turns[tid]["replay_audit"]["answer_calls"][0]["model_evidence_view_chars"])

    items = []
    for t in common:
        n, b = new_rows[t], base_rows[t]
        delta = round(float(n.get("score") or 0.0) - float(b.get("score") or 0.0), 4)
        vn, vb = view_ids_of(turns_new, t), view_ids_of(turns_base, t)
        items.append({
            "task_id": t, "delta": delta,
            "base_score": b.get("score"), "new_score": n.get("score"),
            "gold": b.get("answer"),
            "base_extracted": b.get("pred"), "new_extracted": n.get("pred"),
            "base_raw": b.get("prediction"), "new_raw": n.get("prediction"),
            "view_same": vn == vb and bool(vn or vb),
            "view_added": len(vn - vb), "view_removed": len(vb - vn),
            "full_chars_delta": full_chars_of(turns_new, t) - full_chars_of(turns_base, t),
        })
    items.sort(key=lambda x: (-x["delta"], x["task_id"]))
    improved = sum(1 for x in items if x["delta"] > 1e-6)
    degraded = sum(1 for x in items if x["delta"] < -1e-6)
    same_view_items = [x for x in items if x["view_same"]]
    diff_view_items = [x for x in items if not x["view_same"]]
    summary = {
        "label": label,
        "common_tasks": len(common),
        "base_mean_acc": round(sum(float(base_rows[t].get("score") or 0) for t in common) / len(common), 4) if common else 0,
        "new_mean_acc": round(sum(float(new_rows[t].get("score") or 0) for t in common) / len(common), 4) if common else 0,
        "improved": improved, "degraded": degraded, "unchanged": len(common) - improved - degraded,
        "same_view_tasks": len(same_view_items),
        "same_view_score_changed": sum(1 for x in same_view_items if abs(x["delta"]) > 1e-6),
        "same_view_raw_answer_changed": sum(1 for x in same_view_items if str(x["base_raw"] or "").strip() != str(x["new_raw"] or "").strip()),
        "diff_view_tasks": len(diff_view_items),
        "diff_view_improved": sum(1 for x in diff_view_items if x["delta"] > 1e-6),
        "diff_view_degraded": sum(1 for x in diff_view_items if x["delta"] < -1e-6),
        "changes": [x for x in items if abs(x["delta"]) > 1e-6],
    }
    write_json_atomic(pair_dir / "paired_with_raw_summary.json", {"summary": summary, "items": items})

    lines = [
        f"# {label}（含原答与抽取器对照）",
        "",
        f"- 总均分：{summary['base_mean_acc']:.4f} → {summary['new_mean_acc']:.4f}；"
        f"升 {improved} / 跌 {degraded} / 不变 {summary['unchanged']}（共 {len(common)} 题）",
        f"- 首轮交付视图集合完全相同的题：{len(same_view_items)} 题，其中分数变动 {summary['same_view_score_changed']} 题、"
        f"原答文本变动 {summary['same_view_raw_answer_changed']} 题（纯模型/抽取器噪声）",
        f"- 首轮交付视图发生变化的题：{len(diff_view_items)} 题，其中升 {summary['diff_view_improved']}、跌 {summary['diff_view_degraded']}",
        "",
        "| 题号 | 分数 | 视图是否相同(增/减行) | 金标 | 基线抽取 | 新抽取 | 基线原答 | 新原答 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for x in items:
        if abs(x["delta"]) <= 1e-6 and x["view_same"]:
            continue
        vs = "相同" if x["view_same"] else f"不同(+{x['view_added']}/-{x['view_removed']})"

        def esc(v: Any) -> str:
            return str(v if v is not None else "").replace("|", "\\|").replace("\n", " ")[:70]

        lines.append(
            f"| `{x['task_id'][-6:]}` | {x['base_score']}→{x['new_score']} | {vs} | {esc(x['gold'])} | "
            f"{esc(x['base_extracted'])} | {esc(x['new_extracted'])} | {esc(x['base_raw'])} | {esc(x['new_raw'])} |"
        )
    (pair_dir / "paired_with_raw.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------
# 父进程入口
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="冻结审稿轨迹、只重放回答阶段的多臂对照脚本（支持 dry-run 0 API）")
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    # worker 专用参数
    ap.add_argument("--arm", default="A")
    ap.add_argument("--code-src", default=None)
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--selected-task-ids", nargs="*", default=[])
    # 通用参数
    ap.add_argument("--source-trace", type=Path, default=DEFAULT_SOURCE_TRACE,
                    help="提供审稿 reviews 与 frozen 配置的源 run 目录（默认 v6.8 holdout-v68-p0-run）")
    ap.add_argument("--source-official-dir", type=Path, default=None,
                    help="源 run 对应的官方评分目录（用于测同视图噪声地板；默认按 -run→-official-flash 推断）")
    ap.add_argument("--tasks", type=Path, default=None)
    ap.add_argument("--task-manifest", type=Path, default=None)
    ap.add_argument("--index-dir", type=Path, default=None)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--base-url", default=DEFAULT_BASE_URL)
    ap.add_argument("--extractor-model", default="deepseek-flash")
    ap.add_argument("--arms", default="A,B", help="逗号分隔的臂子集与顺序（可选 A/B，默认 A,B）")
    ap.add_argument("--arm-a-commit", default="e0b0615", help="Arm A 使用的历史 commit（默认 v6.8 跑批代码 e0b0615）")
    ap.add_argument("--tag-prefix", default="replay-v68view-check",
                    help="输出目录前缀（默认 replay-v68view-check；dry-run 自动加 -dry 后缀）")
    ap.add_argument("--limit", type=int, default=None, help="只跑前 N 题（调试/冒烟用）")
    ap.add_argument("--task-ids", default=None, help="只跑指定题号，逗号分隔（支持后 6 位如 000353）")
    ap.add_argument("--skip-main", action="store_true", help="不跑 worker，直接用磁盘已有 turn 结果评分汇总")
    ap.add_argument("--skip-official", action="store_true", help="只跑主流程与本地离线 score_run.py，不调抽取器 API")
    ap.add_argument("--dry-run", action="store_true", help="0 API：拦截所有网络出口跑原装代码，验证复现度并估算 token")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.worker:
        return run_worker(args)

    sys.path.insert(0, str(ROOT / "scripts" / "eval"))
    sys.path.insert(0, str(ROOT / "src"))
    import run_holdout100 as hrun  # noqa: E402
    import run_ledger_subset_eval as subset_mod  # noqa: E402
    from enum_pack_eval_common import INDEX_DIR, VISION_PAGE_ROOT  # noqa: E402

    args.source_trace = args.source_trace.resolve()
    if args.source_official_dir is None:
        inferred = args.source_trace.parent / args.source_trace.name.replace("-run", "-official-flash")
        args.source_official_dir = inferred if inferred.is_dir() else None

    tasks_path = (args.tasks or (subset_mod.DEFAULT_SUBSET_DIR / "tasks.jsonl")).resolve()
    manifest_path = (args.task_manifest or (tasks_path.parent / "manifest.json")).resolve()
    index_dir = (args.index_dir or INDEX_DIR).resolve()

    frozen_for_preflight = read_json(args.source_trace / "run-manifest.json")["frozen"]
    vision_root = Path(frozen_for_preflight.get("vision_page_root") or VISION_PAGE_ROOT)
    preflight = hrun.preflight(
        tasks=tasks_path, task_manifest=manifest_path, index_dir=index_dir,
        model_dir=ROOT / "models/bge-m3", vision_page_root=vision_root,
        dry_run=(args.dry_run or args.skip_main),
    )
    _ = preflight

    all_tasks = [json.loads(line) for line in tasks_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    task_ids_all = [t["task_id"] for t in all_tasks]
    selected_ids = list(task_ids_all)
    if args.task_ids:
        tokens = [x.strip() for x in args.task_ids.split(",") if x.strip()]
        matched: list[str] = []
        for tok in tokens:
            hits = [tid for tid in task_ids_all if tid.endswith(":" + tok) or tid.endswith(tok)]
            if not hits:
                raise SystemExit(f"--task-ids 中的 {tok} 未匹配到任何任务")
            for h in hits:
                if h not in matched:
                    matched.append(h)
        selected_ids = [tid for tid in task_ids_all if tid in matched]
    elif args.limit is not None:
        selected_ids = selected_ids[:args.limit]

    source_turns = load_source_turns(args.source_trace)
    missing_src = [t for t in selected_ids if t not in source_turns]
    if missing_src:
        raise SystemExit(f"源 trace 缺少 {len(missing_src)} 题的有效 result（如 {missing_src[:3]}），请确认 --source-trace 正确。")

    arms = []
    for a in args.arms.split(","):
        a = a.strip().upper()
        if not a:
            continue
        if a not in ARM_LABELS:
            raise SystemExit(f"未知臂 {a}，只支持 A/B")
        if a not in arms:
            arms.append(a)
    if not arms:
        raise SystemExit("--arms 不能为空")

    tag_prefix = args.tag_prefix if args.tag_prefix.endswith("-dry") or not args.dry_run else f"{args.tag_prefix}-dry"
    out_root = ROOT / "outputs/eval"
    run_dirs = {a: out_root / f"mmlong-{tag_prefix}-arm{a}-run" for a in arms}
    score_dirs = {a: out_root / f"mmlong-{tag_prefix}-arm{a}-score" for a in arms}
    official_dirs = {a: out_root / f"mmlong-{tag_prefix}-arm{a}-official-flash" for a in arms}
    cmp_root = out_root / f"mmlong-{tag_prefix}-comparison"

    arm_src_map: dict[str, Path] = {}
    for a in arms:
        if a == "A":
            arm_src_map[a] = ensure_commit_src(args.arm_a_commit, ROOT / "var" / "replay_src_cache")
        else:
            arm_src_map[a] = (ROOT / "src").resolve()

    print("=== 冻结审稿轨迹回放：只跑回答阶段（审稿 0 次 LLM 调用）===")
    print(f"  源审稿/上下文轨迹：{args.source_trace}")
    print(f"  任务数：{len(selected_ids)} / {len(all_tasks)}（tasks={tasks_path}）")
    print(f"  臂顺序：{' → '.join(arms)}")
    for a in arms:
        print(f"    Arm {a} [{ARM_LABELS[a]}] code_src={arm_src_map[a]} run_dir={run_dirs[a]}")
    if args.dry_run:
        print("  模式：dry-run（拦截 urllib 网络出口 + 假 transport，0 API 费用；输出到 -dry 目录）")
    else:
        print("  模式：正式付费回放（只调回答器与少量账本核对/重试，不调审稿与规划模型）")

    python = Path(sys.executable).resolve()
    session_fingerprints: dict[str, Any] = {}

    if not args.skip_main:
        for a in arms:
            run_dir = run_dirs[a]
            fp = {
                "arm": a, "code_src": str(arm_src_map[a]),
                "source_trace": str(args.source_trace),
                "model": args.model, "base_url": args.base_url,
                "dry_run": bool(args.dry_run),
            }
            session_file = run_dir / "replay_session.json"
            if session_file.is_file():
                prev = read_json(session_file)
                if prev != fp:
                    raise SystemExit(
                        f"目录 {run_dir} 的 replay_session.json 与本次配置不一致，拒绝混跑。\n"
                        f"  上次：{prev}\n  本次：{fp}\n请换一个新的 --tag-prefix（或先备份/清理旧目录）。"
                    )
            else:
                write_json_atomic(session_file, fp)
            session_fingerprints[a] = fp

            cmd = [
                str(python), str(SCRIPT_PATH),
                "--worker",
                "--arm", a,
                "--code-src", str(arm_src_map[a]),
                "--run-dir", str(run_dir),
                "--source-trace", str(args.source_trace),
                "--tasks", str(tasks_path),
                "--index-dir", str(index_dir),
                "--model", args.model,
                "--base-url", args.base_url,
                "--selected-task-ids", *selected_ids,
            ]
            if args.dry_run:
                cmd.append("--dry-run")
            env = dict(os.environ)
            env.pop("PYTHONPATH", None)
            env["PYTHONPATH"] = str(arm_src_map[a])
            print(f"\n[{a} 回放子进程] 启动（PYTHONPATH={arm_src_map[a]}）", flush=True)
            subprocess.run(cmd, cwd=str(ROOT), check=True, env=env)

    # 收集各臂 turn 结果并做一致性诊断
    turns_by_arm = {a: collect_arm_turns(run_dirs[a], selected_ids) for a in arms}
    official_by_arm: dict[str, dict[str, dict[str, Any]]] = {}

    if not args.dry_run:
        # 官方评分前先确保每题 runs.jsonl 与 turns 同步（worker 已实时重建）
        for a in arms:
            turns_dir = run_dirs[a] / "turns"
            ordered_runs = []
            for t in all_tasks:
                tid = t["task_id"]
                p = turns_dir / turn_filename(task_ids_all.index(tid), tid)
                if p.is_file():
                    d = read_json(p)
                    if isinstance(d.get("run"), dict):
                        ordered_runs.append(d["run"])
            write_jsonl_atomic(run_dirs[a] / "runs.jsonl", ordered_runs)

        is_partial_run = len(selected_ids) < len(all_tasks)
        for a in arms:
            n_runs = len(read_jsonl(run_dirs[a] / "runs.jsonl"))
            if n_runs < len(selected_ids):
                print(f"\n[警告] Arm {a} 只有 {n_runs}/{len(selected_ids)} 题完成主跑；先对其余已完成题评分，或直接重跑同命令续跑。")
            # score_run.py 要求空输出目录；续跑/重评分前只清理它自身写出的三个产物文件
            if score_dirs[a].is_dir():
                for fname in ("scores.jsonl", "summary.csv", "summary.json"):
                    fpath = score_dirs[a] / fname
                    if fpath.is_file():
                        fpath.unlink()
            score_cmd = [
                str(ROOT / "scripts/eval/score_run.py"),
                "--tasks", str(tasks_path), "--task-manifest", str(manifest_path),
                "--runs", str(run_dirs[a] / "runs.jsonl"), "--output-dir", str(score_dirs[a]),
                "--top-k", "10",
            ]
            official_cmd = [
                str(ROOT / "scripts/eval/score_official_mmlong.py"),
                "--tasks", str(tasks_path), "--task-manifest", str(manifest_path),
                "--runs", str(run_dirs[a] / "runs.jsonl"), "--output-dir", str(official_dirs[a]),
                "--base-url", args.base_url, "--model", args.extractor_model, "--resume",
            ]
            if is_partial_run:
                # 部分题回放：未跑题在本地跳过（0 抽取器 API 调用），不抛 missing_run 中断评分
                score_cmd.append("--allow-partial")
                official_cmd.append("--allow-partial")
            hrun._run_step(
                python, score_cmd,
                dry_run=False, label=f"Arm {a} 本地离线评分（0 API）",
            )
            if not args.skip_official:
                hrun._run_step(
                    python, official_cmd,
                    dry_run=False, label=f"Arm {a} 官方规则评分（抽取器 {args.extractor_model}，--resume 缓存）",
                )
                official_by_arm[a] = {
                    r["task_id"]: r for r in read_jsonl(official_dirs[a] / "official_scores.jsonl")
                    if r.get("status") == "scored"
                }

    diag = build_cross_arm_diagnostics(
        turns_by_arm, selected_ids,
        args.source_official_dir if (args.source_official_dir and not args.skip_official) else None,
        source_turns,
        official_by_arm=official_by_arm,
    )

    print("\n=== 回放台自证与各臂概况 ===")
    for a, st in diag["per_arm"].items():
        print(
            f"Arm {a}（{st['completed']}/{len(selected_ids)} 题）："
            f"检索轮次集合与源trace一致 {st['retrieval_contexts_match_source']}，"
            f"首轮视图ID集合与源trace一致 {st['first_view_set_matches_source']}，"
            f"审稿超界题数 {st['review_overrun_tasks']}，意外非回答器模型调用 {st['unexpected_model_calls']}"
        )
        if args.dry_run:
            print(
                f"    dry估算：prompt≈{st['dry_est_prompt_tokens']:,} tok，completion≈{st['dry_est_completion_tokens']:,} tok，"
                f"平均首轮视图行数 {st['mean_first_view_rows']}，标准序列化字符 {st['mean_first_view_full_chars']:,.0f}"
            )
        else:
            print(f"    实际模型上报：used_tokens={st['real_reported_used_tokens']:,}，used_calls={st['real_reported_used_calls']}")

    print("\n=== 两臂之间对比（检索/视图一致性）===")
    for pair_name, p in diag["pairs"].items():
        print(
            f"{pair_name}: 共同 {p['common_tasks']} 题｜检索轮次不同的题 {p['retrieval_contexts_diff_tasks']}｜"
            f"首轮视图集合相同 {p['answer_view_same_set']}（不同 {p['answer_view_diff_task_count']}）｜"
            f"不同题平均新增/减少行数 +{p['avg_added_rows_on_diff_tasks']}/-{p['avg_removed_rows_on_diff_tasks']}｜"
            f"账本附加提示不同 {p['extra_instruction_diff_tasks']}"
        )

    if diag["noise_floor"]:
        print("\n=== 噪声地板参考（与源 v6.8 trace 视图集合相同的题）===")
        for arm, nf in diag["noise_floor"].items():
            if "scored_same_view_tasks" in nf:
                print(
                    f"Arm {arm} vs 源官方分：同视图 {nf['scored_same_view_tasks']} 题上，"
                    f"源均分 {nf['source_official_mean_acc']:.4f} → 重放均分 {nf['replay_official_mean_acc']:.4f}，"
                    f"分数变动 {nf['score_changed_tasks']} 题（{nf['score_changed_task_suffixes']}），"
                    f"原答文本变动 {nf['raw_answer_text_changed_tasks']} 题"
                )
            else:
                print(f"Arm {arm}：与源视图集合相同 {nf['same_view_task_count']} 题（尚未官方评分，仅有视图一致率）")

    write_json_atomic(cmp_root / "replay_diagnostics.json", diag)

    if not args.dry_run and not args.skip_official:
        # 官方配对报告（带符号检验）+ 含原答/抽取器对照的补充报告
        pair_specs = [
            (("B", "A"), "B_vs_A_当前工作区相对v6.8原装"),
        ]
        for (new_a, base_a), folder_name in pair_specs:
            if new_a not in arms or base_a not in arms:
                continue
            if not (official_dirs[new_a] / "official_summary.json").is_file():
                continue
            if not (official_dirs[base_a] / "official_summary.json").is_file():
                continue
            out_dir = cmp_root / folder_name
            hrun.write_standalone_or_ab_report(
                arm_label=f"Arm {new_a}（{ARM_LABELS[new_a]}）",
                new_official_dir=official_dirs[new_a], new_run_dir=run_dirs[new_a],
                baseline_official_dir=official_dirs[base_a], baseline_run_dir=run_dirs[base_a],
                output_dir=out_dir,
            )
            s = write_pair_with_raw_report(
                out_dir, folder_name, official_dirs[new_a], official_dirs[base_a],
                turns_by_arm.get(new_a, {}), turns_by_arm.get(base_a, {}),
            )
            print(
                f"\n[{folder_name}] 均分 {s['base_mean_acc']:.4f}→{s['new_mean_acc']:.4f}，"
                f"升 {s['improved']} / 跌 {s['degraded']}；"
                f"同视图题中分数变动 {s['same_view_score_changed']}/{s['same_view_tasks']}；"
                f"视图不同题中升 {s['diff_view_improved']} / 跌 {s['diff_view_degraded']}（共 {s['diff_view_tasks']}）"
            )

        if args.source_official_dir and (args.source_official_dir / "official_summary.json").is_file() and "A" in arms:
            out_dir = cmp_root / "A_vs_v68源跑_同视图噪声地板"
            hrun.write_standalone_or_ab_report(
                arm_label="Arm A（冻结v6.8审稿重放）",
                new_official_dir=official_dirs["A"], new_run_dir=run_dirs["A"],
                baseline_official_dir=args.source_official_dir, baseline_run_dir=args.source_trace,
                output_dir=out_dir,
            )
            src_pseudo_turns = {
                tid: {"replay_audit": {"first_answer_view_ids": list(sr.get("answer_view_evidence_ids") or []), "answer_calls": []}}
                for tid, sr in source_turns.items()
            }
            write_pair_with_raw_report(
                out_dir, "A_vs_v68源跑_同视图噪声地板", official_dirs["A"], args.source_official_dir,
                turns_by_arm.get("A", {}), src_pseudo_turns,
            )

    # 只针对实际跑过且成功抽取的 selected_ids 输出配对摘要（避免部分题回放时未跑题 0 分稀释 overall_acc）
    if official_by_arm and source_turns:
        src_off_rows = (
            {r["task_id"]: r for r in read_jsonl(args.source_official_dir / "official_scores.jsonl")}
            if args.source_official_dir and (args.source_official_dir / "official_scores.jsonl").is_file() else {}
        )
        paired_summary: dict[str, Any] = {}
        for a in arms:
            arm_sc = official_by_arm.get(a) or {}
            common_ids = [t for t in selected_ids if t in arm_sc and t in src_off_rows]
            if common_ids:
                per_task = []
                n_imp = n_deg = 0
                for t in common_ids:
                    s0 = float(src_off_rows[t].get("score") or 0.0)
                    s1 = float(arm_sc[t].get("score") or 0.0)
                    if s1 > s0 + 1e-6:
                        n_imp += 1
                    elif s1 < s0 - 1e-6:
                        n_deg += 1
                    per_task.append({
                        "task_id": t, "suffix": t[-6:], "source_score": s0, "replay_score": s1,
                        "source_prediction": src_off_rows[t].get("pred"),
                        "replay_prediction": arm_sc[t].get("pred"),
                        "gold": src_off_rows[t].get("answer"),
                    })
                paired_summary[a] = {
                    "n_paired_tasks": len(common_ids),
                    "source_mean_acc": round(sum(x["source_score"] for x in per_task) / len(per_task), 4),
                    "replay_mean_acc": round(sum(x["replay_score"] for x in per_task) / len(per_task), 4),
                    "improved": n_imp, "degraded": n_deg, "unchanged": len(common_ids) - n_imp - n_deg,
                    "improved_suffixes": [x["suffix"] for x in per_task if x["replay_score"] > x["source_score"] + 1e-6],
                    "degraded_suffixes": [x["suffix"] for x in per_task if x["replay_score"] < x["source_score"] - 1e-6],
                    "per_task": per_task,
                }
        if paired_summary:
            write_json_atomic(cmp_root / "selected_paired_summary.json", paired_summary)
            for a, ps in paired_summary.items():
                print(
                    f"\n[所选 {ps['n_paired_tasks']} 题配对汇总 Arm {a} vs 源跑官方分] "
                    f"均分 {ps['source_mean_acc']:.4f} → {ps['replay_mean_acc']:.4f} "
                    f"（升 {ps['improved']} / 跌 {ps['degraded']} / 平 {ps['unchanged']}）"
                )
                print(f"  升题号：{ps['improved_suffixes']}  跌题号：{ps['degraded_suffixes']}")
            print("  注：请读 selected_paired_summary.json；official_summary.json 的 overall_acc 含未跑题的 0 分，不用于本实验。")

    print(f"\n汇总目录：{cmp_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
