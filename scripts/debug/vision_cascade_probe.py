#!/usr/bin/env python3
"""用真实索引资产调试新视觉观察／级联；dry-run 不调用模型、不需要密钥。"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any, Sequence


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from hybrid_retrieval.hybrid import LocalBm25Session
from hybrid_retrieval.search_corpus import visual_asset_entries
from online.model_client import ModelCallBudget, OpenAICompatibleChatClient
from online.service import EvidenceTaskService
from online.visual_count import run_mode_a, run_mode_b
from online.visual_observations import (
    build_visual_candidate_pool,
    evaluate_independent_sum_gate,
)


DEFAULT_MAX_IMAGES = 8


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True, help="本地 unit-index 目录")
    parser.add_argument("--document-id", required=True)
    parser.add_argument("--page-number", type=int, required=True)
    parser.add_argument("--question", required=True)
    parser.add_argument("--page-root", type=Path, help="解析批次 documents 根目录；A 模式必填")
    parser.add_argument("--mode", choices=("a", "b"), default="b")
    parser.add_argument("--limit", type=int, help="最多选择多少张 B 图片；截断后不会输出完整总数")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--output", type=Path, help="结果目录；若指定则必须不存在")
    parser.add_argument("--base-url", default=os.environ.get("XIAORAG_LLM_BASE_URL"))
    parser.add_argument("--model", default=os.environ.get("XIAORAG_LLM_MODEL"))
    parser.add_argument("--api-key-env", default="XIAORAG_LLM_API_KEY")
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--max-tokens", type=int, default=1600, help="单次观察最大输出 token")
    parser.add_argument("--max-local-calls", type=int, default=10, help="策略本地硬 API 尝试上限")
    parser.add_argument("--max-model-calls", type=int, default=30, help="全局 ModelCallBudget 调用上限")
    parser.add_argument("--max-model-tokens", type=int, default=80000, help="全局 ModelCallBudget token 上限")
    parser.add_argument("--without-response-format", action="store_true")
    parser.add_argument(
        "--accept-quality", action="append", choices=("pass", "review", "unknown"), default=[],
        help="默认 probe 接受 pass/review/unknown 中服务层允许的项；fail 永不接受",
    )
    parser.add_argument(
        "--principal", action="append", default=[],
        help="扩展权限校验使用的身份；未指定时使用目标页目录单元声明的 allowed_principals 并仍经服务门禁",
    )
    return parser


def _service_for_index(index_dir: Path, accept_quality: list[str]) -> EvidenceTaskService:
    qualities = sorted(set(accept_quality or ["pass", "review", "unknown"]))
    session = LocalBm25Session(index_dir)
    return EvidenceTaskService(
        session, index_id=f"visual-probe:{index_dir.resolve()}",
        accepted_quality_statuses=qualities,
    )


def _prepare_pool(service: Any, args: argparse.Namespace) -> tuple[Any, list[dict[str, Any]], dict[str, Any]]:
    if args.page_number < 1:
        raise ValueError("probe_page_number_must_be_positive")
    catalog = service.sessions["knowledge_units"].units_by_id
    candidate_units: list[dict[str, Any]] = []
    for unit in catalog.values():
        if not isinstance(unit, dict) or unit.get("document_id") != args.document_id:
            continue
        entries = visual_asset_entries(unit)
        if any(entry.get("page_number") == args.page_number for entry in entries):
            candidate_units.append(unit)
    candidate_units.sort(key=lambda item: str(item.get("unit_id")))
    if not candidate_units:
        raise ValueError("probe_target_page_units_not_found")

    principals = set(args.principal)
    if not principals:
        for unit in candidate_units:
            allowed = (unit.get("security") or {}).get("allowed_principals")
            if isinstance(allowed, list):
                principals.update(item for item in allowed if isinstance(item, str))
    if not principals:
        raise ValueError("probe_principals_unavailable")

    plan = {"document_ids": [args.document_id]}
    group = {"document_ids": []}
    evidence_rows: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for unit in candidate_units:
        unit_id = unit["unit_id"]
        if not service._record_allowed(plan, group, principals, unit):
            rejected.append({"unit_id": unit_id, "reason": "record_not_allowed"})
            continue
        evidence, reason = service._accept(
            {"unit_id": unit_id, "mode": "visual_cascade_probe"}, {unit_id}, "knowledge_units",
        )
        if evidence is None:
            rejected.append({"unit_id": unit_id, "reason": reason or "evidence_accept_failed"})
            continue
        evidence_rows.append(evidence)

    contexts = [{"evidence": evidence_rows}]
    allowed_ids = {row["evidence_id"] for row in evidence_rows}
    pool = build_visual_candidate_pool(
        contexts, allowed_evidence_ids=allowed_ids, service=service,
        asset_root=args.index, page_root=args.page_root,
        target_page_number=args.page_number,
        max_images=DEFAULT_MAX_IMAGES if args.limit is None else args.limit,
    )
    trace = {
        "principals_count": len(principals),
        "evidence_row_count": len(evidence_rows),
        "authorized_evidence_ids": sorted(allowed_ids),
        "rejected_units": rejected,
    }
    return pool, evidence_rows, trace


def _plan_report(args: argparse.Namespace, pool: Any, prep_trace: dict[str, Any]) -> dict[str, Any]:
    gate = evaluate_independent_sum_gate(pool, {})
    expected_count = len(pool.expected_crop_keys)
    selected_count = len(pool.selected_crop_keys)
    planned_requests = (
        (1 if any(item.unavailable_reason is None for item in pool.page_candidates) else 0)
        if args.mode == "a" else selected_count
    )
    return {
        "schema_version": "vision-cascade-probe.v1",
        "dry_run": args.dry_run, "mode": args.mode,
        "document_id": args.document_id, "page_number": args.page_number,
        "question": args.question,
        "candidate_count": expected_count, "selected_candidate_count": selected_count,
        "truncated_by_limit": selected_count < expected_count,
        "page_rect_norm_ready_count": sum(
            1 for item in pool.crop_candidates if item.page_rect_norm is not None
        ),
        "independent_pairwise_nonoverlap": gate["independent_pairwise_nonoverlap"],
        "overlap_pairs": gate["overlap_pairs"],
        "planned_observation_requests": planned_requests,
        "max_api_attempts_with_one_correction": planned_requests * 2,
        "max_local_calls": args.max_local_calls,
        "pool": pool.to_dict(), "preparation": prep_trace,
    }


def _save(output: Path | None, report: dict[str, Any]) -> None:
    if output is None:
        return
    (output / "results.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )


class _RecordingClient:
    def __init__(self, inner: Any, report: dict[str, Any], output: Path | None) -> None:
        self.inner = inner
        self.report = report
        self.output = output

    def complete(self, messages, **kwargs) -> str:
        try:
            content = self.inner.complete(messages, **kwargs)
        except Exception as exc:
            self.report["api_attempts"].append({
                "status": "error", "error_type": type(exc).__name__,
            })
            _save(self.output, self.report)
            raise
        self.report["api_attempts"].append({"status": "ok", "content": content})
        _save(self.output, self.report)
        return content


def _strategy_summary(strategy: dict[str, Any]) -> dict[str, Any]:
    trace = strategy.get("trace") or {}
    observations = trace.get("observations") or []
    list_lengths = [
        len(item.get("objects") or [])
        for item in observations if isinstance(item, dict) and item.get("status") in {"observed", "uncertain"}
    ]
    gate = trace.get("gate") or trace.get("final_gate") or {}
    coverage = gate.get("coverage") if isinstance(gate, dict) else None
    if isinstance(coverage, dict):
        coverage_complete = bool(coverage.get("complete"))
    else:
        coverage_complete = strategy["decision"] == "answered"
    return {
        "decision": strategy["decision"],
        "answer_source": trace.get("answer_source"),
        "final_strategy_count": strategy.get("count"),
        "complete_count_allowed": strategy["decision"] == "answered",
        "coverage_complete": coverage_complete,
        # 模型不另报 count 字段；这里报告模型生成的对象列表长度与程序求和的区别。
        "model_object_list_lengths": list_lengths,
        "program_sum_of_observed_lists_reference": sum(list_lengths),
        "program_sum_is_complete_count": strategy["decision"] == "answered",
    }


def main(argv: Sequence[str] | None = None, *, service: Any = None, client: Any = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.page_number < 1:
        parser.error("--page-number must be positive")
    if args.limit is not None and args.limit < 0:
        parser.error("--limit must be nonnegative")
    if args.max_tokens < 128:
        parser.error("--max-tokens must be at least 128")
    if args.max_local_calls < 1:
        parser.error("--max-local-calls must be positive")
    if args.mode == "a" and args.page_root is None:
        parser.error("--mode a requires --page-root")
    if not args.dry_run and args.output is None:
        parser.error("non-dry run requires --output")
    if args.output is not None and args.output.exists():
        parser.error("--output must not already exist")
    if not args.dry_run and (client is None and (not args.base_url or not args.model)):
        parser.error("--base-url and --model (or environment variables) required for non-dry run")

    if args.output is not None:
        args.output.mkdir(parents=True, exist_ok=False)
    try:
        if service is None:
            service = _service_for_index(args.index, args.accept_quality)
        pool, evidence_rows, prep_trace = _prepare_pool(service, args)
    except (OSError, ValueError, RuntimeError) as exc:
        report = {
            "schema_version": "vision-cascade-probe.v1", "status": "error",
            "error_type": type(exc).__name__, "error": str(exc)[:300],
        }
        _save(args.output, report)
        print(json.dumps(report, ensure_ascii=False), flush=True)
        return 1

    report = _plan_report(args, pool, prep_trace)
    report["authorized_evidence_ids"] = sorted({row["evidence_id"] for row in evidence_rows})
    if args.dry_run:
        report["status"] = "dry_run"
        _save(args.output, report)
        print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
        return 0

    report["api_attempts"] = []
    _save(args.output, report)
    inner_client = client or OpenAICompatibleChatClient(
        base_url=args.base_url, model=args.model, api_key_env=args.api_key_env,
        timeout=args.timeout, require_api_key=True,
    )
    recording_client = _RecordingClient(inner_client, report, args.output)
    budget = ModelCallBudget(max_calls=args.max_model_calls, max_tokens=args.max_model_tokens)
    allowed_ids = set(report["authorized_evidence_ids"])
    response_format = not args.without_response_format
    try:
        if args.mode == "a":
            page_candidates = [
                item for item in pool.page_candidates if item.unavailable_reason is None
            ]
            if not page_candidates:
                raise ValueError("probe_whole_page_image_unavailable")
            strategy = run_mode_a(
                recording_client, question=args.question, page_candidate=page_candidates[0],
                budget=budget, allowed_evidence_ids=allowed_ids,
                max_local_calls=args.max_local_calls, max_tokens=args.max_tokens,
                response_format=response_format,
            )
        else:
            strategy = run_mode_b(
                recording_client, question=args.question, pool=pool, budget=budget,
                allowed_evidence_ids=allowed_ids, max_local_calls=args.max_local_calls,
                max_tokens=args.max_tokens, response_format=response_format,
            )
        report["status"] = "completed"
        report["strategy"] = strategy
        report["summary"] = _strategy_summary(strategy)
        report["model_budget"] = budget.snapshot()
        _save(args.output, report)
        print(json.dumps({
            "status": report["status"], "summary": report["summary"],
            "results": str(args.output / "results.json"),
        }, ensure_ascii=False), flush=True)
        return 0
    except (ValueError, RuntimeError, OSError) as exc:
        report["status"] = "error"
        report["error_type"] = type(exc).__name__
        report["error"] = str(exc)[:300]
        report["model_budget"] = budget.snapshot()
        _save(args.output, report)
        print(json.dumps({"status": "error", "error_type": report["error_type"]}, ensure_ascii=False), flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
