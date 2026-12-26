#!/usr/bin/env python3
"""按 MMLongBench-Doc 官方协议（抽取器 -> 官方 eval_score）给已有 runs.jsonl 评分。

两种用法：
1. 离线纯重算（0 API、不校验密钥）：
   .venv/Scripts/python.exe scripts/eval/score_official_mmlong.py \
     --tasks outputs/eval/mmlong-exp-116/tasks.jsonl \
     --runs outputs/eval/mmlong-v3-full116-run-v1/runs.jsonl \
     --output-dir <新目录> --rescore-from <已有 extracted.jsonl>
2. 在线抽取后评分（会调用抽取模型 API，产生费用）：
   .venv/Scripts/python.exe scripts/eval/score_official_mmlong.py \
     --tasks outputs/eval/mmlong-exp-116/tasks.jsonl \
     --runs outputs/eval/mmlong-v3-full116-run-v1/runs.jsonl \
     --output-dir <新目录> --base-url https://api.deepseek.com/v1 --model deepseek-flash
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from evaluation.io import (  # noqa: E402
    prepare_empty_output_directory,
    read_json,
    read_jsonl,
    sha256_file,
    write_json,
    write_jsonl,
)
from evaluation.official_mmlong import (  # noqa: E402
    aggregate_official_scores,
    align_upstream_samples,
    build_official_extraction_cache,
    load_official_scorer,
    run_official_extraction,
    score_official_extractions,
)


def _write_human_readable_summary(path: Path, summary: dict, meta: dict) -> None:
    lines = [
        f"Extractor model: {meta['extractor_model']} | official default gpt-4o: {meta['extractor_is_official_default_gpt4o']}",
        f"Official-style Overall Acc (mean score, incl. ANLS partial): {summary['overall_acc']}",
        f"Official-style Overall F1: {summary['overall_f1']}",
        f"Strict full-score rate (score==1.0): {summary['overall_strict_full_score_rate']}",
        f"Official recall component (answerable mean score): {summary['official_recall_component']} | "
        f"precision component: {summary['official_precision_component']} | "
        f"pred == 'Not answerable' count: {summary['pred_not_answerable_count']}",
        "-----------------------",
        f"Single-page | {summary['single_page']}",
        f"Cross-page | {summary['cross_page']}",
        f"Unanswerable | {summary['unanswerable']}",
        "-----------------------",
    ]
    for key, val in summary.get("evidence_sources", {}).items():
        lines.append(f"Evidence Sources: {key} | {val}")
    lines.append("-----------------------")
    for key, val in summary.get("document_types", {}).items():
        lines.append(f"Document Type: {key} | {val}")
    lines.append("-----------------------")
    for key, val in summary.get("answer_formats", {}).items():
        lines.append(f"Answer Format: {key} | {val}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tasks", type=Path, required=True, help="标准化 tasks.jsonl")
    parser.add_argument("--runs", type=Path, required=True, help="eval-run.v1 runs.jsonl")
    parser.add_argument("--output-dir", type=Path, required=True, help="输出目录（--resume 时可复用已有目录）")
    parser.add_argument("--task-manifest", type=Path, help="可选 manifest.json，校验冻结任务哈希")
    parser.add_argument("--samples", type=Path, default=Path("datasets/MMLongBench-Doc/data/samples.json"))
    parser.add_argument("--official-eval-dir", type=Path, default=Path("datasets/MMLongBench-Doc/eval"))
    parser.add_argument("--resume", action="store_true", help="复用输出目录中同 cache_key 的成功抽取结果")
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--rescore-from", type=Path, help="纯离线重算：直接读取已有 extracted.jsonl，不调用 API")
    parser.add_argument("--base-url", default=os.environ.get("XIAORAG_LLM_BASE_URL"))
    parser.add_argument("--model", default=os.environ.get("XIAORAG_LLM_MODEL"))
    parser.add_argument("--api-key-env", default="XIAORAG_LLM_API_KEY")
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--extractor-max-tokens", type=int, default=256, help="官方默认 256")
    parser.add_argument("--no-disable-thinking", action="store_true", help="默认关思考以保证短抽取稳定且便宜")
    parser.add_argument(
        "--disable-thinking-style", choices=("auto", "deepseek", "qwen", "none"), default="auto",
        help="关思考字段风格；auto 只对已知端点发厂商专有字段，未知端点不发（避免被 400 拒收）",
    )
    args = parser.parse_args()

    try:
        tasks_hash = sha256_file(args.tasks)
        if args.task_manifest:
            manifest = read_json(args.task_manifest)
            if manifest.get("schema_version") != "eval-task-set-manifest.v1":
                raise ValueError("unsupported_eval_task_set_manifest")
            if manifest.get("task_set_sha256") != tasks_hash:
                raise ValueError("frozen_task_set_sha256_mismatch")

        tasks = read_jsonl(args.tasks)
        upstream_samples = json.loads(args.samples.read_text(encoding="utf-8"))
        upstream_by_task_id = align_upstream_samples(tasks, upstream_samples)
        scorer = load_official_scorer(args.official_eval_dir / "eval_score.py")

        thinking_style: str | None = None
        if args.rescore_from:
            prepare_empty_output_directory(args.output_dir)
            extraction_rows = read_jsonl(args.rescore_from)
            extraction_summary = {
                "mode": "offline_rescore_only",
                "rescore_source": str(args.rescore_from),
                "extractor_model": "see rescore_source",
                "extractor_is_official_default_gpt4o": False,
            }
        else:
            if not args.base_url or not args.model:
                parser.error("online extraction requires --base-url and --model (or env XIAORAG_LLM_BASE_URL/XIAORAG_LLM_MODEL)")
            if not os.environ.get(args.api_key_env):
                parser.error(f"required_api_key_environment_variable_missing:{args.api_key_env}")

            runs = read_jsonl(args.runs)
            prompt_path = args.official_eval_dir / "prompt_for_answer_extraction.md"
            prompt_text = prompt_path.read_text(encoding="utf-8")
            disable_thinking = not args.no_disable_thinking

            if args.resume:
                if args.output_dir.exists() and not args.output_dir.is_dir():
                    raise ValueError("eval_output_path_requires_directory")
                args.output_dir.mkdir(parents=True, exist_ok=True)
                existing_path = args.output_dir / "extracted.jsonl"
                existing_rows = read_jsonl(existing_path) if existing_path.exists() else []
            else:
                prepare_empty_output_directory(args.output_dir)
                existing_rows = []

            # 逐题原子落盘保护：预置旧缓存行，每处理一题就更新并整体原子重写，崩溃也不丢已付费抽取
            task_order = [str(t["task_id"]) for t in tasks]
            persisted_by_id = {
                str(r["task_id"]): r for r in existing_rows
                if isinstance(r, dict) and isinstance(r.get("task_id"), str)
            }
            extracted_path = args.output_dir / "extracted.jsonl"

            def _persist_row(row: dict) -> None:
                persisted_by_id[str(row["task_id"])] = row
                write_jsonl(
                    extracted_path,
                    [persisted_by_id[tid] for tid in task_order if tid in persisted_by_id],
                )

            from online import OpenAICompatibleChatClient
            client = OpenAICompatibleChatClient(
                base_url=args.base_url,
                model=args.model,
                api_key_env=args.api_key_env,
                timeout=args.timeout,
                require_api_key=True,
                disable_thinking=disable_thinking,
                disable_thinking_style=args.disable_thinking_style,
            )
            thinking_style = client.resolved_thinking_style
            extraction_rows, extraction_summary = run_official_extraction(
                tasks, runs, upstream_by_task_id,
                client=client, extractor_model=args.model, base_url=args.base_url,
                prompt_text=prompt_text, max_tokens=args.extractor_max_tokens,
                disable_thinking=disable_thinking,
                cache=build_official_extraction_cache(existing_rows),
                allow_partial=args.allow_partial,
                on_row=_persist_row,
                max_api_calls=max(200, len(tasks) * 2),
            )
            write_jsonl(extracted_path, extraction_rows)

        scored_rows, official_summary = score_official_extractions(
            tasks, extraction_rows, upstream_by_task_id, scorer,
            allow_partial=True,
        )
        write_jsonl(args.output_dir / "official_scores.jsonl", scored_rows)
        meta = {
            **extraction_summary,
            "task_set_sha256": tasks_hash,
            "runs_sha256": sha256_file(args.runs),
            "official_eval_code": str(args.official_eval_dir / "eval_score.py"),
            # 评分侧固定 allow_partial=True（抽取失败按 0 分入分母，与官方一致）；
            # --allow-partial 只作用于抽取阶段。分开记录，避免元数据与实际口径不符。
            "extraction_allow_partial": bool(args.allow_partial),
            "scoring_allow_partial": True,
            "disable_thinking": not args.no_disable_thinking,
            "disable_thinking_style": thinking_style,
        }
        write_json(args.output_dir / "official_summary.json", {**official_summary, "protocol_meta": meta})
        _write_human_readable_summary(args.output_dir / "summary.txt", official_summary, meta)

        print(json.dumps({
            "questions": official_summary["question_number"],
            "overall_acc": round(official_summary["overall_acc"], 4),
            "overall_f1": round(official_summary["overall_f1"], 4),
            "strict_full_score_rate": round(official_summary["overall_strict_full_score_rate"], 4),
            "sin_acc": round(official_summary["single_page"]["accuracy"], 4),
            "mul_acc": round(official_summary["cross_page"]["accuracy"], 4),
            "una_acc": round(official_summary["unanswerable"]["accuracy"], 4),
            "scored_status_counts": official_summary["scored_status_counts"],
            "extractor_model": meta["extractor_model"],
            "extractor_is_official_default_gpt4o": meta["extractor_is_official_default_gpt4o"],
            "api_calls_this_run": meta.get("api_calls_this_run", 0),
            "tokens_used_this_run": meta.get("tokens_used_this_run", 0),
        }, ensure_ascii=False))
        return 0
    except (ValueError, RuntimeError, OSError, KeyError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
