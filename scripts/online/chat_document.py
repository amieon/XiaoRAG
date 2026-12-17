#!/usr/bin/env python3
"""受控多轮文档对话：规划、证据复核、有限重规划、引用回答与本地会话。"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from feedback import (
    append_jsonl,
    build_issue,
    context_from_turn,
    issues_from_turn,
    scope_from_turn,
)
from hybrid_retrieval.hybrid import PgvectorHybridSession
from hybrid_retrieval.reranking import CrossEncoderReranker
from online import (
    AdaptiveChatEngine,
    ConversationSession,
    EvidenceAnswerer,
    EvidenceReviewer,
    EvidenceTaskService,
    OpenAICompatibleChatClient,
    PlanGuardrails,
    QueryPlanner,
    fingerprint_index,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True, help="本地 hybrid-retrieval-index.v1 目录")
    parser.add_argument("--schema", required=True, help="已导入的 pgvector schema")
    parser.add_argument(
        "--evidence-source", choices=("knowledge_units", "facts", "routed"), default="knowledge_units",
        help="互斥实验证据源；必须与本地索引及 pgvector 清单类型一致",
    )
    parser.add_argument("--base-url", default=os.environ.get("XIAORAG_LLM_BASE_URL"), help="OpenAI 兼容 /v1 地址")
    parser.add_argument("--model", default=os.environ.get("XIAORAG_LLM_MODEL"), help="规划／复核／回答共用模型名")
    parser.add_argument("--api-key-env", default="XIAORAG_LLM_API_KEY", help="只指定 API key 的环境变量名")
    parser.add_argument("--allow-no-api-key", action="store_true", help="显式允许无认证的本地开发服务")
    parser.add_argument("--without-response-format", action="store_true", help="服务不支持 JSON mode 时关闭该请求字段")
    parser.add_argument("--disable-thinking", action="store_true", help="向兼容 Qwen 服务发送关闭思考字段")
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument(
        "--principal", action="append", required=True,
        help="可信调用方身份，可重复；对话层不允许无身份检索",
    )
    parser.add_argument("--document-id", action="append", default=[], help="运行时允许的文档范围，可重复")
    parser.add_argument(
        "--accept-quality", action="append", choices=("pass", "review", "unknown"),
        help="可接受质量状态，可重复；默认仅 pass，fail 永不接受",
    )
    parser.add_argument("--session-dir", type=Path, default=Path("var/chat-sessions"))
    parser.add_argument("--session-id", help="恢复已有会话；索引和权限范围必须完全一致")
    parser.add_argument("--recent-turns", type=int, default=6)
    parser.add_argument("--history-chars", type=int, default=7000)
    parser.add_argument("--summary-chars", type=int, default=1800)
    parser.add_argument("--max-replan-rounds", type=int, choices=(0, 1, 2), default=2)
    parser.add_argument("--max-search-calls", type=int, default=24, help="每个用户问题的实际检索调用硬上限")
    parser.add_argument("--max-model-calls", type=int, default=12, help="含纠错与摘要在内的每轮模型调用上限")
    parser.add_argument("--max-model-tokens", type=int, default=30000, help="每轮估算／上报 token 预算")
    parser.add_argument("--evidence-view-chars", type=int, default=16000)
    parser.add_argument("--max-groups", type=int, default=8)
    parser.add_argument("--max-top-k", type=int, default=20)
    parser.add_argument("--max-candidate-k", type=int, default=200)
    parser.add_argument("--max-context-budget-chars", type=int, default=12000)
    parser.add_argument("--max-refill-rounds", type=int, choices=(0, 1, 2), default=2)
    parser.add_argument("--planner-max-tokens", type=int, default=2400)
    parser.add_argument("--reviewer-max-tokens", type=int, default=2400)
    parser.add_argument("--answer-max-tokens", type=int, default=3200)
    parser.add_argument("--rerank-model", help="可选本地或已缓存 Cross-Encoder")
    parser.add_argument("--rerank-k", type=int, default=30)
    parser.add_argument("--rerank-batch-size", type=int, default=8)
    parser.add_argument("--rerank-max-length", type=int, default=512)
    parser.add_argument("--allow-reranker-download", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--dsn-env", default="PGVECTOR_DSN", help="只指定环境变量名，不在命令行传 DSN")
    parser.add_argument(
        "--facts-index", type=Path,
        help="routed 模式下的事实索引目录；--index 始终是知识单元索引",
    )
    parser.add_argument("--facts-schema", help="routed 模式下事实索引的 pgvector schema")
    parser.add_argument(
        "--routing-mode", choices=("routed", "always_units", "always_facts", "random"),
        default="routed", help="routed 模式的路由策略；消融实验用",
    )
    parser.add_argument(
        "--no-fallback", action="store_true", help="routed 模式关闭跨源回退",
    )
    parser.add_argument("--routing-seed", type=int, default=0, help="random 路由的固定种子")
    parser.add_argument(
        "--feedback-dir", type=Path, default=Path("var/feedback"),
        help="问题单与审核决策的存放目录",
    )
    parser.add_argument("--reporter", default="user", help="问题单报告人标识")
    parser.add_argument(
        "--collect-issues", action="store_true",
        help="每轮自动把缺口与冲突写成问题单草稿（默认只在 --feedback 模式下记录）",
    )
    parser.add_argument("--trace", action="store_true", help="每轮打印停止原因、预算和证据 ID，不打印凭证")
    return parser


def _session_options(args: argparse.Namespace) -> dict:
    return {
        "recent_turns": args.recent_turns,
        "history_chars": args.history_chars,
        "summary_chars": args.summary_chars,
    }


def _new_session(args: argparse.Namespace, index_id: str) -> ConversationSession:
    return ConversationSession.create(
        args.session_dir, index_id=index_id, principals=set(args.principal),
        **_session_options(args),
    )


def _trace(result: dict) -> None:
    view = {
        "session_id": result.get("session_id"),
        "evidence_source": result.get("evidence_source"),
        "status": result.get("status"),
        "stop_reason": result.get("stop_reason"),
        "search_call_count": result.get("search_call_count"),
        "model_usage": result.get("model_usage"),
        "evidence_ids": result.get("evidence_ids") or [],
        "summary_status": result.get("summary_status"),
        "task_ids": [row.get("task_id") for row in result.get("task_contexts") or []],
        "error": result.get("error"),
        "summary_error": result.get("summary_error"),
    }
    print("trace> " + json.dumps(view, ensure_ascii=False, allow_nan=False))


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if not args.base_url:
        parser.error("--base_url_or_XIAORAG_LLM_BASE_URL_required")
    if not args.model:
        parser.error("--model_or_XIAORAG_LLM_MODEL_required")
    dsn = os.environ.get(args.dsn_env, "")
    if not dsn:
        parser.error(f"{args.dsn_env}_required")
    try:
        index_id = fingerprint_index(args.index)
        retrieval = PgvectorHybridSession(
            args.index, dsn=dsn, schema=args.schema,
            device=args.device, batch_size=args.batch_size,
        )
        session_arg = retrieval
        if args.evidence_source == "routed":
            if not args.facts_index or not args.facts_schema:
                parser.error("routed_requires_--facts-index_and_--facts-schema")
            facts_retrieval = PgvectorHybridSession(
                args.facts_index, dsn=dsn, schema=args.facts_schema,
                device=args.device, batch_size=args.batch_size,
            )
            session_arg = {"knowledge_units": retrieval, "facts": facts_retrieval}
            index_id = f"{index_id}+{fingerprint_index(args.facts_index)}"
        reranker = None
        if args.rerank_model:
            reranker = CrossEncoderReranker(
                args.rerank_model, device=args.device,
                batch_size=args.rerank_batch_size, max_length=args.rerank_max_length,
                allow_download=args.allow_reranker_download,
            )
        service = EvidenceTaskService(
            session_arg, index_id=index_id, reranker=reranker, rerank_k=args.rerank_k,
            accepted_quality_statuses=args.accept_quality or ("pass",),
            evidence_source=args.evidence_source,
            routing={
                "mode": args.routing_mode, "allow_fallback": not args.no_fallback,
                "random_seed": args.routing_seed,
            },
        )
        client = OpenAICompatibleChatClient(
            base_url=args.base_url, model=args.model, api_key_env=args.api_key_env,
            timeout=args.timeout, require_api_key=not args.allow_no_api_key,
            disable_thinking=args.disable_thinking,
        )
        response_format = not args.without_response_format
        guardrails = PlanGuardrails(
            max_groups=args.max_groups, max_top_k=args.max_top_k,
            max_candidate_k=args.max_candidate_k,
            max_context_budget_chars=args.max_context_budget_chars,
            max_refill_rounds=args.max_refill_rounds,
            allowed_document_ids=tuple(args.document_id),
        )
        planner = QueryPlanner(
            client, guardrails=guardrails, max_tokens=args.planner_max_tokens,
            response_format=response_format,
        )
        engine = AdaptiveChatEngine(
            service=service, principals=set(args.principal), planner=planner,
            reviewer=EvidenceReviewer(
                client, max_tokens=args.reviewer_max_tokens, response_format=response_format,
                guardrails=guardrails,
            ),
            answerer=EvidenceAnswerer(
                client, max_tokens=args.answer_max_tokens, response_format=response_format,
            ),
            guardrails=guardrails, max_replan_rounds=args.max_replan_rounds,
            max_search_calls=args.max_search_calls,
            evidence_view_chars=args.evidence_view_chars,
            max_model_calls=args.max_model_calls, max_model_tokens=args.max_model_tokens,
        )
        if args.session_id:
            session = ConversationSession.load(
                args.session_dir, args.session_id, index_id=index_id,
                principals=set(args.principal), **_session_options(args),
            )
        else:
            session = _new_session(args, index_id)
    except (ValueError, RuntimeError, OSError, KeyError) as exc:
        parser.error(str(exc))
        return 2

    print(f"会话 {session.session_id}；输入 q／quit／exit 退出，输入 /new 新建会话。")
    print("输入 --feedback 进入反馈模式，为上一轮结果填写问题单。")
    last_result: dict | None = None
    while True:
        try:
            question = input("你> ").strip()
        except EOFError:
            print()
            break
        except KeyboardInterrupt:
            print("\n已退出。")
            break
        if not question:
            continue
        if question.casefold() in {"q", "quit", "exit"}:
            break
        if question == "/new":
            try:
                session = _new_session(args, index_id)
                print(f"已新建会话 {session.session_id}")
            except (ValueError, RuntimeError, OSError) as exc:
                print(f"新建会话失败：{exc}")
            continue
        if question.startswith("--feedback"):
            # 反馈是旁路采集：不影响任何一轮回答，只把上一轮的证据上下文写成问题单。
            if last_result is None:
                print("还没有可反馈的轮次。")
                continue
            try:
                summary = question[len("--feedback"):].strip() or input("问题描述> ").strip()
                why = input("为什么需要修改（可留空）> ").strip() or "用户反馈本轮结果需要修正"
                category = input(
                    "类别 page_quality/table_structure/unit_boundary/fact_extraction/"
                    "index/retrieval_eval/permission/other（默认 other）> "
                ).strip() or "other"
                kind = input("类型 answer/retrieval/gap/conflict/other（默认 answer）> ").strip() or "answer"
                issue = build_issue(
                    kind=kind, category=category, summary=summary, why=why,
                    reporter_id=args.reporter, scope=scope_from_turn(last_result),
                    context=context_from_turn(last_result),
                )
                appended = append_jsonl(
                    args.feedback_dir / "issues.jsonl", [issue], key="issue_id",
                )
                print(f"已记录问题单 {issue['issue_id']}（新增 {appended} 条）")
            except (ValueError, OSError, EOFError, KeyboardInterrupt) as exc:
                print(f"反馈记录失败：{exc}")
            continue
        try:
            result = engine.run_session_turn(session, question)
        except (ValueError, RuntimeError, OSError) as exc:
            # 单轮失败不删除会话，也不破坏后续输入；旧证据不会直接用于下一轮回答。
            print(f"本轮失败：{exc}")
            continue
        last_result = result
        if args.collect_issues:
            try:
                collected = issues_from_turn(result, reporter_id=args.reporter)
                appended = append_jsonl(
                    args.feedback_dir / "issues.jsonl", collected, key="issue_id",
                )
                if appended:
                    print(f"已自动记录 {appended} 条问题单草稿。")
            except (ValueError, OSError) as exc:
                print(f"问题单采集失败：{exc}")
        print("助手> " + (result.get("answer") or "本轮没有可显示的回答。"))
        if args.trace:
            _trace(result)
    print(f"会话已保存：{session.session_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
