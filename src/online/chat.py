"""固定双 LLM 职责的受控自适应对话编排，不是开放 Agent 主循环。"""
from __future__ import annotations

from typing import Any, Mapping

from .answering import EvidenceAnswerer
from .context_views import evidence_prompt_view
from .conversation import ConversationSession, principal_scope_hash
from .model_client import ModelBudgetExceeded, ModelCallBudget
from .query_cleaning import (
    QUERY_CLEANING_SCHEMA,
    QueryRejectedError,
    sanitize_user_query,
)
from .planner import (
    EvidenceReviewer,
    PlanGuardrails,
    QueryPlanner,
    plan_from_review,
    plan_signature,
    query_signature,
    retrieval_call_upper_bound,
)
from .service import EvidenceTaskService


CHAT_TURN_RESULT_SCHEMA = "chat-turn-result.v1"


class AdaptiveChatEngine:
    def __init__(
        self, *, service: EvidenceTaskService, principals: set[str],
        planner: QueryPlanner, reviewer: EvidenceReviewer, answerer: EvidenceAnswerer,
        guardrails: PlanGuardrails, max_replan_rounds: int = 2,
        max_search_calls: int = 24, evidence_view_chars: int = 16000,
        max_model_calls: int = 12, max_model_tokens: int = 30000,
    ) -> None:
        if not principals:
            # 仍允许构造后返回 forbidden 的底层服务；对话层不提供无身份检索。
            raise ValueError("adaptive_chat_requires_at_least_one_runtime_principal")
        if type(max_replan_rounds) is not int or not 0 <= max_replan_rounds <= 2:
            raise ValueError("chat_max_replan_rounds_must_be_0_1_or_2")
        if type(max_search_calls) is not int or max_search_calls < 1:
            raise ValueError("chat_max_search_calls_must_be_positive_integer")
        if type(evidence_view_chars) is not int or evidence_view_chars < 1:
            raise ValueError("chat_evidence_view_chars_must_be_positive_integer")
        self.service = service
        self.principals = set(principals)
        self.planner = planner
        self.reviewer = reviewer
        self.answerer = answerer
        self.guardrails = guardrails
        self.max_replan_rounds = max_replan_rounds
        self.max_search_calls = max_search_calls
        self.evidence_view_chars = evidence_view_chars
        self.max_model_calls = max_model_calls
        self.max_model_tokens = max_model_tokens

    def _budget(self) -> ModelCallBudget:
        return ModelCallBudget(max_calls=self.max_model_calls, max_tokens=self.max_model_tokens)

    @staticmethod
    def _search_count(context: Mapping[str, Any]) -> int:
        return sum(
            len(group.get("search_attempts") or [])
            for group in context.get("evidence_groups") or []
        )

    @staticmethod
    def _known_evidence_ids(contexts: list[Mapping[str, Any]]) -> set[str]:
        return {
            row["evidence_id"] for context in contexts
            for row in context.get("evidence") or []
            if isinstance(row.get("evidence_id"), str)
        }

    @staticmethod
    def _retryable_model_response_error(exc: BaseException) -> bool:
        """模型空响应／推理截断属瞬时失败：缩小证据视图重试一次，不让整轮直接降级。"""
        message = str(exc).casefold()
        return "chat_model_response_content_empty" in message or "finish_reason='length'" in message

    @staticmethod
    def _gap_text(contexts: list[Mapping[str, Any]]) -> str:
        if not contexts:
            return "尚未形成可执行证据计划。"
        gaps = contexts[-1].get("gaps") or []
        if not gaps:
            return "当前证据仍不足以支持完整结论。"
        descriptions = [
            f"{gap.get('group_id')}: {gap.get('reason')}" for gap in gaps[:5]
        ]
        return "；".join(descriptions)

    def _base_result(
        self, question: str, plans: list[dict[str, Any]], contexts: list[dict[str, Any]],
        reviews: list[dict[str, Any]], budget: ModelCallBudget,
    ) -> dict[str, Any]:
        return {
            "schema_version": CHAT_TURN_RESULT_SCHEMA,
            "question": question,
            "evidence_source": getattr(self.service, "evidence_source", "knowledge_units"),
            "status": "insufficient",
            "answer": "",
            "stop_reason": "not_started",
            "plans": plans,
            "task_contexts": contexts,
            "reviews": reviews,
            "evidence_ids": [],
            "search_call_count": sum(self._search_count(context) for context in contexts),
            "model_usage": budget.snapshot(),
        }

    def run_turn(
        self, question: str, history: Mapping[str, Any], *, budget: ModelCallBudget | None = None,
    ) -> dict[str, Any]:
        if not isinstance(question, str) or not question.strip():
            raise ValueError("chat_question_requires_nonempty_string")
        budget = budget or self._budget()
        plans: list[dict[str, Any]] = []
        contexts: list[dict[str, Any]] = []
        reviews: list[dict[str, Any]] = []
        result = self._base_result(question.strip(), plans, contexts, reviews, budget)
        try:
            cleaning = sanitize_user_query(question, name="chat_question")
        except QueryRejectedError as exc:
            # 被拒绝的问题不进入规划与检索，也不消耗模型预算。
            result.update({
                "status": "rejected", "stop_reason": "query_rejected",
                "answer": "本轮问题未通过清洗或安全检查，未执行检索。",
                "error": exc.code,
                "query_cleaning": {
                    "schema_version": QUERY_CLEANING_SCHEMA, "normalized": "",
                    "injection_codes": [exc.code],
                },
                "model_usage": budget.snapshot(),
            })
            return result
        question = cleaning["normalized"]
        result["question"] = question
        result["query_cleaning"] = cleaning
        try:
            next_plan = self.planner.plan(question, history, budget=budget)
        except (ValueError, RuntimeError) as exc:
            result.update({
                "status": "error", "answer": "本轮问题规划失败，请调整问题或检查模型配置。",
                "stop_reason": "planner_error", "error": str(exc),
                "model_usage": budget.snapshot(),
            })
            return result

        seen_plans: set[str] = set()
        seen_queries: set[tuple[str, tuple[str, ...]]] = set()
        search_used = 0
        stop_reason = "replan_budget_exhausted"
        latest_review: dict[str, Any] | None = None
        degraded_from: str | None = None
        view_chars = self.evidence_view_chars
        seen_rounds: set[tuple] = set()
        pending_open: list[dict] = []
        opened_evidence_ids: set[str] = set()

        for outer_round in range(self.max_replan_rounds + 1):
            try:
                if latest_review is not None:
                    next_plan = self.guardrails.constrain(
                        plan_from_review(latest_review, question)
                    )
            except (ValueError, RuntimeError) as exc:
                stop_reason = "replan_contract_error"
                degraded_from = stop_reason
                result["error"] = str(exc)
                break

            signature = plan_signature(next_plan)
            queries = query_signature(next_plan)
            round_key = (
                signature,
                tuple(sorted(str(row.get("evidence_id") or "") for row in pending_open)),
            )
            if round_key in seen_rounds or (
                not pending_open
                and (signature in seen_plans or (seen_queries and not queries - seen_queries))
            ):
                stop_reason = "repeated_plan_or_queries"
                break
            upper_bound = retrieval_call_upper_bound(
                next_plan,
                allow_source_fallback=bool(getattr(self.service, "routing_allow_fallback", True)),
                allow_scope_fallback=bool(
                    getattr(self.service, "routing_chapter_scope_fallback", True)
                ),
            )
            if search_used + upper_bound > self.max_search_calls:
                stop_reason = "search_call_budget_exhausted"
                break

            # 只有通过运行时门禁的计划才进入检索；身份不来自任何模型输出。
            plans.append(next_plan)
            seen_plans.add(signature)
            seen_queries.update(queries)
            seen_rounds.add(round_key)
            before_ids = self._known_evidence_ids(contexts)
            if pending_open:
                # 复核器点名打开的图块正文：不过 BM25，直接注入下一轮上下文。
                context = self.service.build_task_context(
                    next_plan, principals=self.principals, open_evidence=pending_open,
                )
                pending_open = []
            else:
                context = self.service.build_task_context(next_plan, principals=self.principals)
            contexts.append(context)
            search_used += self._search_count(context)
            if search_used > self.max_search_calls:
                raise RuntimeError("internal_search_call_budget_accounting_mismatch")
            result["search_call_count"] = search_used

            if context["status"] == "forbidden":
                stop_reason = "forbidden"
                break

            evidence_view = evidence_prompt_view(contexts, max_chars=view_chars)
            try:
                review = self.reviewer.review(
                    question, contexts, evidence_view, reviews, budget=budget,
                )
            except (ValueError, RuntimeError) as exc:
                if not self._retryable_model_response_error(exc):
                    stop_reason = "reviewer_error"
                    degraded_from = stop_reason
                    result["error"] = str(exc)
                    break
                # 证据视图过大导致复核模型返回空内容／截断：减半后重试一次。
                view_chars = max(1, view_chars // 2)
                retry_view = evidence_prompt_view(contexts, max_chars=view_chars)
                result["reviewer_retry_count"] = 1
                try:
                    review = self.reviewer.review(
                        question, contexts, retry_view, reviews, budget=budget,
                    )
                    evidence_view = retry_view
                except (ValueError, RuntimeError) as retry_exc:
                    stop_reason = "reviewer_error"
                    degraded_from = stop_reason
                    result["error"] = str(retry_exc)
                    break
            reviews.append(review)
            latest_review = review

            if review["status"] == "ready":
                # 模型不能用 ready 凭空绕过空证据门禁。
                if not evidence_view["evidence"]:
                    stop_reason = "ready_rejected_without_evidence"
                else:
                    stop_reason = "ready"
                break
            if review["status"] == "clarify":
                stop_reason = "clarification_required"
                break
            if review["status"] == "impossible":
                stop_reason = "reviewer_impossible"
                break

            # 复核器可以点名打开当前视图里只给了资产清单、正文未进证据的图块。
            known_rows = {
                row["evidence_id"]: row
                for context in contexts
                for row in (context.get("evidence") or [])
                if isinstance(row, dict) and isinstance(row.get("evidence_id"), str)
            }
            for evidence_id in review.get("open_evidence_ids") or []:
                if evidence_id in opened_evidence_ids or evidence_id not in known_rows:
                    continue
                opened_evidence_ids.add(evidence_id)
                pending_open.append(known_rows[evidence_id])

            after_ids = self._known_evidence_ids(contexts)
            if before_ids == after_ids and not pending_open:
                stop_reason = "no_new_evidence_progress"
                break
            if outer_round == self.max_replan_rounds:
                stop_reason = "replan_budget_exhausted"
                break

        evidence_view = evidence_prompt_view(contexts, max_chars=view_chars)
        # 复核器选了给回答器看的 evidence 子集时，回答器只看这些；未给出或全无效则维持全量视图。
        if latest_review is not None and latest_review.get("status") == "ready":
            visible_ids = {row["evidence_id"] for row in evidence_view["evidence"]}
            selected_ids = [
                item for item in (latest_review.get("answer_evidence_ids") or [])
                if isinstance(item, str) and item in visible_ids
            ]
            if selected_ids:
                evidence_view = evidence_prompt_view(
                    contexts, max_chars=view_chars, only_ids=selected_ids,
                )
        result.update({
            "stop_reason": stop_reason,
            "model_usage": budget.snapshot(),
        })
        if stop_reason == "clarification_required" and latest_review is not None:
            result.update({
                "status": "clarify", "answer": latest_review["clarification"],
                "model_usage": budget.snapshot(),
            })
            return result
        if stop_reason == "forbidden":
            result.update({
                "status": "forbidden", "answer": "当前调用方没有可用于回答的授权证据。",
            })
            return result
        if not evidence_view["evidence"]:
            result.update({
                "status": "insufficient",
                "answer": "当前文档证据不足，不能形成可靠结论。" + self._gap_text(contexts),
                "model_usage": budget.snapshot(),
            })
            return result

        answer_mode = "answered" if stop_reason == "ready" else "partial"
        answer: dict[str, Any] | None = None
        answer_error: Exception | None = None
        try:
            answer = self.answerer.answer(
                question, evidence_view, answer_mode=answer_mode,
                gaps=contexts[-1].get("gaps") or [], budget=budget,
            )
        except (ValueError, RuntimeError) as exc:
            if not self._retryable_model_response_error(exc):
                answer_error = exc
            else:
                # 与 reviewer 相同：模型把 token 预算耗在推理上导致正文为空／截断时，
                # 减半证据视图重试一次，避免整题退化成 run_error。
                view_chars = max(1, view_chars // 2)
                evidence_view = evidence_prompt_view(contexts, max_chars=view_chars)
                result["answer_retry_count"] = 1
                try:
                    answer = self.answerer.answer(
                        question, evidence_view, answer_mode=answer_mode,
                        gaps=contexts[-1].get("gaps") or [], budget=budget,
                    )
                except (ValueError, RuntimeError) as retry_exc:
                    answer_error = retry_exc
        if answer is not None:
            try:
                if answer["status"] != answer_mode:
                    raise ValueError("chat_answer_status_does_not_match_runtime_mode")
                result.update({
                    "status": answer["status"], "answer": answer["answer"],
                    "evidence_ids": answer["evidence_ids"],
                })
                if degraded_from is not None:
                    # 循环降级（重规划契约/裁判失败）但仍产出答案：调用方可据此按答案评分。
                    result["degraded_from"] = degraded_from
            except (ValueError, RuntimeError) as exc:
                answer_error = exc
        if answer_error is not None:
            result.update({
                "status": "partial",
                "answer": (
                    "已获取部分相关证据，但本轮回答生成或引用校验失败，不能把证据直接改写为确定结论。"
                ),
                "evidence_ids": [],
                "error": str(answer_error),
            })
        result["model_usage"] = budget.snapshot()
        return result

    def run_session_turn(
        self, session: ConversationSession, question: str,
    ) -> dict[str, Any]:
        if session.index_id != self.service.index_id:
            raise ValueError("conversation_session_index_does_not_match_chat_engine")
        if session.scope_hash != principal_scope_hash(self.principals):
            raise ValueError("conversation_session_principal_scope_does_not_match_chat_engine")
        budget = self._budget()
        result = self.run_turn(question, session.history_view(), budget=budget)
        session.append_turn(question, result)
        try:
            summarized = session.maybe_summarize(self.planner.client, budget=budget)
            result["summary_status"] = "updated" if summarized else "not_needed"
        except (ValueError, RuntimeError) as exc:
            # 摘要失败不推翻已完成的回答；完整原始轮次仍保留在本地，下轮可重试。
            result["summary_status"] = "deferred"
            result["summary_error"] = str(exc)
        result["model_usage"] = budget.snapshot()
        result["session_id"] = session.session_id
        return result
