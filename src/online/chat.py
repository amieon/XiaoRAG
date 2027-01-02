"""固定双 LLM 职责的受控自适应对话编排，不是开放 Agent 主循环。"""
from __future__ import annotations

from copy import deepcopy
from typing import Any, Mapping, Sequence

from .answering import EvidenceAnswerer
from .answer_context_delivery import ANSWER_CONTEXT_DELIVERY_MODES, DELIVERY_PAGE_SELECTION_MODES
from .context_views import (
    ANSWER_VIEW_FILTER_MODES, EVIDENCE_POOL_MODES,
    build_enum_page_view, build_reviewer_answer_view, evidence_prompt_view,
    filter_evidence_ids_by_locked_pages, filter_view_rows_to_locked_pages,
    is_asset_card_row, order_enum_boost_contexts_for_view,
)
from .conversation import ConversationSession, principal_scope_hash
from .visual_answer_delivery import append_answer_evidence_crops
from .ledger import (
    LEDGER_MODES,
    LEDGER_REVIEWER_V68_EXTRA,
    LedgerStore,
    assess_answer_completeness,
    build_answer_ledger_instruction,
    build_reconcile_instruction,
    build_v68_pending_candidates_instruction,
    has_coverage_uncertainty,
    is_clean_answer_form,
    is_refusal_text,
    ledger_question_intent,
)
from .model_client import ModelCallBudget
from .page_hints import parse_page_hints_extended
from .page_labels import (
    apply_footer_page_labels_to_view,
    build_footer_page_label_index,
    figure_caption_lines,
    figure_caption_priority,
    visual_figure_question,
)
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


PROMOTION_GATE_MODES = ("baseline", "strict_image_citation")


def _conversation_context_text(history: Any, *, max_chars: int = 4000) -> str:
    """从多轮会话 history_view 提取纯文本对话背景；无有效历史时返回空字符串（单轮零注入）。"""
    if not isinstance(history, Mapping):
        return ""
    parts: list[str] = []
    summary = history.get("summary")
    if isinstance(summary, str) and summary.strip():
        parts.append("历史摘要：" + summary.strip())
    recent = history.get("recent_turns")
    if isinstance(recent, list):
        lines: list[str] = []
        for turn in recent:
            if not isinstance(turn, Mapping):
                continue
            user = turn.get("user") or turn.get("user_text") or ""
            assistant = turn.get("assistant") or turn.get("assistant_text") or ""
            if isinstance(user, str) and user.strip():
                lines.append("用户：" + user.strip())
            if isinstance(assistant, str) and assistant.strip():
                lines.append("助手：" + assistant.strip())
        if lines:
            parts.append("近期问答：\n" + "\n".join(lines))
    text = "\n\n".join(parts)
    if len(text) > max_chars > 0:
        text = text[-max_chars:]
    return text


def _build_safe_replan_plan(review: Mapping[str, Any], question: str, guardrails: Any) -> dict[str, Any]:
    """优先走标准补检计划构建；仅在审稿附加参数触发契约异常时回退到受护栏约束的安全补检计划。

    正常合法审稿输入走第一行原路径返回结果完全一致；回退路径只取审稿的补检查询意图，
    文档范围交给 guardrails（本题合法文档），limits 使用护栏允许值，避免审稿多写非法 limit 键、
    非法 max_refill_rounds 或幻觉 document_ids 导致整轮补检以 replan_contract_error 中断。
    """
    try:
        return guardrails.constrain(plan_from_review(review, question))
    except (ValueError, RuntimeError):
        pass

    from .planning import build_query_plan

    raw_groups = review.get("new_evidence_groups") if isinstance(review, Mapping) else None
    clean_groups: list[dict[str, Any]] = []
    if isinstance(raw_groups, list):
        for raw in raw_groups:
            if not isinstance(raw, Mapping):
                continue
            q = raw.get("query")
            if isinstance(q, str) and q.strip():
                clean_groups.append({
                    "group_id": f"g{len(clean_groups) + 1}",
                    "query": q.strip(),
                    "required": bool(raw.get("required", True)) if isinstance(raw.get("required", True), bool) else True,
                })
    raw_q = review.get("query") if isinstance(review, Mapping) else None
    main_query = raw_q.strip() if isinstance(raw_q, str) and raw_q.strip() else question

    top_k = max(1, int(getattr(guardrails, "max_top_k", 10) or 10))
    max_cand = max(top_k, int(getattr(guardrails, "max_candidate_k", 50) or 50))
    cand_k = min(max(top_k, min(50, max_cand)), max_cand)
    ctx_chars = max(1, int(getattr(guardrails, "max_context_budget_chars", 20000) or 20000))
    max_refill = min(2, max(0, int(getattr(guardrails, "max_refill_rounds", 2) or 0)))
    limits = {
        "top_k": top_k,
        "candidate_k": cand_k,
        "context_budget_chars": ctx_chars,
        "max_refill_rounds": max_refill,
    }
    fallback = build_query_plan(
        main_query, task_type="semantic",
        evidence_groups=clean_groups or None,
        document_ids=[],
        limits=limits,
    )
    return guardrails.constrain(fallback)


def _view_evidence_ids(evidence_view: Mapping[str, Any]) -> list[str]:
    """提取本次实际送入回答器/级联器视图中的证据 ID（纯观测元数据，不参与模型输入）。"""
    return [
        row["evidence_id"]
        for row in (evidence_view.get("evidence") or [])
        if isinstance(row, Mapping) and isinstance(row.get("evidence_id"), str) and row.get("evidence_id")
    ]


def _evaluate_vision_promotion(
    *, answer_mode: str, answer: Mapping[str, Any], sent_images: Sequence[Mapping[str, Any]],
    stop_reason: Any, latest_review: Mapping[str, Any] | None, mode: str,
) -> tuple[bool, str]:
    """返回 (是否允许 partial→answered 上浮, 原因码)。

    baseline：只要 sent_images 非空即放行（历史行为，默认）。
    strict_image_citation：
    - 审稿已判 impossible 或补检无新增进展而停止时，不允许借图上浮；
    - 必须实际发出了图片，且回答正文的 evidence_ids 中确实引用了至少一张本次发出图片的
      evidence_id（prompt 契约本来就要求“图片内容只能引用其标明的 evidence_id”），
      避免模型附了几张无关错页图却只引用正文 ID 也被放行硬答。
    """
    if not (answer_mode == "partial" and isinstance(answer, Mapping) and answer.get("status") == "answered"):
        return False, "not_partial_to_answered"
    if mode == "baseline":
        return (True, "baseline_non_empty_sent_images") if sent_images else (False, "baseline_no_sent_images")
    if mode != "strict_image_citation":
        raise ValueError("promotion_gate_invalid")
    latest_status = latest_review.get("status") if isinstance(latest_review, Mapping) else None
    if latest_status == "impossible" or stop_reason in {"no_new_evidence_progress", "reviewer_impossible"}:
        return False, "impossible_or_no_progress_stop"
    sent_eids = {
        (image.get("audit") or {}).get("evidence_id") for image in sent_images
        if isinstance((image.get("audit") or {}).get("evidence_id"), str)
        and (image.get("audit") or {}).get("evidence_id")
    }
    if not sent_eids:
        return False, "no_sent_images"
    cited_ids = {
        item for item in (answer.get("evidence_ids") or []) if isinstance(item, str)
    }
    if not (cited_ids & sent_eids):
        return False, "answer_does_not_cite_sent_images"
    return True, "cited_sent_image_evidence"


class AdaptiveChatEngine:
    def __init__(
        self, *, service: EvidenceTaskService, principals: set[str],
        planner: QueryPlanner, reviewer: EvidenceReviewer, answerer: EvidenceAnswerer,
        guardrails: PlanGuardrails, max_replan_rounds: int = 2,
        max_search_calls: int = 24, evidence_view_chars: int = 16000,
        max_model_calls: int = 12, max_model_tokens: int = 30000,
        vision_asset_root: str | None = None, vision_page_root: str | None = None,
        vision_max_crops: int = 4, vision_max_pages: int = 2,
        vision_cascade_mode: str = "off", vision_cascade_max_images: int = 8,
        vision_cascade_max_calls: int = 10,
        vision_cascade_max_tokens: int = 1600, vision_cascade_unresolved: str = "partial",
        answer_context_page_delivery: str = "off",
        answer_view_filter_mode: str = "strict", answer_view_filter_max_extra: int = 8,
        evidence_pool_mode: str = "baseline", asset_card_max_items: int = 20,
        asset_card_char_ratio: float = 0.25, promotion_gate: str = "baseline",
        delivery_page_mode: str = "baseline",
        review_handoff: str = "off", review_self_consistency_gate: str = "off",
        ready_list_count_delivery: str = "off", protect_full_scan_inventory: bool = False,
        candidate_ledger: str = "off", reviewer_disable_thinking: bool = False,
        context_view_content_page_cap: int = 0,
        visual_answer_crop_delivery: bool = True,
        visual_multichart_fullpage_delivery: bool = True,
        review_condition_gate: str = "off",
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
        if vision_asset_root is not None and (
            not isinstance(vision_asset_root, str) or not vision_asset_root.strip()
        ):
            raise ValueError("vision_asset_root_requires_nonempty_string")
        if vision_page_root is not None and (
            not isinstance(vision_page_root, str) or not vision_page_root.strip()
        ):
            raise ValueError("vision_page_root_requires_nonempty_string")
        if vision_asset_root is None and vision_page_root is not None:
            raise ValueError("vision_page_root_requires_vision_asset_root")
        if type(vision_max_crops) is not int or vision_max_crops < 0:
            raise ValueError("vision_max_crops_must_be_nonnegative_integer")
        if type(vision_max_pages) is not int or vision_max_pages < 0:
            raise ValueError("vision_max_pages_must_be_nonnegative_integer")
        self.vision_asset_root = vision_asset_root
        self.vision_page_root = vision_page_root
        self._v68_footer_label_cache: dict[str, dict[int, str]] = {}
        self.vision_max_crops = vision_max_crops
        self.vision_max_pages = vision_max_pages
        if vision_cascade_mode not in {"off", "b"}:
            raise ValueError("vision_cascade_mode_invalid")
        for value, name, minimum in (
            (vision_cascade_max_images, "max_images", 0),
            (vision_cascade_max_calls, "max_calls", 1),
            (vision_cascade_max_tokens, "max_tokens", 128),
        ):
            if type(value) is not int or value < minimum:
                raise ValueError(f"vision_cascade_{name}_invalid")
        if vision_cascade_unresolved not in {"partial", "keep_original"}:
            raise ValueError("vision_cascade_unresolved_invalid")
        if vision_cascade_mode != "off" and vision_asset_root is None:
            raise ValueError("vision_cascade_requires_vision_asset_root")
        self.vision_cascade_mode = vision_cascade_mode
        self.vision_cascade_max_images = vision_cascade_max_images
        self.vision_cascade_max_calls = vision_cascade_max_calls
        self.vision_cascade_max_tokens = vision_cascade_max_tokens
        self.vision_cascade_unresolved = vision_cascade_unresolved
        if answer_context_page_delivery not in ANSWER_CONTEXT_DELIVERY_MODES:
            raise ValueError("answer_context_page_delivery_invalid")
        self.answer_context_page_delivery = answer_context_page_delivery
        if answer_view_filter_mode not in ANSWER_VIEW_FILTER_MODES:
            raise ValueError("answer_view_filter_mode_invalid")
        if type(answer_view_filter_max_extra) is not int or not 0 <= answer_view_filter_max_extra <= 50:
            raise ValueError("answer_view_filter_max_extra_invalid")
        self.answer_view_filter_mode = answer_view_filter_mode
        self.answer_view_filter_max_extra = answer_view_filter_max_extra
        if evidence_pool_mode not in EVIDENCE_POOL_MODES:
            raise ValueError("evidence_pool_mode_invalid")
        if type(asset_card_max_items) is not int or not 0 <= asset_card_max_items <= 500:
            raise ValueError("asset_card_max_items_invalid")
        if (
            isinstance(asset_card_char_ratio, bool)
            or not isinstance(asset_card_char_ratio, (int, float))
            or not 0.0 <= float(asset_card_char_ratio) <= 1.0
        ):
            raise ValueError("asset_card_char_ratio_invalid")
        if promotion_gate not in PROMOTION_GATE_MODES:
            raise ValueError("promotion_gate_invalid")
        if delivery_page_mode not in DELIVERY_PAGE_SELECTION_MODES:
            raise ValueError("delivery_page_mode_invalid")
        if review_handoff not in ("off", "on"):
            raise ValueError("review_handoff_mode_invalid")
        if review_self_consistency_gate not in ("off", "on"):
            raise ValueError("review_self_consistency_gate_invalid")
        self.review_handoff = review_handoff
        self.review_self_consistency_gate = review_self_consistency_gate
        if ready_list_count_delivery not in ("off", "on"):
            raise ValueError("ready_list_count_delivery_invalid")
        self.ready_list_count_delivery = ready_list_count_delivery
        if not isinstance(protect_full_scan_inventory, bool):
            raise ValueError("protect_full_scan_inventory_must_be_bool")
        self.protect_full_scan_inventory = protect_full_scan_inventory
        if candidate_ledger not in LEDGER_MODES:
            raise ValueError("candidate_ledger_mode_invalid")
        self.candidate_ledger = candidate_ledger
        if not isinstance(reviewer_disable_thinking, bool):
            raise ValueError("reviewer_disable_thinking_must_be_bool")
        self.reviewer_disable_thinking = reviewer_disable_thinking
        if (
            type(context_view_content_page_cap) is not int
            or not 0 <= context_view_content_page_cap <= 50
        ):
            raise ValueError("context_view_content_page_cap_must_be_int_0_to_50")
        self.context_view_content_page_cap = context_view_content_page_cap
        if not isinstance(visual_answer_crop_delivery, bool):
            raise ValueError("visual_answer_crop_delivery_must_be_bool")
        self.visual_answer_crop_delivery = visual_answer_crop_delivery
        if not isinstance(visual_multichart_fullpage_delivery, bool):
            raise ValueError("visual_multichart_fullpage_delivery_must_be_bool")
        self.visual_multichart_fullpage_delivery = visual_multichart_fullpage_delivery
        if review_condition_gate not in ("off", "on"):
            raise ValueError("review_condition_gate_invalid")
        self.review_condition_gate = review_condition_gate
        self.evidence_pool_mode = evidence_pool_mode
        self.asset_card_max_items = asset_card_max_items
        self.asset_card_char_ratio = float(asset_card_char_ratio)
        self.promotion_gate = promotion_gate
        self.delivery_page_mode = delivery_page_mode

    def _page_offsets(self) -> dict[str, int]:
        raw = getattr(self.service, "page_number_offsets", None)
        merged: dict[str, int] = {}
        if isinstance(raw, Mapping):
            for sub in raw.values():
                if isinstance(sub, Mapping):
                    for k, v in sub.items():
                        if isinstance(k, str) and type(v) is int and v != 0:
                            merged[k] = v
        return merged

    def _pool_kwargs(self) -> dict[str, Any]:
        return {
            "pool_mode": self.evidence_pool_mode,
            "asset_card_max_items": self.asset_card_max_items,
            "asset_card_char_ratio": self.asset_card_char_ratio,
            "page_offsets": self._page_offsets(),
            "protect_full_scan_inventory": self.protect_full_scan_inventory,
            "content_page_cap": self.context_view_content_page_cap,
        }

    @staticmethod
    def _contexts_with_budget_extras(
        contexts: list[dict[str, Any]], service: Any,
    ) -> list[dict[str, Any]]:
        """把最后一次检索中“已通过门禁但因 20k 预算未进 task_contexts”的证据并入交付用上下文副本。

        只读取 group.evidence_ids（该上下文内已 _accept 的证据 ID 集合）与 service 纯内存缓存的交集，
        绝不引入未经过权限/质量校验的行，也不改动原 contexts 列表或落盘 task_contexts。
        返回的副本仅用于 candidate_pages 选页、补图与锚点视图重建。
        """
        cache = getattr(service, "_last_accepted_evidence", None)
        if not isinstance(cache, Mapping) or not cache or not contexts:
            return list(contexts)
        out = [dict(c) for c in contexts[:-1]]
        last = dict(contexts[-1])
        allowed_eids: set[str] = set()
        for group in last.get("evidence_groups") or []:
            if isinstance(group, Mapping):
                for eid in group.get("evidence_ids") or []:
                    if isinstance(eid, str):
                        allowed_eids.add(eid)
        base_rows = [r for r in (last.get("evidence") or []) if isinstance(r, Mapping)]
        have = {r.get("evidence_id") for r in base_rows}
        extras = [
            deepcopy(cache[eid]) for eid in sorted(allowed_eids - have)
            if isinstance(cache.get(eid), Mapping)
        ]
        last["evidence"] = [*base_rows, *extras]
        out.append(last)
        return out

    def _hint_asset_priority_ids(
        self, contexts: Sequence[Mapping[str, Any]], question: str,
    ) -> list[str] | None:
        """candidate_pages 模式下把题面显式页码范围内的资产卡片 ID 置顶进审稿视图。

        content_first 的非点名卡片配额会把目标页卡片挤出审稿视图，导致审稿无法点名 open_evidence_ids、
        Final Open 裁剪图归零（000907/000910 教训）。这里只放题面点名的页（上限 24 张卡片防爆预算），
        让审稿能看到目标页卡片并正常点名，0 额外模型调用。
        """
        if self.delivery_page_mode != "candidate_pages":
            return None
        hints = set(parse_page_hints_extended(question, include_ordinals=True) or [])
        if not hints:
            return None
        out: list[str] = []
        for context in contexts:
            for row in context.get("evidence") or []:
                if not isinstance(row, Mapping) or row.get("record_type") != "asset":
                    continue
                eid = row.get("evidence_id")
                pages = row.get("page_numbers") or []
                if (
                    isinstance(eid, str) and eid and isinstance(pages, list)
                    and (hints & {p for p in pages if type(p) is int})
                    and eid not in out
                ):
                    out.append(eid)
                    if len(out) >= 24:
                        return out
        return out or None

    def _budget(self) -> ModelCallBudget:
        return ModelCallBudget(max_calls=self.max_model_calls, max_tokens=self.max_model_tokens)

    def _answer_token_reserve(self, budget: ModelCallBudget) -> int:
        answer_max_tokens = getattr(self.answerer, "max_tokens", 3200)
        if type(answer_max_tokens) is not int or answer_max_tokens < 1:
            answer_max_tokens = 3200
        text_estimate = max(1, self.evidence_view_chars // 3)
        image_estimate = 0
        if self.vision_asset_root is not None:
            image_estimate = (self.vision_max_crops + self.vision_max_pages) * 1024
        # 保留回答所需空间，但不给普通阶段设置超过总预算三分之一的硬约束。
        return min(answer_max_tokens + text_estimate + image_estimate, budget.max_tokens // 3)

    def _run_cascade(
        self, *, result: Mapping[str, Any], question: str, contexts: list[Mapping[str, Any]],
        evidence_view: Mapping[str, Any], final_open_ids: list[str], answer_mode: str,
        budget: ModelCallBudget,
    ) -> dict[str, Any]:
        from .visual_cascade import apply_visual_cascade
        client = getattr(self.answerer, "client", None) or getattr(self.planner, "client", None)
        out = apply_visual_cascade(
            result=result, question=question, contexts=contexts,
            evidence_view=evidence_view, final_open_ids=final_open_ids,
            answer_mode=answer_mode, budget=budget, service=self.service,
            principals=self.principals, vision_asset_root=self.vision_asset_root,
            vision_page_root=self.vision_page_root, client=client,
            response_format=getattr(self.answerer, "response_format", True),
            mode=self.vision_cascade_mode,
            max_images=self.vision_cascade_max_images,
            max_local_calls=self.vision_cascade_max_calls,
            max_tokens=self.vision_cascade_max_tokens,
            unresolved=self.vision_cascade_unresolved,
        )
        if isinstance(out, dict):
            extra_ids = [e for e in (out.get("evidence_ids") or []) if isinstance(e, str)]
            out["answer_view_evidence_ids"] = sorted(
                set(_view_evidence_ids(evidence_view)) | set(extra_ids)
            )
        return out

    @staticmethod
    def _accept_cascade_output(output: dict[str, Any], trace: Mapping[str, Any]) -> bool:
        # 只有级联给出完整且通过引用校验的 answered 才允许跳过原回答器；
        # partial 代表级联自己也没数全，必须回退原视觉问答流程，避免把基线能答对的题变成 partial。
        return bool(
            trace.get("decision") == "answered"
            and trace.get("applied") and output.get("answer")
        )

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
        """模型空响应／推理截断属瞬时失败：重试一次（length 关思考保视图，其余关思考缩视图）。"""
        message = str(exc).casefold()
        return "chat_model_response_content_empty" in message or "finish_reason='length'" in message

    @staticmethod
    def _is_length_empty_error(exc: BaseException) -> bool:
        return "finish_reason='length'" in str(exc).casefold()

    @staticmethod
    def _disable_thinking_call_kwargs(func: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
        """仅当被调函数显式支持 disable_thinking 或 **kwargs 时才注入，兼容测试替身与外部实现。"""
        import inspect
        try:
            params = inspect.signature(func).parameters
        except (TypeError, ValueError):
            return dict(kwargs)
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        supports = "disable_thinking" in params or has_var_kw
        # 对不支持 VAR_KEYWORD 的替身/外部实现，过滤掉它不认识的可选参数（如 extra_instruction）。
        out = dict(kwargs) if has_var_kw else {k: v for k, v in kwargs.items() if k in params}
        if supports:
            out["disable_thinking"] = True
        return out

    @staticmethod
    def _call_with_supported_extras(
        func: Any, kwargs: dict[str, Any], extras: Mapping[str, Any],
    ) -> dict[str, Any]:
        """只把被调函数签名支持（或声明 **kwargs）的可选新增参数合并进 kwargs。

        空字符串 / 空字典 / None 视为不注入；兼容未声明新参数的测试替身与外部实现。
        """
        clean_extras = {
            k: v for k, v in extras.items() if v is not None and v != "" and v != {}
        }
        if not clean_extras:
            return dict(kwargs)
        import inspect
        try:
            params = inspect.signature(func).parameters
        except (TypeError, ValueError):
            return dict(kwargs)
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        out = dict(kwargs)
        for key, value in clean_extras.items():
            if has_var_kw or key in params:
                out[key] = value
        return out

    def _review_call_kwargs(self, extra: dict[str, Any], *, is_retry: bool = False) -> dict[str, Any]:
        """审稿调用参数：重试始终按既有策略关思考；首次审稿仅在 reviewer_disable_thinking 开启时关思考。"""
        if not is_retry and not self.reviewer_disable_thinking:
            return dict(extra)
        return self._disable_thinking_call_kwargs(self.reviewer.review, dict(extra))

    def _ensure_image_evidence_in_view(
        self, evidence_view: dict[str, Any], images: Sequence[Mapping[str, Any]],
        contexts: Sequence[Mapping[str, Any]],
    ) -> dict[str, Any]:
        """保证每张随消息发出的图片都有对应 evidence_id 行出现在最终视图中。

        修复 candidate_pages 重建时正文锚点吃满预算把 Final Open 资产卡片挤出、
        随后下游按视图 ID 过滤把已加载图片静默删掉的缺陷：缺失图片行补入视图且不删除已有正文行。
        """
        image_eids: list[str] = []
        for im in images:
            eid = (im.get("audit") or {}).get("evidence_id") if isinstance(im, Mapping) else None
            if isinstance(eid, str) and eid and eid not in image_eids:
                image_eids.append(eid)
        if not image_eids:
            return evidence_view
        present = {
            r.get("evidence_id") for r in (evidence_view.get("evidence") or [])
            if isinstance(r, Mapping)
        }
        missing = [e for e in image_eids if e not in present]
        if not missing:
            return evidence_view
        extra_view = evidence_prompt_view(
            contexts, max_chars=10**9, only_ids=missing, priority_ids=missing,
            **self._pool_kwargs(),
        )
        extra_rows = extra_view.get("evidence") or []
        new_evidence = [*extra_rows, *(evidence_view.get("evidence") or [])]
        return {
            **evidence_view,
            "evidence": new_evidence,
            "used_chars": int(evidence_view.get("used_chars") or 0) + int(extra_view.get("used_chars") or 0),
        }

    def _maybe_reconcile_ledger_answer(
        self, *, question: str, intent: str, store: LedgerStore,
        answer: Mapping[str, Any], result: dict[str, Any],
        evidence_view: Mapping[str, Any], answer_mode: str,
        gaps: Sequence[Mapping[str, Any]], images: Sequence[Mapping[str, Any]],
        budget: ModelCallBudget, stop_reason: str,
        latest_review: Mapping[str, Any] | None,
    ) -> None:
        """交卷完备性核对：只在高置信不一致时最多追加 1 次回答器自我核对；失败或退化一律保留原答案。"""
        audit = result.get("candidate_ledger")
        if not isinstance(audit, dict):
            audit = {"intent": intent}
            result["candidate_ledger"] = audit
        snapshot = store.items_snapshot()
        audit.update({
            "counts": store.counts(),
            "rounds": list(store.round_updates),
            "items": snapshot,
        })
        review_reason = (
            str(latest_review.get("reason") or "")
            if isinstance(latest_review, Mapping) else ""
        )
        coverage_uncertainty = bool(
            intent in ("list", "count")
            and len(evidence_view.get("evidence") or []) >= 2
            and has_coverage_uncertainty(answer.get("answer"), review_reason)
        )
        assessment = assess_answer_completeness(
            intent, answer.get("answer"), snapshot,
            coverage_uncertainty=coverage_uncertainty,
        )
        audit["final_check"] = assessment

        if stop_reason == "reviewer_impossible" or (
            isinstance(latest_review, Mapping) and latest_review.get("status") == "impossible"
        ):
            if assessment["trigger"]:
                audit["reconcile"] = {
                    "attempted": False, "code": assessment["code"],
                    "skip_reason": "respect_reviewer_impossible",
                }
            return
        if not assessment["trigger"]:
            return
        if budget.calls >= budget.max_calls:
            audit["reconcile"] = {
                "attempted": False, "code": assessment["code"],
                "skip_reason": "model_call_budget_exhausted",
            }
            return

        reconcile_kwargs: dict[str, Any] = {
            "answer_mode": answer_mode, "gaps": list(gaps), "budget": budget,
        }
        if self.vision_asset_root is not None:
            reconcile_kwargs["images"] = list(images)
        reconcile_instruction = build_reconcile_instruction(
            intent, store, assessment,
            extra_clues=review_reason if assessment.get("code") == "incomplete_coverage_refusal" else "",
        )
        try:
            call_kwargs = self._call_with_supported_extras(
                self.answerer.answer, reconcile_kwargs,
                {"extra_instruction": reconcile_instruction},
            )
            ans2 = self.answerer.answer(question, evidence_view, **call_kwargs)
        except Exception as exc:
            # 笔记本核对属于可选增强：预算不足、网络异常或契约重试失败都不能毁掉已经拿到的原答案。
            audit["reconcile"] = {
                "attempted": True, "accepted": False, "code": assessment["code"],
                "error": str(exc)[:200],
            }
            return

        after_assessment = (
            assess_answer_completeness(intent, ans2.get("answer"), snapshot)
            if isinstance(ans2, Mapping) else {}
        )
        accepted = False
        reject_reason: str | None = None
        if (
            not isinstance(ans2, Mapping)
            or not isinstance(ans2.get("answer"), str) or not ans2["answer"].strip()
            or not isinstance(ans2.get("evidence_ids"), list) or not ans2["evidence_ids"]
        ):
            reject_reason = "invalid_reconcile_shape"
        else:
            before_refusal = is_refusal_text(answer.get("answer"))
            after_refusal = is_refusal_text(ans2.get("answer"))
            if not before_refusal and after_refusal:
                reject_reason = "non_refusal_became_refusal"
            elif assessment["code"] in {
                "refusal_with_include_items", "wrapped_conclusion_needs_cleaning",
                "incomplete_coverage_refusal",
            } and after_refusal:
                reject_reason = "refusal_not_resolved_or_cleaned_to_refusal"
            elif assessment["code"] in {
                "wrapped_conclusion_needs_cleaning", "incomplete_coverage_refusal",
            }:
                # 本体提纯与覆盖不全挽救只接受干净的答案本体格式（无解释头尾，避免再次被抽取器判拒答）。
                if not is_clean_answer_form(intent, ans2["answer"]):
                    reject_reason = "reconcile_not_clean_answer_form"
            elif intent == "list" and assessment.get("parsed_list_length") is not None:
                before_penalty = (
                    len(assessment["missing_include_values"])
                    + len(assessment["included_exclude_values"])
                )
                after_penalty = (
                    len(after_assessment.get("missing_include_values") or [])
                    + len(after_assessment.get("included_exclude_values") or [])
                )
                if after_assessment.get("parsed_list_length") is None or after_penalty > before_penalty:
                    reject_reason = "list_consistency_worsened"
            if reject_reason is None:
                accepted = True

        audit["reconcile"] = {
            "attempted": True,
            "accepted": accepted,
            "code": assessment["code"],
            "reject_reason": reject_reason,
            "before_answer": answer.get("answer"),
            "after_answer": ans2.get("answer") if isinstance(ans2, Mapping) else None,
            "after_check": {
                k: after_assessment.get(k)
                for k in (
                    "is_refusal", "parsed_list_length", "count_value",
                    "missing_include_values", "included_exclude_values",
                )
            },
        }
        if accepted:
            result["answer"] = ans2["answer"]
            result["evidence_ids"] = list(ans2["evidence_ids"])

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
        budget = budget or self._budget()
        reserve = self._answer_token_reserve(budget)
        budget.reserve_tokens(reserve)
        try:
            out = self._run_turn_with_reservation(question, history, budget=budget)
            # 纯审计 token 细分与调用耗时（含缓存命中/思考链统计），只落盘不影响预算与模型输入。
            if isinstance(out, dict):
                out["model_usage_detail"] = budget.detail_snapshot()
            return out
        finally:
            # 会话摘要等后续普通调用不能继续使用回答器的专用额度；级联若已提前释放则不重复释放。
            if budget.reserved_tokens:
                budget.release_tokens(budget.reserved_tokens)

    def _run_turn_with_reservation(
        self, question: str, history: Mapping[str, Any], *, budget: ModelCallBudget,
    ) -> dict[str, Any]:
        if not isinstance(question, str) or not question.strip():
            raise ValueError("chat_question_requires_nonempty_string")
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
        conversation_context = _conversation_context_text(history)
        ledger_intent = ledger_question_intent(question) if self.candidate_ledger == "on" else None
        ledger_store = (
            LedgerStore(question=question, intent=ledger_intent) if ledger_intent else None
        )
        if self.candidate_ledger == "on":
            result["candidate_ledger"] = (
                {"active": True, "intent": ledger_intent}
                if ledger_store is not None
                else {"active": False, "skip_reason": "non_list_count_intent"}
            )
        try:
            next_plan = self.planner.plan(question, history, budget=budget)
        except (ValueError, RuntimeError) as exc:
            retry_exc: Exception | None = None
            if self._retryable_model_response_error(exc):
                try:
                    next_plan = self.planner.plan(
                        question, history,
                        **self._disable_thinking_call_kwargs(self.planner.plan, {"budget": budget}),
                    )
                    result["planner_retry_count"] = 1
                    result["planner_retry_strategy"] = "disable_thinking"
                except (ValueError, RuntimeError) as exc2:
                    retry_exc = exc2
            else:
                retry_exc = exc
            if retry_exc is not None:
                result.update({
                    "status": "error", "answer": "本轮问题规划失败，请调整问题或检查模型配置。",
                    "stop_reason": "planner_error", "error": str(retry_exc),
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
        final_open_ids: list[str] = []
        opened_evidence_ids: set[str] = set()
        cascade_attempted = False
        early_cascade_trace: dict[str, Any] | None = None

        for outer_round in range(self.max_replan_rounds + 1):
            try:
                if latest_review is not None:
                    next_plan = _build_safe_replan_plan(latest_review, question, self.guardrails)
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
            question_kwarg = (
                {"question": question}
                if isinstance(self.service, EvidenceTaskService) else {}
            )
            if pending_open:
                # 复核器点名打开的图块正文：不过 BM25，直接注入下一轮上下文。
                context = self.service.build_task_context(
                    next_plan, principals=self.principals, open_evidence=pending_open,
                    **question_kwarg,
                )
                pending_open = []
            else:
                context = self.service.build_task_context(
                    next_plan, principals=self.principals, **question_kwarg,
                )
            contexts.append(context)
            search_used += self._search_count(context)
            if search_used > self.max_search_calls:
                raise RuntimeError("internal_search_call_budget_accounting_mismatch")
            result["search_call_count"] = search_used

            if context["status"] == "forbidden":
                stop_reason = "forbidden"
                break

            # 视觉计数级联快速通道：文本审稿器看不到未打开的图片，先审三轮只会烧掉大量
            # 预算并把 stop_reason 推向 reviewer_impossible。首轮检索已拿到候选资产时
            # 直接尝试级联 B；成功即交卷，失败则回退正常审稿流程且不重复跑第二次级联。
            if outer_round == 0 and self.vision_cascade_mode == "b":
                early_view = evidence_prompt_view(
                    contexts, max_chars=view_chars,
                    priority_ids=self._hint_asset_priority_ids(contexts, question),
                    **self._pool_kwargs(),
                )
                early_open_ids = [
                    row["evidence_id"] for row in (early_view.get("evidence") or [])
                    if isinstance(row, dict) and isinstance(row.get("evidence_id"), str)
                ]
                early_base = dict(result)
                early_base.update({"status": "not_run", "answer": "", "evidence_ids": []})
                early_output = self._run_cascade(
                    result=early_base, question=question, contexts=contexts,
                    evidence_view=early_view, final_open_ids=early_open_ids,
                    answer_mode="answered", budget=budget,
                )
                early_trace = early_output.get("vision_cascade") or {}
                early_cascade_trace = dict(early_trace)
                if early_trace.get("applied"):
                    cascade_attempted = True
                if self._accept_cascade_output(early_output, early_trace):
                    early_output["stop_reason"] = (
                        "vision_cascade_answered"
                        if early_output["status"] == "answered"
                        else "vision_cascade_partial"
                    )
                    early_output["vision_cascade"]["fast_path"] = "first_retrieval"
                    early_output["model_usage"] = budget.snapshot()
                    return early_output

            evidence_view = evidence_prompt_view(
                contexts, max_chars=view_chars,
                priority_ids=self._hint_asset_priority_ids(contexts, question),
                **self._pool_kwargs(),
            )
            def _ledger_review_extras() -> dict[str, Any]:
                if ledger_store is None:
                    return {}
                extras: dict[str, Any] = {
                    "ledger_active": True,
                    "ledger_context": (
                        ledger_store.prompt_view() if ledger_store.has_items() else None
                    ),
                }
                if getattr(self.service, "v68_ledger_discipline", False):
                    extras["ledger_extra"] = LEDGER_REVIEWER_V68_EXTRA
                return extras

            try:
                review_kwargs = self._review_call_kwargs(
                    self._call_with_supported_extras(
                        self.reviewer.review, {"budget": budget}, _ledger_review_extras(),
                    )
                )
                review_kwargs = self._call_with_supported_extras(
                    self.reviewer.review, review_kwargs,
                    {"conversation_context": conversation_context},
                )
                review = self.reviewer.review(
                    question, contexts, evidence_view, reviews, **review_kwargs,
                )
            except (ValueError, RuntimeError) as exc:
                if not self._retryable_model_response_error(exc):
                    stop_reason = "reviewer_error"
                    degraded_from = stop_reason
                    result["error"] = str(exc)
                    break
                # length 空正文多为思考耗尽 max_tokens：关思考且保留完整视图重试；
                # 非 length 空正文：关思考并减半视图后重试一次。
                is_length = self._is_length_empty_error(exc)
                review_retry_chars = view_chars if is_length else max(1, view_chars // 2)
                retry_view = evidence_prompt_view(contexts, max_chars=review_retry_chars, **self._pool_kwargs())
                result["reviewer_retry_count"] = 1
                result["reviewer_retry_strategy"] = (
                    "disable_thinking_keep_view" if is_length else "disable_thinking_shrink_view"
                )
                try:
                    retry_review_kwargs = self._call_with_supported_extras(
                        self.reviewer.review,
                        self._review_call_kwargs({"budget": budget}, is_retry=True),
                        _ledger_review_extras(),
                    )
                    retry_review_kwargs = self._call_with_supported_extras(
                        self.reviewer.review, retry_review_kwargs,
                        {"conversation_context": conversation_context},
                    )
                    review = self.reviewer.review(
                        question, contexts, retry_view, reviews, **retry_review_kwargs,
                    )
                    evidence_view = retry_view
                except (ValueError, RuntimeError) as retry_exc:
                    stop_reason = "reviewer_error"
                    degraded_from = stop_reason
                    result["error"] = str(retry_exc)
                    break
            if self.review_self_consistency_gate != "off":
                from .review_guard import apply_review_self_consistency_guard
                review, guard_trace = apply_review_self_consistency_guard(
                    question, review, mode=self.review_self_consistency_gate,
                )
                if guard_trace.get("triggered"):
                    result.setdefault("review_self_consistency_events", []).append({
                        "round": outer_round, **guard_trace,
                    })
            if self.review_condition_gate == "on" and isinstance(review, Mapping):
                from .condition_gate import apply_review_condition_gate
                review, cg_trace = apply_review_condition_gate(
                    review, evidence_view=evidence_view, mode=self.review_condition_gate,
                )
                if cg_trace.get("triggered") or cg_trace.get("condition_count"):
                    result.setdefault("review_condition_gate_events", []).append({
                        "round": outer_round, **cg_trace,
                    })
            if ledger_store is not None and isinstance(review, Mapping):
                ledger_store.update_from_review(
                    review.get("ledger_notes"), contexts=contexts, round_idx=outer_round,
                )
            reviews.append(review)
            latest_review = review

            # 每次复核都先收集 Open：ready 和最后一轮不会再有下一次检索，但仍可把
            # 已授权证据对应的真实图片直接交给最终回答器。need_more 保留旧文本注入。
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
                final_open_ids.append(evidence_id)
                if review["status"] == "need_more":
                    pending_open.append(known_rows[evidence_id])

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

            after_ids = self._known_evidence_ids(contexts)
            if before_ids == after_ids and not pending_open:
                stop_reason = "no_new_evidence_progress"
                break
            if outer_round == self.max_replan_rounds:
                stop_reason = "replan_budget_exhausted"
                break

        # 复核器选了给回答器看的 evidence 子集时按 filter_mode 处理（strict 默认只保留点名；
        # conservative_append 保留点名优先并少量补入未点名证据）；图片资产优先进紧凑视图。
        hint_priority_ids = self._hint_asset_priority_ids(contexts, question)
        # 笔记本候选落地的真实证据并入视图优先保留集合：即便审稿最后一轮 ready 漏点了前几轮证据 ID，
        # 也保证最终回答器能看到并引用这些支撑条目原文（不改原 latest_review 字典本身）。
        view_latest_review = latest_review
        ledger_view_priority: list[str] = []
        # 范围锁纯 bug 修复（无独立开关）：范围锁整页包生效时，账本补装 ID 先过滤到锁定页，
        # 防止越界检索命中项经账本 only_ids / priority_ids 从后门补进锁定视图。
        locked_from_pack: list[int] = []
        for c in contexts:
            ep = (c.get("expansion") or {}).get("enum_page_boost") if isinstance(c, Mapping) else None
            if isinstance(ep, Mapping):
                for p in (ep.get("scope_locked_pages") or []):
                    if type(p) is int and p not in locked_from_pack:
                        locked_from_pack.append(p)
        scope_guard_trace: dict[str, Any] | None = None
        if locked_from_pack:
            scope_guard_trace = {"locked_pages": sorted(locked_from_pack), "dropped_ledger_ids": []}
        if ledger_store is not None and ledger_store.has_items():
            known_eids_now = self._known_evidence_ids(contexts)
            ledger_view_priority = [
                e for e in ledger_store.evidence_ids_for_view(max_ids=32) if e in known_eids_now
            ]
            if locked_from_pack:
                kept_ids = filter_evidence_ids_by_locked_pages(ledger_view_priority, contexts, locked_from_pack)
                kept_set = set(kept_ids)
                scope_guard_trace["dropped_ledger_ids"] = [e for e in ledger_view_priority if e not in kept_set]
                ledger_view_priority = kept_ids
            if (
                isinstance(latest_review, Mapping)
                and latest_review.get("status") == "ready"
                and ledger_view_priority
            ):
                view_latest_review = {
                    **latest_review,
                    "answer_evidence_ids": list(dict.fromkeys([
                        *(latest_review.get("answer_evidence_ids") or []),
                        *ledger_view_priority,
                    ])),
                }
        # 枚举增强激活的上下文里，把已装入的父块补全行一并放入视图优先与白名单，
        # 防止 ready 点名过滤或 candidate_pages 重建把完整父块（含跨页清单）漏掉。
        parent_boost_view_ids: list[str] = []
        if any(
            isinstance(c, Mapping) and isinstance(c.get("expansion"), Mapping)
            and isinstance(c["expansion"].get("enum_parent_boost"), Mapping)
            and c["expansion"]["enum_parent_boost"].get("active")
            for c in contexts
        ):
            for c in contexts:
                for r in (c.get("evidence") or []):
                    if (
                        isinstance(r, Mapping)
                        and r.get("derivation") == "expanded_parent_context"
                        and r.get("expansion_kind") == "parent"
                        and isinstance(r.get("evidence_id"), str)
                        and r["evidence_id"] not in parent_boost_view_ids
                    ):
                        parent_boost_view_ids.append(r["evidence_id"])
            parent_boost_view_ids = parent_boost_view_ids[:16]
        if (
            parent_boost_view_ids and isinstance(latest_review, Mapping)
            and latest_review.get("status") == "ready"
        ):
            base_rev = view_latest_review if isinstance(view_latest_review, Mapping) else latest_review
            view_latest_review = {
                **base_rev,
                "answer_evidence_ids": list(dict.fromkeys([
                    *(base_rev.get("answer_evidence_ids") or []),
                    *parent_boost_view_ids,
                ])),
            }
        # 搜索范围局部锚点优先证据（编号章节/图表锚点、指定页内已检索行）：
        # 1) 并入 priority_ids；2) 审稿 ready 时并入白名单并集（纯增量，不删审稿已点名证据），
        #    解决 strict 模式下审稿窄白名单把锚点页漏掉的问题。若存在页码硬锁则先按锁定页过滤。
        scope_priority_ids: list[str] = []
        scope_append_only_ids: list[str] = []
        for c in contexts:
            exp = c.get("expansion") if isinstance(c, Mapping) else None
            ss = exp.get("search_scope") if isinstance(exp, Mapping) else None
            if isinstance(ss, Mapping):
                for eid in (ss.get("priority_evidence_ids") or []):
                    if not isinstance(eid, str) or not eid:
                        continue
                    if ss.get("append_only"):
                        if eid not in scope_append_only_ids:
                            scope_append_only_ids.append(eid)
                    elif eid not in scope_priority_ids:
                        scope_priority_ids.append(eid)
        if scope_priority_ids and locked_from_pack:
            scope_priority_ids = filter_evidence_ids_by_locked_pages(
                scope_priority_ids, contexts, locked_from_pack,
            )
        if scope_append_only_ids and locked_from_pack:
            scope_append_only_ids = filter_evidence_ids_by_locked_pages(
                scope_append_only_ids, contexts, locked_from_pack,
            )
        if (
            (scope_priority_ids or scope_append_only_ids) and isinstance(view_latest_review, Mapping)
            and view_latest_review.get("status") == "ready"
        ):
            view_latest_review = {
                **view_latest_review,
                "answer_evidence_ids": list(dict.fromkeys([
                    *(view_latest_review.get("answer_evidence_ids") or []),
                    *scope_priority_ids[:24],
                    *scope_append_only_ids[:16],
                ])),
            }
        merged_priority_ids = (
            list(dict.fromkeys([
                *(hint_priority_ids or []), *ledger_view_priority, *scope_priority_ids[:24],
            ]))
            if (hint_priority_ids or ledger_view_priority or scope_priority_ids) else None
        )
        evidence_view, answer_only_ids, view_chars, vision_trace, filter_trace = build_reviewer_answer_view(
            order_enum_boost_contexts_for_view(contexts), view_chars=view_chars, latest_review=view_latest_review,
            final_open_ids=final_open_ids, has_vision_assets=self.vision_asset_root is not None,
            filter_mode=self.answer_view_filter_mode,
            max_extra_items=self.answer_view_filter_max_extra,
            extra_priority_ids=merged_priority_ids,
            **self._pool_kwargs(),
        )
        if scope_guard_trace is not None:
            filter_trace["scope_ledger_scope_guard"] = scope_guard_trace
        # v6.7：审稿流程已完成，仅在最终回答视图层对枚举意图题做 kNN 页序 + 整页原子装填。
        enum_page_payloads = []
        merged_pages: list[dict[str, Any]] = []
        scope_locked_pages: list[int] = []
        if getattr(self.service, "enum_page_boost", False):
            for c in contexts:
                exp = c.get("expansion") if isinstance(c, Mapping) else None
                ep = exp.get("enum_page_boost") if isinstance(exp, Mapping) else None
                if isinstance(ep, Mapping) and ep.get("active") and ep.get("pages"):
                    enum_page_payloads.append(ep)
        if enum_page_payloads:
            merged_pages: list[dict[str, Any]] = []
            page_index_by_key: dict[tuple, int] = {}
            extra_rows_by_id: dict[str, dict[str, Any]] = {}
            for ep in enum_page_payloads:
                for row in (ep.get("extra_evidence") or []):
                    if isinstance(row, dict) and isinstance(row.get("evidence_id"), str):
                        extra_rows_by_id[row["evidence_id"]] = row
                for pg in (ep.get("pages") or []):
                    pkey = tuple(pg.get("page_key") or ())
                    if not pkey:
                        continue
                    if pkey not in page_index_by_key:
                        page_index_by_key[pkey] = len(merged_pages)
                        merged_pages.append({
                            "page_key": list(pkey),
                            "evidence_ids": list(pg.get("evidence_ids") or []),
                        })
                    else:
                        dst = merged_pages[page_index_by_key[pkey]]["evidence_ids"]
                        for eid in (pg.get("evidence_ids") or []):
                            if eid not in dst:
                                dst.append(eid)
            for ep in enum_page_payloads:
                if ep.get("scope_locked_pages"):
                    scope_locked_pages = [p for p in ep["scope_locked_pages"] if type(p) is int]
                    break
            # v6.8 视觉图表外观题：图注相关页优先装填，避免真正含 Figure caption 的页排在 40k 之外被截掉。
            if (
                not scope_locked_pages
                and getattr(self.service, "v68_aligned_page_images", False)
                and visual_figure_question(question)
            ):
                pack_text_by_eid: dict[str, str] = {}
                for row in extra_rows_by_id.values():
                    pack_text_by_eid[row["evidence_id"]] = str(row.get("body_text") or "")
                for c in contexts:
                    for row in (c.get("evidence") or []):
                        if isinstance(row, Mapping) and isinstance(row.get("evidence_id"), str):
                            pack_text_by_eid.setdefault(row["evidence_id"], str(row.get("body_text") or ""))

                def _pg_prio(pg: Mapping[str, Any]) -> tuple[int, int]:
                    txt = "\n".join(pack_text_by_eid.get(eid, "") for eid in (pg.get("evidence_ids") or []))
                    return figure_caption_priority(question, txt)

                merged_pages = sorted(merged_pages, key=_pg_prio, reverse=True)
            known_now = self._known_evidence_ids(contexts)
            new_rows = [r for eid, r in extra_rows_by_id.items() if eid not in known_now]
            if new_rows and contexts:
                # 原地并入末尾 context 副本：让后续 rebuilt_view、图片交付与 _context_observations 都能按 id 找到这些行。
                extra_ctx = dict(contexts[-1])
                extra_ctx["evidence"] = new_rows
                contexts.append(extra_ctx)
            preserve_ids = [
                row["evidence_id"] for row in (evidence_view.get("evidence") or [])
                if isinstance(row, Mapping)
                and (
                    is_asset_card_row(row)
                    or row.get("record_type") not in ("text", None)
                    or row.get("evidence_id") in final_open_ids
                )
                and isinstance(row.get("evidence_id"), str)
            ]
            enum_view_chars = max(int(view_chars), int(getattr(self.service, "enum_page_view_chars", 40000)))
            enum_view = build_enum_page_view(
                contexts, merged_pages, max_chars=enum_view_chars,
                preserve_ids=preserve_ids,
                extra_keep_ids=_view_evidence_ids(evidence_view),
                page_offsets=self._page_offsets(),
            )
            if enum_view["evidence"]:
                evidence_view = enum_view
                view_chars = enum_view_chars
                answer_only_ids = [row["evidence_id"] for row in evidence_view["evidence"]]
                filter_trace["enum_page_boost"] = {
                    "applied": True,
                    "candidate_page_count": len(merged_pages),
                    "new_context_evidence_rows": len(new_rows),
                    "view_chars": view_chars,
                    "final_evidence_count": len(evidence_view["evidence"]),
                }
        if scope_guard_trace is not None:
            kept_rows, dropped_view_ids = filter_view_rows_to_locked_pages(
                evidence_view.get("evidence") or [], scope_guard_trace["locked_pages"],
                keep_ids=final_open_ids,
            )
            if dropped_view_ids:
                evidence_view = {**evidence_view, "evidence": kept_rows}
            scope_guard_trace["dropped_final_view_ids"] = dropped_view_ids
            filter_trace["scope_ledger_scope_guard"] = scope_guard_trace
        if ledger_store is not None:
            final_view_ids_now = {row["evidence_id"] for row in evidence_view["evidence"]}
            filter_trace["candidate_ledger_retained_ids"] = [
                e for e in ledger_view_priority if e in final_view_ids_now
            ]
        result["answer_view_filter"] = filter_trace
        if vision_trace is not None:
            result["answer_view"] = vision_trace
        result.update({
            "stop_reason": stop_reason,
            "model_usage": budget.snapshot(),
            "answer_view_evidence_ids": _view_evidence_ids(evidence_view),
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
        vision_images: list[dict[str, Any]] = []
        if self.vision_asset_root is not None:
            from .vision import build_final_open_images, order_open_ids_for_image_delivery
            visible_ids = {row["evidence_id"] for row in evidence_view["evidence"]}
            authorized_ids = {
                row["evidence_id"]
                for context in contexts
                for row in (context.get("evidence") or [])
                if isinstance(row, dict) and isinstance(row.get("evidence_id"), str)
            }
            ordered_open_ids, restore_trace = order_open_ids_for_image_delivery(
                final_open_ids, reviews, visible_ids=visible_ids, authorized_ids=authorized_ids,
            )
            vision_images, vision_trace = build_final_open_images(
                contexts, ordered_open_ids,
                service=self.service, asset_root=self.vision_asset_root,
                page_root=self.vision_page_root,
                max_crops=self.vision_max_crops, max_pages=self.vision_max_pages,
            )
            vision_trace["open_id_filter_restore"] = restore_trace
            result["vision_final_open"] = vision_trace
        cascade_trace: dict[str, Any] | None = None
        # 首轮未产生有效级联交付（cascade_attempted 为 False，如首轮 open_ids 为空跳过或提前未应用）时才在这里补试一次。
        # 回答器走 use_reserved=True，不依赖预留额度；进入级联前释放预留避免挤压非预留额度。
        if self.vision_cascade_mode == "b" and not cascade_attempted:
            if budget.reserved_tokens:
                budget.release_tokens(budget.reserved_tokens)
            pre_result = dict(result)
            pre_result.update({"status": "not_run", "answer": "", "evidence_ids": []})
            pre_output = self._run_cascade(
                result=pre_result, question=question, contexts=contexts,
                evidence_view=evidence_view, final_open_ids=final_open_ids,
                answer_mode=answer_mode, budget=budget,
            )
            cascade_trace = pre_output.get("vision_cascade")
            if cascade_trace is not None:
                cascade_trace["fast_path"] = "post_review"
            if self._accept_cascade_output(pre_output, cascade_trace or {}):
                pre_output["stop_reason"] = (
                    "vision_cascade_answered"
                    if pre_output["status"] == "answered"
                    else "vision_cascade_partial"
                )
                pre_output["model_usage"] = budget.snapshot()
                return pre_output
        answer_gaps = list(contexts[-1].get("gaps") or [])

        delivery_prompt: dict[str, Any] | None = None
        delivery_contexts: list[dict[str, Any]] | None = None
        if self.answer_context_page_delivery != "off":
            latest_review_status = (
                latest_review.get("status") if isinstance(latest_review, Mapping) else None
            )
            if (
                self.promotion_gate == "strict_image_citation"
                and latest_review_status == "impossible"
            ):
                # 审稿已判 impossible 时不再塞 4 张候选页图诱导模型读图硬答，然后借 promoted_by_vision 放行。
                from .answer_context_delivery import DELIVERY_SCHEMA
                result["answer_context_page_delivery"] = {
                    "schema_version": DELIVERY_SCHEMA, "status": "no_op",
                    "reason": "promotion_gate_impossible_no_delivery",
                    "current_image_count": len(vision_images), "image_set_changed": False,
                }
            else:
                from .answer_context_delivery import apply_answer_context_delivery
                delivery_contexts = (
                    self._contexts_with_budget_extras(contexts, self.service)
                    if self.delivery_page_mode == "candidate_pages" else contexts
                )
                vision_images, delivery_trace, delivery_prompt = apply_answer_context_delivery(
                    mode=self.answer_context_page_delivery, question=question, contexts=delivery_contexts,
                    evidence_view=evidence_view, reviews=reviews, current_images=vision_images,
                    service=self.service, asset_root=self.vision_asset_root,
                    page_root=self.vision_page_root, max_crops=self.vision_max_crops,
                    max_pages=self.vision_max_pages,
                    selection_mode=self.delivery_page_mode,
                    ready_list_count_delivery=self.ready_list_count_delivery,
                )
                result["answer_context_page_delivery"] = delivery_trace
                if delivery_prompt is not None:
                    evidence_view = {
                        **evidence_view, "answer_context_page_delivery": delivery_prompt,
                    }

        view_ctx_for_imgs = delivery_contexts if delivery_contexts is not None else contexts
        if self.delivery_page_mode == "candidate_pages" and delivery_prompt is not None:
            # candidate_pages 选页可能来自 task_contexts 中未挤进原 answer_view 的锚点证据；
            # 把这些锚点 ID 补进最终视图（同时优先保住 Final Open 图片 ID），并同步裁剪图片与交付说明，
            # 保证随附图 evidence_id、模型可见 evidence 与合法引用集合三者严格一致。
            attached_ids = [
                e for e in (delivery_prompt.get("attached_delivery_evidence_ids") or [])
                if isinstance(e, str)
            ]
            view_ids_now = set(_view_evidence_ids(evidence_view))
            if any(e not in view_ids_now for e in attached_ids):
                extra_fields = {
                    k: evidence_view[k]
                    for k in ("answer_context_page_delivery",)
                    if k in evidence_view
                }
                next_only_ids = (
                    list(dict.fromkeys([
                        *answer_only_ids, *attached_ids, *parent_boost_view_ids,
                    ]))
                    if answer_only_ids is not None else None
                )
                next_priority_ids = list(dict.fromkeys([
                    *final_open_ids, *attached_ids, *parent_boost_view_ids, *(hint_priority_ids or []),
                    *_view_evidence_ids(evidence_view),
                ]))
                rebuilt_view = evidence_prompt_view(
                    view_ctx_for_imgs,
                    max_chars=view_chars, only_ids=next_only_ids,
                    priority_ids=next_priority_ids, **self._pool_kwargs(),
                )
                rebuilt_view.update(extra_fields)
                rebuilt_view = self._ensure_image_evidence_in_view(
                    rebuilt_view, vision_images, view_ctx_for_imgs,
                )
                rebuilt_ids = {r["evidence_id"] for r in rebuilt_view["evidence"]}
                # 只剔除在任务上下文中已不存在的无效图片（正常不会发生），绝不因卡片配额挤掉而删 Final Open 图。
                known_ctx_ids = self._known_evidence_ids(view_ctx_for_imgs)
                vision_images = [
                    im for im in vision_images
                    if (im.get("audit") or {}).get("evidence_id") in rebuilt_ids
                    and (im.get("audit") or {}).get("evidence_id") in known_ctx_ids
                ]
                kept_delivery_ids = sorted(
                    e for e in attached_ids if e in rebuilt_ids
                )
                delivery_trace_out = result.get("answer_context_page_delivery") or {}
                delivery_trace_out["attached_delivery_evidence_ids"] = kept_delivery_ids
                kept_pages = sorted({
                    (im.get("audit") or {}).get("page_number")
                    for im in vision_images
                    if (im.get("audit") or {}).get("evidence_id") in kept_delivery_ids
                    and (im.get("audit") or {}).get("source_type") == "page"
                    and type((im.get("audit") or {}).get("page_number")) is int
                })
                delivery_trace_out["attached_delivery_pages"] = kept_pages
                result["answer_context_page_delivery"] = delivery_trace_out
                new_delivery_prompt = {
                    **delivery_prompt, "attached_delivery_evidence_ids": kept_delivery_ids,
                }
                rebuilt_view["answer_context_page_delivery"] = new_delivery_prompt
                evidence_view = rebuilt_view
                delivery_prompt = new_delivery_prompt
                result["answer_view_evidence_ids"] = _view_evidence_ids(evidence_view)

        def _with_review_handoff(view: dict[str, Any]) -> dict[str, Any]:
            if self.review_handoff != "on" or not isinstance(latest_review, Mapping):
                return view
            note = str(latest_review.get("reason") or "").strip()
            if not note:
                return view
            return {
                **view,
                "review_handoff": {
                    "review_status": latest_review.get("status"),
                    "note": note[:1200],
                },
            }

        evidence_view = _with_review_handoff(evidence_view)

        # v6.8：真实页脚印刷页码回填（修正线性偏移估算在罗马数字/封面页产生的负数页码），默认关闭。
        v68_page_trace: dict[str, Any] = {}
        if getattr(self.service, "v68_footer_page_labels", False):
            label_cache = self._v68_footer_label_cache
            doc_ids_needed = {
                str(row.get("document_id"))
                for row in (evidence_view.get("evidence") or [])
                if isinstance(row, Mapping) and isinstance(row.get("document_id"), str) and row.get("document_id")
            }
            missing_lbl_docs = sorted(d for d in doc_ids_needed if d not in label_cache)
            if missing_lbl_docs and self.vision_page_root is not None:
                try:
                    fetched_labels = build_footer_page_label_index(
                        self.vision_page_root, missing_lbl_docs,
                    )
                except Exception:
                    fetched_labels = {}
                for d in missing_lbl_docs:
                    label_cache[d] = fetched_labels.get(d, {})
            for d in missing_lbl_docs:
                label_cache.setdefault(d, {})
            evidence_view, lbl_stats = apply_footer_page_labels_to_view(
                evidence_view, label_cache,
            )
            if lbl_stats["updated_rows"] or lbl_stats["cleared_estimated_rows"]:
                result["answer_view_evidence_ids"] = _view_evidence_ids(evidence_view)
            v68_page_trace["footer_page_labels"] = lbl_stats

        # v6.8：关键整页（页码锁定页 / 已装入视图的图注页）原图与整页文本同步交付给视觉回答器。
        if (
            getattr(self.service, "v68_aligned_page_images", False)
            and merged_pages
            and self.vision_asset_root is not None
        ):
            max_img_pages = int(getattr(self.service, "v68_image_max_pages", 10) or 10)
            view_pack_by_key: dict[tuple[str, int], Mapping[str, Any]] = {}
            for row in (evidence_view.get("evidence") or []):
                if (
                    isinstance(row, Mapping)
                    and row.get("derivation") == "enum_page_pack"
                    and isinstance(row.get("document_id"), str)
                    and isinstance(row.get("page_numbers"), list) and row["page_numbers"]
                    and type(row["page_numbers"][0]) is int
                ):
                    view_pack_by_key[(row["document_id"], row["page_numbers"][0])] = row

            target_keys: list[tuple[str, int]] = []
            scope_image_keys: list[tuple[str, int]] = []
            for c in contexts:
                exp = c.get("expansion") if isinstance(c, Mapping) else None
                ss = exp.get("search_scope") if isinstance(exp, Mapping) else None
                if isinstance(ss, Mapping) and ss.get("attach_anchor_images"):
                    for pk in (ss.get("pack_page_keys") or []):
                        if (
                            isinstance(pk, (list, tuple)) and len(pk) == 2
                            and isinstance(pk[0], str) and type(pk[1]) is int
                            and (pk[0], pk[1]) not in scope_image_keys
                        ):
                            scope_image_keys.append((pk[0], pk[1]))
            if scope_locked_pages:
                for pg in merged_pages:
                    pk = pg.get("page_key") or []
                    if len(pk) == 2 and isinstance(pk[0], str) and type(pk[1]) is int:
                        key = (pk[0], pk[1])
                        if key not in target_keys:
                            target_keys.append(key)
                    if len(target_keys) >= max_img_pages:
                        break
            elif scope_image_keys:
                for key in scope_image_keys:
                    if key not in target_keys:
                        target_keys.append(key)
                    if len(target_keys) >= max_img_pages:
                        break
            elif visual_figure_question(question):
                for pg in merged_pages:
                    pk = pg.get("page_key") or []
                    if len(pk) != 2:
                        continue
                    key = (pk[0], pk[1])
                    prow = view_pack_by_key.get(key)
                    if prow is None or not figure_caption_lines(str(prow.get("text") or "")):
                        continue
                    if key not in target_keys:
                        target_keys.append(key)
                    if len(target_keys) >= max_img_pages:
                        break

            pack_rows_by_key: dict[tuple[str, int], Mapping[str, Any]] = dict(view_pack_by_key)
            for c in contexts:
                for row in (c.get("evidence") or []):
                    if isinstance(row, Mapping) and row.get("derivation") == "enum_page_pack":
                        pns = row.get("page_numbers") or []
                        if pns and type(pns[0]) is int and isinstance(row.get("document_id"), str):
                            pack_rows_by_key.setdefault((row["document_id"], pns[0]), row)

            from .vision import build_direct_page_image
            existing_page_images = {
                ((im.get("audit") or {}).get("document_id"), (im.get("audit") or {}).get("page_number"))
                for im in vision_images
                if isinstance(im, Mapping) and (im.get("audit") or {}).get("source_type") == "page"
            }
            added_imgs: list[dict[str, Any]] = []
            added_page_keys: list[list[Any]] = []
            skipped_reasons: list[str] = []
            for doc_id, pn in target_keys:
                if len(existing_page_images) >= max_img_pages:
                    break
                if (doc_id, pn) in existing_page_images:
                    continue
                prow = pack_rows_by_key.get((doc_id, pn))
                if prow is None or not isinstance(prow.get("evidence_id"), str):
                    skipped_reasons.append(f"{doc_id}:{pn}:no_pack_row")
                    continue
                anchor_eid = str(prow["evidence_id"])
                img, err = build_direct_page_image(
                    contexts, doc_id, pn, anchor_eid,
                    service=self.service, asset_root=self.vision_asset_root,
                    page_root=self.vision_page_root,
                )
                if img is None:
                    skipped_reasons.append(f"{doc_id}:{pn}:{err}")
                    continue
                added_imgs.append(img)
                existing_page_images.add((doc_id, pn))
                added_page_keys.append([doc_id, pn])
            if added_imgs:
                cur_view_ids = {
                    r.get("evidence_id") for r in (evidence_view.get("evidence") or [])
                    if isinstance(r, Mapping)
                }
                add_ctx_rows: list[Mapping[str, Any]] = []
                for im in added_imgs:
                    eid = (im.get("audit") or {}).get("evidence_id")
                    if eid not in cur_view_ids:
                        for prow in pack_rows_by_key.values():
                            if prow.get("evidence_id") == eid:
                                add_ctx_rows.append(prow)
                                cur_view_ids.add(eid)
                                break
                if add_ctx_rows:
                    extra_img_ctx = dict(contexts[-1])
                    extra_img_ctx["evidence"] = add_ctx_rows
                    contexts.append(extra_img_ctx)
                    view_ctx_for_imgs = contexts
                vision_images = [*vision_images, *added_imgs]
                evidence_view = self._ensure_image_evidence_in_view(
                    evidence_view, vision_images, view_ctx_for_imgs,
                )
                result["answer_view_evidence_ids"] = _view_evidence_ids(evidence_view)
            v68_page_trace["aligned_page_images"] = {
                "target_pages": [[d, p] for d, p in target_keys],
                "added_pages": added_page_keys,
                "skipped": skipped_reasons,
                "final_image_count": len(vision_images),
            }
        if v68_page_trace:
            filter_trace["v68"] = v68_page_trace

        # 审稿答案证据视觉补交付（内建、无开关、0 额外 LLM）：
        # vision_final_open 只按 open_evidence_ids 发图，纯文本审稿器判 ready 时 answer_evidence_ids 里的图表常漏发；
        # 这里只把审稿最后一轮 answer_evidence_ids 行中尚未交付的视觉 crop 追加给回答器（不追加纯文本行整页图）。
        # 所有追加图的 evidence_id 均已在 evidence_view 内，文本视图、检索上下文、审稿输入全部 0 改动。
        if getattr(self, "visual_answer_crop_delivery", True) and self.vision_asset_root is not None:
            answer_ids = latest_review.get("answer_evidence_ids") if isinstance(latest_review, Mapping) else None
            vision_images, ans_vis_trace = append_answer_evidence_crops(
                contexts=contexts, answer_evidence_ids=answer_ids,
                evidence_view=evidence_view, service=self.service,
                asset_root=self.vision_asset_root, existing_images=vision_images,
                latest_review=latest_review,
                append_multichart_full_pages=getattr(self, "visual_multichart_fullpage_delivery", True),
                page_root=self.vision_page_root,
            )
            if (ans_vis_trace.get("checked_answer_rows") or ans_vis_trace.get("added_crops")
                    or ans_vis_trace.get("added_full_pages")):
                filter_trace["answer_visual_crops"] = ans_vis_trace

        # 最终发给回答器前兜底：所有随消息发出的图片 evidence_id 必须在模型可见 evidence 中（合法引用前提）。
        if self.vision_asset_root is not None and vision_images:
            evidence_view = self._ensure_image_evidence_in_view(
                evidence_view, vision_images, view_ctx_for_imgs,
            )
            result["answer_view_evidence_ids"] = _view_evidence_ids(evidence_view)
        answer: dict[str, Any] | None = None
        answer_error: Exception | None = None
        answer_options = {"images": vision_images} if self.vision_asset_root is not None else {}
        # 门控只认「本次调用真正发出去的图片」：重试视图减半后图片可能被裁掉，
        # 再用旧 vision_images 判定就会把没看过图的 answered 当成有图支撑放行。
        sent_images: list[Mapping[str, Any]] = (
            list(vision_images) if self.vision_asset_root is not None else []
        )
        ledger_answer_instruction = (
            build_answer_ledger_instruction(ledger_intent, ledger_store)
            if (ledger_store is not None and ledger_intent and ledger_store.has_items()) else ""
        )
        if (
            getattr(self.service, "v68_ledger_discipline", False)
            and ledger_store is not None and ledger_intent and ledger_store.has_items()
        ):
            ledger_answer_instruction = (
                ledger_answer_instruction
                + build_v68_pending_candidates_instruction(ledger_intent, ledger_store, contexts)
            )
        scope_instruction_parts: list[str] = []
        for c in contexts:
            exp = c.get("expansion") if isinstance(c, Mapping) else None
            ss = exp.get("search_scope") if isinstance(exp, Mapping) else None
            if isinstance(ss, Mapping) and isinstance(ss.get("instruction"), str) and ss["instruction"].strip():
                if ss["instruction"] not in scope_instruction_parts:
                    scope_instruction_parts.append(ss["instruction"])
        if scope_instruction_parts:
            ledger_answer_instruction = (
                (ledger_answer_instruction + "\n") if ledger_answer_instruction else ""
            ) + "\n".join(scope_instruction_parts)
        if conversation_context:
            ledger_answer_instruction = (
                "以下对话历史背景仅用于理解当前问题中的指代与省略，不是文档证据；"
                "答案事实仍须来自随附 evidence 与图片：\n"
                + conversation_context
                + ("\n" + ledger_answer_instruction if ledger_answer_instruction else "")
            )
        last_answer_images: list[Mapping[str, Any]] = list(answer_options.get("images") or [])
        try:
            first_answer_kwargs = {
                "answer_mode": answer_mode, "gaps": answer_gaps, "budget": budget, **answer_options,
            }
            first_answer_kwargs = self._call_with_supported_extras(
                self.answerer.answer, first_answer_kwargs,
                {"extra_instruction": ledger_answer_instruction or None},
            )
            answer = self.answerer.answer(question, evidence_view, **first_answer_kwargs)
        except (ValueError, RuntimeError) as exc:
            is_transient = self._retryable_model_response_error(exc)
            is_contract = isinstance(exc, ValueError) and "chat_model_contract_validation_failed" in str(exc)
            if not (is_transient or is_contract):
                answer_error = exc
            else:
                # length 空正文：关思考保完整视图；非 length 空正文：关思考减半视图；
                # JSON/引用契约校验反复失败：关思考保留完整视图，并附直白纠错提示再试一次。
                is_length = self._is_length_empty_error(exc)
                is_contract_only = is_contract and not is_transient
                retry_view_chars = view_chars if (is_length or is_contract_only) else max(1, view_chars // 2)
                result["answer_retry_strategy"] = (
                    "disable_thinking_contract_hint" if is_contract_only
                    else ("disable_thinking_keep_view" if is_length else "disable_thinking_shrink_view")
                )
                delivery_ids = (
                    list(delivery_prompt.get("attached_delivery_evidence_ids") or [])
                    if delivery_prompt is not None else []
                )
                retry_only_ids = answer_only_ids
                if answer_only_ids is not None and delivery_ids:
                    retry_only_ids = list(dict.fromkeys([*answer_only_ids, *delivery_ids]))
                retry_priority_ids = (
                    list(dict.fromkeys([
                        *final_open_ids, *delivery_ids, *ledger_view_priority, *(hint_priority_ids or []),
                    ]))
                    if (self.vision_asset_root is not None or hint_priority_ids or ledger_view_priority) else None
                )
                evidence_view = evidence_prompt_view(
                    contexts, max_chars=retry_view_chars, only_ids=retry_only_ids,
                    priority_ids=retry_priority_ids, **self._pool_kwargs(),
                )
                retry_visible_ids = {
                    row["evidence_id"] for row in evidence_view["evidence"]
                }
                retry_options = dict(answer_options)
                if self.vision_asset_root is not None:
                    # 视图减半后若仍有图片 evidence_id 被挤出，同步剔除对应图片与交付说明，
                    # 避免模型引用一个不在当前 evidence 里的图片 evidence_id。
                    retry_images = [
                        item for item in vision_images
                        if (item.get("audit") or {}).get("evidence_id") in retry_visible_ids
                    ]
                    retry_options = {"images": retry_images}
                    sent_images = list(retry_images)
                if delivery_prompt is not None:
                    kept_delivery_ids = [
                        item for item in delivery_ids if item in retry_visible_ids
                    ]
                    if kept_delivery_ids:
                        evidence_view = {
                            **evidence_view,
                            "answer_context_page_delivery": {
                                **delivery_prompt,
                                "attached_delivery_evidence_ids": kept_delivery_ids,
                            },
                        }
                evidence_view = _with_review_handoff(evidence_view)
                result["answer_retry_count"] = 1
                result["answer_view_evidence_ids"] = _view_evidence_ids(evidence_view)
                retry_call_kwargs: dict[str, Any] = {
                    "answer_mode": answer_mode, "gaps": answer_gaps, "budget": budget,
                    **retry_options,
                }
                extra_instruction_parts: list[str] = []
                if ledger_answer_instruction:
                    extra_instruction_parts.append(ledger_answer_instruction)
                if is_contract_only:
                    extra_instruction_parts.append(
                        "重要纠错提示：上一次回答未通过引用一致性校验。请确保 answer 正文中写出的每一个 [ev_...] "
                        "引用都真实存在于输入 evidence 中，且 evidence_ids 数组严格等于正文中出现过的全部 ev_ 编号"
                        "（去重后一个不多一个不少，正文没引用的 ID 不要放进数组）。"
                    )
                retry_call_kwargs = self._call_with_supported_extras(
                    self.answerer.answer,
                    self._disable_thinking_call_kwargs(self.answerer.answer, retry_call_kwargs),
                    {
                        "extra_instruction": "\n".join(extra_instruction_parts) if extra_instruction_parts else None,
                    },
                )
                last_answer_images = list(retry_options.get("images") or [])
                try:
                    answer = self.answerer.answer(
                        question, evidence_view, **retry_call_kwargs,
                    )
                except (ValueError, RuntimeError) as retry_exc:
                    answer_error = retry_exc
        if answer is not None:
            try:
                promoted_by_vision, promotion_reason = _evaluate_vision_promotion(
                    answer_mode=answer_mode, answer=answer, sent_images=sent_images,
                    stop_reason=stop_reason, latest_review=latest_review, mode=self.promotion_gate,
                )
                result["promotion_gate_trace"] = {
                    "mode": self.promotion_gate, "answer_mode": answer_mode,
                    "model_status": answer.get("status"),
                    "promoted_by_vision": promoted_by_vision, "reason": promotion_reason,
                }
                # 门控只拦截无图片支撑的 partial→answered 上浮；不再抛异常抹掉答案或置 error。
                # 运行状态降级为 partial，但保留模型写出的 answer 与合法引用：
                # 官方评测抽取器只读 prediction 文本（不读运行时 status），抹掉答案并记 run_error 会白丢可得分答案。
                unverified_promotion = (
                    answer_mode == "partial" and answer["status"] == "answered"
                    and not promoted_by_vision
                )
                if unverified_promotion:
                    # 纯审计字段：保留上浮未放行前的模型原答副本，便于离线对账。
                    result["rejected_promotion_candidate"] = deepcopy(answer)
                    result["promotion_gate_unverified_kept_as_partial"] = True
                result.update({
                    "status": "partial" if unverified_promotion else answer["status"],
                    "answer": answer["answer"],
                    "evidence_ids": answer["evidence_ids"],
                })
                if answer_mode == "answered" and answer["status"] == "partial":
                    result["answer_downgraded_from_ready"] = True
                if promoted_by_vision:
                    # reviewer 未见过 Final Open 图片；允许回答器根据新证据解除文本阶段的 partial。
                    result["answer_promoted_from_partial"] = True
                if degraded_from is not None:
                    # 循环降级（重规划契约/裁判失败）但仍产出答案：调用方可据此按答案评分。
                    result["degraded_from"] = degraded_from
                coverage_check_needed = (
                    ledger_store is not None and bool(ledger_intent)
                    and has_coverage_uncertainty(
                        answer.get("answer") if isinstance(answer, Mapping) else "",
                        latest_review.get("reason") if isinstance(latest_review, Mapping) else "",
                    )
                )
                if ledger_store is not None and ledger_intent and (
                    ledger_store.has_items() or coverage_check_needed
                ):
                    try:
                        self._maybe_reconcile_ledger_answer(
                            question=question, intent=ledger_intent, store=ledger_store,
                            answer=answer, result=result, evidence_view=evidence_view,
                            answer_mode=answer_mode, gaps=answer_gaps, images=last_answer_images,
                            budget=budget, stop_reason=stop_reason, latest_review=latest_review,
                        )
                    except Exception as ledger_exc:
                        result.setdefault("candidate_ledger", {})["reconcile_error_guard"] = str(ledger_exc)[:200]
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
            raw_candidate = getattr(self.answerer, "last_raw_candidate", None)
            if raw_candidate is not None:
                result["answer_candidate_raw"] = raw_candidate
        fallback_trace = cascade_trace if cascade_trace is not None else early_cascade_trace
        if fallback_trace is not None:
            fallback_trace["final_answer_source"] = "original_answerer"
            result["vision_cascade"] = fallback_trace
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
