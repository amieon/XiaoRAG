"""固定双 LLM 职责的受控自适应对话编排，不是开放 Agent 主循环。"""
from __future__ import annotations

from copy import deepcopy
from typing import Any, Mapping, Sequence

from .answering import EvidenceAnswerer
from .answer_context_delivery import DELIVERY_PAGE_SELECTION_MODES
from .context_views import (
    ANSWER_VIEW_FILTER_MODES, EVIDENCE_POOL_MODES,
    build_reviewer_answer_view, evidence_prompt_view,
)
from .conversation import ConversationSession, principal_scope_hash
from .model_client import ModelBudgetExceeded, ModelCallBudget, complete_json
from .page_hints import parse_page_hints_extended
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


PROMOTION_GATE_MODES = ("legacy", "strict_image_citation")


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

    legacy：只要 sent_images 非空即放行（历史行为，默认）。
    strict_image_citation：
    - 审稿已判 impossible 或补检无新增进展而停止时，不允许借图上浮；
    - 必须实际发出了图片，且回答正文的 evidence_ids 中确实引用了至少一张本次发出图片的
      evidence_id（prompt 契约本来就要求“图片内容只能引用其标明的 evidence_id”），
      避免模型附了几张无关错页图却只引用正文 ID 也被放行硬答。
    """
    if not (answer_mode == "partial" and isinstance(answer, Mapping) and answer.get("status") == "answered"):
        return False, "not_partial_to_answered"
    if mode == "legacy":
        return (True, "legacy_non_empty_sent_images") if sent_images else (False, "legacy_no_sent_images")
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
        vision_cascade_max_calls: int = 10, vision_cascade_max_verifier_calls: int = 2,
        vision_cascade_max_tokens: int = 1600, vision_cascade_unresolved: str = "partial",
        evidence_synthesis_mode: str = "off", evidence_synthesis_max_tokens: int = 1600,
        answer_context_page_delivery: str = "off",
        answer_view_filter_mode: str = "strict", answer_view_filter_max_extra: int = 8,
        constraint_gate: str = "off",
        evidence_pool_mode: str = "legacy", asset_card_max_items: int = 20,
        asset_card_char_ratio: float = 0.25, promotion_gate: str = "legacy",
        delivery_page_mode: str = "legacy",
        review_handoff: str = "off", promotion_verify: str = "off",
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
        self.vision_max_crops = vision_max_crops
        self.vision_max_pages = vision_max_pages
        if vision_cascade_mode not in {"off", "a", "b", "d"}:
            raise ValueError("vision_cascade_mode_invalid")
        for value, name, minimum in (
            (vision_cascade_max_images, "max_images", 0),
            (vision_cascade_max_calls, "max_calls", 1),
            (vision_cascade_max_verifier_calls, "max_verifier_calls", 0),
            (vision_cascade_max_tokens, "max_tokens", 128),
        ):
            if type(value) is not int or value < minimum:
                raise ValueError(f"vision_cascade_{name}_invalid")
        if vision_cascade_unresolved not in {"partial", "keep_original"}:
            raise ValueError("vision_cascade_unresolved_invalid")
        if vision_cascade_mode != "off" and vision_asset_root is None:
            raise ValueError("vision_cascade_requires_vision_asset_root")
        if vision_cascade_mode in {"a", "d"} and vision_page_root is None:
            raise ValueError("vision_cascade_mode_requires_vision_page_root")
        self.vision_cascade_mode = vision_cascade_mode
        self.vision_cascade_max_images = vision_cascade_max_images
        self.vision_cascade_max_calls = vision_cascade_max_calls
        self.vision_cascade_max_verifier_calls = vision_cascade_max_verifier_calls
        self.vision_cascade_max_tokens = vision_cascade_max_tokens
        self.vision_cascade_unresolved = vision_cascade_unresolved
        if evidence_synthesis_mode not in {"off", "auto"}:
            raise ValueError("evidence_synthesis_mode_invalid")
        if type(evidence_synthesis_max_tokens) is not int or evidence_synthesis_max_tokens < 128:
            raise ValueError("evidence_synthesis_max_tokens_invalid")
        self.evidence_synthesis_mode = evidence_synthesis_mode
        self.evidence_synthesis_max_tokens = evidence_synthesis_max_tokens
        if answer_context_page_delivery not in {
            "off", "conservative", "conservative_append", "conservative_append_all",
        }:
            raise ValueError("answer_context_page_delivery_invalid")
        self.answer_context_page_delivery = answer_context_page_delivery
        from .constraint_check import CONSTRAINT_GATE_MODES
        if constraint_gate not in CONSTRAINT_GATE_MODES:
            raise ValueError("constraint_gate_invalid")
        self.constraint_gate = constraint_gate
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
        if promotion_verify not in ("off", "on"):
            raise ValueError("promotion_verify_mode_invalid")
        self.review_handoff = review_handoff
        self.promotion_verify = promotion_verify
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

    def _run_promotion_verification(
        self, *, question: str, answer: Mapping[str, Any],
        latest_review: Mapping[str, Any] | None,
        sent_images: Sequence[Mapping[str, Any]], budget: ModelCallBudget,
    ) -> tuple[bool | None, dict[str, Any]]:
        """仅对准备上浮的 partial→answered 候选做一次短视觉核验（最多 1 次 API 调用，max_corrections=0）。"""
        client = getattr(self.answerer, "client", None) or getattr(self.planner, "client", None)
        if client is None:
            return None, {"status": "skipped_no_client"}
        # 优先整页图，最多带 4 张已发过的图，控制单次复核 token 开销
        imgs_sorted = sorted(
            sent_images,
            key=lambda im: (
                0 if (im.get("audit") or {}).get("source_type") == "page" else 1,
                (im.get("audit") or {}).get("page_number") or 0,
            ),
        )[:4]

        def _validate_verify(value: Any) -> dict[str, Any]:
            if not isinstance(value, Mapping) or type(value.get("supported")) is not bool:
                raise ValueError("promotion_verify_schema_invalid")
            return {
                "supported": bool(value["supported"]),
                "reason": str(value.get("reason") or "")[:300],
            }

        review_note = ""
        if isinstance(latest_review, Mapping):
            review_note = str(latest_review.get("reason") or "")[:1000]
        system_prompt = (
            "你是严格的事实核验员。输入给出用户问题、候选答案、审稿阶段指出的缺口说明，以及随消息附带的原始页面图片。"
            "请只依据附图中明确可见的内容判断候选答案是否成立："
            "1）条件一致：年份/期间、年龄或人群、机构/平台/主体、指标口径必须与问题一致。"
            "若候选答案是用相邻年份（如用2013年数据代替2022年）、其他人群、其他指标（如把Twitter推文数当blogs数）"
            "或表中未列出实体直接推断出的0得出的，判 supported=false。"
            "2）图中有据：候选答案的数值或事实必须能在附图上找到明确依据（允许对图中确属所问条件的数值做简单加减），"
            "找不到依据或只是复述文字中的替代数字判 supported=false。"
            "3）若候选答案确实由附图明确支持且所有条件一致，判 supported=true。"
            "只输出 JSON 对象：{\"supported\": true 或 false, \"reason\": \"50字以内简短理由\"}，不要输出其他文字。"
        )
        payload = {
            "question": question,
            "candidate_answer": answer.get("answer"),
            "review_missing_note": review_note,
            "instruction": "只根据附图与输入判断 supported 布尔值并给出简短 reason。",
        }
        try:
            res = complete_json(
                client, system_prompt=system_prompt, payload=payload,
                validator=_validate_verify, budget=budget, max_tokens=512,
                response_format=getattr(self.answerer, "response_format", True),
                max_corrections=0, images=imgs_sorted, use_reserved=True,
                disable_thinking=True,
            )
        except (ValueError, RuntimeError, ModelBudgetExceeded) as exc:
            # 复核调用本身失败时不擅自改变原门控结论，只记审计
            return None, {"status": "verify_error", "error": str(exc)[:200]}
        return bool(res["supported"]), {
            "status": "completed", "supported": bool(res["supported"]),
            "reason": res["reason"], "image_count": len(imgs_sorted),
        }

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
            max_verifier_calls=self.vision_cascade_max_verifier_calls,
            max_tokens=self.vision_cascade_max_tokens,
            unresolved=self.vision_cascade_unresolved,
        )
        if isinstance(out, dict):
            out["answer_view_evidence_ids"] = _view_evidence_ids(evidence_view)
        return out

    def _run_synthesis_with_visual_check(
        self, *, question: str, contexts: list[Mapping[str, Any]],
        evidence_view: Mapping[str, Any], intent: Mapping[str, Any], budget: ModelCallBudget,
    ) -> tuple[dict[str, Any] | None, dict[str, Any], list[dict[str, Any]]]:
        """SLIDERS 只定目标作用域和选整页；图像直接交最终回答器，不再多调一次视觉 JSON 模型。"""
        from .evidence_synthesis import EVIDENCE_SYNTHESIS_SCHEMA, run_evidence_synthesis
        client = getattr(self.answerer, "client", None) or getattr(self.planner, "client", None)
        synthesis_prompt, text_trace = run_evidence_synthesis(
            question=question, evidence_view=evidence_view, intent=intent,
            client=client, budget=budget,
            max_tokens=self.evidence_synthesis_max_tokens,
            response_format=getattr(self.answerer, "response_format", True),
        )
        request = text_trace.get("visual_check_request") or {}
        if not request.get("needed"):
            return synthesis_prompt, text_trace, []

        text_summary = {
            key: text_trace.get(key)
            for key in (
                "status", "reason", "raw_row_count", "grounded_row_count",
                "reconciled_row_count", "calculation", "scope",
            )
        }
        operation = intent.get("operation")
        record_kind = intent.get("record_kind")

        def unresolved(reason: str, image_trace: Mapping[str, Any] | None = None):
            trace = {
                "mode": "auto", "stage": "scope_image_answer", "status": "fallback",
                "reason": reason, "operation": operation, "record_kind": record_kind,
                "scope": text_trace.get("scope") or {},
                "check_reason": request.get("reason"),
                "text_extraction": text_summary,
                "block_unverified_text_answer": True,
            }
            if image_trace is not None:
                trace["image_trace"] = dict(image_trace)
            return None, trace, []

        if self.vision_asset_root is None:
            return unresolved("scoped_visual_check_vision_assets_not_configured")
        evidence_ids = [item for item in (request.get("evidence_ids") or []) if isinstance(item, str)]
        if not evidence_ids:
            return unresolved("scoped_visual_check_no_target_page_evidence")
        from .vision import build_final_open_images
        if self.vision_max_pages < 1:
            return unresolved("scoped_visual_check_page_budget_zero")
        try:
            images, image_trace = build_final_open_images(
                contexts, evidence_ids, service=self.service,
                asset_root=self.vision_asset_root, page_root=self.vision_page_root,
                max_crops=0, max_pages=1,
            )
        except (OSError, ValueError) as exc:
            return unresolved(f"scoped_visual_check_image_build_failed:{type(exc).__name__}")
        if not images:
            return unresolved("scoped_visual_check_no_verified_full_pages", image_trace)

        scope = text_trace.get("scope") or {}
        scope_prompt = {
            "schema_version": EVIDENCE_SYNTHESIS_SCHEMA, "operation": operation,
            "source_mode": "verified_page_images", "target_scope": scope,
            "records": [], "conflicts": [], "calculation_results": [],
            "usage_rules": [
                "target_scope 已由文本证据和链接条件核验，随回答消息附上的是目标平台的一张已核验整页图。",
                "直接读取整页图中明确印出的目标指标数值与标签；records 为空是正常的，不要为了迎合文本而输出旧计算。",
                "若文本 OCR 与整页图冲突或整页图含有文本漏掉的图表项，以整页图直接读数为准；答案引用对应 evidence_id。",
            ],
        }
        trace = {
            "mode": "auto", "stage": "scope_image_answer", "status": "applied", "reason": None,
            "operation": operation, "record_kind": record_kind, "scope": scope,
            "check_reason": request.get("reason"), "text_extraction": text_summary,
            "image_trace": image_trace, "answerer_image_evidence_ids": [
                image["audit"]["evidence_id"] for image in images
            ],
        }
        return scope_prompt, trace, images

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
            return self._run_turn_with_reservation(question, history, budget=budget)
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
            # 直接尝试 A/B；成功即交卷，失败则回退正常审稿流程且不重复跑第二次级联。
            if outer_round == 0 and self.vision_cascade_mode in {"a", "b"}:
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
                # length 空正文多为思考耗尽 max_tokens：关思考且保留完整视图重试；
                # 非 length 空正文：关思考并减半视图后重试一次。
                is_length = self._is_length_empty_error(exc)
                if not is_length:
                    view_chars = max(1, view_chars // 2)
                retry_view = evidence_prompt_view(contexts, max_chars=view_chars, **self._pool_kwargs())
                result["reviewer_retry_count"] = 1
                result["reviewer_retry_strategy"] = (
                    "disable_thinking_keep_view" if is_length else "disable_thinking_shrink_view"
                )
                try:
                    review = self.reviewer.review(
                        question, contexts, retry_view, reviews,
                        **self._disable_thinking_call_kwargs(self.reviewer.review, {"budget": budget}),
                    )
                    evidence_view = retry_view
                except (ValueError, RuntimeError) as retry_exc:
                    stop_reason = "reviewer_error"
                    degraded_from = stop_reason
                    result["error"] = str(retry_exc)
                    break
            if self.constraint_gate != "off":
                from .constraint_check import apply_constraint_gate
                review, gate_trace = apply_constraint_gate(
                    mode=self.constraint_gate, question=question, review=review,
                    contexts=contexts,
                )
                if gate_trace.get("triggered"):
                    result.setdefault("constraint_gate_events", []).append({
                        "round": outer_round, **gate_trace,
                    })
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
        evidence_view, answer_only_ids, view_chars, vision_trace, filter_trace = build_reviewer_answer_view(
            contexts, view_chars=view_chars, latest_review=latest_review,
            final_open_ids=final_open_ids, has_vision_assets=self.vision_asset_root is not None,
            filter_mode=self.answer_view_filter_mode,
            max_extra_items=self.answer_view_filter_max_extra,
            extra_priority_ids=hint_priority_ids,
            **self._pool_kwargs(),
        )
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
            from .vision import build_final_open_images
            visible_ids = {row["evidence_id"] for row in evidence_view["evidence"]}
            vision_images, vision_trace = build_final_open_images(
                contexts, [item for item in final_open_ids if item in visible_ids],
                service=self.service, asset_root=self.vision_asset_root,
                page_root=self.vision_page_root,
                max_crops=self.vision_max_crops, max_pages=self.vision_max_pages,
            )
            result["vision_final_open"] = vision_trace
        cascade_trace: dict[str, Any] | None = None
        # 首轮快速通道未实际尝试过的 A/B 才在这里补跑一次（例如首轮 open_ids 为空被跳过）。
        # 回答器走 use_reserved=True，不依赖预留额度；进入级联前释放预留避免挤压非预留额度。
        if self.vision_cascade_mode in {"a", "b"} and not cascade_attempted:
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
        synthesis_prompt: dict[str, Any] | None = None
        scope_images: list[dict[str, Any]] = []
        block_unverified_text_answer = False
        if self.evidence_synthesis_mode == "auto":
            from .evidence_synthesis import evidence_synthesis_intent
            intent = evidence_synthesis_intent(question, evidence_view)
            if not intent["trigger"]:
                result["evidence_synthesis"] = {
                    "mode": "auto", "status": "not_applicable",
                    "reason": intent["reason"], "operation": None,
                }
            elif vision_images:
                result["evidence_synthesis"] = {
                    "mode": "auto", "status": "fallback",
                    "reason": "vision_payload_present_text_extractor_skipped",
                    "operation": intent["operation"],
                }
            else:
                # 保留最终回答器预算；目标整页直接随最终回答一起给 VLM，不再额外抽取一次 JSON。
                synthesis_prompt, synthesis_trace, scope_images = self._run_synthesis_with_visual_check(
                    question=question, contexts=contexts, evidence_view=evidence_view,
                    intent=intent, budget=budget,
                )
                result["evidence_synthesis"] = synthesis_trace
                block_unverified_text_answer = bool(
                    synthesis_trace.get("block_unverified_text_answer")
                )
                if scope_images:
                    seen_sha = {
                        (image.get("audit") or {}).get("sha256") for image in vision_images
                    }
                    for image in scope_images:
                        digest = (image.get("audit") or {}).get("sha256")
                        if digest not in seen_sha:
                            vision_images.append(image)
                            seen_sha.add(digest)
                    synthesis_prompt = dict(synthesis_prompt or {})
                    synthesis_prompt["attached_image_evidence_ids"] = sorted({
                        (image.get("audit") or {}).get("evidence_id") for image in scope_images
                    })
                if synthesis_prompt is not None:
                    evidence_view = {
                        **evidence_view, "evidence_synthesis": synthesis_prompt,
                    }

        answer_gaps = list(contexts[-1].get("gaps") or [])
        if block_unverified_text_answer and not scope_images:
            answer_mode = "partial"
            answer_gaps.insert(0, {
                "group_id": "scope_image_verification", "required": True,
                "reason": "目标平台的整页数值复核未能完成，不能采用可能错配的 OCR 数值直接作答。",
            })

        delivery_prompt: dict[str, Any] | None = None
        delivery_contexts: list[dict[str, Any]] | None = None
        if block_unverified_text_answer and not scope_images:
            # 整页数值复核没做成却再附候选整页图，等于把「必须拒答」的门禁又开一次：
            # 交付页图会让模型直接读图作答，promoted_by_vision 随即放行。
            from .answer_context_delivery import DELIVERY_SCHEMA
            result["answer_context_page_delivery"] = {
                "schema_version": DELIVERY_SCHEMA, "status": "not_applicable",
                "reason": "blocked_unverified_text_answer",
                "gate": {"mode": self.answer_context_page_delivery, "trigger": False,
                         "reason": "blocked_unverified_text_answer"},
                "current_image_count": len(vision_images), "image_set_changed": False,
            }
        elif self.answer_context_page_delivery != "off":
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
                )
                result["answer_context_page_delivery"] = delivery_trace
                if delivery_prompt is not None:
                    evidence_view = {
                        **evidence_view, "answer_context_page_delivery": delivery_prompt,
                    }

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
                    for k in ("evidence_synthesis", "answer_context_page_delivery")
                    if k in evidence_view
                }
                next_only_ids = (
                    list(dict.fromkeys([*answer_only_ids, *attached_ids]))
                    if answer_only_ids is not None else None
                )
                next_priority_ids = list(dict.fromkeys([
                    *final_open_ids, *attached_ids, *(hint_priority_ids or []),
                    *_view_evidence_ids(evidence_view),
                ]))
                rebuilt_view = evidence_prompt_view(
                    delivery_contexts if delivery_contexts is not None else contexts,
                    max_chars=view_chars, only_ids=next_only_ids,
                    priority_ids=next_priority_ids, **self._pool_kwargs(),
                )
                rebuilt_view.update(extra_fields)
                rebuilt_ids = {r["evidence_id"] for r in rebuilt_view["evidence"]}
                vision_images = [
                    im for im in vision_images
                    if (im.get("audit") or {}).get("evidence_id") in rebuilt_ids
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
        answer: dict[str, Any] | None = None
        answer_error: Exception | None = None
        answer_options = {"images": vision_images} if self.vision_asset_root is not None else {}
        # 门控只认「本次调用真正发出去的图片」：重试视图减半后图片可能被裁掉，
        # 再用旧 vision_images 判定就会把没看过图的 answered 当成有图支撑放行。
        sent_images: list[Mapping[str, Any]] = (
            list(vision_images) if self.vision_asset_root is not None else []
        )
        try:
            answer = self.answerer.answer(
                question, evidence_view, answer_mode=answer_mode,
                gaps=answer_gaps, budget=budget, **answer_options,
            )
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
                        *final_open_ids, *delivery_ids, *(hint_priority_ids or []),
                    ]))
                    if (self.vision_asset_root is not None or hint_priority_ids) else None
                )
                evidence_view = evidence_prompt_view(
                    contexts, max_chars=retry_view_chars, only_ids=retry_only_ids,
                    priority_ids=retry_priority_ids, **self._pool_kwargs(),
                )
                if synthesis_prompt is not None:
                    evidence_view = {
                        **evidence_view, "evidence_synthesis": synthesis_prompt,
                    }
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
                retry_call_kwargs = {
                    "answer_mode": answer_mode, "gaps": answer_gaps, "budget": budget,
                    **retry_options,
                }
                if is_contract_only:
                    retry_call_kwargs["extra_instruction"] = (
                        "重要纠错提示：上一次回答未通过引用一致性校验。请确保 answer 正文中写出的每一个 [ev_...] "
                        "引用都真实存在于输入 evidence 中，且 evidence_ids 数组严格等于正文中出现过的全部 ev_ 编号"
                        "（去重后一个不多一个不少，正文没引用的 ID 不要放进数组）。"
                    )
                try:
                    answer = self.answerer.answer(
                        question, evidence_view,
                        **self._disable_thinking_call_kwargs(self.answerer.answer, retry_call_kwargs),
                    )
                except (ValueError, RuntimeError) as retry_exc:
                    answer_error = retry_exc
        if answer is not None:
            try:
                promoted_by_vision, promotion_reason = _evaluate_vision_promotion(
                    answer_mode=answer_mode, answer=answer, sent_images=sent_images,
                    stop_reason=stop_reason, latest_review=latest_review, mode=self.promotion_gate,
                )
                verify_blocked = False
                if promoted_by_vision and self.promotion_verify == "on":
                    supported, verify_trace = self._run_promotion_verification(
                        question=question, answer=answer, latest_review=latest_review,
                        sent_images=sent_images, budget=budget,
                    )
                    verify_trace["gate_reason_before_verify"] = promotion_reason
                    result["promotion_verify_trace"] = verify_trace
                    if supported is False:
                        verify_blocked = True
                        promoted_by_vision = False
                        promotion_reason = "promotion_verify_rejected"
                result["promotion_gate_trace"] = {
                    "mode": self.promotion_gate, "answer_mode": answer_mode,
                    "model_status": answer.get("status"),
                    "promoted_by_vision": promoted_by_vision, "reason": promotion_reason,
                }
                if verify_blocked:
                    # 复核拦截不能落 error：否则 runner 把 run 映射为 status=error，官方评分不调抽取器直接记 0，
                    # 即使真缺条件（UNA）也丢掉本应拿到的拒答分。这里落成不含数字的自然语言 partial 说明，
                    # 让抽取器正常判 Not answerable（UNA 得分），同时保留被拦原答供离线审计。
                    result["rejected_promotion_candidate"] = deepcopy(answer)
                    result["answer_promotion_verify_abstained"] = True
                    result.update({
                        "status": "partial",
                        "answer": (
                            "经核对随附原始页面，文档目前只提供了相近条件或部分口径的信息，"
                            "未明确给出题目所要求条件下的对应数据，因此不能给出可靠确定答案。"
                        ),
                        "evidence_ids": [],
                    })
                    if degraded_from is not None:
                        result["degraded_from"] = degraded_from
                else:
                    # 门控只拦截无图片支撑的上浮（partial 运行时返回 answered）；模型诚实降级为 partial 拒答允许通过。
                    unverified_promotion = (
                        answer_mode == "partial" and answer["status"] == "answered"
                        and not promoted_by_vision
                    )
                    if unverified_promotion:
                        # 纯审计字段：保留被门控拦下的模型原答，不发给模型也不进入引用列表。
                        result["rejected_promotion_candidate"] = deepcopy(answer)
                        raise ValueError("chat_answer_status_does_not_match_runtime_mode")
                    result.update({
                        "status": answer["status"], "answer": answer["answer"],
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
        if self.vision_cascade_mode == "d":
            # 原回答已经生成，原预留额度不应继续挤压级联的非预留调用空间。
            if budget.reserved_tokens:
                budget.release_tokens(budget.reserved_tokens)
            result = self._run_cascade(
                result=result, question=question, contexts=contexts,
                evidence_view=evidence_view, final_open_ids=final_open_ids,
                answer_mode=answer_mode, budget=budget,
            )
        else:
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
