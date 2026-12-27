"""XiaoRAG 本地评测运行器：真实检索／回答、逐题落盘和严格续跑。"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any, Iterable, Mapping

from hybrid_retrieval.hybrid import (
    LocalBm25Session,
    LocalDenseHybridSession,
    fuse_rrf,
)
from online import (
    AdaptiveChatEngine,
    EvidenceAnswerer,
    EvidenceReviewer,
    EvidenceTaskService,
    PlanGuardrails,
    QueryPlanner,
    build_query_plan,
    fingerprint_index,
)

from .evidence import EVAL_RUN_SCHEMA, validate_eval_run
from .io import (
    canonical_json,
    jsonl_bytes,
    prepare_empty_output_directory,
    read_jsonl,
    write_json,
    write_jsonl,
)


RUN_MANIFEST_SCHEMA = "eval-run-manifest.v1"
_CITATION = re.compile(r"\s*\[ev_[A-Za-z0-9_-]+\]")


def empty_history() -> dict[str, Any]:
    return {
        "summary": "", "summary_is_not_evidence": True, "recent_turns": [],
        "omitted_unsummarized_turn_count": 0, "history_chars": 0,
        "history_char_limit": 7000,
    }


def prediction_without_citations(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    return _CITATION.sub("", value).strip()


def _record_observations(
    observations: list[dict[str, Any]], hits: Iterable[Mapping[str, Any]],
) -> None:
    """记录实际返回命中的页与排名；同一命中的重复页只记一次。"""
    for fallback_rank, hit in enumerate(hits, 1):
        rank = hit.get("rank") or fallback_rank
        pages = hit.get("page_numbers") or []
        for page in dict.fromkeys(pages):
            observations.append({
                "document_id": hit["document_id"], "page_number": page,
                "unit_id": hit["unit_id"], "rank": rank,
            })


class LocalBm25TaskSession(LocalBm25Session):
    """EvidenceTaskService 的本地 BM25 适配器；明确不是 dense／RRF 混合会话。"""

    def __init__(self, index_dir: str | Path) -> None:
        super().__init__(index_dir)
        self.observations: list[dict[str, Any]] = []
        # 本次检索观测的起点；服务层 observe_final_hits 只覆盖这一段，不清掉此前各次检索。
        self._observation_mark = 0

    def reset_observations(self) -> None:
        self.observations = []
        self._observation_mark = 0

    def observe_final_hits(self, hits) -> None:
        """服务层完成 CE／降权后覆盖「本次检索」的 RRF 观测，保留此前各次检索的观测。"""
        mark = getattr(self, "_observation_mark", 0)
        if type(mark) is not int or mark < 0 or mark > len(self.observations):
            mark = 0
        del self.observations[mark:]
        self._observation_mark = mark
        _record_observations(self.observations, hits)

    def search(
        self, query: str, *, top_k: int = 10, candidate_k: int = 50,
        rrf_k: int = 60, dense_weight: float = 1.0, bm25_weight: float = 1.0,
        allowed_unit_ids=None,
    ) -> list[dict[str, Any]]:
        # 记下本次观测起点：服务层随后只覆盖这一段，多轮检索的 retrieved 不会被最后一轮清空。
        self._observation_mark = len(self.observations)
        # candidate_k 只扩大 BM25 候选；dense_weight/rrf_k 不制造虚假的 dense 排名。
        hits = super().search(
            query, top_k=max(top_k, candidate_k), allowed_unit_ids=allowed_unit_ids,
        )[:top_k]
        _record_observations(self.observations, hits)
        return hits


class LocalHybridTaskSession(LocalDenseHybridSession):
    """EvidenceTaskService 的本地 dense＋BM25 RRF 适配器。

    融合参数在构造时冻结：运行期计划给出的 rrf_k／dense_weight／bm25_weight 不再生效，
    保证 run-manifest 里记录的配置完全决定检索行为。
    """

    def __init__(
        self, index_dir: str | Path, *, rrf_k: int = 60, dense_weight: float = 1.0,
        bm25_weight: float = 1.0, device: str = "cpu", batch_size: int = 16,
    ) -> None:
        super().__init__(index_dir, device=device, batch_size=batch_size)
        # 用融合函数自身校验参数，构造期就失败关闭，而不是跑完第一题才报错。
        fuse_rrf([], [], top_k=1, candidate_k=1, rrf_k=rrf_k,
                 dense_weight=dense_weight, bm25_weight=bm25_weight)
        self.frozen_rrf_k = rrf_k
        self.frozen_dense_weight = dense_weight
        self.frozen_bm25_weight = bm25_weight
        self.observations: list[dict[str, Any]] = []
        # 本次检索观测的起点；服务层 observe_final_hits 只覆盖这一段，不清掉此前各次检索。
        self._observation_mark = 0

    def reset_observations(self) -> None:
        self.observations = []
        self._observation_mark = 0

    def observe_final_hits(self, hits) -> None:
        """服务层完成 CE／降权后覆盖「本次检索」的 RRF 观测，保留此前各次检索的观测。"""
        mark = getattr(self, "_observation_mark", 0)
        if type(mark) is not int or mark < 0 or mark > len(self.observations):
            mark = 0
        del self.observations[mark:]
        self._observation_mark = mark
        _record_observations(self.observations, hits)

    def search(
        self, query: str, *, top_k: int = 10, candidate_k: int = 50,
        rrf_k: int = 60, dense_weight: float = 1.0, bm25_weight: float = 1.0,
        allowed_unit_ids=None,
    ) -> list[dict[str, Any]]:
        # 记下本次观测起点：服务层随后只覆盖这一段，多轮检索的 retrieved 不会被最后一轮清空。
        self._observation_mark = len(self.observations)
        # 计划侧权重被有意忽略：见类文档。
        hits = super().search(
            query, top_k=top_k, candidate_k=candidate_k,
            rrf_k=self.frozen_rrf_k, dense_weight=self.frozen_dense_weight,
            bm25_weight=self.frozen_bm25_weight, allowed_unit_ids=allowed_unit_ids,
        )
        _record_observations(self.observations, hits)
        return hits


def _context_observations(result: Mapping[str, Any]) -> list[dict[str, Any]]:
    evidence = {
        row.get("evidence_id"): row
        for context in result.get("task_contexts") or []
        for row in context.get("evidence") or []
        if isinstance(row, Mapping)
    }
    rows = []
    # answer_view_evidence_ids 是实际送入回答器的视图证据；旧 result 或测试桩没有该字段时回退引用 ID。
    raw_ids = result.get("answer_view_evidence_ids")
    source_ids = raw_ids if isinstance(raw_ids, list) else (result.get("evidence_ids") or [])
    for evidence_id in dict.fromkeys(item for item in source_ids if isinstance(item, str)):
        row = evidence.get(evidence_id)
        if not row:
            continue
        for page in dict.fromkeys(row.get("page_numbers") or []):
            rows.append({
                "document_id": row["document_id"], "page_number": page,
                "unit_id": row.get("unit_id", ""), "rank": None,
            })
    return rows


def _zero_eligible_reason(result: Mapping[str, Any]) -> str | None:
    reasons = sorted({
        gap.get("reason")
        for context in result.get("task_contexts") or []
        for gap in context.get("gaps") or []
        if isinstance(gap, Mapping) and isinstance(gap.get("reason"), str)
    })
    if "no_permission_and_quality_eligible_candidates" in reasons:
        return "no_permission_and_quality_eligible_candidates"
    return None


def _preflight_eligible_candidate(
    session: LocalBm25TaskSession, task: Mapping[str, Any], config: Mapping[str, Any],
) -> None:
    documents = {row["document_id"] for row in task["documents"]}
    qualities = set(config["accepted_quality_statuses"])
    principals = set(config["principals"])
    for unit in session.units_by_id.values():
        if unit.get("document_id") not in documents:
            continue
        if unit.get("quality_status", "unknown") not in qualities:
            continue
        security = unit.get("security")
        if not isinstance(security, Mapping):
            continue
        allowed = security.get("allowed_principals")
        if isinstance(allowed, list) and principals.intersection(allowed):
            return
    raise ValueError(f"eval_no_permission_or_quality_eligible_candidates:{task['task_id']}")


def run_from_chat_result(
    task: Mapping[str, Any], result: Mapping[str, Any], retrieved: list[dict[str, Any]],
) -> dict[str, Any]:
    status = result.get("status")
    stop_reason = result.get("stop_reason")
    error = None
    prediction = prediction_without_citations(result.get("answer"))
    if status in {"answered", "partial"}:
        # 重规划契约/裁判降级但仍产出答案文本时，按答案评分而不是记运行错误；
        # 只有完全没有可用答案时才记 error，避免把"证据不足"这类可评答案丢掉。
        degraded = result.get("degraded_from")
        if result.get("error") and not (
            degraded in {"replan_contract_error", "reviewer_error"} and prediction.strip()
        ):
            mapped = "error"
            error = str(result["error"])
        else:
            mapped = "impossible" if stop_reason == "reviewer_impossible" else "answered"
    elif status == "insufficient":
        zero_eligible = _zero_eligible_reason(result)
        mapped = "error" if zero_eligible else "impossible"
        if zero_eligible:
            error = f"eval_configuration_{zero_eligible}"
    elif status == "clarify":
        mapped = "clarify"
    else:
        mapped = "error"
        error = str(result.get("error") or stop_reason or status or "unknown_chat_error")
    run = {
        "schema_version": EVAL_RUN_SCHEMA,
        "task_id": task["task_id"],
        "prediction": prediction,
        "status": mapped,
        "retrieved": retrieved,
        "context_evidence": _context_observations(result),
        "error": error,
    }
    return validate_eval_run(run, task)


def _answer_output_instruction(
    task: Mapping[str, Any], *, condition_fidelity: bool = False, eval_contract_v2: bool = False,
) -> str:
    # 仅评测 --concise-answers 开启时注入；严禁读取 task["answer_spec"]（防金标类型/数值泄漏）。
    # 通用拒答与 Final Open 规则已在基础 prompt 说明，这里只补评测格式契约与防猜极值约束。
    from online.answering import (
        CONDITION_FIDELITY_EVAL_EXTRA, EVAL_ANSWER_CONTRACT_PROMPT, EVAL_ANSWER_CONTRACT_V2_EXTRA,
    )

    _ = task
    base = (
        "本次为基准评测，answer_mode=answered（含 Final Open 图片补足后改为 status=answered）时，"
        "答案主体取最短充分的原文短语或数值，不写背景与计算过程，仍须追加真实 [evidence_id] 引用。"
        + EVAL_ANSWER_CONTRACT_PROMPT
        + "若问题要求最大、最高、排名或完整比较，而证据未覆盖全部必要比较对象，"
        "不得给出确定答案、名次或唯一候选，也不得把当前唯一可见候选当成第一名。"
    )
    out = base + (CONDITION_FIDELITY_EVAL_EXTRA if condition_fidelity else "")
    if eval_contract_v2:
        out += EVAL_ANSWER_CONTRACT_V2_EXTRA
    return out


class DirectQueryPlanner:
    """显式评测基线：首计划不调用 LLM，只建立单组语义检索。"""

    def __init__(self, client: Any, task: Mapping[str, Any], guardrails: PlanGuardrails) -> None:
        self.client = client
        self.task = task
        self.guardrails = guardrails

    def plan(self, question: str, history: Mapping[str, Any], *, budget: Any) -> dict[str, Any]:
        # 直接基线不调用规划模型，直接用满运行时允许的检索预算（不再写死 top_k=10）。
        top_k = min(self.guardrails.max_top_k, self.guardrails.max_candidate_k)
        candidate_k = min(max(top_k, 50), self.guardrails.max_candidate_k)
        plan = build_query_plan(
            question, task_type="semantic",
            document_ids=[row["document_id"] for row in self.task["documents"]],
            limits={
                "top_k": top_k, "candidate_k": candidate_k,
                "max_refill_rounds": self.guardrails.max_refill_rounds,
                "context_budget_chars": self.guardrails.max_context_budget_chars,
            },
        )
        return self.guardrails.constrain(plan)


def _engine_for_task(
    *, service: EvidenceTaskService, client: Any, task: Mapping[str, Any], config: Mapping[str, Any],
) -> AdaptiveChatEngine:
    guard = config["guardrails"]
    guardrails = PlanGuardrails(
        max_groups=guard["max_groups"], max_top_k=guard["max_top_k"],
        max_candidate_k=guard["max_candidate_k"],
        max_context_budget_chars=guard["max_context_budget_chars"],
        max_refill_rounds=guard["max_refill_rounds"],
        allowed_document_ids=tuple(row["document_id"] for row in task["documents"]),
    )
    response_format = config["response_format"]
    chat = config["chat"]
    planner = (
        DirectQueryPlanner(client, task, guardrails) if config.get("direct_plan")
        else QueryPlanner(
            client, guardrails=guardrails, max_tokens=config["planner_max_tokens"],
            response_format=response_format,
        )
    )
    condition_fidelity = bool(config.get("condition_fidelity_prompt", False))
    eval_v2 = bool(config.get("eval_contract_v2", False))
    reviewer_extra = ""
    answerer_extra = ""
    if condition_fidelity:
        from online.planner import (
            CONDITION_FIDELITY_REVIEWER_EXTRA, CONDITION_FIDELITY_REVIEWER_EXTRA_V2,
        )
        from online.answering import (
            CONDITION_FIDELITY_ANSWERER_EXTRA, CONDITION_FIDELITY_ANSWERER_EXTRA_V2,
        )
        reviewer_extra = CONDITION_FIDELITY_REVIEWER_EXTRA_V2 if eval_v2 else CONDITION_FIDELITY_REVIEWER_EXTRA
        answerer_extra = CONDITION_FIDELITY_ANSWERER_EXTRA_V2 if eval_v2 else CONDITION_FIDELITY_ANSWERER_EXTRA
    if eval_v2:
        from online.planner import REVIEWER_REFILL_QUERY_V2_EXTRA
        reviewer_extra = (reviewer_extra + "\n" + REVIEWER_REFILL_QUERY_V2_EXTRA).strip()
    return AdaptiveChatEngine(
        service=service, principals=set(config["principals"]),
        planner=planner,
        reviewer=EvidenceReviewer(
            client, max_tokens=config["reviewer_max_tokens"], response_format=response_format,
            guardrails=guardrails, extra_system_rules=reviewer_extra,
        ),
        answerer=EvidenceAnswerer(
            client, max_tokens=config["answer_max_tokens"], response_format=response_format,
            output_instruction=(
                _answer_output_instruction(
                    task, condition_fidelity=condition_fidelity, eval_contract_v2=eval_v2,
                )
                if config.get("concise_answers") else ""
            ),
            system_prompt_extra=answerer_extra,
            citation_repair=config.get("citation_repair", "off"),
        ),
        guardrails=guardrails, max_replan_rounds=chat["max_replan_rounds"],
        max_search_calls=chat["max_search_calls"],
        evidence_view_chars=chat["evidence_view_chars"],
        max_model_calls=chat["max_model_calls"], max_model_tokens=chat["max_model_tokens"],
        vision_asset_root=(
            str(service.session.index_dir) if config.get("vision_final_open") else None
        ),
        vision_page_root=config.get("vision_page_root"),
        vision_max_crops=config.get("vision_max_crops", 4),
        vision_max_pages=config.get("vision_max_pages", 2),
        vision_cascade_mode=config.get("vision_cascade_mode", "off"),
        vision_cascade_max_images=config.get("vision_cascade_max_images", 8),
        vision_cascade_max_calls=config.get("vision_cascade_max_calls", 10),
        vision_cascade_max_verifier_calls=config.get("vision_cascade_max_verifier_calls", 2),
        vision_cascade_max_tokens=config.get("vision_cascade_max_tokens", 1600),
        vision_cascade_unresolved=config.get("vision_cascade_unresolved", "partial"),
        evidence_synthesis_mode=config.get("evidence_synthesis", "off"),
        evidence_synthesis_max_tokens=config.get("evidence_synthesis_max_tokens", 1600),
        answer_context_page_delivery=config.get("answer_context_page_delivery", "off"),
        answer_view_filter_mode=config.get("answer_view_filter_mode", "strict"),
        answer_view_filter_max_extra=config.get("answer_view_filter_max_extra", 8),
        constraint_gate=config.get("constraint_gate", "off"),
        evidence_pool_mode=config.get("evidence_pool_mode", "legacy"),
        asset_card_max_items=config.get("asset_card_max_items", 20),
        asset_card_char_ratio=config.get("asset_card_char_ratio", 0.25),
        promotion_gate=config.get("promotion_gate", "legacy"),
        delivery_page_mode=config.get("delivery_page_mode", "legacy"),
        review_handoff=config.get("review_handoff", "off"),
        promotion_verify=config.get("promotion_verify", "off"),
    )


def _validate_resume(output: Path, frozen: Mapping[str, Any], tasks: list[Mapping[str, Any]]):
    manifest_path = output / "run-manifest.json"
    if not manifest_path.is_file():
        raise ValueError("eval_resume_manifest_missing")
    from .io import read_json
    previous = read_json(manifest_path)
    if previous.get("schema_version") != RUN_MANIFEST_SCHEMA or previous.get("frozen") != frozen:
        raise ValueError("eval_resume_frozen_config_mismatch")
    if previous.get("status") == "completed":
        raise ValueError("eval_resume_run_already_completed")
    runs = read_jsonl(output / "runs.jsonl") if (output / "runs.jsonl").is_file() else []
    if len(runs) > len(tasks):
        raise ValueError("eval_resume_run_count_exceeds_tasks")
    for index, run in enumerate(runs):
        if run.get("task_id") != tasks[index]["task_id"]:
            raise ValueError("eval_resume_runs_are_not_task_order_prefix")
        validate_eval_run(run, tasks[index])
    return runs


def run_xiaorag_evaluation(
    tasks: Iterable[Mapping[str, Any]], task_manifest: Mapping[str, Any], *,
    index_dir: str | Path, output_dir: str | Path, client: Any,
    config: Mapping[str, Any], resume: bool = False, engine_factory=None,
) -> dict[str, Any]:
    tasks = list(tasks)
    task_hash = hashlib.sha256(jsonl_bytes(tasks)).hexdigest()
    if task_manifest.get("task_set_sha256") != task_hash:
        raise ValueError("eval_task_set_sha256_mismatch")
    index_id = fingerprint_index(index_dir)
    settings = canonical_config(config)
    backend = settings.pop("retrieval_backend", "local_bm25")
    fusion = {
        "rrf_k": settings.pop("retrieval_rrf_k", 60),
        "dense_weight": settings.pop("retrieval_dense_weight", 1.0),
        "bm25_weight": settings.pop("retrieval_bm25_weight", 1.0),
    }
    device = settings.pop("retrieval_device", "cpu")
    embed_batch_size = settings.pop("retrieval_embed_batch_size", 16)
    if backend == "local_bm25":
        if fusion != {"rrf_k": 60, "dense_weight": 1.0, "bm25_weight": 1.0}:
            raise ValueError("eval_local_bm25_backend_ignores_fusion_weights")
        session = LocalBm25TaskSession(index_dir)
        backend_frozen: dict[str, Any] = {}
    elif backend == "local_hybrid":
        session = LocalHybridTaskSession(
            index_dir, device=device, batch_size=embed_batch_size, **fusion,
        )
        backend_frozen = {
            "embedding_model": session.model_id,
            "embedding_device": device,
            "embedding_batch_size": embed_batch_size,
            "retrieval_rrf_k": fusion["rrf_k"],
            "retrieval_dense_weight": fusion["dense_weight"],
            "retrieval_bm25_weight": fusion["bm25_weight"],
        }
    else:
        raise ValueError(f"eval_unsupported_retrieval_backend:{backend}")
    required_docs = {row["document_id"] for task in tasks for row in task["documents"]}
    index_docs = {row.get("document_id") for row in session.units_by_id.values()}
    missing = sorted(required_docs - index_docs)
    if missing:
        raise ValueError(f"eval_index_missing_task_documents:{','.join(missing)}")
    reranker = None
    reranker_model = settings.get("reranker_model")
    if reranker_model:
        from hybrid_retrieval.reranking import CrossEncoderReranker
        reranker = CrossEncoderReranker(
            reranker_model, device=settings.get("reranker_device", "cpu"),
            batch_size=settings.get("reranker_batch_size", 8),
            max_length=settings.get("reranker_max_length", 512),
            allow_download=False,
        )
    service = EvidenceTaskService(
        session, index_id=index_id, reranker=reranker,
        rerank_k=settings.get("rerank_k", 50),
        boilerplate_demotion=settings.get("boilerplate_demotion", False),
        accepted_quality_statuses=tuple(config["accepted_quality_statuses"]),
        evidence_source="knowledge_units",
        routing={
            "neighbor_expansion": config.get("neighbor_expansion", "off"),
            "context_pool_mode": config.get("evidence_pool_mode", "legacy"),
            "page_hint_mode": config.get("page_hint_mode", "hard"),
            "page_direct_max_units": config.get("page_direct_max_units", 24),
        },
    )
    frozen = {
        **settings, "task_set_sha256": task_hash,
        "index_id": index_id, "retrieval_backend": backend, **backend_frozen,
    }
    output = Path(output_dir)
    if resume:
        runs = _validate_resume(output, frozen, tasks)
    else:
        prepare_empty_output_directory(output)
        runs = []
    engine_factory = engine_factory or _engine_for_task
    manifest = {
        "schema_version": RUN_MANIFEST_SCHEMA, "status": "running", "frozen": frozen,
        "task_count": len(tasks), "completed_tasks": len(runs),
        "error_count": sum(run["status"] == "error" for run in runs),
    }
    write_json(output / "run-manifest.json", manifest)
    for index in range(len(runs), len(tasks)):
        task = tasks[index]
        session.reset_observations()
        turn_path = output / "turns" / f"{index:06d}-{hashlib.sha256(task['task_id'].encode()).hexdigest()[:12]}.json"
        try:
            _preflight_eligible_candidate(session, task, frozen)
            engine = engine_factory(service=service, client=client, task=task, config=frozen)
            result = engine.run_turn(task["question"], empty_history())
            run = run_from_chat_result(task, result, session.observations)
            write_json(turn_path, {"task_id": task["task_id"], "result": result})
        except (ValueError, RuntimeError, OSError, KeyError) as exc:
            run = validate_eval_run({
                "schema_version": EVAL_RUN_SCHEMA, "task_id": task["task_id"],
                "prediction": "", "status": "error", "retrieved": session.observations,
                "context_evidence": [], "error": f"{type(exc).__name__}: {exc}",
            }, task)
            write_json(turn_path, {
                "task_id": task["task_id"],
                "error": {"error_type": type(exc).__name__, "error": str(exc)},
            })
        runs.append(run)
        write_jsonl(output / "runs.jsonl", runs)
        manifest.update({
            "completed_tasks": len(runs),
            "error_count": sum(row["status"] == "error" for row in runs),
        })
        write_json(output / "run-manifest.json", manifest)
    manifest["status"] = "completed"
    write_json(output / "run-manifest.json", manifest)
    return manifest


def canonical_config(value: Mapping[str, Any]) -> dict[str, Any]:
    # 防止调用方传入不可序列化配置，也保证续跑比较使用同一规范化形状。
    import json
    return json.loads(canonical_json(value))
