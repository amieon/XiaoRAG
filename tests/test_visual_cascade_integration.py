from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from evaluation.runner import _validate_resume, canonical_config, run_from_chat_result
from evaluation.tasks import validate_eval_tasks
from online import ModelCallBudget, OpenAICompatibleChatClient, PlanGuardrails, build_query_plan, validate_evidence_review
from online.answering import validate_chat_answer
from online.service import EvidenceTaskService
from online.visual_cascade import apply_visual_cascade
from online.visual_observations import VisualCandidate, VisualCandidatePool, VisualScope
from test_evaluation_foundation import task as eval_task


def _load_script(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


run_script = _load_script(ROOT / "scripts" / "eval" / "run_xiaorag.py", "run_xiaorag_test_module")
probe_script = _load_script(ROOT / "scripts" / "debug" / "vision_cascade_probe.py", "vision_probe_test_module")


def _png(path: Path, color: tuple[int, int, int], mark: bool = True) -> bytes:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", (100, 100), color)
    if mark:
        ImageDraw.Draw(image).rectangle((10, 10, 70, 70), fill=(30, 50, 180))
    image.save(path, format="PNG")
    return path.read_bytes()


def _asset_ref(root: Path, block_id: str, payload: bytes) -> dict:
    digest = hashlib.sha256(payload).hexdigest()
    relative = f"assets/{digest[:2]}/{digest}.png"
    target = root / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(payload)
    return {
        "block_id": block_id, "kind": "image", "path": relative,
        "file": {
            "schema_version": "asset-file.v1", "path": relative,
            "sha256": digest, "size_bytes": len(payload), "mime_type": "image/png",
        },
    }


def _make_service_and_assets(tmp_path: Path):
    asset_root = tmp_path / "index"
    page_root = tmp_path / "documents"
    page_dir = page_root / "parsed-doc"
    page_dir.mkdir(parents=True)
    (page_dir / "manifest.json").write_text(json.dumps({"document_id": "doc1"}), encoding="utf-8")
    _png(page_dir / "pages" / "0001.png", (245, 245, 245))
    page_result = page_dir / "results" / "pages" / "0001" / "page_result.json"
    page_result.parent.mkdir(parents=True)
    page_result.write_text(json.dumps({
        "page": {"page_no": 1, "width": 100, "height": 100, "blocks": []},
    }), encoding="utf-8")

    specs = [
        ("u1", "b0", [0, 0, 40, 100], (230, 100, 100)),
        ("u2", "b1", [60, 0, 100, 100], (100, 220, 100)),
    ]
    units = []
    for index, (uid, block_id, bbox, color) in enumerate(specs):
        ref = _asset_ref(asset_root, block_id, _png(tmp_path / f"staging-{block_id}.png", color))
        unit = {
            "schema_version": "retrieval-unit.v1", "unit_id": uid,
            "document_id": "doc1", "parent_id": f"parent-{index}",
            "body_text": f"visual body {index}", "context_prefix": "",
            "title_path": [], "clause_path": [], "page_numbers": [1],
            "source_refs": [{
                "block_id": block_id, "page_number": 1, "bbox": bbox,
                "page_image_ref": "pages/0001.png",
            }],
            "asset_refs": [ref],
            "block_metadata": [{"block_id": block_id, "kind": "image"}],
            "quality_status": "pass",
            "security": {"classification": "internal", "allowed_principals": ["group:dev"]},
            "content_kinds": ["image"],
        }
        units.append(unit)

    class Session:
        def __init__(self):
            self.units_by_id = {unit["unit_id"]: unit for unit in units}
            self.parents_by_id = {}
            self.local_manifest = {"evidence_source": "knowledge_units"}

        def search(self, query, **options):
            allowed = set(options.get("allowed_unit_ids") or self.units_by_id)
            # 初次检索只放 u1；u2 必须通过同页扩展并由服务门禁加入。
            ids = [uid for uid in ("u1",) if uid in allowed]
            return [{"unit_id": uid, "mode": "fake", "rank": i + 1} for i, uid in enumerate(ids)]

    session = Session()
    service = EvidenceTaskService(session, index_id="cascade-test", accepted_quality_statuses=("pass",))
    return SimpleNamespace(service=service, session=session, asset_root=asset_root, page_root=page_root, units=units)


def _plan() -> dict:
    return build_query_plan(
        "q", task_type="generic", evidence_groups=[{
            "group_id": "g1", "query": "q", "required": True,
        }], limits={"top_k": 10, "candidate_k": 10, "max_refill_rounds": 0, "context_budget_chars": 12000},
    )


class _Planner:
    def __init__(self):
        self.client = None

    def plan(self, question, history, *, budget):
        return _plan()


class _Reviewer:
    def review(self, question, contexts, evidence_view, previous_reviews, *, budget):
        rows = [row for row in evidence_view["evidence"] if row.get("unit_id") == "u1"]
        assert rows
        return validate_evidence_review({
            "schema_version": "evidence-review.v1", "status": "ready",
            "reason": "ready", "clarification": "", "query": "q", "task_type": "generic",
            "document_ids": [], "new_evidence_groups": [], "limits": {},
            "answer_evidence_ids": [], "open_evidence_ids": [rows[0]["evidence_id"]],
        })


class _Answerer:
    response_format = True
    max_tokens = 3200

    def __init__(self, client, text="99"):
        self.client = client
        self.text = text
        self.calls = []

    def answer(self, question, evidence_view, *, answer_mode, gaps, budget, images=()):
        self.calls.append((question, answer_mode, list(images)))
        evidence_id = evidence_view["evidence"][0]["evidence_id"]
        return {
            "schema_version": "chat-answer.v1", "status": answer_mode,
            "answer": f"{self.text} [{evidence_id}]", "evidence_ids": [evidence_id],
        }


class _Transport:
    def __init__(self, *items):
        self.items = list(items)
        self.payloads = []

    def __call__(self, payload):
        self.payloads.append(payload)
        item = self.items.pop(0)
        content = item if isinstance(item, str) else json.dumps(item, ensure_ascii=False)
        return {
            "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
            "usage": {"total_tokens": 80},
        }


def _client(transport):
    return OpenAICompatibleChatClient(
        base_url="http://offline.invalid", model="fake", require_api_key=False,
        transport=transport,
    )


def _payload_objects(count: int):
    return {
        "objects": [
            {"bbox_2d": [100 + i * 100, 100, 150 + i * 100, 300], "label": "person", "description": "p"}
            for i in range(count)
        ],
        "uncertain": False, "notes": str(count),
    }


def _make_engine(fixture, answerer_client, *, mode="off", text="99", unresolved="partial"):
    from online.chat import AdaptiveChatEngine
    return AdaptiveChatEngine(
        service=fixture.service, principals={"group:dev"}, planner=_Planner(),
        reviewer=_Reviewer(), answerer=_Answerer(answerer_client, text=text),
        guardrails=PlanGuardrails(), max_replan_rounds=0,
        vision_asset_root=str(fixture.asset_root), vision_page_root=str(fixture.page_root),
        vision_cascade_mode=mode, vision_cascade_unresolved=unresolved,
    )


# T6 -------------------------------------------------------------------------


def test_engine_off_keeps_baseline_and_non_count_never_calls_cascade(tmp_path):
    fixture = _make_service_and_assets(tmp_path)
    off_transport = _Transport(_payload_objects(5))
    baseline = _make_engine(fixture, _client(off_transport), mode="off").run_turn("How many people?", {})
    assert baseline["status"] == "answered" and "vision_cascade" not in baseline
    assert baseline["answer"].startswith("99 ")
    assert off_transport.payloads == []

    non_count_transport = _Transport(_payload_objects(5))
    non_count = _make_engine(fixture, _client(non_count_transport), mode="b").run_turn(
        "文档里有多少张图？", {},
    )
    assert non_count["answer"].startswith("99")
    assert non_count["vision_cascade"]["decision"] == "not_applicable"
    assert non_count_transport.payloads == []


def test_engine_mode_b_expands_authorized_siblings_and_replaces_answer_with_citations(tmp_path):
    fixture = _make_service_and_assets(tmp_path)
    transport = _Transport(_payload_objects(2), _payload_objects(3))
    engine = _make_engine(fixture, _client(transport), mode="b")
    result = engine.run_turn("How many people are in the images?", {})
    assert engine.answerer.calls == []  # A/B 成功时不再调用原混合多图回答器
    assert result["status"] == "answered"
    assert result["answer"].startswith("5 ")
    assert result["vision_cascade"]["answer_source"] == "b_independent_sum"
    assert result["vision_cascade"]["expansion"]["added_evidence_ids"]
    assert len(transport.payloads) == 2
    assert set(result["evidence_ids"]).issubset(set(result["vision_cascade"]["strategy"]["evidence_ids"]))
    # 扩展证据已经进入 task_contexts，评分上下文页码观测能解析它。
    raw_task = eval_task()
    raw_task["documents"][0]["document_id"] = "doc1"
    raw_task["evidence"]["groups"][0]["alternatives"][0]["document_id"] = "doc1"
    task = validate_eval_tasks([raw_task])[0]
    converted = run_from_chat_result(task, result, [])
    assert converted["status"] == "answered" and converted["prediction"].startswith("5")
    serialized = json.dumps(result, ensure_ascii=False)
    assert "data_base64" not in serialized and str(tmp_path) not in serialized


def test_engine_budget_shortfall_keeps_original_answer_and_releases_reservation(tmp_path):
    fixture = _make_service_and_assets(tmp_path)
    transport = _Transport(_payload_objects(2), _payload_objects(3))
    engine = _make_engine(fixture, _client(transport), mode="b", text="7")
    budget = ModelCallBudget(max_calls=20, max_tokens=2500)
    result = engine.run_turn("How many people are there in the images?", {}, budget=budget)
    assert result["answer"].startswith("7 ")
    assert result["vision_cascade"]["decision"] == "fallback"
    assert len(engine.answerer.calls) == 1  # B 回退后才运行原回答器
    assert budget.reserved_tokens == 0


class _ImpossibleReviewer:
    def __init__(self):
        self.calls = 0

    def review(self, question, contexts, evidence_view, previous_reviews, *, budget):
        self.calls += 1
        return validate_evidence_review({
            "schema_version": "evidence-review.v1", "status": "impossible",
            "reason": "文本中没有人数", "clarification": "", "query": "", "task_type": "generic",
            "document_ids": [], "new_evidence_groups": [], "limits": {},
            "answer_evidence_ids": [], "open_evidence_ids": [],
        })


def test_engine_mode_b_first_retrieval_fast_path_skips_impossible_reviewer(tmp_path):
    fixture = _make_service_and_assets(tmp_path)
    transport = _Transport(_payload_objects(2), _payload_objects(3))
    engine = _make_engine(fixture, _client(transport), mode="b")
    reviewer = _ImpossibleReviewer()
    engine.reviewer = reviewer
    result = engine.run_turn("How many people are in the images?", {})
    assert reviewer.calls == 0  # 首轮检索后直接级联，不让文本审稿器空烧预算判 impossible
    assert engine.answerer.calls == []
    assert len(transport.payloads) == 2
    assert result["status"] == "answered" and result["answer"].startswith("5 ")
    assert result["stop_reason"] == "vision_cascade_answered"
    assert result["vision_cascade"]["fast_path"] == "first_retrieval"
    assert result["model_usage"]["used_calls"] == 2  # planner 假实现不计数，仅 2 次单图观察
    raw_task = eval_task()
    raw_task["documents"][0]["document_id"] = "doc1"
    raw_task["evidence"]["groups"][0]["alternatives"][0]["document_id"] = "doc1"
    task = validate_eval_tasks([raw_task])[0]
    converted = run_from_chat_result(task, result, [])
    assert converted["status"] == "answered" and converted["prediction"].startswith("5")


def test_engine_mode_b_failed_early_attempt_is_not_retried_after_review(tmp_path):
    fixture = _make_service_and_assets(tmp_path)
    transport = _Transport(_payload_objects(2), _payload_objects(3))
    engine = _make_engine(fixture, _client(transport), mode="b", text="7")
    budget = ModelCallBudget(max_calls=20, max_tokens=2500)
    result = engine.run_turn("How many people are there in the images?", {}, budget=budget)
    assert result["answer"].startswith("7 ")
    assert result["stop_reason"] == "ready"
    assert result["vision_cascade"]["decision"] == "fallback"
    assert result["vision_cascade"]["final_answer_source"] == "original_answerer"
    assert transport.payloads == []  # 预算不足未发出请求，且审稿后没有重跑第二次级联
    assert len(engine.answerer.calls) == 1
    assert budget.reserved_tokens == 0


def test_engine_constructor_rejects_incomplete_cascade_config(tmp_path):
    fixture = _make_service_and_assets(tmp_path)
    with pytest.raises(ValueError, match="vision_asset_root"):
        from online.chat import AdaptiveChatEngine
        AdaptiveChatEngine(
            service=fixture.service, principals={"group:dev"}, planner=_Planner(),
            reviewer=_Reviewer(), answerer=_Answerer(None), guardrails=PlanGuardrails(),
            vision_cascade_mode="b",
        )
    with pytest.raises(ValueError, match="vision_page_root"):
        from online.chat import AdaptiveChatEngine
        AdaptiveChatEngine(
            service=fixture.service, principals={"group:dev"}, planner=_Planner(),
            reviewer=_Reviewer(), answerer=_Answerer(None), guardrails=PlanGuardrails(),
            vision_asset_root=str(fixture.asset_root), vision_page_root=None,
            vision_cascade_mode="a",
        )


def test_engine_mode_d_releases_answer_reservation_before_cascade(monkeypatch, tmp_path):
    fixture = _make_service_and_assets(tmp_path)
    from online import visual_cascade as module
    seen_reserved = []
    original_apply = module.apply_visual_cascade

    def fake_run_mode_d(*args, **kwargs):
        evidence_id = sorted(kwargs["allowed_evidence_ids"])[0]
        return {
            "schema_version": "visual-count-strategy.v1", "mode": "d",
            "decision": "answered", "count": 42,
            "answer": {
                "schema_version": "chat-answer.v1", "status": "answered",
                "answer": f"42 [{evidence_id}]", "evidence_ids": [evidence_id],
            },
            "evidence_ids": [evidence_id], "fallback_answer": None,
            "trace": {"answer_source": "fake_d", "observations": []},
        }

    def recording_apply(**kwargs):
        seen_reserved.append(kwargs["budget"].reserved_tokens)
        return original_apply(**kwargs)

    monkeypatch.setattr(module, "run_mode_d", fake_run_mode_d)
    monkeypatch.setattr(module, "apply_visual_cascade", recording_apply)
    engine = _make_engine(fixture, _client(_Transport()), mode="d", text="99")
    budget = ModelCallBudget(max_calls=20, max_tokens=30000)
    result = engine.run_turn("How many people are there in the images?", {}, budget=budget)
    assert seen_reserved == [0]
    assert result["answer"].startswith("42") and len(engine.answerer.calls) == 1
    assert budget.reserved_tokens == 0


def _direct_apply_case(monkeypatch, tmp_path, *, original_status, answer_mode, strategy_decision, strategy_answer=None):
    from online import visual_cascade as module
    scope = VisualScope("ev_open", 1, block_id="b0", page_rect=[0, 0, 10, 10])
    pool = VisualCandidatePool((), (), (), (), (), 8)
    monkeypatch.setattr(module, "expand_same_page_evidence_rows", lambda *a, **k: ([], {"added_evidence_ids": []}))
    monkeypatch.setattr(module, "build_visual_candidate_pool", lambda *a, **k: pool)
    if strategy_decision == "answered":
        assert strategy_answer is not None
    strategy = {
        "schema_version": "visual-count-strategy.v1", "mode": "b", "decision": strategy_decision,
        "count": 3 if strategy_decision == "answered" else None,
        "answer": strategy_answer, "evidence_ids": strategy_answer["evidence_ids"] if strategy_answer else [],
        "fallback_answer": None, "trace": {"answer_source": "mock_strategy", "observations": []},
    }
    monkeypatch.setattr(module, "run_mode_b", lambda *a, **k: strategy)
    result = {
        "status": original_status, "stop_reason": "ready" if answer_mode == "answered" else "reviewer_error",
        "answer": f"7 [ev_open]", "evidence_ids": ["ev_open"], "error": "previous_error" if original_status == "partial" else "ignored",
    }
    if original_status == "answered":
        result.pop("error", None)
    evidence_view = {"evidence": [{"evidence_id": "ev_open", "document_id": "doc1", "unit_id": "u1"}]}
    return module.apply_visual_cascade(
        result=result, question="How many people are there in the images?", contexts=[{"evidence": [{
            "evidence_id": "ev_open", "document_id": "doc1", "unit_id": "u1",
            "source_refs": [{"page_number": 1}], "page_numbers": [1],
        }]}],
        evidence_view=evidence_view, final_open_ids=["ev_open"], answer_mode=answer_mode,
        budget=ModelCallBudget(), service=object(), principals={"group:dev"},
        vision_asset_root=str(tmp_path), vision_page_root=None, client=object(),
        response_format=True, mode="b", max_images=8, max_local_calls=10,
        max_verifier_calls=2, max_tokens=1600, unresolved="partial",
    )


def test_cascade_status_matrix_and_reference_validation(monkeypatch, tmp_path):
    answered = {
        "schema_version": "chat-answer.v1", "status": "answered",
        "answer": "3 [ev_open]", "evidence_ids": ["ev_open"],
    }
    promoted = _direct_apply_case(
        monkeypatch, tmp_path, original_status="partial", answer_mode="partial",
        strategy_decision="answered", strategy_answer=answered,
    )
    assert promoted["status"] == "answered" and promoted["answer_promoted_from_partial"] is True
    assert promoted["stop_reason"] == "reviewer_error" and "error" not in promoted

    partial_answer = {
        "schema_version": "chat-answer.v1", "status": "partial",
        "answer": "证据不足 [ev_open]", "evidence_ids": ["ev_open"],
    }
    downgraded = _direct_apply_case(
        monkeypatch, tmp_path, original_status="answered", answer_mode="answered",
        strategy_decision="partial", strategy_answer=partial_answer,
    )
    assert downgraded["status"] == "partial" and downgraded["vision_cascade_downgraded_to_partial"] is True

    kept = _direct_apply_case(
        monkeypatch, tmp_path, original_status="partial", answer_mode="answered",
        strategy_decision="fallback", strategy_answer=None,
    )
    assert kept["status"] == "partial" and kept["error"] == "previous_error"
    assert kept["vision_cascade"]["decision"] == "fallback"

    invalid = {
        "schema_version": "chat-answer.v1", "status": "answered",
        "answer": "3 [ev_not_allowed]", "evidence_ids": ["ev_not_allowed"],
    }
    rejected = _direct_apply_case(
        monkeypatch, tmp_path, original_status="answered", answer_mode="answered",
        strategy_decision="answered", strategy_answer=invalid,
    )
    assert rejected["answer"] == "7 [ev_open]"
    assert rejected["vision_cascade"]["engine_validation_error"]


# T7 -------------------------------------------------------------------------


def _base_cli_args():
    return [
        "--tasks", "tasks.jsonl", "--task-manifest", "manifest.json",
        "--index", "index", "--output-dir", "out", "--principal", "group:dev",
    ]


def test_cli_defaults_config_and_dependency_validation():
    parser = run_script.build_parser()
    args = parser.parse_args(_base_cli_args())
    config = run_script._config(args)
    assert config["vision_cascade_mode"] == "off"
    for key, value in (
        ("vision_cascade_max_images", 8), ("vision_cascade_max_calls", 10),
        ("vision_cascade_max_verifier_calls", 2), ("vision_cascade_max_tokens", 1600),
    ):
        assert config[key] == value
    run_script.validate_vision_cascade_args(args, parser)

    with pytest.raises(SystemExit):
        bad = parser.parse_args(_base_cli_args() + ["--vision-cascade-mode", "b"])
        run_script.validate_vision_cascade_args(bad, parser)
    with pytest.raises(SystemExit):
        bad = parser.parse_args(_base_cli_args() + ["--vision-final-open", "--vision-cascade-mode", "d"])
        run_script.validate_vision_cascade_args(bad, parser)
    with pytest.raises(SystemExit):
        bad = parser.parse_args(_base_cli_args() + [
            "--vision-final-open", "--vision-cascade-max-tokens", "64",
        ])
        run_script.validate_vision_cascade_args(bad, parser)

    valid = parser.parse_args(_base_cli_args() + [
        "--vision-final-open", "--vision-cascade-mode", "b",
        "--vision-cascade-unresolved", "keep_original",
    ])
    run_script.validate_vision_cascade_args(valid, parser)
    assert run_script._config(valid)["vision_cascade_unresolved"] == "keep_original"


def test_runner_forwards_config_and_resume_freezes_cascade_settings(tmp_path):
    from evaluation.runner import _engine_for_task
    captured = {}
    sentinel = object()

    class FakeEngine:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch = pytest.MonkeyPatch()
    try:
        monkeypatch.setattr("evaluation.runner.AdaptiveChatEngine", FakeEngine)
        config = {
            "guardrails": {"max_groups": 4, "max_top_k": 10, "max_candidate_k": 20,
                           "max_context_budget_chars": 12000, "max_refill_rounds": 1},
            "response_format": True, "principals": ["group:dev"],
            "planner_max_tokens": 100, "reviewer_max_tokens": 100, "answer_max_tokens": 100,
            "chat": {"max_replan_rounds": 0, "max_search_calls": 5, "evidence_view_chars": 1000,
                     "max_model_calls": 10, "max_model_tokens": 10000},
            "vision_final_open": True, "vision_page_root": "pages",
            "vision_cascade_mode": "b", "vision_cascade_max_images": 3,
            "vision_cascade_max_calls": 4, "vision_cascade_max_verifier_calls": 1,
            "vision_cascade_max_tokens": 900, "vision_cascade_unresolved": "keep_original",
        }
        service = SimpleNamespace(session=SimpleNamespace(index_dir="index"))
        task = {"documents": [{"document_id": "doc1"}], "answer_spec": {"type": "integer"}}
        result = _engine_for_task(service=service, client=object(), task=task, config=config)
        assert isinstance(result, FakeEngine)
    finally:
        monkeypatch.undo()
    assert captured["vision_cascade_mode"] == "b"
    assert captured["vision_cascade_max_images"] == 3
    assert captured["vision_cascade_max_verifier_calls"] == 1
    assert captured["vision_cascade_unresolved"] == "keep_original"
    assert captured["vision_asset_root"] == "index"

    assert canonical_config({"vision_cascade_mode": "a"}) != canonical_config({"vision_cascade_mode": "b"})
    manifest_dir = tmp_path / "resume"
    manifest_dir.mkdir()
    (manifest_dir / "run-manifest.json").write_text(json.dumps({
        "schema_version": "eval-run-manifest.v1", "frozen": {"vision_cascade_mode": "a"},
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="frozen_config_mismatch"):
        _validate_resume(manifest_dir, {"vision_cascade_mode": "b"}, [])


# T8 -------------------------------------------------------------------------


def test_probe_real_fixture_dry_run_and_limit_cannot_be_complete(tmp_path, capsys):
    fixture = _make_service_and_assets(tmp_path)
    base = [
        "--index", str(fixture.asset_root), "--document-id", "doc1", "--page-number", "1",
        "--question", "How many people?", "--page-root", str(fixture.page_root), "--mode", "b",
    ]
    assert probe_script.main(base + ["--dry-run"], service=fixture.service) == 0
    dry = json.loads(capsys.readouterr().out)
    assert dry["status"] == "dry_run" and dry["candidate_count"] == 2
    assert dry["selected_candidate_count"] == 2 and not dry["truncated_by_limit"]

    output = tmp_path / "probe-output"
    transport = _Transport(_payload_objects(4))
    assert probe_script.main(
        base + ["--limit", "1", "--output", str(output)], service=fixture.service,
        client=_client(transport),
    ) == 0
    saved = json.loads((output / "results.json").read_text(encoding="utf-8"))
    assert saved["truncated_by_limit"] is True and len(saved["api_attempts"]) == 1
    assert saved["summary"]["complete_count_allowed"] is False
    assert saved["summary"]["program_sum_is_complete_count"] is False
    assert saved["summary"]["final_strategy_count"] is None

    # 输出目录必须不存在，防止覆盖。
    with pytest.raises(SystemExit):
        probe_script.main(base + ["--dry-run", "--output", str(output)], service=fixture.service)


def test_resolve_target_page_handles_cover_explicit_page_and_multipage_vote():
    from online.visual_cascade import _resolve_target_page
    rows = [
        {
            "asset_refs": [{"block_id": "b_p6"}],
            "source_refs": [{"block_id": "b_p6", "page_number": 6, "bbox": [0, 0, 10, 10]}],
        },
        {
            "asset_refs": [{"block_id": "b_p1"}],
            "source_refs": [{"block_id": "b_p1", "page_number": 1, "bbox": [0, 0, 10, 10]}],
        },
    ]
    pages = {1, 6}
    assert _resolve_target_page("How many people are in the images on the cover?", rows, pages) == (
        1, "question_cover_page1",
    )
    assert _resolve_target_page("图中有多少人？看第 6 页", rows, pages) == (6, "question_explicit_page")
    assert _resolve_target_page("How many people appear on page 6?", rows, pages) == (
        6, "question_explicit_page",
    )
    # 无显式提示且多页命中时，按带 bbox 的图像块投票选一页，绝不返回 None 跨页混算。
    voted = _resolve_target_page("How many people?", rows * 2 + rows[:1], pages)
    assert voted[0] in {1, 6} and voted[1] == "image_block_vote"


def test_cascade_declines_unanchored_multipage_vote_without_vlm_calls(tmp_path):
    fixture = _make_service_and_assets(tmp_path)
    transport = _Transport(_payload_objects(2))
    # 构造跨第 1、5 页的证据，问题只提 images 不提页码/封面：不允许靠投票猜页去求和。
    base = fixture.units[0]
    ev1, _ = fixture.service._accept({"unit_id": "u1"}, {"u1"}, "knowledge_units")
    unit5 = dict(
        base, unit_id="u-page5", parent_id="parent-page5",
        page_numbers=[5],
        source_refs=[{"block_id": "b_p5", "page_number": 5, "bbox": [0, 0, 40, 40], "page_image_ref": "pages/0005.png"}],
        asset_refs=[{"block_id": "b_p5"}],
    )
    fixture.session.units_by_id["u-page5"] = unit5
    ev5, _ = fixture.service._accept({"unit_id": "u-page5"}, {"u-page5"}, "knowledge_units")
    contexts = [{"evidence": [ev1, ev5]}]
    evidence_view = {"evidence": contexts[0]["evidence"]}
    result = {
        "schema_version": "chat-answer.v1", "status": "answered",
        "answer": "7 [ev]", "evidence_ids": [],
    }
    out = apply_visual_cascade(
        result=result, question="How many people are there in the images?",
        contexts=contexts, evidence_view=evidence_view,
        final_open_ids=[ev1["evidence_id"], ev5["evidence_id"]], answer_mode="answered",
        budget=ModelCallBudget(max_tokens=50000), service=fixture.service,
        principals={"group:dev"}, vision_asset_root=str(fixture.asset_root),
        vision_page_root=str(fixture.page_root), client=_client(transport),
        response_format=True, mode="b", max_images=10, max_local_calls=10,
        max_verifier_calls=2, max_tokens=1600, unresolved="partial",
    )
    assert out["vision_cascade"]["decision"] == "not_applicable"
    assert out["vision_cascade"]["reason"] == "target_page_not_explicitly_scoped"
    assert out["vision_cascade"]["target_page_source"] == "image_block_vote"
    assert transport.payloads == []  # 未发出任何视觉观察调用


def test_engine_mode_b_partial_does_not_skip_original_answerer_and_runs_once(tmp_path):
    fixture = _make_service_and_assets(tmp_path)
    uncertain_payload = dict(_payload_objects(1), uncertain=True)
    transport = _Transport(_payload_objects(2), uncertain_payload)
    engine = _make_engine(fixture, _client(transport), mode="b", text="7")
    result = engine.run_turn("How many people are in the images?", {})
    # B 有一个候选 uncertain，给出 unresolved partial；引擎不采用它，回退原回答器且不重复跑 B。
    assert len(transport.payloads) == 2
    assert len(engine.answerer.calls) == 1
    assert result["status"] == "answered" and result["answer"].startswith("7 ")
    assert result["vision_cascade"]["decision"] == "partial"
    assert result["vision_cascade"]["final_answer_source"] == "original_answerer"
