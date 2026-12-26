from __future__ import annotations

import hashlib
from io import BytesIO
import json
from pathlib import Path
import sys

import pytest
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from online.answering import validate_chat_answer
from online.model_client import ModelCallBudget, OpenAICompatibleChatClient
from online.visual_count import (
    aggregate_independent_counts,
    map_a_objects_to_assets,
    run_mode_a,
    run_mode_b,
    run_mode_d,
    visual_count_intent,
)
from online.visual_observations import (
    VisualCandidate,
    VisualCandidatePool,
    VisualObject,
    VisualObservation,
    VisualScope,
)


def _image_file(path: Path, color: tuple[int, int, int]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", (80, 80), color)
    draw = ImageDraw.Draw(image)
    draw.rectangle((5, 5, 35, 35), fill=(20, 40, 200))
    image.save(path, format="PNG")
    return path


def _candidate(
    tmp_path: Path, key: str, block_id: str, evidence_id: str,
    *, page_rect=(0, 0, 40, 100), page_rect_norm=(0.0, 0.0, 0.4, 1.0),
    source_type: str = "crop", document_id: str = "doc-test",
) -> VisualCandidate:
    path = _image_file(tmp_path / f"{key}.png", (210, 220, 230))
    scope = VisualScope(
        evidence_id=evidence_id, page_number=1, block_id=block_id,
        source_type=source_type, page_rect=page_rect, document_id=document_id,
    )
    return VisualCandidate(
        key=key, kind="image" if source_type == "crop" else "page", scope=scope,
        page_rect_norm=page_rect_norm, coordinate_basis="test", _path=path,
    )


def _pool(candidates: list[VisualCandidate], max_images: int | None = None) -> VisualCandidatePool:
    limit = len(candidates) if max_images is None else max_images
    return VisualCandidatePool(
        crop_candidates=tuple(candidates), page_candidates=(),
        not_applicable=(), invalid_crops=(),
        selected_crop_keys=tuple(item.key for item in candidates[:limit]), max_images=limit,
    )


def _obs(candidate: VisualCandidate, count: int, status: str = "observed") -> VisualObservation:
    objects = tuple(
        VisualObject("person", [100 + i * 100, 100, 150 + i * 100, 300], f"obj {i}")
        for i in range(count)
    )
    return VisualObservation(scope=candidate.scope, status=status, objects=objects)


def _coverage_for(pool: VisualCandidatePool, observations: dict[str, VisualObservation]) -> dict:
    keys = pool.expected_crop_keys
    observed = [key for key in keys if key in observations and observations[key].status in {"observed", "uncertain"}]
    return {
        "expected_asset_keys": keys,
        "observed_asset_keys": observed,
        "missing_asset_keys": [key for key in keys if key not in observed],
        "complete": bool(keys) and len(observed) == len(keys),
    }


def _gate(can_sum: bool, coverage: dict, reasons=None) -> dict:
    return {"can_sum": can_sum, "coverage": coverage, "reasons": list(reasons or [])}


def _objects_payload(count: int, *, start_x: int = 50) -> dict:
    return {
        "objects": [
            {
                "bbox_2d": [start_x + i * 100, 100, start_x + i * 100 + 50, 300],
                "label": "person", "description": f"p{i}",
            }
            for i in range(count)
        ],
        "uncertain": False,
        "notes": f"{count} objects",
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
            "usage": {"total_tokens": 100},
        }


def _client(transport):
    return OpenAICompatibleChatClient(
        base_url="http://offline.invalid", model="fake", api_key_env="UNUSED_TEST_KEY",
        require_api_key=False, transport=transport,
    )


def _current_answer(text: str, status: str = "answered") -> dict:
    return {"schema_version": "chat-answer.v1", "status": status, "answer": text, "evidence_ids": ["ev_cur"]}


# T4 -------------------------------------------------------------------------


def test_aggregate_independent_counts_answerable_and_partial_details():
    c0 = VisualScope("ev_a", 1, block_id="b0").to_dict()
    candidates = [
        VisualScope("ev_a", 1, block_id="b0"),
        VisualScope("ev_b", 1, block_id="b1"),
        VisualScope("ev_c", 1, block_id="b2"),
    ]
    observations = {
        "a": VisualObservation(candidates[0], "observed", ()),
        "b": VisualObservation(candidates[1], "observed", (VisualObject("p", [0, 0, 10, 10]),)),
        "c": VisualObservation(candidates[2], "observed", tuple(VisualObject("p", [i, i, i + 1, i + 2]) for i in range(2))),
    }
    coverage = _coverage_for(
        VisualCandidatePool((), (), (), (), (), 3),
        observations,
    )
    coverage = {
        "expected_asset_keys": ["a", "b", "c"],
        "observed_asset_keys": ["a", "b", "c"],
        "missing_asset_keys": [], "complete": True,
    }
    result = aggregate_independent_counts(
        observations, coverage, _gate(True, coverage),
        allowed_evidence_ids={"ev_a", "ev_b", "ev_c"},
    )
    assert result["decision"] == "answerable" and result["count"] == 3
    assert [item["object_count"] for item in result["items"]] == [0, 1, 2]
    validate_chat_answer(result["answer"], allowed_evidence_ids={"ev_a", "ev_b", "ev_c"})

    coverage["missing_asset_keys"] = ["c"]
    coverage["observed_asset_keys"] = ["a", "b"]
    coverage["complete"] = False
    partial = aggregate_independent_counts(
        observations, coverage, _gate(False, coverage, ["candidate_coverage_incomplete"]),
        allowed_evidence_ids={"ev_a", "ev_b", "ev_c"},
    )
    assert partial["decision"] == "partial" and partial["count"] is None
    assert partial["observed_partial_sum"] == 1
    assert partial["answer"]["status"] == "partial"
    assert partial["answer"]["answer"].startswith("证据不足")
    validate_chat_answer(partial["answer"], allowed_evidence_ids={"ev_a", "ev_b", "ev_c"})


def test_aggregate_uncertain_unallowed_and_fallback_never_force_answer():
    c = VisualScope("ev_a", 1, block_id="b0")
    obs = {"a": VisualObservation(c, "uncertain", (VisualObject("p", [0, 0, 10, 10]),))}
    coverage = {
        "expected_asset_keys": ["a"], "observed_asset_keys": ["a"],
        "missing_asset_keys": [], "complete": True,
    }
    uncertain = aggregate_independent_counts(
        obs, coverage, _gate(True, coverage), allowed_evidence_ids={"ev_a"},
    )
    assert uncertain["decision"] == "partial" and "observations_uncertain" in uncertain["blocking_reasons"]

    disallowed = aggregate_independent_counts(
        obs, coverage, _gate(True, coverage), allowed_evidence_ids={"ev_other"},
        unresolved="partial",
    )
    assert disallowed["decision"] == "fallback" and disallowed["answer"] is None

    fallback = aggregate_independent_counts(
        obs, coverage, _gate(True, coverage), allowed_evidence_ids={"ev_a"},
        unresolved="keep_original",
    )
    assert fallback["decision"] == "fallback" and fallback["answer"] is None


# T5 A / B -------------------------------------------------------------------


def test_mode_a_and_b_produce_valid_program_answers(tmp_path):
    page = _candidate(
        tmp_path, "page", None, "ev_page", source_type="page",
        page_rect=None, page_rect_norm=None,
    )
    transport = _Transport(_objects_payload(2, start_x=50))
    allowed = {"ev_page", "ev_a", "ev_b"}
    result_a = run_mode_a(
        _client(transport), question="How many people?", page_candidate=page,
        budget=ModelCallBudget(max_tokens=20000), allowed_evidence_ids=allowed,
    )
    assert result_a["decision"] == "answered" and result_a["count"] == 2
    validate_chat_answer(result_a["answer"], allowed_evidence_ids=allowed)

    c1 = _candidate(tmp_path, "c1", "b1", "ev_a")
    c2 = _candidate(
        tmp_path, "c2", "b2", "ev_b", page_rect=(50, 0, 90, 100),
        page_rect_norm=(0.5, 0.0, 0.9, 1.0),
    )
    transport_b = _Transport(_objects_payload(1), _objects_payload(2))
    result_b = run_mode_b(
        _client(transport_b), question="How many people?", pool=_pool([c1, c2]),
        budget=ModelCallBudget(max_tokens=30000), allowed_evidence_ids={"ev_a", "ev_b"},
    )
    assert result_b["decision"] == "answered" and result_b["count"] == 3
    assert result_b["trace"]["answer_source"] == "b_independent_sum"
    validate_chat_answer(result_b["answer"], allowed_evidence_ids={"ev_a", "ev_b"})


def test_mode_b_partial_and_local_hard_call_cap_never_leak_partial_sum(tmp_path):
    c1 = _candidate(tmp_path, "c1", "b1", "ev_a")
    c2 = _candidate(
        tmp_path, "c2", "b2", "ev_b", page_rect=(50, 0, 90, 100),
        page_rect_norm=(0.5, 0.0, 0.9, 1.0),
    )
    limited_pool = _pool([c1, c2], max_images=1)
    transport = _Transport(_objects_payload(5))
    result = run_mode_b(
        _client(transport), question="Count", pool=limited_pool,
        budget=ModelCallBudget(max_tokens=30000), allowed_evidence_ids={"ev_a", "ev_b"},
    )
    assert result["decision"] == "partial" and result["count"] is None
    assert result["answer"]["answer"].startswith("证据不足")
    assert result["trace"]["aggregation"]["observed_partial_sum"] == 5

    # 第一张图两次契约失败正好用完本地两次硬调用；第二张图不能再发 API。
    transport_cap = _Transport("bad", "still bad")
    cap_result = run_mode_b(
        _client(transport_cap), question="Count", pool=_pool([c1, c2]),
        budget=ModelCallBudget(max_tokens=30000), allowed_evidence_ids={"ev_a", "ev_b"},
        max_local_calls=2,
    )
    assert len(transport_cap.payloads) == 2
    # 两次都契约失败且没有任何已观察证据可引用，不能伪造 partial 引用答案。
    assert cap_result["decision"] == "fallback" and cap_result["answer"] is None
    assert cap_result["trace"]["local_model_calls"] == 2


# T5 D -----------------------------------------------------------------------


def _d_fixture(tmp_path: Path):
    page = _candidate(
        tmp_path, "page", None, "ev_page", source_type="page",
        page_rect=None, page_rect_norm=None,
    )
    c1 = _candidate(tmp_path, "c1", "b1", "ev_a")
    c2 = _candidate(
        tmp_path, "c2", "b2", "ev_b", page_rect=(50, 0, 90, 100),
        page_rect_norm=(0.5, 0.0, 0.9, 1.0),
    )
    pool = _pool([c1, c2])
    allowed = {"ev_page", "ev_a", "ev_b"}
    return page, pool, c1, c2, allowed


def _two_people_spread():
    # 一个框在 c1（中心 0.1），一个框在 c2（中心 0.65）。
    return {
        "objects": [
            {"bbox_2d": [50, 100, 150, 300], "label": "person", "description": "c1"},
            {"bbox_2d": [600, 100, 700, 300], "label": "person", "description": "c2"},
        ],
        "uncertain": False, "notes": "two",
    }


def _one_at(x: int):
    return {"bbox_2d": [x, 100, x + 50, 300], "label": "person", "description": "p"}


def test_mode_d_high_confidence_agreement_skips_b_and_ab_agreement_skips_review(tmp_path):
    page, pool, _, _, allowed = _d_fixture(tmp_path)
    transport = _Transport(_two_people_spread())
    direct = run_mode_d(
        _client(transport), question="Count", pool=pool, page_candidate=page,
        current_answer=_current_answer("2 [ev_cur]"), budget=ModelCallBudget(max_tokens=30000),
        allowed_evidence_ids=allowed,
    )
    assert direct["decision"] == "answered" and direct["count"] == 2
    assert len(transport.payloads) == 1

    # 当前答案是 11，触发 B；A 与 B 在每个资产上的计数一致，因此不复核。
    transport_ab = _Transport(
        _two_people_spread(), _objects_payload(1), _objects_payload(1),
    )
    agree = run_mode_d(
        _client(transport_ab), question="Count", pool=pool, page_candidate=page,
        current_answer=_current_answer("11 [ev_cur]"), budget=ModelCallBudget(max_tokens=30000),
        allowed_evidence_ids=allowed,
    )
    assert agree["decision"] == "answered" and agree["count"] == 2
    assert len(transport_ab.payloads) == 3
    assert agree["trace"]["answer_source"] == "d_ab_asset_consistent"
    assert agree["trace"]["disputed_asset_keys"] == []


def test_mode_d_only_reviews_disputed_asset_and_uses_reviewed_observation(tmp_path):
    page, pool, _, _, allowed = _d_fixture(tmp_path)
    a_payload = {
        "objects": [_one_at(50), _one_at(600)], "uncertain": False, "notes": "A",
    }
    transport = _Transport(
        a_payload,
        _objects_payload(1, start_x=100),  # c1 B=1，与 A 相同
        _objects_payload(2, start_x=100),  # c2 B=2，与 A=1 不同
        _objects_payload(2, start_x=120),  # 只复核 c2，结果为 2
    )
    result = run_mode_d(
        _client(transport), question="Count", pool=pool, page_candidate=page,
        current_answer=_current_answer("3 [ev_cur]"), budget=ModelCallBudget(max_tokens=30000),
        allowed_evidence_ids=allowed, max_verifier_calls=2,
    )
    assert result["decision"] == "answered" and result["count"] == 3
    assert result["trace"]["disputed_asset_keys"] == ["c2"]
    assert len(transport.payloads) == 4
    content_blocks = transport.payloads[-1]["messages"][-1]["content"]
    review_payload = json.loads(content_blocks[0]["text"])
    assert review_payload["mode"] == "review"
    assert review_payload["scope"]["block_id"] == "b2"
    assert result["trace"]["answer_source"] == "d_dispute_review_sum"
    validate_chat_answer(result["answer"], allowed_evidence_ids=allowed)


def test_mode_d_verifier_cap_leaves_unreviewed_dispute_unresolved(tmp_path):
    page, pool, _, _, allowed = _d_fixture(tmp_path)
    transport = _Transport(
        {"objects": [], "uncertain": False, "notes": "A zero"},
        _objects_payload(1), _objects_payload(1),
        _objects_payload(1),  # 只复核 c1
    )
    result = run_mode_d(
        _client(transport), question="Count", pool=pool, page_candidate=page,
        current_answer=_current_answer("2 [ev_cur]"), budget=ModelCallBudget(max_tokens=30000),
        allowed_evidence_ids=allowed, max_verifier_calls=1,
    )
    assert result["decision"] == "partial" and result["count"] is None
    assert result["trace"]["unresolved_dispute_keys"] == ["c2"]
    assert len(transport.payloads) == 4
    coverage_text = result["answer"]["answer"].split("已观察 ", 1)[1].split(" 个候选", 1)[0]
    observed_count, expected_count = (int(part) for part in coverage_text.split("/"))
    assert 0 <= observed_count <= expected_count == 2


def test_mode_d_same_total_but_different_distribution_is_not_treated_as_agreement(tmp_path):
    page, pool, _, _, allowed = _d_fixture(tmp_path)
    # A 两个都在 c1；B 每图各一个，A/B 总数都为 2，但逐资产分布不同。
    a_payload = {
        "objects": [_one_at(20), _one_at(100)], "uncertain": False, "notes": "both in c1",
    }
    transport = _Transport(a_payload, _objects_payload(1), _objects_payload(1),
                           _objects_payload(2), _objects_payload(1))
    result = run_mode_d(
        _client(transport), question="Count", pool=pool, page_candidate=page,
        current_answer=_current_answer("11 [ev_cur]"), budget=ModelCallBudget(max_tokens=30000),
        allowed_evidence_ids=allowed, max_verifier_calls=2,
    )
    assert set(result["trace"]["disputed_asset_keys"]) == {"c1", "c2"}
    assert len(transport.payloads) == 5


def test_mode_d_mapping_uncertainty_falls_back_without_fullpage_rerun(tmp_path):
    page, pool, _, _, allowed = _d_fixture(tmp_path)
    # 框中心位于两候选之间 0.4~0.5 的间隙，不可归属；不进入复核也不硬求和。
    transport = _Transport(
        {"objects": [_one_at(430)], "uncertain": False, "notes": "ambiguous"},
        _objects_payload(0), _objects_payload(0),
    )
    result = run_mode_d(
        _client(transport), question="Count", pool=pool, page_candidate=page,
        current_answer=_current_answer("0 [ev_cur]"), budget=ModelCallBudget(max_tokens=30000),
        allowed_evidence_ids=allowed, unresolved="keep_original",
    )
    assert result["decision"] == "fallback"
    assert result["fallback_answer"]["answer"] == "0 [ev_cur]"
    assert result["trace"]["reviews"] == []
    assert "a_to_asset_mapping_incomplete" in result["trace"]["reasons"]
    serialized = json.dumps(result, ensure_ascii=False)
    assert str(tmp_path) not in serialized and "data_base64" not in serialized


def test_mode_d_review_uncertain_and_shared_local_budget_both_fall_back(tmp_path):
    page, pool, _, _, allowed = _d_fixture(tmp_path)
    uncertain_review = {
        "objects": [_one_at(600)], "uncertain": True, "notes": "unclear",
    }
    transport = _Transport(
        {"objects": [], "uncertain": False, "notes": "A zero"},
        _objects_payload(1), _objects_payload(0), uncertain_review,
    )
    result = run_mode_d(
        _client(transport), question="Count", pool=pool, page_candidate=page,
        current_answer=_current_answer("2 [ev_cur]"), budget=ModelCallBudget(max_tokens=30000),
        allowed_evidence_ids=allowed, max_verifier_calls=2,
    )
    assert result["decision"] == "partial" and result["count"] is None
    assert result["trace"]["unresolved_dispute_keys"] == ["c1"]

    # A 已消耗 1 次本地调用；B 第一张图也消耗 1 次后，第二张图与复核均不能越限。
    cap_transport = _Transport(
        {"objects": [], "uncertain": False, "notes": "A"}, _objects_payload(1),
        _objects_payload(2), _objects_payload(2),
    )
    capped = run_mode_d(
        _client(cap_transport), question="Count", pool=pool, page_candidate=page,
        current_answer=_current_answer("2 [ev_cur]"), budget=ModelCallBudget(max_tokens=30000),
        allowed_evidence_ids=allowed, max_local_calls=2, unresolved="keep_original",
    )
    assert len(cap_transport.payloads) == 2
    assert capped["decision"] == "fallback" and capped["count"] is None
    assert capped["trace"]["local_model_calls"] == 2


def test_map_a_objects_to_assets_requires_verified_normalized_rects(tmp_path):
    candidate = _candidate(tmp_path, "c1", "b1", "ev_a", page_rect_norm=None)
    obs = VisualObservation(candidate.scope, "observed", (VisualObject("person", [0, 0, 100, 100]),))
    mapping = map_a_objects_to_assets(obs, [candidate])
    assert mapping["mapping_complete"] is False


@pytest.mark.parametrize("question", [
    "How many people are there in the images on the cover?",
    "How many cats are there in the images on page 1?",
    "In the example image, how many bounding boxes are there?",
    "封面上的照片里有几个人？",
])
def test_visual_count_intent_accepts_scene_instance_counts(question):
    assert visual_count_intent(question)["supported"] is True


@pytest.mark.parametrize("question,expected_reason", [
    ("How many people who do not go online in the 2013 survey?", "count_without_visual_scene_locator"),
    ("What's the phone number of Office of Residential Life?", "count_without_visual_scene_locator"),
    ("Give me a number of its square.", "count_without_visual_scene_locator"),
    ("How many people can be found in the figures in Pages 18-19?", "multi_page_scope_exceeds_single_page_sum"),
    ("How many 'Pioneers' and people on the cover of the slides are there in total?", "compound_multi_group_count_exceeds_single_sum"),
    ("How many figures are there in total in the article?", "document_or_occurrence_count_not_visual_content"),
])
def test_visual_count_intent_rejects_statistical_multipage_and_nonvisual_counts(question, expected_reason):
    intent = visual_count_intent(question)
    assert intent["supported"] is False and intent["reason"] == expected_reason
