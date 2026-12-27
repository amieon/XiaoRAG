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
    run_mode_b,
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


def test_mode_b_produces_valid_program_answer(tmp_path):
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
