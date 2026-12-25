#!/usr/bin/env python3
"""离线验证“scope 选页 -> 整页直交最终回答器”的新在线链路；不发网络请求。

文本阶段与最终回答 JSON 均由本地 transport 模拟，只验证触发、真实整页解析、
图片进入回答消息、引用与预算接口，不模拟或宣称真实 VLM 的视觉读数能力。
"""
from __future__ import annotations

import argparse
from types import SimpleNamespace
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from evaluation.io import prepare_empty_output_directory, read_json, read_jsonl, write_json
from online.answering import EvidenceAnswerer
from online.chat import AdaptiveChatEngine
from online.context_views import evidence_prompt_view
from online.evidence_synthesis import (
    EVIDENCE_SYNTHESIS_SCHEMA, evidence_synthesis_intent,
)
from online.model_client import ModelCallBudget, OpenAICompatibleChatClient


def _response(content):
    return {
        "choices": [{"message": {"content": json.dumps(content, ensure_ascii=False)}, "finish_reason": "stop"}],
        "usage": {"total_tokens": 500},
    }


def _client(fn):
    return OpenAICompatibleChatClient(
        base_url="http://offline.invalid", model="offline-simulation",
        require_api_key=False, transport=fn,
    )


def _row(eid, page, quote, value, entity, metric):
    return {
        "kind": "numeric", "entity": entity, "period": "", "metric": metric,
        "value_raw": value, "unit": "%", "scope": "", "platform": "LinkedIn",
        "table_label": "", "quote": quote, "evidence_id": eid, "page_number": page,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, default=ROOT / "outputs/eval/mmlong-sliders-scope-2-run-v1")
    parser.add_argument("--subset-dir", type=Path, default=ROOT / "outputs/eval/mmlong-sliders-scope-2-frozen-v1")
    parser.add_argument("--asset-root", type=Path, default=ROOT / "var/mmlong-exp-116-bgem3/unit-index")
    parser.add_argument("--page-root", type=Path, default=ROOT / "var/mmlong-exp-116-v2/parsed/documents")
    args = parser.parse_args()

    tasks = read_jsonl(args.subset_dir / "tasks.jsonl")

    class OfflineCatalogService:
        sessions = {}

    cases = []
    for task in tasks:
        short = task["task_id"][-6:]
        tid = task["task_id"]
        index = [i for i, row in enumerate(tasks) if row["task_id"] == tid][0]
        digest = hashlib.sha256(tid.encode()).hexdigest()[:12]
        prior = read_json(args.run_dir / "turns" / f"{index:06d}-{digest}.json")["result"]
        contexts = prior["task_contexts"]
        evidence_view = evidence_prompt_view(contexts, max_chars=20000)
        rows_view = evidence_view["evidence"]

        if short == "000527":
            data = next(row for row in rows_view if 20 in (row.get("page_numbers") or []) and "22%" in (row.get("text") or ""))
            tools = next(row for row in rows_view if 24 in (row.get("page_numbers") or []) and "Google Analytics" in (row.get("text") or ""))
            scope = {
                "platforms": ["LinkedIn"], "sections": [],
                "resolution_evidence": [{
                    "platform": "LinkedIn", "constraint": "Google Analytics",
                    "evidence_id": tools["evidence_id"], "page_number": 24, "quote": "Google Analytics",
                }],
            }
            text_rows = [
                _row(data["evidence_id"], 20, "GRADUATE | 22%", "22%", "College graduate", "Education"),
                _row(data["evidence_id"], 20, "HIGH SCHOOL OR LESS | 10%", "10%", "High school or less", "Education"),
            ]
            answer_mode = "answered"
        else:
            # 模拟线上 000530 模型漏填 scope.platforms 的情况，程序应自行绑定 LinkedIn。
            scope = {"platforms": [], "sections": [], "resolution_evidence": []}
            text_rows = []
            answer_mode = "partial"

        text_client = _client(lambda _p, scope=scope, text_rows=text_rows: _response({
            "schema_version": EVIDENCE_SYNTHESIS_SCHEMA, "scope": scope, "rows": text_rows,
        }))
        engine = object.__new__(AdaptiveChatEngine)
        engine.service = OfflineCatalogService()
        engine.answerer = SimpleNamespace(client=text_client, response_format=True)
        engine.planner = SimpleNamespace(client=None)
        engine.evidence_synthesis_max_tokens = 1600
        engine.vision_asset_root = str(args.asset_root)
        engine.vision_page_root = str(args.page_root)
        engine.vision_max_pages = 2

        budget = ModelCallBudget(max_calls=10, max_tokens=200000)
        intent = evidence_synthesis_intent(task["question"], evidence_view)
        scope_prompt, trace, scope_images = engine._run_synthesis_with_visual_check(
            question=task["question"], contexts=contexts, evidence_view=evidence_view,
            intent=intent, budget=budget,
        )
        assert trace["stage"] == "scope_image_answer" and trace["status"] == "applied"
        assert len(scope_images) == 1 and scope_images[0]["audit"]["page_number"] == 20
        if short == "000530":
            assert trace["scope"]["platforms"] == ["LinkedIn"]

        attached_evidence = scope_images[0]["audit"]["evidence_id"]
        answer_calls = []

        def answer_transport(payload):
            answer_calls.append(payload)
            content = payload["messages"][1]["content"]
            assert isinstance(content, list) and any(block.get("type") == "image_url" for block in content)
            assert scope_prompt["records"] == [] and scope_prompt["calculation_results"] == []
            simulated = "62%" if short == "000527" else "44%"
            return _response({
                "schema_version": "chat-answer.v1", "status": "answered",
                "answer": f"{simulated} [{attached_evidence}]", "evidence_ids": [attached_evidence],
            })

        answer_client = _client(answer_transport)
        answerer = EvidenceAnswerer(answer_client, max_tokens=8192)
        answer_result = answerer.answer(
            task["question"], {**evidence_view, "evidence_synthesis": scope_prompt},
            answer_mode=answer_mode, gaps=[], budget=budget, images=scope_images,
        )
        assert answer_result["status"] == "answered" and len(answer_calls) == 1
        cases.append({
            "task_id": tid, "scope": trace["scope"], "text_extraction": trace["text_extraction"],
            "scope_image_evidence_ids": trace["answerer_image_evidence_ids"],
            "scope_image_pages": [image["audit"]["page_number"] for image in scope_images],
            "answer_mode_at_answerer": answer_mode, "answerer_saw_image_blocks": True,
            "scope_prompt_had_old_calculation": bool(scope_prompt["calculation_results"]),
            "simulated_answerer_result_not_a_real_vlm_prediction": answer_result,
        })

    prepare_empty_output_directory(args.output_dir)
    write_json(args.output_dir / "report.json", {
        "schema_version": "scope-direct-image-offline.v1", "network_calls": 0,
        "interpretation": "验证控制流、真实整页文件与回答消息图片附加；模拟答案不是真实在线结果。",
        "cases": cases,
    })
    print(json.dumps({
        "network_calls": 0, "cases": [{
            "task_id": case["task_id"], "scope_platforms": case["scope"]["platforms"],
            "scope_image_pages": case["scope_image_pages"],
            "answer_mode_at_answerer": case["answer_mode_at_answerer"],
            "answerer_saw_image_blocks": case["answerer_saw_image_blocks"],
            "scope_prompt_had_old_calculation": case["scope_prompt_had_old_calculation"],
        } for case in cases],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
