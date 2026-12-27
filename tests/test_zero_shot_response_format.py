from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from chapter_tree.heading_classifier import HeadingExample
from chapter_tree.heading_hierarchy import HeadingHierarchyResolver
from chapter_tree.local_hf_classifier import LocalHFHeadingClassifier
from chapter_tree.zero_shot_classifier import (
    RESPONSE_FORMAT_MODES, OpenAICompatibleHeadingClassifier,
)


def example(position: int, text: str) -> HeadingExample:
    return HeadingExample(
        block_id=f"doc_p0001_b{position:04d}", page_id="doc_p0001", document_id="doc",
        text=text,
        context={"previous": {"text": f"前文{position}"}, "next": {"text": f"后文{position}"}},
        raw_label="text", reading_order=position, source_page_result="synthetic",
    )


def prediction(item: HeadingExample, *, level: int = 1) -> dict:
    return {
        "block_id": item.block_id, "label": "heading", "heading_level": level,
        "native_heading_count": 0, "native_evidence": [],
    }


def json_response(value) -> dict:
    return {"choices": [{"message": {"content": json.dumps(value, ensure_ascii=False)}}]}


def body_transport(calls):
    def transport(payload):
        calls.append(payload)
        user = json.loads(payload["messages"][1]["content"])
        return json_response({"predictions": [
            {"block_id": item["block_id"], "label": "body", "heading_level": None}
            for item in user["blocks"]
        ]})
    return transport


def client_for(transport, **kwargs) -> OpenAICompatibleHeadingClassifier:
    return OpenAICompatibleHeadingClassifier(
        base_url="http://localhost/v1", model="fake-model", transport=transport, **kwargs,
    )


class BatchResponseFormatTests(unittest.TestCase):
    def test_default_mode_keeps_json_object(self):
        calls = []
        client_for(body_transport(calls)).predict([example(0, "正文一"), example(1, "正文二")])
        self.assertEqual(RESPONSE_FORMAT_MODES, ("json_object", "json_schema"))
        self.assertEqual(calls[0]["response_format"], {"type": "json_object"})

    def test_json_schema_locks_block_ids_labels_and_levels(self):
        calls = []
        client_for(body_transport(calls), response_format_mode="json_schema").predict([
            example(0, "正文一"), example(1, "正文二"), example(2, "正文三"),
        ])
        response_format = calls[0]["response_format"]
        self.assertEqual(response_format["type"], "json_schema")
        self.assertEqual(response_format["json_schema"]["name"], "heading_predictions")
        self.assertIs(response_format["json_schema"]["strict"], True)
        schema = response_format["json_schema"]["schema"]
        predictions = schema["properties"]["predictions"]
        self.assertEqual(predictions["type"], "object")
        self.assertEqual(list(predictions["properties"]), ["b0", "b1", "b2"])
        self.assertEqual(predictions["required"], ["b0", "b1", "b2"])
        self.assertIs(predictions["additionalProperties"], False)
        heading_branch, body_branch = predictions["properties"]["b0"]["oneOf"]
        for branch in (heading_branch, body_branch):
            self.assertEqual(branch["required"], ["label", "heading_level"])
            self.assertIs(branch["additionalProperties"], False)
        # heading 分支只接受 1..6，body 分支只接受 null；不允许 "heading + null"。
        self.assertEqual(heading_branch["properties"]["label"]["enum"], ["heading"])
        self.assertEqual(
            heading_branch["properties"]["heading_level"]["enum"], [1, 2, 3, 4, 5, 6],
        )
        self.assertEqual(body_branch["properties"]["label"]["enum"], ["body"])
        self.assertEqual(body_branch["properties"]["heading_level"], {"type": "null"})
        self.assertEqual(schema["required"], ["predictions"])
        self.assertIs(schema["additionalProperties"], False)

    def test_schema_enumeration_follows_each_batch(self):
        calls = []
        client_for(body_transport(calls), response_format_mode="json_schema").predict(
            [example(index, f"正文{index}") for index in range(5)], batch_size=2,
        )
        self.assertEqual(len(calls), 3)
        keys = [
            list(
                call["response_format"]["json_schema"]["schema"]["properties"]["predictions"]
                ["properties"]
            )
            for call in calls
        ]
        self.assertEqual(keys, [["b0", "b1"], ["b0", "b1"], ["b0"]])

    def test_keyed_object_response_is_parsed(self):
        def transport(payload):
            user = json.loads(payload["messages"][1]["content"])
            return json_response({"predictions": {
                item["block_id"]: {"label": "body", "heading_level": None}
                for item in user["blocks"]
            }})

        rows = client_for(transport, response_format_mode="json_schema").predict([
            example(0, "正文一"), example(1, "正文二"),
        ])
        self.assertEqual([row["label"] for row in rows], ["body", "body"])
        self.assertEqual([row["block_id"] for row in rows], [
            "doc_p0001_b0000", "doc_p0001_b0001",
        ])

    def test_duplicate_json_keys_fail_closed(self):
        def transport(payload):
            return {"choices": [{"message": {"content": (
                '{"predictions":{"b0":{"label":"heading","heading_level":1},'
                '"b0":{"label":"heading","heading_level":2}}}'
            )}}]}

        with self.assertRaisesRegex(ValueError, "duplicate key"):
            client_for(transport, response_format_mode="json_schema").predict([example(0, "正文")])

    def test_keyed_response_with_non_object_value_fails_closed(self):
        def transport(payload):
            return json_response({"predictions": {"b0": "body"}})

        with self.assertRaisesRegex(ValueError, "every input block"):
            client_for(transport, response_format_mode="json_schema").predict([example(0, "正文")])

    def test_without_response_format_sends_no_constraint(self):
        calls = []
        client_for(
            body_transport(calls), use_response_format=False, response_format_mode="json_schema",
        ).predict([example(0, "正文")])
        self.assertNotIn("response_format", calls[0])

    def test_unknown_response_format_mode_fails_closed(self):
        with self.assertRaisesRegex(ValueError, "response_format_mode"):
            OpenAICompatibleHeadingClassifier(
                base_url="http://localhost/v1", model="fake", response_format_mode="grammar",
            )

    def test_server_ignoring_schema_still_fails_closed(self):
        def transport(payload):
            return json_response({"predictions": [
                {"block_id": "b0", "label": "heading", "heading_level": 92},
            ]})

        with self.assertRaisesRegex(ValueError, "heading_level"):
            client_for(transport, response_format_mode="json_schema").predict([example(0, "正文")])


class HierarchyResponseFormatTests(unittest.TestCase):
    def test_streaming_schema_locks_active_path(self):
        items = [example(index, text) for index, text in enumerate([
            "平台方案", "总体设计", "详细设计",
        ])]
        calls = []
        parents = {"总体设计": "h000", "详细设计": "h000"}

        def transport(payload):
            calls.append(payload)
            user = json.loads(payload["messages"][1]["content"])
            return json_response({"parent_id": parents[user["current"]["text"]]})

        HeadingHierarchyResolver(
            client_for(transport, response_format_mode="json_schema"), mode="streaming",
        ).resolve(items, [prediction(item, level=6) for item in items])

        self.assertEqual(len(calls), 2)
        for call in calls:
            user = json.loads(call["messages"][1]["content"])
            schema = call["response_format"]["json_schema"]["schema"]
            self.assertEqual(call["response_format"]["json_schema"]["name"], "heading_parent")
            self.assertEqual(schema["properties"]["parent_id"]["enum"], [
                node["heading_id"] for node in user["active_path"]
            ])
            self.assertEqual(schema["required"], ["parent_id"])
            self.assertIs(schema["additionalProperties"], False)

    def test_global_schema_locks_query_and_parent_ids(self):
        items = [example(index, text) for index, text in enumerate([
            "平台方案", "总体设计", "详细设计", "实施保障",
        ])]
        calls = []

        def transport(payload):
            calls.append(payload)
            return json_response({"predictions": [
                {"heading_id": "h001", "parent_id": "h000"},
                {"heading_id": "h002", "parent_id": "h001"},
                {"heading_id": "h003", "parent_id": "h000"},
            ]})

        HeadingHierarchyResolver(
            client_for(transport, response_format_mode="json_schema"), mode="global",
        ).resolve(items, [prediction(item, level=6) for item in items])

        self.assertEqual(len(calls), 1)
        user = json.loads(calls[0]["messages"][1]["content"])
        response_format = calls[0]["response_format"]
        self.assertEqual(response_format["json_schema"]["name"], "heading_parents")
        predictions = response_format["json_schema"]["schema"]["properties"]["predictions"]
        self.assertEqual(predictions["minItems"], len(user["query_heading_ids"]))
        self.assertEqual(predictions["maxItems"], len(user["query_heading_ids"]))
        self.assertEqual(
            predictions["items"]["properties"]["heading_id"]["enum"], user["query_heading_ids"],
        )
        self.assertEqual(predictions["items"]["properties"]["parent_id"]["enum"], [
            *[row["heading_id"] for row in user["headings"]], None,
        ])

    def test_hierarchy_keeps_json_object_without_the_new_attribute(self):
        items = [example(0, "平台方案"), example(1, "总体设计")]
        calls = []

        def transport(payload):
            calls.append(payload)
            return json_response({"parent_id": "h000"})

        class BaselineClient:
            model = "fake"
            max_tokens = 4096
            use_response_format = True
            disable_thinking = False

            def _post(self, payload):
                return transport(payload)

        HeadingHierarchyResolver(BaselineClient(), mode="streaming").resolve(
            items, [prediction(item, level=6) for item in items],
        )
        self.assertEqual(calls[0]["response_format"], {"type": "json_object"})


class LocalPathGuardTests(unittest.TestCase):
    def test_local_hf_rejects_json_schema_mode(self):
        with tempfile.TemporaryDirectory() as temporary:
            model_path = Path(temporary) / "Qwen-Quantized"
            model_path.mkdir()
            (model_path / "config.json").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "response_format_mode"):
                LocalHFHeadingClassifier(model_path, response_format_mode="json_schema")


if __name__ == "__main__":
    unittest.main()
