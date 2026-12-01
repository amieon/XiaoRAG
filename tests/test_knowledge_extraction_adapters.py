from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from knowledge_extraction import (
    DeepSeekAssertionExtractor, ExtractionUnit, OpenAICompatibleAssertionExtractor,
    QwenLocalAssertionExtractor, QwenOnlineAssertionExtractor, build_extractor,
)


BODY = "系统X：功能Y"
VALID = {
    "facts": [{
        "fact_type": "attribute", "subject": "系统X", "predicate": "显式键值",
        "object": "功能Y", "value_raw": None, "value_normalized": None,
        "value_unit": None, "qualifiers": [], "evidence_quotes": [BODY],
    }],
    "relations": [],
}


def response(content):
    if not isinstance(content, str):
        content = json.dumps(content, ensure_ascii=False)
    return {"choices": [{"message": {"content": content}, "finish_reason": "stop"}]}


def current():
    return ExtractionUnit(unit_id="u1", document_id="doc", body_text=BODY, context_prefix="文档 > 章节")


class OnlineAdapterTests(unittest.TestCase):
    def test_deepseek_qwen_and_generic_adapter_share_strict_protocol(self):
        constructors = [
            lambda transport: DeepSeekAssertionExtractor(transport=transport, max_retries=0),
            lambda transport: QwenOnlineAssertionExtractor(model="qwen-test", transport=transport, max_retries=0, disable_thinking=True),
            lambda transport: OpenAICompatibleAssertionExtractor(base_url="http://localhost:8000/v1", model="other", transport=transport, max_retries=0),
        ]
        for constructor in constructors:
            with self.subTest(constructor=constructor):
                payloads = []
                extractor = constructor(lambda payload: payloads.append(payload) or response(VALID))
                candidates = extractor.extract(current())
                self.assertEqual(len(candidates.facts), 1)
                self.assertEqual(candidates.facts[0].evidence_quotes, [BODY])
                self.assertEqual(len(payloads), 1)
                self.assertNotIn("api_key", payloads[0])
                user = json.loads(payloads[0]["messages"][1]["content"])
                self.assertEqual(user["unit"]["body_text"], BODY)
                self.assertNotIn("source_refs", user["unit"])
                self.assertNotIn("DEEPSEEK_API_KEY", json.dumps(extractor.descriptor()))

    def test_invalid_json_is_corrected_then_reparsed(self):
        payloads = []

        def transport(payload):
            payloads.append(payload)
            return response("not-json") if len(payloads) == 1 else response("```json\n" + json.dumps(VALID, ensure_ascii=False) + "\n```")

        extractor = DeepSeekAssertionExtractor(transport=transport, max_retries=1)
        candidates = extractor.extract(current())
        self.assertEqual(len(candidates.facts), 1)
        self.assertEqual(len(payloads), 2)
        self.assertEqual(len(payloads[1]["messages"]), 4)
        self.assertIn("重新提取", payloads[1]["messages"][-1]["content"])

    def test_unknown_fields_and_reasoning_only_response_are_not_accepted(self):
        invalid = dict(VALID, unexpected=[])
        extractor = DeepSeekAssertionExtractor(transport=lambda payload: response(invalid), max_retries=0)
        with self.assertRaises(ValueError):
            extractor.extract(current())
        reasoning = {"choices": [{"message": {"content": "", "reasoning_content": json.dumps(VALID)}, "finish_reason": "stop"}]}
        extractor = DeepSeekAssertionExtractor(transport=lambda payload: reasoning, max_retries=0)
        with self.assertRaises(ValueError):
            extractor.extract(current())

    def test_empty_unit_does_not_call_model(self):
        calls = []
        extractor = DeepSeekAssertionExtractor(transport=lambda payload: calls.append(payload) or response(VALID))
        result = extractor.extract(ExtractionUnit(unit_id="empty", document_id="doc", body_text=""))
        self.assertEqual((result.facts, result.relations), ([], []))
        self.assertEqual(calls, [])

    def test_required_online_key_fails_before_network_without_exposing_secret(self):
        with patch.dict(os.environ, {}, clear=True):
            extractor = DeepSeekAssertionExtractor()
            with self.assertRaises(RuntimeError) as caught:
                extractor._post({})
        self.assertIn("DEEPSEEK_API_KEY", str(caught.exception))
        self.assertNotIn("api_key", extractor.descriptor()["parameters"])

    def test_factory_supports_all_remote_and_rule_types(self):
        cases = [
            ({"type": "rules"}, "rules"),
            ({"type": "deepseek"}, "deepseek_api"),
            ({"type": "qwen_online", "model": "qwen-test"}, "qwen_openai_compatible_api"),
            ({"type": "openai_compatible", "base_url": "http://localhost/v1", "model": "other"}, "openai_compatible"),
        ]
        for config, implementation in cases:
            with self.subTest(config=config):
                extractor = build_extractor(config, transport=lambda payload: response(VALID))
                self.assertEqual(extractor.implementation, implementation)


class FakeInputs(dict):
    def to(self, device):
        return self


class FakeTokenizer:
    eos_token_id = 99

    def apply_chat_template(self, messages, **kwargs):
        return "local-chat"

    def __call__(self, texts, return_tensors):
        return FakeInputs(input_ids=[[1, 2, 3]])

    def decode(self, tokens, skip_special_tokens):
        self.decoded = list(tokens)
        return json.dumps(VALID, ensure_ascii=False)


class FakeModel:
    device = "cpu"
    config = SimpleNamespace(max_position_embeddings=10000)

    def eval(self):
        self.evaluated = True

    def generate(self, **kwargs):
        self.kwargs = kwargs
        return [[1, 2, 3, 4, 5]]


class FakeCuda:
    @staticmethod
    def is_available():
        return False


class FakeTorch:
    cuda = FakeCuda()

    class inference_mode:
        def __enter__(self):
            return None

        def __exit__(self, exc_type, exc, tb):
            return False


class LocalQwenAdapterTests(unittest.TestCase):
    def test_local_qwen_loads_only_local_files_and_decodes_generated_suffix(self):
        with tempfile.TemporaryDirectory() as temp:
            model_path = Path(temp) / "qwen-local"
            model_path.mkdir()
            (model_path / "config.json").write_text("{}", encoding="utf-8")
            tokenizer, model = FakeTokenizer(), FakeModel()
            loader_calls = []

            def tokenizer_loader(path, **kwargs):
                loader_calls.append(("tokenizer", path, kwargs))
                return tokenizer

            def model_loader(path, **kwargs):
                loader_calls.append(("model", path, kwargs))
                return model

            extractor = QwenLocalAssertionExtractor(
                model_path, max_retries=0, model_loader=model_loader,
                tokenizer_loader=tokenizer_loader, torch_module=FakeTorch(),
            )
            candidates = extractor.extract(current())
            self.assertEqual(len(candidates.facts), 1)
            self.assertEqual(tokenizer.decoded, [4, 5])
            self.assertTrue(model.evaluated)
            self.assertFalse(model.kwargs["do_sample"])
            self.assertTrue(all(call[2]["local_files_only"] for call in loader_calls))
            self.assertEqual(loader_calls[1][2]["device_map"], "auto")
            self.assertTrue(extractor.descriptor()["parameters"]["local_files_only"])

    def test_local_qwen_rejects_remote_only_model_identifier(self):
        with self.assertRaises(ValueError):
            QwenLocalAssertionExtractor("Qwen/not-a-local-directory")


if __name__ == "__main__":
    unittest.main()
