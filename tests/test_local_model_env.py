from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from chapter_tree.local_hf_classifier import LocalHFHeadingClassifier
from knowledge_extraction.local_qwen import QwenLocalAssertionExtractor
from local_model_env import (
    LOCAL_HF_OFFLINE_ENV, configure_local_hf_offline, hf_offline_env_applied_too_late,
)


class FakeTokenizer:
    eos_token_id = 0


class FakeModel:
    device = "cpu"
    config = None

    def eval(self):
        return self


class FakeTorch:
    @staticmethod
    def inference_mode():
        raise AssertionError("本测试不触发生成")


def _clear_offline_env() -> dict[str, str]:
    return {name: os.environ.pop(name) for name in LOCAL_HF_OFFLINE_ENV if name in os.environ}


class LocalModelEnvTests(unittest.TestCase):
    def test_defaults_are_written_when_unset(self):
        environ: dict[str, str] = {}
        effective = configure_local_hf_offline(environ)
        self.assertEqual(effective, LOCAL_HF_OFFLINE_ENV)
        self.assertEqual(environ, LOCAL_HF_OFFLINE_ENV)

    def test_explicit_values_are_preserved(self):
        environ = {"HF_HUB_OFFLINE": "0", "USE_HUB_KERNELS": "1"}
        effective = configure_local_hf_offline(environ)
        self.assertEqual(effective["HF_HUB_OFFLINE"], "0")
        self.assertEqual(effective["USE_HUB_KERNELS"], "1")
        self.assertEqual(effective["TRANSFORMERS_OFFLINE"], "1")
        self.assertEqual(environ["HF_HUB_DISABLE_TELEMETRY"], "1")

    def test_too_late_detection_follows_imported_modules(self):
        with patch.dict(sys.modules, {"transformers": object()}):
            self.assertTrue(hf_offline_env_applied_too_late())
        with patch.dict(sys.modules, {}):
            for name in ("transformers", "huggingface_hub"):
                sys.modules.pop(name, None)
            self.assertFalse(hf_offline_env_applied_too_late())

    def test_local_hf_classifier_sets_offline_env_before_loading(self):
        with tempfile.TemporaryDirectory() as temporary:
            model_path = Path(temporary) / "Qwen3-0.6B"
            model_path.mkdir()
            (model_path / "config.json").write_text("{}", encoding="utf-8")
            observed = []

            def tokenizer_loader(path, **options):
                observed.append(("tokenizer", dict(os.environ)))
                return FakeTokenizer()

            def model_loader(path, **options):
                observed.append(("model", dict(os.environ)))
                return FakeModel()

            with patch.dict(os.environ, {}, clear=False):
                _clear_offline_env()
                LocalHFHeadingClassifier(
                    model_path, model_loader=model_loader,
                    tokenizer_loader=tokenizer_loader, torch_module=FakeTorch(),
                )
                for name, value in LOCAL_HF_OFFLINE_ENV.items():
                    self.assertEqual(os.environ[name], value)

            # 变量必须在加载器被调用之前就已生效，而不是事后补写。
            self.assertEqual([item[0] for item in observed], ["tokenizer", "model"])
            for _, environ in observed:
                for name, value in LOCAL_HF_OFFLINE_ENV.items():
                    self.assertEqual(environ[name], value)

    def test_local_qwen_extractor_sets_offline_env_before_loading(self):
        with tempfile.TemporaryDirectory() as temporary:
            model_path = Path(temporary) / "qwen-local"
            model_path.mkdir()
            (model_path / "config.json").write_text("{}", encoding="utf-8")
            observed = []

            def tokenizer_loader(path, **options):
                observed.append(dict(os.environ))
                return FakeTokenizer()

            def model_loader(path, **options):
                observed.append(dict(os.environ))
                return FakeModel()

            with patch.dict(os.environ, {}, clear=False):
                _clear_offline_env()
                QwenLocalAssertionExtractor(
                    model_path, max_retries=0, model_loader=model_loader,
                    tokenizer_loader=tokenizer_loader, torch_module=FakeTorch(),
                )
            self.assertEqual(len(observed), 2)
            for environ in observed:
                for name, value in LOCAL_HF_OFFLINE_ENV.items():
                    self.assertEqual(environ[name], value)

    def test_remote_zero_shot_mode_is_not_touched(self):
        from chapter_tree.zero_shot_classifier import OpenAICompatibleHeadingClassifier

        with patch.dict(os.environ, {}, clear=False):
            _clear_offline_env()
            OpenAICompatibleHeadingClassifier(base_url="http://127.0.0.1:8000/v1", model="Qwen")
            for name in LOCAL_HF_OFFLINE_ENV:
                self.assertNotIn(name, os.environ)


if __name__ == "__main__":
    unittest.main()
