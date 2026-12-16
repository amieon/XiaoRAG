from __future__ import annotations

from contextlib import redirect_stderr
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from doc_parser.model_backend import PageRuntime, PaddleModelBackend, _cleanup_gpu_cache, _read_response
from doc_parser.pipeline import ParserConfig

ROOT = Path(__file__).resolve().parents[1]
WORKER_SPEC = importlib.util.spec_from_file_location("light_ocr_worker", ROOT / "scripts" / "offline" / "light_ocr_worker.py")
light_ocr_worker = importlib.util.module_from_spec(WORKER_SPEC)
WORKER_SPEC.loader.exec_module(light_ocr_worker)


class NonClosingBytesIO(io.BytesIO):
    def close(self):
        # 测试结束后仍需审计父进程写入的原始请求字节。
        pass


class FakeWorker:
    def __init__(self, response: bytes):
        self.stdout = io.BytesIO(response)
        self.stdin = NonClosingBytesIO()
        self.returncode = None

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        self.returncode = 0
        return 0

    def kill(self):
        self.returncode = -9


class ModelBackendEncodingTests(unittest.TestCase):
    def test_gbk_native_log_before_utf8_ready_does_not_crash(self):
        # 中文 Windows 原生库可能绕过 Python redirect_stdout，直接写 GBK 字节。
        log = "Paddle 原生库：正在初始化中文模型".encode("gb18030")
        ready = json.dumps({"event": "READY", "device": "中文 GPU"}, ensure_ascii=False).encode("utf-8")
        errors = io.StringIO()
        with redirect_stderr(errors):
            response = _read_response(io.BytesIO(log + b"\n" + ready + b"\n"), timeout=2)
        self.assertEqual(response["event"], "READY")
        self.assertEqual(response["device"], "中文 GPU")
        self.assertIn("正在初始化中文模型", errors.getvalue())

    def test_non_utf8_json_fails_instead_of_waiting_for_timeout(self):
        response = json.dumps({"outputs": [{"result": "中文正文"}]}, ensure_ascii=False).encode("gb18030")
        with self.assertRaisesRegex(RuntimeError, "JSON protocol is not valid UTF-8"):
            _read_response(io.BytesIO(response + b"\n"), timeout=2)

    def test_worker_process_uses_binary_pipes_and_utf8_environment(self):
        cases = (
            (False, "both", "0"),
            (True, "both", "1"),
            (True, "parent", "0"),
            (True, "worker", "1"),
        )
        for enabled, scope, expected in cases:
            with self.subTest(gpu_cache_cleanup=enabled, gpu_cache_cleanup_scope=scope):
                worker = FakeWorker(b'{"event":"READY"}\n')
                fake_paddlex = SimpleNamespace(create_model=lambda **kwargs: object())
                with tempfile.TemporaryDirectory() as temp, \
                        patch.dict(sys.modules, {
                            "torch": SimpleNamespace(),
                            "paddlex": fake_paddlex,
                            "paddle": SimpleNamespace(),
                        }), \
                        patch("doc_parser.model_backend.subprocess.Popen", return_value=worker) as popen:
                    backend = PaddleModelBackend(temp, ParserConfig(
                        gpu_cache_cleanup=enabled, gpu_cache_cleanup_scope=scope,
                    ))
                    kwargs = popen.call_args.kwargs
                    self.assertNotIn("text", kwargs)
                    self.assertNotIn("encoding", kwargs)
                    # Windows 的 os.environ 会把键名统一转成大写；环境变量名在
                    # Windows 上本就不区分大小写，因此断言必须大小写无关。
                    env = {str(key).upper(): value for key, value in kwargs["env"].items()}
                    self.assertEqual(env["PYTHONIOENCODING"], "utf-8")
                    self.assertEqual(env["FLAGS_ALLOCATOR_STRATEGY"], "naive_best_fit")
                    self.assertEqual(env["XIAORAG_GPU_CACHE_CLEANUP"], expected)
                    backend.close()
                self.assertEqual(worker.stdin.getvalue(), b'{"stop":true}\n')

    def test_invalid_cleanup_scope_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "gpu_cache_cleanup_scope"):
            ParserConfig(gpu_cache_cleanup=True, gpu_cache_cleanup_scope="everything")

    def test_cleanup_collects_garbage_before_emptying_paddle_cache(self):
        empty_cache = Mock()
        fake_paddle = SimpleNamespace(device=SimpleNamespace(cuda=SimpleNamespace(empty_cache=empty_cache)))
        with patch.dict(sys.modules, {"paddle": fake_paddle}), \
                patch("doc_parser.model_backend.gc.collect") as collect:
            _cleanup_gpu_cache()
        collect.assert_called_once_with()
        empty_cache.assert_called_once_with()

    def test_recognize_text_writes_utf8_request_and_reads_chinese_response(self):
        response = json.dumps({
            "outputs": [{"result": "中文识别结果", "line_scores": [0.9], "line_boxes": []}],
        }, ensure_ascii=False).encode("utf-8") + b"\n"
        worker = FakeWorker(response)
        backend = PaddleModelBackend.__new__(PaddleModelBackend)
        backend.worker = worker
        with patch.dict("os.environ", {"PADDLEOCR_WORKER_INFER_TIMEOUT": "2"}):
            result = backend.recognize_text([np.zeros((2, 2), dtype=np.uint8)])
        self.assertEqual(result[0]["result"], "中文识别结果")
        request = json.loads(worker.stdin.getvalue().decode("utf-8"))
        self.assertEqual(len(request["images"]), 1)


class VlmOomRetryTests(unittest.TestCase):
    @staticmethod
    def backend(predict, *, retries=2):
        backend = PaddleModelBackend.__new__(PaddleModelBackend)
        backend.config = ParserConfig(vlm_oom_retries=retries)
        backend.vlm_model = SimpleNamespace(predict=predict)
        backend.cleanup_gpu_cache = Mock()
        return backend

    @staticmethod
    def groups():
        return {(1000, 2000): {
            "images": [np.zeros((4, 6, 3), dtype=np.uint8)],
            "queries": ["OCR:"],
        }}

    def test_successful_first_attempt_preserves_original_limits(self):
        calls = []

        def predict(items, **kwargs):
            calls.append(kwargs)
            return iter([{"res": {"result": "正常识别"}}])

        backend = self.backend(predict)
        groups = self.groups()
        backend.recognize_vlm(groups)
        self.assertEqual([call["max_pixels"] for call in calls], [2000])
        backend.cleanup_gpu_cache.assert_not_called()
        execution = groups[(1000, 2000)]["vlm_results"][0]["vlm_execution"]
        self.assertFalse(execution["oom_fallback"])
        self.assertEqual(execution["actual_pixel_limits"], [1000, 2000])
        self.assertEqual(execution["attempt_count"], 1)

    def test_oom_retries_half_and_quarter_with_auditable_execution(self):
        calls = []

        def predict(items, **kwargs):
            calls.append(kwargs)
            if len(calls) < 3:
                raise MemoryError("ResourceExhausted: Not enough available GPU memory")
            return iter([{"res": {"result": "降级后成功"}}])

        backend = self.backend(predict)
        groups = {(500, 2000): {
            "images": [np.zeros((4, 6, 3), dtype=np.uint8)],
            "queries": ["OCR:"],
        }}
        with redirect_stderr(io.StringIO()) as errors:
            backend.recognize_vlm(groups)
        self.assertEqual([call["max_pixels"] for call in calls], [2000, 1000, 500])
        self.assertEqual(backend.cleanup_gpu_cache.call_count, 2)
        execution = groups[(500, 2000)]["vlm_results"][0]["vlm_execution"]
        self.assertTrue(execution["oom_fallback"])
        self.assertEqual(execution["requested_pixel_limits"], [500, 2000])
        self.assertEqual(execution["actual_pixel_limits"], [500, 500])
        self.assertEqual(
            [attempt["status"] for attempt in execution["attempts"]],
            ["oom", "oom", "success"],
        )
        self.assertIn("max_pixels 2000 -> 1000", errors.getvalue())

    def test_exhausted_oom_ladder_fails_closed(self):
        calls = []

        def predict(items, **kwargs):
            calls.append(kwargs)
            raise MemoryError("ResourceExhausted: Not enough available GPU memory")

        backend = self.backend(predict, retries=1)
        with redirect_stderr(io.StringIO()), self.assertRaisesRegex(MemoryError, "ResourceExhausted"):
            backend.recognize_vlm(self.groups())
        self.assertEqual([call["max_pixels"] for call in calls], [2000, 1000])
        backend.cleanup_gpu_cache.assert_called_once_with()

    def test_non_oom_error_is_not_retried(self):
        predict = Mock(side_effect=RuntimeError("unexpected model failure"))
        backend = self.backend(predict)
        with self.assertRaisesRegex(RuntimeError, "unexpected model failure"):
            backend.recognize_vlm(self.groups())
        self.assertEqual(predict.call_count, 1)
        backend.cleanup_gpu_cache.assert_not_called()


class PageRuntimeCleanupTests(unittest.TestCase):
    @staticmethod
    def runtime(*, enabled: bool, parser, cleanup, scope: str = "both"):
        runtime = PageRuntime.__new__(PageRuntime)
        runtime.config = ParserConfig(gpu_cache_cleanup=enabled, gpu_cache_cleanup_scope=scope)
        runtime.backend = SimpleNamespace(cleanup_gpu_cache=cleanup)
        runtime.parser = SimpleNamespace(parse_image=parser)
        runtime.lock = threading.Lock()
        return runtime

    def test_default_does_not_cleanup_after_page(self):
        cleanup = Mock(side_effect=AssertionError("默认模式不应清理"))
        parser = Mock(return_value="page-result")
        runtime = self.runtime(enabled=False, parser=parser, cleanup=cleanup)
        self.assertEqual(runtime.parse_page(page_no=1), "page-result")
        cleanup.assert_not_called()

    def test_enabled_cleanup_runs_after_successful_page(self):
        cleanup = Mock()
        parser = Mock(return_value="page-result")
        runtime = self.runtime(enabled=True, parser=parser, cleanup=cleanup)
        self.assertEqual(runtime.parse_page(page_no=1), "page-result")
        cleanup.assert_called_once_with()

    def test_parent_cleanup_respects_scope(self):
        for scope, expected_calls in (("both", 1), ("parent", 1), ("worker", 0)):
            with self.subTest(scope=scope):
                cleanup = Mock()
                runtime = self.runtime(
                    enabled=True, parser=Mock(return_value="page"), cleanup=cleanup, scope=scope,
                )
                self.assertEqual(runtime.parse_page(page_no=1), "page")
                self.assertEqual(cleanup.call_count, expected_calls)

    def test_cleanup_failure_does_not_mask_original_oom(self):
        cleanup = Mock(side_effect=RuntimeError("cleanup failed"))
        parser = Mock(side_effect=MemoryError("ResourceExhausted: Not enough available GPU memory"))
        runtime = self.runtime(enabled=True, parser=parser, cleanup=cleanup)
        with redirect_stderr(io.StringIO()) as errors, \
                self.assertRaisesRegex(MemoryError, "ResourceExhausted"):
            runtime.parse_page(page_no=9)
        cleanup.assert_called_once_with()
        self.assertIn("GPU cache cleanup failed", errors.getvalue())

    def test_cleanup_failure_does_not_replace_successful_page(self):
        cleanup = Mock(side_effect=RuntimeError("cleanup failed"))
        parser = Mock(return_value="page-result")
        runtime = self.runtime(enabled=True, parser=parser, cleanup=cleanup)
        with redirect_stderr(io.StringIO()):
            self.assertEqual(runtime.parse_page(page_no=2), "page-result")
        cleanup.assert_called_once_with()


class LightOCRDeviceConfigTests(unittest.TestCase):
    def test_cpu_disables_mkldnn_by_default_and_gpu_leaves_it_unchanged(self):
        for device, cpu_expected in (("cpu", False), ("gpu:0", None)):
            with self.subTest(device=device):
                calls = []

                class FakePaddleOCR:
                    def __init__(self, **kwargs):
                        calls.append(kwargs)

                with patch.dict(sys.modules, {
                    "torch": SimpleNamespace(),
                    "paddleocr": SimpleNamespace(PaddleOCR=FakePaddleOCR),
                }), patch.dict("os.environ", {
                    "PADDLEOCR_DEVICE": device,
                    "PADDLEOCR_ENABLE_MKLDNN": "0",
                }):
                    light_ocr_worker.build_model(ROOT)
                if cpu_expected is None:
                    self.assertNotIn("enable_mkldnn", calls[0])
                else:
                    self.assertIs(calls[0]["enable_mkldnn"], cpu_expected)


class LightOCRWorkerCleanupTests(unittest.TestCase):
    def test_worker_cleanup_switch_is_applied_once_per_request(self):
        class FakeModel:
            def predict(self, image):
                self.last_image_shape = image.shape
                yield {"rec_texts": ["轻量识别"], "rec_scores": [0.8], "rec_boxes": []}

        for enabled in (False, True):
            with self.subTest(gpu_cache_cleanup=enabled), tempfile.TemporaryDirectory() as temp:
                image_path = Path(temp) / "crop.npy"
                np.save(image_path, np.zeros((2, 2), dtype=np.uint8), allow_pickle=False)
                requests = (
                    json.dumps({"images": [str(image_path)]}) + "\n"
                    + json.dumps({"stop": True}) + "\n"
                ).encode("utf-8")
                stdin = io.TextIOWrapper(io.BytesIO(requests), encoding="utf-8")
                stdout_buffer = io.BytesIO()
                stdout = io.TextIOWrapper(stdout_buffer, encoding="utf-8")
                cleanup = Mock()
                model = FakeModel()
                with patch.dict("os.environ", {"XIAORAG_GPU_CACHE_CLEANUP": "1" if enabled else "0"}), \
                        patch.object(light_ocr_worker, "build_model", return_value=model), \
                        patch.object(light_ocr_worker, "_cleanup_gpu_cache", cleanup), \
                        patch.object(light_ocr_worker.faulthandler, "dump_traceback_later"), \
                        patch.object(light_ocr_worker.faulthandler, "cancel_dump_traceback_later"), \
                        patch.object(light_ocr_worker.sys, "stdin", stdin), \
                        patch.object(light_ocr_worker.sys, "stdout", stdout), \
                        patch.object(light_ocr_worker.sys, "stderr", io.StringIO()):
                    light_ocr_worker.main()
                    stdout.flush()
                    messages = [json.loads(line) for line in stdout_buffer.getvalue().decode("utf-8").splitlines()]
                self.assertEqual(messages[0]["event"], "READY")
                self.assertIs(messages[0]["gpu_cache_cleanup"], enabled)
                self.assertEqual(messages[1]["outputs"][0]["result"], "轻量识别")
                self.assertEqual(model.last_image_shape, (2, 2))
                self.assertEqual(cleanup.call_count, 1 if enabled else 0)


if __name__ == "__main__":
    unittest.main()
