"""Qwen 本地 Transformers 实现；只读本地模型目录，不启动外部推理服务。"""
from __future__ import annotations

from pathlib import Path
import sys
from typing import Any, Callable

from local_model_env import configure_local_hf_offline, hf_offline_env_applied_too_late

from .llm import ChatAssertionExtractor


class QwenLocalAssertionExtractor(ChatAssertionExtractor):
    extractor_id = "qwen-local"
    implementation = "qwen_local_transformers"

    def __init__(
        self,
        model_path: str | Path,
        *,
        device: str = "auto",
        model_loader: Callable[..., Any] | None = None,
        tokenizer_loader: Callable[..., Any] | None = None,
        torch_module: Any = None,
        **kwargs: Any,
    ) -> None:
        # 必须在导入 torch/transformers 之前写入，否则 hub 常量已解析、离线开关不生效。
        offline_env = configure_local_hf_offline()
        if hf_offline_env_applied_too_late():
            print(
                "[qwen-local] WARNING: transformers/huggingface_hub 已在进程内提前导入，"
                "离线环境变量可能不生效；若仍出现联网超时，请在启动前手动设置",
                file=sys.stderr, flush=True,
            )
        print(f"[qwen-local] offline env: {offline_env}", file=sys.stderr, flush=True)

        path = Path(model_path).resolve()
        if not path.is_dir() or not (path / "config.json").is_file():
            raise ValueError(f"local_qwen_model_requires_directory_with_config_json:{path}")
        if device != "auto" and not device.strip():
            raise ValueError("device_must_be_auto_or_nonempty_specification")
        if model_loader is None or tokenizer_loader is None or torch_module is None:
            try:
                import torch
                from transformers import AutoModelForCausalLM, AutoTokenizer
            except ImportError as exc:
                raise RuntimeError(
                    "local_qwen_requires_torch_transformers_accelerate; "
                    "quantized_models_also_require_matching_runtime"
                ) from exc
            model_loader = model_loader or AutoModelForCausalLM.from_pretrained
            tokenizer_loader = tokenizer_loader or AutoTokenizer.from_pretrained
            torch_module = torch_module or torch
        requested_device = device.strip()
        if requested_device.startswith("cuda"):
            cuda = getattr(torch_module, "cuda", None)
            if cuda is None or not cuda.is_available():
                raise RuntimeError("local_qwen_cuda_requested_but_unavailable")
        super().__init__(model=path.name, **kwargs)
        self.model_path = path
        self.requested_device = requested_device
        self.torch = torch_module
        self.tokenizer = tokenizer_loader(str(path), local_files_only=True)
        self.hf_model = model_loader(
            str(path), device_map=requested_device, torch_dtype="auto", local_files_only=True,
        )
        self.hf_model.eval()

    def parameters(self) -> dict[str, Any]:
        return {**super().parameters(), "requested_device": self.requested_device, "local_files_only": True}

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        template_options: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
        if self.disable_thinking:
            template_options["enable_thinking"] = False
        text = self.tokenizer.apply_chat_template(payload["messages"], **template_options)
        inputs = self.tokenizer([text], return_tensors="pt").to(self.hf_model.device)
        input_length = len(inputs["input_ids"][0])
        max_tokens = int(payload["max_tokens"])
        context_limit = int(getattr(getattr(self.hf_model, "config", None), "max_position_embeddings", 0) or 0)
        if context_limit and input_length + max_tokens > context_limit:
            raise ValueError(
                f"local_qwen_context_exceeded:input_tokens={input_length},"
                f"max_new_tokens={max_tokens},context_limit={context_limit}"
            )
        generation_options = {
            **inputs, "max_new_tokens": max_tokens, "do_sample": False,
            "pad_token_id": self.tokenizer.eos_token_id,
        }
        with self.torch.inference_mode():
            generated = self.hf_model.generate(**generation_options)
        new_tokens = generated[0][input_length:]
        content = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        completion_tokens = len(new_tokens)
        return {
            "choices": [{
                "message": {"content": content},
                "finish_reason": "length" if completion_tokens >= max_tokens else "stop",
            }],
            "usage": {"completion_tokens": completion_tokens},
        }
