"""从非敏感配置构造提取器；凭证只按环境变量名称读取。"""
from __future__ import annotations

import os
from typing import Any, Callable, Mapping

from .base import AssertionExtractor
from .llm import DeepSeekAssertionExtractor, OpenAICompatibleAssertionExtractor, QwenOnlineAssertionExtractor
from .local_qwen import QwenLocalAssertionExtractor
from .models import OPEN_GENERIC_PROFILE
from .rules import RuleBasedAssertionExtractor


EXTRACTOR_TYPES = {"rules", "deepseek", "qwen_online", "qwen_local", "openai_compatible"}


def build_extractor(
    config: Mapping[str, Any],
    *,
    transport: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    local_options: dict[str, Any] | None = None,
) -> AssertionExtractor:
    if not isinstance(config, Mapping):
        raise ValueError("extractor_config_requires_object")
    kind = config.get("type", "rules")
    if kind not in EXTRACTOR_TYPES:
        raise ValueError(f"unsupported_extractor_type:{kind}")
    profile_id = config.get("profile_id", OPEN_GENERIC_PROFILE)
    if kind == "rules":
        return RuleBasedAssertionExtractor(profile_id=profile_id)
    common = {
        "profile_id": profile_id,
        "max_tokens": config.get("max_tokens", 4096),
        "max_retries": config.get("max_retries", 2),
        "use_response_format": config.get("use_response_format", True),
        "disable_thinking": config.get("disable_thinking", False),
    }
    if kind == "qwen_local":
        model_path = config.get("model_path") or os.environ.get("QWEN_EXTRACTION_MODEL_PATH")
        if not model_path:
            raise ValueError("qwen_local_requires_model_path_or_QWEN_EXTRACTION_MODEL_PATH")
        return QwenLocalAssertionExtractor(
            model_path, device=config.get("device", "auto"), **common, **(local_options or {}),
        )
    timeout = config.get("timeout", 120.0)
    if kind == "deepseek":
        return DeepSeekAssertionExtractor(
            base_url=config.get("base_url") or os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1"),
            model=config.get("model") or os.environ.get("DEEPSEEK_MODEL_NAME", "deepseek-chat"),
            api_key_env=config.get("api_key_env", "DEEPSEEK_API_KEY"),
            timeout=timeout, transport=transport, **common,
        )
    if kind == "qwen_online":
        model = config.get("model") or os.environ.get("QWEN_EXTRACTION_MODEL_NAME")
        if not model:
            raise ValueError("qwen_online_requires_model_or_QWEN_EXTRACTION_MODEL_NAME")
        return QwenOnlineAssertionExtractor(
            base_url=config.get("base_url") or os.environ.get(
                "QWEN_EXTRACTION_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1",
            ),
            model=model, api_key_env=config.get("api_key_env", "DASHSCOPE_API_KEY"),
            timeout=timeout, transport=transport, **common,
        )
    base_url = config.get("base_url") or os.environ.get("ASSERTION_MODEL_BASE_URL")
    model = config.get("model") or os.environ.get("ASSERTION_MODEL_NAME")
    if not base_url or not model:
        raise ValueError("openai_compatible_requires_base_url_and_model")
    return OpenAICompatibleAssertionExtractor(
        base_url=base_url, model=model,
        api_key_env=config.get("api_key_env", "ASSERTION_MODEL_API_KEY"),
        timeout=timeout, transport=transport, **common,
    )
