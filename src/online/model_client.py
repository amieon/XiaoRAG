"""在线对话使用的最小 OpenAI 兼容客户端与实时模型预算。

只依赖标准库；模型始终是受限调用方，凭证只按环境变量名称读取。
"""
from __future__ import annotations

import http.client
import json
import os
import re
import time
from typing import Any, Callable, Mapping, Sequence
from urllib import error, parse, request


class ModelBudgetExceeded(RuntimeError):
    """本轮模型调用或 token 预算耗尽；不是证据不足，也不是模型回答。"""


class ModelCallBudget:
    """在每次网络调用前实时准入，不能把超额调用留到事后结算。"""

    def __init__(self, *, max_calls: int = 12, max_tokens: int = 30000) -> None:
        if type(max_calls) is not int or max_calls < 1:
            raise ValueError("model_max_calls_must_be_positive_integer")
        if type(max_tokens) is not int or max_tokens < 1:
            raise ValueError("model_max_tokens_must_be_positive_integer")
        self.max_calls = max_calls
        self.max_tokens = max_tokens
        self.calls = 0
        self.tokens = 0
        self.reserved_tokens = 0
        # 纯审计明细：输入/输出/缓存命中/思考链 token 与 HTTP 耗时，只落盘不进模型输入，不参与预算准入。
        self.detail_calls: list[dict[str, Any]] = []

    def reserve_tokens(self, tokens: int) -> None:
        """为最终回答保留普通规划／复核调用不可使用的 token 空间。"""
        if type(tokens) is not int or not 0 <= tokens <= self.max_tokens:
            raise ValueError("model_reserved_tokens_must_be_within_total_budget")
        if self.reserved_tokens:
            raise ValueError("model_token_reservation_already_active")
        self.reserved_tokens = tokens

    def release_tokens(self, tokens: int) -> None:
        if type(tokens) is not int or tokens != self.reserved_tokens:
            raise ValueError("model_token_reservation_mismatch")
        self.reserved_tokens = 0

    @staticmethod
    def estimate_messages(messages: list[dict[str, Any]]) -> int:
        # 只用于预算准入，不冒充 tokenizer 的精确 token 数。图片按 DeepSeek 官方
        # 当前上限每张 1024 tokens 单独估算，绝不能把 Base64 字符串当文本计数。
        characters = 0
        image_tokens = 0
        for message in messages:
            content = message.get("content") or ""
            if isinstance(content, str):
                characters += len(content)
                continue
            if not isinstance(content, list):
                characters += len(str(content))
                continue
            for block in content:
                if not isinstance(block, Mapping):
                    characters += len(str(block))
                elif block.get("type") in {"text", "input_text"}:
                    characters += len(str(block.get("text") or ""))
                elif block.get("type") == "image_url":
                    image_tokens += 1024
        return max(1, characters // 3 + image_tokens)

    def begin(
        self, messages: list[dict[str, Any]], max_output_tokens: int, *,
        use_reserved: bool = False,
    ) -> int:
        if self.calls >= self.max_calls:
            raise ModelBudgetExceeded("model_call_budget_exceeded")
        prompt_estimate = self.estimate_messages(messages)
        available_max = self.max_tokens if use_reserved else self.max_tokens - self.reserved_tokens
        if self.tokens + prompt_estimate + max_output_tokens > available_max:
            raise ModelBudgetExceeded("model_token_budget_exceeded_before_call")
        self.calls += 1
        return prompt_estimate

    def finish(
        self, prompt_estimate: int, content: str, usage: Any, *,
        elapsed_seconds: float | None = None,
    ) -> None:
        reported = usage.get("total_tokens") if isinstance(usage, Mapping) else None
        if type(reported) is int and reported >= 0:
            charged = reported
        else:
            charged = prompt_estimate + max(1, len(content) // 3)
        self.tokens += charged
        self._record_detail(usage, elapsed_seconds)
        # 调用前按 prompt 估算＋最大输出准入；若实际上报仍超额，丢弃该次内容并停止后续调用。
        if self.tokens > self.max_tokens:
            raise ModelBudgetExceeded("model_token_budget_exceeded_after_call")

    @staticmethod
    def _usage_int(usage: Mapping[str, Any], key: str) -> int:
        val = usage.get(key)
        return int(val) if type(val) is int and val >= 0 else 0

    def _record_detail(
        self, usage: Any, elapsed_seconds: float | None,
    ) -> None:
        u = usage if isinstance(usage, Mapping) else {}
        completion_details = u.get("completion_tokens_details")
        reasoning = (
            self._usage_int(completion_details, "reasoning_tokens")
            if isinstance(completion_details, Mapping) else 0
        )
        self.detail_calls.append({
            "prompt_tokens": self._usage_int(u, "prompt_tokens") or 0,
            "completion_tokens": self._usage_int(u, "completion_tokens") or 0,
            "total_tokens": self._usage_int(u, "total_tokens"),
            "cache_hit_tokens": self._usage_int(u, "prompt_cache_hit_tokens"),
            "cache_miss_tokens": self._usage_int(u, "prompt_cache_miss_tokens"),
            "reasoning_tokens": reasoning,
            "latency_seconds": round(float(elapsed_seconds), 4) if elapsed_seconds is not None else None,
        })

    def detail_snapshot(self) -> dict[str, Any]:
        rows = self.detail_calls
        lat = sorted(r["latency_seconds"] for r in rows if r.get("latency_seconds") is not None)

        def _pct(p: float) -> float:
            if not lat:
                return 0.0
            idx = min(len(lat) - 1, max(0, int(round((p / 100.0) * (len(lat) - 1)))))
            return round(lat[idx], 4)

        return {
            "calls_recorded": len(rows),
            "prompt_tokens": sum(r["prompt_tokens"] for r in rows),
            "completion_tokens": sum(r["completion_tokens"] for r in rows),
            "cache_hit_tokens": sum(r["cache_hit_tokens"] for r in rows),
            "cache_miss_tokens": sum(r["cache_miss_tokens"] for r in rows),
            "reasoning_tokens": sum(r["reasoning_tokens"] for r in rows),
            "total_tokens_reported": sum(r["total_tokens"] for r in rows),
            "latency_p50_seconds": _pct(50),
            "latency_p95_seconds": _pct(95),
        }

    def abort(self, prompt_estimate: int) -> None:
        # 失败调用也消耗了网络请求和可能的 prompt；保留保守审计量。
        self.tokens += prompt_estimate

    def snapshot(self) -> dict[str, int]:
        return {
            "used_calls": self.calls, "max_calls": self.max_calls,
            "used_tokens": self.tokens, "max_tokens": self.max_tokens,
            "reserved_tokens": self.reserved_tokens,
        }


def _endpoint(base_url: str) -> str:
    if not isinstance(base_url, str) or not base_url.strip():
        raise ValueError("chat_model_base_url_requires_nonempty_string")
    value = base_url.strip().rstrip("/")
    return value if value.endswith("/chat/completions") else value + "/chat/completions"


def parse_json_content(content: str) -> Any:
    """接受纯 JSON 或完整 JSON 代码围栏，不截取混杂解释中的疑似对象。"""
    if not isinstance(content, str) or not content.strip():
        raise ValueError("chat_model_content_requires_nonempty_string")
    stripped = content.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if (
            len(lines) < 2
            or lines[0].strip().casefold() not in {"```", "```json"}
            or lines[-1].strip() != "```"
        ):
            raise ValueError("chat_model_json_code_fence_must_be_complete")
        stripped = "\n".join(lines[1:-1]).strip()
    try:
        return json.loads(stripped)
    except json.JSONDecodeError as exc:
        raise ValueError(f"chat_model_did_not_return_valid_json:{exc.msg}") from exc


def _message_content(payload: dict[str, Any]) -> tuple[str, Any]:
    try:
        choice = payload["choices"][0]
        content = choice["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError("chat_model_response_requires_choices_0_message_content") from exc
    if isinstance(content, list):
        content = "".join(
            str(item.get("text") or "") for item in content
            if isinstance(item, dict) and item.get("type") in {None, "text", "output_text"}
        )
    if not isinstance(content, str) or not content.strip():
        reason = choice.get("finish_reason") if isinstance(choice, dict) else None
        raise ValueError(f"chat_model_response_content_empty:finish_reason={reason!r}")
    return content.strip(), payload.get("usage")


_RETRYABLE_HTTP_CODES = frozenset({408, 409, 425, 429, 500, 502, 503, 504})

# 关思考字段风格：deepseek=官方 thinking 开关；qwen=enable_thinking＋chat_template_kwargs；
# none=不发任何厂商专有字段（端点未知时的安全默认，避免 OpenAI 等因未知参数直接 400）。
DISABLE_THINKING_STYLES = ("auto", "deepseek", "qwen", "none")


class OpenAICompatibleChatClient:
    """同步 chat/completions 客户端。

    传输层只对瞬时网络错误与可重试 HTTP 状态码做有界重试（默认最多重试 2 次），
    业务 JSON 契约错误不做隐式重试，修正次数由上层契约控制。
    """

    def __init__(
        self, *, base_url: str, model: str, api_key_env: str = "XIAORAG_LLM_API_KEY",
        timeout: float = 120.0, require_api_key: bool = True,
        disable_thinking: bool = False, disable_thinking_style: str = "auto",
        transport: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        max_transport_retries: int = 2, transport_backoff_seconds: float = 1.0,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        if not isinstance(model, str) or not model.strip():
            raise ValueError("chat_model_requires_nonempty_model")
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", api_key_env):
            raise ValueError("chat_model_api_key_env_requires_environment_variable_name")
        if timeout <= 0:
            raise ValueError("chat_model_timeout_must_be_positive")
        if type(max_transport_retries) is not int or not 0 <= max_transport_retries <= 5:
            raise ValueError("chat_model_max_transport_retries_invalid")
        if transport_backoff_seconds < 0:
            raise ValueError("chat_model_transport_backoff_seconds_invalid")
        if disable_thinking_style not in DISABLE_THINKING_STYLES:
            raise ValueError("chat_model_disable_thinking_style_invalid")
        self.url = _endpoint(base_url)
        self.model = model.strip()
        self.api_key_env = api_key_env
        self.timeout = float(timeout)
        self.require_api_key = bool(require_api_key)
        self.disable_thinking = bool(disable_thinking)
        self.disable_thinking_style = disable_thinking_style
        self.transport = transport
        self.max_transport_retries = max_transport_retries
        self.transport_backoff_seconds = float(transport_backoff_seconds)
        self._sleep_fn = sleep_fn
        self.transport_retries_total = 0
        self.transport_attempts_total = 0

    @property
    def _is_official_deepseek_endpoint(self) -> bool:
        host = (parse.urlparse(self.url).hostname or "").casefold()
        return "deepseek" in host

    @property
    def resolved_thinking_style(self) -> str:
        """本次实际使用的关思考字段风格。

        auto 只认已知端点/模型；识别不出就返回 none，宁可思考照常开着，
        也不向未知端点塞厂商专有字段（OpenAI 等会直接 400 拒收整次调用）。
        """
        if self.disable_thinking_style != "auto":
            return self.disable_thinking_style
        host = (parse.urlparse(self.url).hostname or "").casefold()
        model = self.model.casefold()
        if "deepseek" in host or "deepseek" in model:
            # 兼容中转/代理域名（host 不含 deepseek 但 model 为 deepseek-*），防止静默漏发关思考参数。
            return "deepseek"
        if "dashscope" in host or "aliyuncs" in host or "qwen" in model or "qwq" in model:
            return "qwen"
        return "none"

    def _apply_disable_thinking(self, payload: dict[str, Any]) -> None:
        style = self.resolved_thinking_style
        if style == "deepseek":
            # DeepSeek 官方 Chat Completions 开关为 {"thinking": {"type": "disabled"}}
            # （见 api-docs.deepseek.com/guides/thinking_mode）；不发 Qwen 专有字段。
            payload["thinking"] = {"type": "disabled"}
        elif style == "qwen":
            payload["enable_thinking"] = False
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        # style == "none"：不发任何厂商专有字段。

    def complete(
        self, messages: list[dict[str, Any]], *, budget: ModelCallBudget,
        max_tokens: int, response_format: bool = True, use_reserved: bool = False,
        disable_thinking: bool | None = None,
    ) -> str:
        if type(max_tokens) is not int or max_tokens < 128:
            raise ValueError("chat_model_max_tokens_must_be_integer_at_least_128")
        payload: dict[str, Any] = {
            "model": self.model, "temperature": 0, "max_tokens": max_tokens,
            "messages": messages,
        }
        if response_format:
            payload["response_format"] = {"type": "json_object"}
        effective_disable = self.disable_thinking if disable_thinking is None else bool(disable_thinking)
        if effective_disable:
            self._apply_disable_thinking(payload)
        prompt_estimate = budget.begin(messages, max_tokens, use_reserved=use_reserved)
        started = time.perf_counter()
        try:
            response = self._post(payload)
            content, usage = _message_content(response)
        except Exception:
            budget.abort(prompt_estimate)
            raise
        elapsed = time.perf_counter() - started
        budget.finish(prompt_estimate, content, usage, elapsed_seconds=elapsed)
        return content

    def _sleep(self, seconds: float) -> None:
        if seconds <= 0:
            return
        (self._sleep_fn or time.sleep)(seconds)

    def _post_once(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self.transport is not None:
            result = self.transport(payload)
            if not isinstance(result, dict):
                raise ValueError("chat_model_transport_response_requires_object")
            return result
        api_key = os.environ.get(self.api_key_env, "")
        if self.require_api_key and not api_key:
            raise RuntimeError(f"required_api_key_environment_variable_missing:{self.api_key_env}")
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        req = request.Request(
            self.url, data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=headers, method="POST",
        )
        with request.urlopen(req, timeout=self.timeout) as response:
            result = json.loads(response.read().decode("utf-8"))
        if not isinstance(result, dict):
            raise ValueError("chat_model_response_requires_json_object")
        return result

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        attempt = 0
        while True:
            self.transport_attempts_total += 1
            try:
                return self._post_once(payload)
            except error.HTTPError as exc:
                # 不回显请求头或环境变量；服务端响应只保留有限诊断文本。
                code = exc.code
                detail = exc.read().decode("utf-8", errors="replace")[:1000]
                if code not in _RETRYABLE_HTTP_CODES or attempt >= self.max_transport_retries:
                    raise RuntimeError(f"chat_model_http_{code}:{detail}") from exc
                retry_after = None
                if exc.headers is not None:
                    raw_after = exc.headers.get("Retry-After")
                    try:
                        retry_after = min(5.0, max(0.0, float(raw_after))) if raw_after is not None else None
                    except ValueError:
                        retry_after = None
                delay = (
                    retry_after if retry_after is not None
                    else self.transport_backoff_seconds * (2 ** attempt)
                )
            except (error.URLError, TimeoutError, ConnectionError, http.client.HTTPException, json.JSONDecodeError) as exc:
                # ConnectionResetError 属于 ConnectionError；RemoteDisconnected 属于 HTTPException。
                # json.JSONDecodeError 只可能来自 HTTP 原始响应体不完整/非 JSON，尚未进入业务校验。
                if attempt >= self.max_transport_retries:
                    raise RuntimeError(f"chat_model_request_failed:{type(exc).__name__}:{exc}") from exc
                delay = self.transport_backoff_seconds * (2 ** attempt)
            attempt += 1
            self.transport_retries_total += 1
            self._sleep(delay)


def complete_json(
    client: OpenAICompatibleChatClient, *, system_prompt: str, payload: Mapping[str, Any],
    validator: Callable[[Any], dict[str, Any]], budget: ModelCallBudget,
    max_tokens: int, response_format: bool = True, max_corrections: int = 1,
    images: Sequence[Mapping[str, Any]] = (), use_reserved: bool = False,
    disable_thinking: bool | None = None,
) -> dict[str, Any]:
    """严格 JSON 调用；校验失败只做有限纠错，不静默修补模型语义。"""
    if type(max_corrections) is not int or not 0 <= max_corrections <= 1:
        raise ValueError("chat_model_max_corrections_must_be_0_or_1")
    text = json.dumps(payload, ensure_ascii=False, allow_nan=False)
    user_content: str | list[dict[str, Any]] = text
    if images:
        # 延迟导入，保持无视觉任务的最小依赖和旧消息形状。
        from .vision import validate_vision_images
        content: list[dict[str, Any]] = [{"type": "text", "text": text}]
        for image in validate_vision_images(images):
            audit = image["audit"]
            content.append({
                "type": "text",
                "text": (
                    f"以下图片属于证据 {audit['evidence_id']}；"
                    f"block_id={audit.get('block_id')}；page_number={audit.get('page_number')}；"
                    f"source_type={audit.get('source_type')}。图片与文字证据具有相同引用约束。"
                ),
            })
            content.append({
                "type": "image_url",
                "image_url": {
                    "url": f"data:{image['mime_type']};base64,{image['data_base64']}",
                },
            })
        user_content = content
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]
    content = ""
    extra_complete_kwargs = {} if disable_thinking is None else {"disable_thinking": disable_thinking}
    for attempt in range(max_corrections + 1):
        content = client.complete(
            messages, budget=budget, max_tokens=max_tokens, response_format=response_format,
            use_reserved=use_reserved, **extra_complete_kwargs,
        )
        try:
            return validator(parse_json_content(content))
        except ValueError as exc:
            if attempt == max_corrections:
                raise ValueError(f"chat_model_contract_validation_failed:{exc}") from exc
            messages = messages + [
                {"role": "assistant", "content": content},
                {"role": "user", "content": json.dumps({
                    "validation_error": str(exc),
                    "instruction": "仅修正输出使其符合既定 JSON 契约，不改变任务，不添加字段。",
                }, ensure_ascii=False)},
            ]
    raise AssertionError("unreachable")
