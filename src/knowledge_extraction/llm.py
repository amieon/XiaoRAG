"""DeepSeek、Qwen 在线服务及其他 OpenAI 兼容模型的统一提取协议。"""
from __future__ import annotations

from abc import abstractmethod
import json
import os
import re
from typing import Any, Callable, Sequence
from urllib import error, request

from .base import AssertionExtractor
from .models import ExtractionCandidates, OPEN_GENERIC_PROFILE
from .units import ExtractionUnit


PROMPT_VERSION = "open-assertion-extraction.v1"
SYSTEM_PROMPT = """你是文档类型无关的事实与关系候选提取器，不是摘要器。
只依据当前知识单元的 body_text；context_prefix 和标题路径仅用于理解，不能作为 Evidence。
不得使用外部知识，不得补全省略对象，不得把推测写成事实。
一个单元可以输出0条记录；不要为凑数提取标题、页眉或无意义片段。
Fact 的 fact_type 只能是 attribute、event、state；attribute 必须有 object、value_raw 或 value_normalized 之一。
Relation 使用开放的 relation_type、source_text、target_text，不建立领域本体。
qualifiers 保留原文中的条件、时间、范围、单位、例外等限定；没有则输出空数组。
evidence_quotes 必须逐字复制 body_text 中足以支持该记录的原文切片，可有多条；不得复制 context_prefix。
保留 subject、predicate、object 等字段的表面文本；value_normalized 可选且只能是有限标量，不确定时为 null。
如果当前单元明显被切断（例如条件在上一单元、结论在下一单元），先输出已能确认的记录，
再在可选字段 need_context 里申请相邻单元：{"direction":"next"|"prev"|"both","reason":"..."}。
不需要上下文时不要输出该字段；不要为了申请上下文而编造记录。
只输出 JSON 对象，不要 Markdown、解释或额外字段：
{"facts":[{"fact_type":"attribute","subject":"...","predicate":"...","object":"...","value_raw":null,"value_normalized":null,"value_unit":null,"qualifiers":[{"type":"condition","text":"...","value":null}],"evidence_quotes":["..."]}],"relations":[{"relation_type":"...","source_text":"...","target_text":"...","qualifiers":[],"evidence_quotes":["..."]}]}
"""


CONTEXT_SYSTEM_PROMPT = """你是文档类型无关的事实与关系候选提取器，不是摘要器。
当前单元是 body_text；context_units 是程序放行的相邻单元正文，只用于补全被切断的语义。
不得使用外部知识，不得补全省略对象，不得把推测写成事实。
evidence_quotes 必须逐字复制 body_text 或某个 context_unit 正文中的切片，并且只能出现在其中一个单元里；
不得复制 context_prefix 或标题路径。
Fact 的 fact_type 只能是 attribute、event、state；attribute 必须有 object、value_raw 或 value_normalized 之一。
qualifiers 保留原文中的条件、时间、范围、单位、例外等限定；没有则输出空数组。
只输出 JSON 对象，不要 Markdown、解释或额外字段：
{"facts":[{"fact_type":"attribute","subject":"...","predicate":"...","object":"...","value_raw":null,"value_normalized":null,"value_unit":null,"qualifiers":[{"type":"condition","text":"...","value":null}],"evidence_quotes":["..."]}],"relations":[{"relation_type":"...","source_text":"...","target_text":"...","qualifiers":[],"evidence_quotes":["..."]}]}
"""


def _endpoint(base_url: str) -> str:
    if not isinstance(base_url, str) or not base_url.strip():
        raise ValueError("base_url_requires_nonempty_string")
    value = base_url.strip().rstrip("/")
    return value if value.endswith("/chat/completions") else value + "/chat/completions"


def _message_content(payload: dict[str, Any]) -> str:
    try:
        choice = payload["choices"][0]
        message = choice["message"]
        content = message["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError("model_response_requires_choices_0_message_content") from exc
    if isinstance(content, list):
        content = "".join(
            str(item.get("text") or "") for item in content
            if isinstance(item, dict) and item.get("type") in {None, "text", "output_text"}
        )
    if not isinstance(content, str) or not content.strip():
        finish_reason = choice.get("finish_reason") if isinstance(choice, dict) else None
        raise ValueError(f"model_response_content_empty:finish_reason={finish_reason!r}")
    return content.strip()


def _json_content(content: str) -> Any:
    stripped = content.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines and lines[0].strip().casefold() in {"```", "```json"}:
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        stripped = "\n".join(lines).strip()
    try:
        return json.loads(stripped)
    except json.JSONDecodeError as exc:
        raise ValueError(f"model_did_not_return_valid_json:{exc.msg}") from exc


class ChatAssertionExtractor(AssertionExtractor):
    """共用提示词、重试和严格 JSON 校验；子类只替换一次模型调用。"""

    extractor_id = "chat-model"
    extractor_version = PROMPT_VERSION
    implementation = "abstract"

    def __init__(
        self,
        *,
        model: str,
        profile_id: str = OPEN_GENERIC_PROFILE,
        max_tokens: int = 4096,
        max_retries: int = 2,
        use_response_format: bool = True,
        disable_thinking: bool = False,
    ) -> None:
        super().__init__(profile_id=profile_id)
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model_requires_nonempty_string")
        if type(max_tokens) is not int or max_tokens < 256:
            raise ValueError("max_tokens_must_be_integer_at_least_256")
        if type(max_retries) is not int or max_retries < 0:
            raise ValueError("max_retries_must_be_nonnegative_integer")
        self.model = model.strip()
        self.max_tokens = max_tokens
        self.max_retries = max_retries
        self.use_response_format = bool(use_response_format)
        self.disable_thinking = bool(disable_thinking)

    def parameters(self) -> dict[str, Any]:
        return {
            "model": self.model, "prompt_version": PROMPT_VERSION,
            "max_tokens": self.max_tokens, "max_retries": self.max_retries,
            "use_response_format": self.use_response_format,
            "disable_thinking": self.disable_thinking,
        }

    @abstractmethod
    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        """执行一次聊天调用并返回 OpenAI 兼容响应。"""

    def extract(self, unit: ExtractionUnit) -> ExtractionCandidates:
        return self._run(SYSTEM_PROMPT, {"unit": unit.extraction_payload()}, unit)

    def extract_with_context(
        self, unit: ExtractionUnit, context_units: Sequence[ExtractionUnit],
    ) -> ExtractionCandidates:
        payload = {
            "unit": unit.extraction_payload(),
            "context_units": [item.extraction_payload() for item in context_units],
        }
        return self._run(CONTEXT_SYSTEM_PROMPT, payload, unit)

    def _run(
        self, system_prompt: str, user_payload: dict[str, Any], unit: ExtractionUnit,
    ) -> ExtractionCandidates:
        if not unit.body_text.strip():
            return ExtractionCandidates()
        payload: dict[str, Any] = {
            "model": self.model, "temperature": 0, "max_tokens": self.max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
            ],
        }
        if self.use_response_format:
            payload["response_format"] = {"type": "json_object"}
        if self.disable_thinking:
            payload["enable_thinking"] = False
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        messages = payload["messages"]
        content = ""
        for attempt in range(self.max_retries + 1):
            try:
                response = self._post({**payload, "messages": messages})
                content = _message_content(response)
                return ExtractionCandidates.from_dict(_json_content(content))
            except ValueError as exc:
                if attempt == self.max_retries:
                    raise ValueError(
                        f"assertion_model_invalid_response:{exc};raw_response={content[:500]!r}"
                    ) from exc
                correction = json.dumps({
                    "error": str(exc),
                    "instruction": "重新提取同一单元，只输出符合协议的 facts 和 relations 两个数组；不得添加字段。",
                }, ensure_ascii=False)
                messages = messages + [
                    {"role": "assistant", "content": content},
                    {"role": "user", "content": correction},
                ]
        raise AssertionError("unreachable")


class OpenAICompatibleAssertionExtractor(ChatAssertionExtractor):
    extractor_id = "openai-compatible"
    implementation = "openai_compatible"
    require_api_key = False

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key_env: str | None = None,
        timeout: float = 120.0,
        transport: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(model=model, **kwargs)
        if timeout <= 0:
            raise ValueError("timeout_must_be_positive")
        if api_key_env is not None and not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", api_key_env):
            raise ValueError("api_key_env_requires_environment_variable_name")
        self.url = _endpoint(base_url)
        self.api_key_env = api_key_env
        self.timeout = float(timeout)
        self.transport = transport

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self.transport is not None:
            response = self.transport(payload)
            if not isinstance(response, dict):
                raise ValueError("transport_response_requires_object")
            return response
        api_key = os.environ.get(self.api_key_env) if self.api_key_env else None
        if self.require_api_key and not api_key:
            raise RuntimeError(f"required_api_key_environment_variable_missing:{self.api_key_env}")
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        req = request.Request(
            self.url, data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=headers, method="POST",
        )
        try:
            with request.urlopen(req, timeout=self.timeout) as response:
                result = json.loads(response.read().decode("utf-8"))
        except error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:1000]
            raise RuntimeError(f"assertion_model_http_{exc.code}:{detail}") from exc
        except (error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"assertion_model_request_failed:{exc}") from exc
        if not isinstance(result, dict):
            raise ValueError("model_response_requires_json_object")
        return result


class DeepSeekAssertionExtractor(OpenAICompatibleAssertionExtractor):
    extractor_id = "deepseek"
    implementation = "deepseek_api"
    require_api_key = True

    def __init__(
        self,
        *,
        base_url: str = "https://api.deepseek.com/v1",
        model: str = "deepseek-chat",
        api_key_env: str = "DEEPSEEK_API_KEY",
        **kwargs: Any,
    ) -> None:
        super().__init__(base_url=base_url, model=model, api_key_env=api_key_env, **kwargs)


class QwenOnlineAssertionExtractor(OpenAICompatibleAssertionExtractor):
    extractor_id = "qwen-online"
    implementation = "qwen_openai_compatible_api"
    require_api_key = True

    def __init__(
        self,
        *,
        base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1",
        model: str,
        api_key_env: str = "DASHSCOPE_API_KEY",
        **kwargs: Any,
    ) -> None:
        super().__init__(base_url=base_url, model=model, api_key_env=api_key_env, **kwargs)
