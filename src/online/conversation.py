"""有界对话历史、滚动摘要与追加式 JSONL 会话；摘要不是文档证据。"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Mapping
from uuid import uuid4

from .model_client import ModelCallBudget, OpenAICompatibleChatClient, complete_json


SESSION_SCHEMA = "conversation-session.v1"
TURN_SCHEMA = "conversation-turn.v1"
SUMMARY_SCHEMA = "conversation-summary.v1"
_SESSION_ID = re.compile(r"[A-Za-z0-9_-]{1,80}\Z")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def principal_scope_hash(principals: set[str]) -> str:
    payload = "\0".join(sorted(principals))
    return "sha256:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _validate_session_id(value: str) -> str:
    if not isinstance(value, str) or not _SESSION_ID.fullmatch(value):
        raise ValueError("conversation_session_id_requires_safe_identifier")
    return value


class ConversationSession:
    def __init__(
        self, path: Path, *, index_id: str, scope_hash: str,
        recent_turns: int = 6, history_chars: int = 7000, summary_chars: int = 1800,
    ) -> None:
        if type(recent_turns) is not int or recent_turns < 1:
            raise ValueError("conversation_recent_turns_must_be_positive_integer")
        if type(history_chars) is not int or history_chars < 500:
            raise ValueError("conversation_history_chars_must_be_at_least_500")
        if type(summary_chars) is not int or summary_chars < 100 or summary_chars > history_chars:
            raise ValueError("conversation_summary_chars_must_be_100_to_history_chars")
        self.path = path
        self.session_id = _validate_session_id(path.stem)
        self.index_id = index_id
        self.scope_hash = scope_hash
        self.recent_turns = recent_turns
        self.history_chars = history_chars
        self.summary_chars = summary_chars
        self.summary = ""
        self.summarized_turn_count = 0
        self.turns: list[dict[str, Any]] = []

    @classmethod
    def create(
        cls, directory: str | Path, *, index_id: str, principals: set[str],
        session_id: str | None = None, **options: Any,
    ) -> "ConversationSession":
        session_id = _validate_session_id(session_id or ("chat_" + uuid4().hex))
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        path = root / f"{session_id}.jsonl"
        if path.exists():
            raise ValueError("conversation_session_already_exists")
        session = cls(
            path, index_id=index_id, scope_hash=principal_scope_hash(principals), **options,
        )
        session._append({
            "schema_version": SESSION_SCHEMA, "session_id": session_id,
            "created_at": _now(), "index_id": index_id,
            "principal_scope_hash": session.scope_hash,
        })
        return session

    @classmethod
    def load(
        cls, directory: str | Path, session_id: str, *, index_id: str,
        principals: set[str], **options: Any,
    ) -> "ConversationSession":
        session_id = _validate_session_id(session_id)
        path = Path(directory) / f"{session_id}.jsonl"
        session = cls(
            path, index_id=index_id, scope_hash=principal_scope_hash(principals), **options,
        )
        saw_header = False
        with path.open("r", encoding="utf-8-sig") as handle:
            for line_no, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"conversation_invalid_jsonl_line:{line_no}") from exc
                if not isinstance(event, dict):
                    raise ValueError("conversation_event_requires_object")
                schema = event.get("schema_version")
                if line_no == 1:
                    if (
                        schema != SESSION_SCHEMA or event.get("session_id") != session_id
                        or event.get("index_id") != index_id
                        or event.get("principal_scope_hash") != session.scope_hash
                    ):
                        raise ValueError("conversation_session_scope_or_schema_mismatch")
                    saw_header = True
                elif schema == TURN_SCHEMA:
                    if not isinstance(event.get("user_text"), str) or not isinstance(event.get("assistant_text"), str):
                        raise ValueError("conversation_turn_text_invalid")
                    session.turns.append(event)
                elif schema == SUMMARY_SCHEMA:
                    count = event.get("summarized_turn_count")
                    summary = event.get("summary")
                    if (
                        type(count) is not int or count < session.summarized_turn_count
                        or count > len(session.turns) or not isinstance(summary, str) or not summary.strip()
                    ):
                        raise ValueError("conversation_summary_event_invalid")
                    session.summary = summary
                    session.summarized_turn_count = count
                else:
                    raise ValueError("conversation_unknown_event_schema")
        if not saw_header:
            raise ValueError("conversation_session_header_missing")
        return session

    def _append(self, event: Mapping[str, Any]) -> None:
        with self.path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n")
            handle.flush()

    def history_view(self) -> dict[str, Any]:
        candidates = self.turns[-self.recent_turns:]
        included_reversed = []
        used = len(self.summary)
        include_summary = bool(self.summary) and used <= self.history_chars
        if not include_summary:
            used = 0
        for turn in reversed(candidates):
            compact = {
                "user": turn["user_text"], "assistant": turn["assistant_text"],
                "standalone_query": turn.get("standalone_query", ""),
                "status": turn.get("status"),
            }
            cost = len(json.dumps(compact, ensure_ascii=False))
            if included_reversed and used + cost > self.history_chars:
                continue
            if used + cost > self.history_chars:
                continue
            included_reversed.append(compact)
            used += cost
        included = list(reversed(included_reversed))
        represented_by_summary = self.summarized_turn_count if include_summary else 0
        omitted = max(0, len(self.turns) - represented_by_summary - len(included))
        return {
            "summary": self.summary if include_summary else "",
            "summary_is_not_evidence": True,
            "recent_turns": included,
            "omitted_unsummarized_turn_count": omitted,
            "history_chars": used,
            "history_char_limit": self.history_chars,
        }

    def append_turn(self, user_text: str, result: Mapping[str, Any]) -> dict[str, Any]:
        plans = result.get("plans") or []
        standalone_query = plans[-1].get("query", "") if plans else ""
        contexts = result.get("task_contexts") or []
        event = {
            "schema_version": TURN_SCHEMA,
            "turn_id": "turn_" + uuid4().hex,
            "created_at": _now(),
            "user_text": user_text,
            "assistant_text": result.get("answer", ""),
            "status": result.get("status"),
            "stop_reason": result.get("stop_reason"),
            "standalone_query": standalone_query,
            "task_ids": [context.get("task_id") for context in contexts],
            "evidence_ids": list(result.get("evidence_ids") or []),
            "plans": deepcopy_json(plans),
        }
        if result.get("status") == "rejected":
            # 被清洗或安全检查拒绝的问题单独留痕，便于统计命中码与发现新的绕过方式。
            event["rejection"] = {
                "error": result.get("error"),
                "query_cleaning": deepcopy_json(result.get("query_cleaning") or {}),
            }
        self.turns.append(event)
        self._append(event)
        return event

    def maybe_summarize(
        self, client: OpenAICompatibleChatClient, *, budget: ModelCallBudget,
        max_tokens: int = 1200, response_format: bool = True,
    ) -> bool:
        target = max(0, len(self.turns) - self.recent_turns)
        if target <= self.summarized_turn_count:
            return False
        new_turns = self.turns[self.summarized_turn_count:target]
        if not new_turns:
            return False

        def validate(value: Any) -> dict[str, Any]:
            if not isinstance(value, Mapping) or set(value) != {"schema_version", "summary"}:
                raise ValueError("conversation_summary_requires_exact_fields")
            if value.get("schema_version") != SUMMARY_SCHEMA:
                raise ValueError("unsupported_conversation_summary_schema")
            summary = value.get("summary")
            if not isinstance(summary, str) or not summary.strip():
                raise ValueError("conversation_summary_requires_nonempty_text")
            if len(summary.strip()) > self.summary_chars:
                raise ValueError("conversation_summary_exceeds_character_limit")
            return {"schema_version": SUMMARY_SCHEMA, "summary": summary.strip()}

        result = complete_json(
            client,
            system_prompt=(
                "你是对话压缩器。只输出 conversation-summary.v1 JSON。"
                "摘要只保留解决后续指代所需的用户意图、实体、版本和已回答状态；"
                "不得把助手声明升级为文档事实，不得添加新信息或凭证。"
            ),
            payload={"previous_summary": self.summary, "older_turns": new_turns},
            validator=validate, budget=budget, max_tokens=max_tokens,
            response_format=response_format,
        )
        event = {
            **result, "created_at": _now(), "summarized_turn_count": target,
        }
        self._append(event)
        self.summary = result["summary"]
        self.summarized_turn_count = target
        return True


def deepcopy_json(value: Any) -> Any:
    # 会话事件只允许 JSON 数据，同时避免调用方之后修改内存中的计划。
    return json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))
