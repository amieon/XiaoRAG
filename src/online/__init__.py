"""受控在线证据与对话：动态计划、有限复核重规划、引用回答和有界会话。"""

from .agent_tool import DOCUMENT_CONTEXT_TOOL_SCHEMA, execute_document_context_tool
from .answering import CHAT_ANSWER_SCHEMA, EvidenceAnswerer, validate_chat_answer
from .chat import CHAT_TURN_RESULT_SCHEMA, AdaptiveChatEngine
from .context_views import context_review_view, evidence_prompt_view
from .conversation import (
    SESSION_SCHEMA,
    SUMMARY_SCHEMA,
    TURN_SCHEMA,
    ConversationSession,
    principal_scope_hash,
)
from .model_client import (
    ModelBudgetExceeded,
    ModelCallBudget,
    OpenAICompatibleChatClient,
    complete_json,
    parse_json_content,
)
from .planner import (
    EVIDENCE_REVIEW_SCHEMA,
    REVIEW_STATUSES,
    EvidenceReviewer,
    PlanGuardrails,
    QueryPlanner,
    plan_from_review,
    plan_signature,
    query_signature,
    retrieval_call_upper_bound,
    validate_evidence_review,
)
from .conflicts import CONFLICT_SCHEMA, detect_conflicts
from .evidence_synthesis import (
    EVIDENCE_SYNTHESIS_SCHEMA,
    evidence_synthesis_intent,
    reconcile_synthesis_rows,
)
from .planning import (
    EVIDENCE_SOURCE_CHOICES,
    QUERY_PLAN_SCHEMA,
    TASK_TYPES,
    build_query_plan,
    validate_query_plan,
)
from .prompt_guards import UNTRUSTED_INPUT_NOTICE
from .query_cleaning import (
    QUERY_CLEANING_SCHEMA,
    QueryRejectedError,
    detect_prompt_injection,
    extract_query_hints,
    normalize_query_text,
    sanitize_query_text,
    sanitize_user_query,
)
from .service import (
    EVIDENCE_SOURCES,
    ROUTING_MODES,
    TASK_CONTEXT_SCHEMA,
    EvidenceTaskService,
)
from .snapshot import fingerprint_index

__all__ = [
    "QUERY_PLAN_SCHEMA", "TASK_CONTEXT_SCHEMA", "TASK_TYPES", "EVIDENCE_SOURCES",
    "EVIDENCE_REVIEW_SCHEMA", "REVIEW_STATUSES", "CHAT_ANSWER_SCHEMA",
    "CHAT_TURN_RESULT_SCHEMA", "SESSION_SCHEMA", "TURN_SCHEMA", "SUMMARY_SCHEMA",
    "DOCUMENT_CONTEXT_TOOL_SCHEMA", "execute_document_context_tool",
    "EvidenceTaskService", "build_query_plan", "validate_query_plan",
    "ModelBudgetExceeded", "ModelCallBudget", "OpenAICompatibleChatClient",
    "complete_json", "parse_json_content", "PlanGuardrails", "QueryPlanner",
    "EvidenceReviewer", "validate_evidence_review", "plan_from_review",
    "plan_signature", "query_signature", "retrieval_call_upper_bound",
    "EvidenceAnswerer", "validate_chat_answer", "AdaptiveChatEngine",
    "ConversationSession", "principal_scope_hash", "evidence_prompt_view",
    "context_review_view", "fingerprint_index",
    "CONFLICT_SCHEMA", "detect_conflicts", "EVIDENCE_SYNTHESIS_SCHEMA",
    "evidence_synthesis_intent", "reconcile_synthesis_rows", "QUERY_CLEANING_SCHEMA",
    "EVIDENCE_SOURCE_CHOICES", "ROUTING_MODES",
    "UNTRUSTED_INPUT_NOTICE",
    "QueryRejectedError", "detect_prompt_injection", "extract_query_hints",
    "normalize_query_text", "sanitize_query_text", "sanitize_user_query",
]
