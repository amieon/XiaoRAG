"""XiaoRAG 可复现评测基础组件。"""

from .answers import score_answer
from .evidence import score_page_evidence
from .tasks import EVAL_TASK_SCHEMA, validate_eval_task, validate_eval_tasks

__all__ = [
    "EVAL_TASK_SCHEMA", "score_answer", "score_page_evidence",
    "validate_eval_task", "validate_eval_tasks",
]
