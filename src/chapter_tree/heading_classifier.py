"""heading/body 二分类的数据链、输入构造与推理。

正式训练在 scripts/headings/train_heading_encoder.py；原先这里的 v1 微调函数
（train_transformer / split_examples_by_document / binary_metrics）只有测试还在调用，
已移到 tests/heading_training_v1.py。推理依赖 PyTorch 与 Transformers，
但数据读取、输入构造和测试不要求安装它们。
二分类只决定“标题或正文”，标题层级由后续章节树恢复，不在这里假装完成。
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Sequence

from local_model_env import configure_local_hf_offline


BODY_LABEL = "body"
HEADING_LABEL = "heading"
LABELS = (BODY_LABEL, HEADING_LABEL)
LABEL_TO_ID = {label: index for index, label in enumerate(LABELS)}
ID_TO_LABEL = {index: label for label, index in LABEL_TO_ID.items()}
LABEL_ALIASES = {
    "body": BODY_LABEL, "paragraph": BODY_LABEL, "text": BODY_LABEL,
    "heading": HEADING_LABEL, "title": HEADING_LABEL,
    "section_heading": HEADING_LABEL, "document_title": HEADING_LABEL,
    "doc_title": HEADING_LABEL, "paragraph_title": HEADING_LABEL,
}


@dataclass(frozen=True)
class HeadingExample:
    block_id: str
    page_id: str
    document_id: str
    text: str
    context: dict[str, Any]
    raw_label: str
    reading_order: int | None
    source_page_result: str
    label: str | None = None
    native_structures: list[dict[str, Any]] = field(default_factory=list)


def heading_input_fingerprint(examples: Sequence[HeadingExample]) -> str:
    """指纹绑定真实模型输入；实验目录等 source_page_result 路径不参与。"""
    rows = [{
        "block_id": item.block_id,
        "page_id": item.page_id,
        "document_id": item.document_id,
        "text": item.text,
        "context": item.context,
        "raw_label": item.raw_label,
        "reading_order": item.reading_order,
        "native_structures": item.native_structures,
    } for item in examples]
    encoded = json.dumps(
        rows, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number}: each JSONL row must be an object")
            rows.append(value)
    return rows


def _read_labels(path: Path) -> dict[str, str]:
    labels: dict[str, str] = {}
    for row in _read_jsonl(path):
        block_id = str(row.get("block_id") or "").strip()
        raw_label = str(row.get("label") or "").strip().lower()
        if not block_id or raw_label not in LABEL_ALIASES:
            raise ValueError(
                f"{path}: expected block_id and label in {sorted(LABEL_ALIASES)}"
            )
        if block_id in labels:
            raise ValueError(f"Duplicate label for block_id={block_id}")
        labels[block_id] = LABEL_ALIASES[raw_label]
    if not labels:
        raise ValueError(f"No labels found in {path}")
    return labels


def _page_result_paths(source: Path) -> list[Path]:
    if source.is_file():
        if source.name != "page_result.json":
            raise ValueError("Input file must be named page_result.json")
        return [source]
    if not source.is_dir():
        raise ValueError(f"Input does not exist: {source}")
    paths = sorted(source.rglob("page_result.json"))
    if not paths:
        raise ValueError(f"No page_result.json found below: {source}")
    return paths


def _document_id(page_id: str) -> str:
    match = re.match(r"^(.*)_p\d+$", page_id)
    return match.group(1) if match else page_id


def _native_only_document_paths(source: Path) -> list[Path]:
    """Native text/JSON has real IR blocks but no visual page_result."""
    if source.is_file():
        return [source] if source.name == "document.json" else []
    if not source.is_dir():
        return []
    result = []
    for path in sorted(source.rglob("document.json")):
        if not path.is_file():
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            pages = payload.get("pages") or []
        except (OSError, UnicodeError, json.JSONDecodeError):
            continue
        if pages and all((page.get("metadata") or {}).get("native_only") is True for page in pages):
            result.append(path)
    return result


def load_heading_examples(
    source: str | Path,
    labels: str | Path | None = None,
    *,
    require_labels: bool = False,
) -> list[HeadingExample]:
    """读取 page_result；有标签文件时仅返回已标注块，并检查悬空标签。"""
    source_path = Path(source)
    label_map = _read_labels(Path(labels)) if labels is not None else {}
    if require_labels and not label_map:
        raise ValueError("Training requires a non-empty labels JSONL file")
    examples: list[HeadingExample] = []
    used_labels: set[str] = set()
    seen_block_ids: set[str] = set()
    page_result_paths = [] if source_path.is_file() and source_path.name == "document.json" else _page_result_paths(source_path)
    native_document_paths = _native_only_document_paths(source_path)
    if not page_result_paths and not native_document_paths:
        raise ValueError(f"No page_result.json or native-only document.json found below: {source}")
    for path in page_result_paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        page = payload.get("page") or {}
        page_id = str(page.get("page_id") or "")
        routes = payload.get("routes") or []
        route_by_region = {}
        for route in routes:
            route_id = route.get("block_id")
            if isinstance(route_id, list) and len(route_id) == 2:
                route_by_region[int(route_id[1])] = route
        for position, block in enumerate(page.get("blocks") or []):
            order = block.get("reading_order", position)
            route = route_by_region.get(int(order), {})
            metadata = block.get("metadata") or {}
            context = metadata.get("context") or route.get("context") or {}
            native_structures = metadata.get("native_structures", metadata.get("native_structure", []))
            if isinstance(native_structures, dict):
                native_structures = [native_structures]
            if not isinstance(native_structures, list):
                native_structures = []
            block_id = str(block.get("block_id") or "")
            if not block_id:
                raise ValueError(f"{path}: block without block_id")
            if block_id in seen_block_ids:
                raise ValueError(f"Duplicate block_id across input page results: {block_id}")
            seen_block_ids.add(block_id)
            label = label_map.get(block_id)
            if label_map and label is None:
                continue
            if label is not None:
                used_labels.add(block_id)
            examples.append(HeadingExample(
                block_id=block_id,
                page_id=str(block.get("page_id") or page_id),
                document_id=_document_id(str(block.get("page_id") or page_id)),
                text=str(block.get("text") or route.get("result") or "").strip(),
                context=context,
                raw_label=str(metadata.get("raw_label") or block.get("block_type") or ""),
                reading_order=int(order) if order is not None else None,
                source_page_result=str(path),
                label=label,
                native_structures=[item for item in native_structures if isinstance(item, dict)],
            ))
    for path in native_document_paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        document_id = str(payload["document_id"])
        for page in sorted(payload.get("pages") or [], key=lambda item: item.get("page_no") or 0):
            page_id = str(page.get("page_id") or "")
            for position, block in enumerate(page.get("blocks") or []):
                block_id = str(block.get("block_id") or "")
                if not block_id:
                    raise ValueError(f"{path}: native block without block_id")
                if block_id in seen_block_ids:
                    raise ValueError(f"Duplicate block_id across input documents: {block_id}")
                seen_block_ids.add(block_id)
                label = label_map.get(block_id)
                if label_map and label is None:
                    continue
                if label is not None:
                    used_labels.add(block_id)
                metadata = block.get("metadata") or {}
                native_structures = metadata.get("native_structures", metadata.get("native_structure", []))
                if isinstance(native_structures, dict):
                    native_structures = [native_structures]
                if not isinstance(native_structures, list):
                    native_structures = []
                examples.append(HeadingExample(
                    block_id=block_id,
                    page_id=str(block.get("page_id") or page_id),
                    document_id=document_id,
                    text=str(block.get("text") or "").strip(),
                    context=metadata.get("context") or {},
                    raw_label=str(metadata.get("raw_label") or block.get("block_type") or ""),
                    reading_order=int(block.get("reading_order", position)),
                    source_page_result=f"{path}#native_only",
                    label=label,
                    native_structures=[item for item in native_structures if isinstance(item, dict)],
                ))
    missing = sorted(set(label_map) - used_labels)
    if missing:
        preview = ", ".join(missing[:5])
        raise ValueError(f"Labels reference unknown block_id values: {preview}")
    if require_labels and not examples:
        raise ValueError("No labeled heading examples found")
    return examples


def check_inference_features(summary: dict, model_dir: Path) -> None:
    """训练特征必须与 format_model_input 的纯 text 输入一致。

    train_heading_encoder.py 的 --features 不是 text 时，输入多出 [上游标签] 前缀或几何行，
    本类的 format_model_input 生成不出来：加载不报错，预测却会静默偏移。所以直接失败关闭。
    旧格式 summary 没有 features 字段，按 text 处理（v1 训练用的就是 format_model_input）。
    """
    features = str(summary.get("features") or "text")
    if features != "text":
        raise ValueError(
            f"训练特征为 {features}，与 format_model_input 的 text 输入不一致：{model_dir} "
            "不能由 TransformerHeadingClassifier 加载；推理端必须复用 "
            "scripts/headings/train_heading_encoder.py 的 build_input_text。"
        )


def format_model_input(example: HeadingExample) -> str:
    """当前块置首，避免 tokenizer 右侧截断把被分类文本吃掉。"""
    previous = (example.context.get("previous") or {}).get("text") or ""
    following = (example.context.get("next") or {}).get("text") or ""
    return (
        f"[当前块]\n{example.text}\n"
        f"[前一块]\n{previous}\n"
        f"[后一块]\n{following}"
    )


def _ml_dependencies():
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "Transformer training/inference requires torch and transformers; "
            "install the deep-learning dependencies in a separate environment"
        ) from exc
    return torch, AutoTokenizer, AutoModelForSequenceClassification


def _resolve_device(torch, requested: str | None) -> str:
    if requested and requested != "auto":
        return requested
    return "cuda" if torch.cuda.is_available() else "cpu"


def _predict_probabilities(
    model, tokenizer, examples: Sequence[HeadingExample], *,
    batch_size: int, max_length: int, device: str, torch,
) -> list[list[float]]:
    probabilities: list[list[float]] = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(examples), batch_size):
            batch = examples[start:start + batch_size]
            encoded = tokenizer(
                [format_model_input(item) for item in batch],
                padding=True, truncation=True, max_length=max_length,
                return_tensors="pt",
            )
            encoded = {key: value.to(device) for key, value in encoded.items()}
            logits = model(**encoded).logits
            probabilities.extend(torch.softmax(logits, dim=-1).cpu().tolist())
    return probabilities


class TransformerHeadingClassifier:
    """加载已微调目录；没有训练产物时不提供伪造的默认预测。

    只接受 training_summary.json 里 features 为 text（或缺省）的产物；训练用了
    [上游标签]／几何特征的模型输入格式不同，加载即失败，避免静默错配。
    """

    def __init__(
        self, model_dir: str | Path, *, device: str | None = None,
        max_length: int | None = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        if not self.model_dir.is_dir():
            raise ValueError(f"Trained model directory does not exist: {self.model_dir}")
        summary_path = self.model_dir / "training_summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
        check_inference_features(summary, self.model_dir)
        # 推理只读本地微调目录；离线开关必须在导入 torch/transformers 之前写入。
        configure_local_hf_offline()
        torch, AutoTokenizer, AutoModelForSequenceClassification = _ml_dependencies()
        self._torch = torch
        self.device = _resolve_device(torch, device)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.model_dir)
        self.model.to(self.device).eval()
        self.max_length = max_length or int(summary.get("hyperparameters", {}).get("max_length", 256))

    def predict(
        self, examples: Sequence[HeadingExample], *, batch_size: int = 16,
    ) -> list[dict[str, Any]]:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        probabilities = _predict_probabilities(
            self.model, self.tokenizer, examples,
            batch_size=batch_size, max_length=self.max_length,
            device=self.device, torch=self._torch,
        )
        results = []
        for example, scores in zip(examples, probabilities):
            label_id = max(range(2), key=lambda index: scores[index])
            results.append({
                "block_id": example.block_id,
                "page_id": example.page_id,
                "document_id": example.document_id,
                "reading_order": example.reading_order,
                "label": ID_TO_LABEL[label_id],
                "confidence": scores[label_id],
                "scores": {label: scores[index] for index, label in ID_TO_LABEL.items()},
                "raw_label": example.raw_label,
                "source_page_result": example.source_page_result,
                "task": "binary_heading_body",
            })
        return results
