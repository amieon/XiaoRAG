"""旧 v1 微调入口（heading-classifier-training.v1）的测试辅助。

``split_examples_by_document``、``binary_metrics`` 与 ``train_transformer`` 原先在
``src/chapter_tree/heading_classifier.py``，正式培训已改为
``scripts/headings/train_heading_encoder.py``，仓库里只有测试还在调用它们，
因此挪到测试目录，避免 src 保留无人调用的训练代码，也避免让人误以为它和
``train_heading_encoder.py`` 产出同一套 ``training_summary.json``：

- 这里写的是 ``heading-classifier-training.v1``，特征固定 ``text``，只能由
  ``TransformerHeadingClassifier`` 加载；
- ``train_heading_encoder.py`` 的产物 schema 不同，且 ``--features`` 非 ``text``
  时会被 ``check_inference_features`` 拒绝加载。

生产推理仍使用 ``chapter_tree.heading_classifier`` 的 ``_predict_probabilities`` /
``_ml_dependencies`` / ``_resolve_device`` / ``format_model_input``。
"""
from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
import random
from typing import Any, Sequence

from chapter_tree.heading_classifier import (
    ID_TO_LABEL,
    LABEL_TO_ID,
    LABELS,
    HeadingExample,
    _ml_dependencies,
    _predict_probabilities,
    _resolve_device,
    format_model_input,
)


def binary_metrics(labels: Sequence[int], predictions: Sequence[int]) -> dict[str, Any]:
    if len(labels) != len(predictions) or not labels:
        raise ValueError("Metrics require equally sized, non-empty labels and predictions")
    tp = sum(int(y == 1 and p == 1) for y, p in zip(labels, predictions))
    tn = sum(int(y == 0 and p == 0) for y, p in zip(labels, predictions))
    fp = sum(int(y == 0 and p == 1) for y, p in zip(labels, predictions))
    fn = sum(int(y == 1 and p == 0) for y, p in zip(labels, predictions))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "count": len(labels), "accuracy": (tp + tn) / len(labels),
        "heading_precision": precision, "heading_recall": recall,
        "heading_f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def split_examples_by_document(
    examples: Sequence[HeadingExample], *, val_ratio: float = 0.2, seed: int = 42,
) -> tuple[list[HeadingExample], list[HeadingExample]]:
    """文档级隔离，防止同篇文档的相邻 crop 同时泄漏到训练集和验证集。"""
    if not 0 <= val_ratio < 1:
        raise ValueError("val_ratio must be in [0, 1)")
    documents = sorted({example.document_id for example in examples})
    if not documents:
        raise ValueError("No examples to split")
    if val_ratio == 0 or len(documents) == 1:
        return list(examples), []
    rng = random.Random(seed)
    rng.shuffle(documents)
    val_count = min(len(documents) - 1, max(1, round(len(documents) * val_ratio)))
    val_documents = set(documents[:val_count])
    train = [item for item in examples if item.document_id not in val_documents]
    val = [item for item in examples if item.document_id in val_documents]
    if not train or not val:
        raise ValueError("Document split produced an empty train or validation set")
    return train, val


def train_transformer(
    train_examples: Sequence[HeadingExample],
    val_examples: Sequence[HeadingExample],
    *,
    base_model: str,
    output: str | Path,
    epochs: int = 3,
    batch_size: int = 8,
    learning_rate: float = 2e-5,
    max_length: int = 256,
    seed: int = 42,
    max_grad_norm: float = 1.0,
    device: str | None = None,
) -> dict[str, Any]:
    """微调预训练编码器；每次训练必须使用新目录，避免混合实验产物。"""
    if not train_examples:
        raise ValueError("Training set is empty")
    if epochs < 1 or batch_size < 1 or max_length < 16:
        raise ValueError("epochs/batch_size must be positive and max_length at least 16")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be a positive finite number")
    if not math.isfinite(max_grad_norm) or max_grad_norm <= 0:
        raise ValueError("max_grad_norm must be a positive finite number")
    if any(item.label not in LABEL_TO_ID for item in [*train_examples, *val_examples]):
        raise ValueError("Every training and validation example must have a binary label")
    train_label_counts = Counter(item.label for item in train_examples)
    if set(train_label_counts) != set(LABELS):
        raise ValueError("Training set must contain both body and heading examples")
    output_path = Path(output)
    if output_path.exists() and (not output_path.is_dir() or any(output_path.iterdir())):
        raise ValueError("Training output directory must be empty; use a new experiment directory")

    torch, AutoTokenizer, AutoModelForSequenceClassification = _ml_dependencies()
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    resolved_device = _resolve_device(torch, device)
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    model = AutoModelForSequenceClassification.from_pretrained(
        base_model, num_labels=2, id2label=ID_TO_LABEL, label2id=LABEL_TO_ID,
    )
    max_positions = getattr(model.config, "max_position_embeddings", max_length)
    if max_length > max_positions:
        raise ValueError(f"max_length={max_length} exceeds model limit {max_positions}")
    model.to(resolved_device)

    def collate(batch: Sequence[HeadingExample]):
        encoded = tokenizer(
            [format_model_input(item) for item in batch],
            padding=True, truncation=True, max_length=max_length,
            return_tensors="pt",
        )
        encoded["labels"] = torch.tensor(
            [LABEL_TO_ID[item.label] for item in batch], dtype=torch.long,
        )
        return encoded

    generator = torch.Generator()
    generator.manual_seed(seed)
    loader = torch.utils.data.DataLoader(
        list(train_examples), batch_size=batch_size, shuffle=True,
        collate_fn=collate, generator=generator,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    total = sum(train_label_counts.values())
    class_weights = torch.tensor(
        [total / (2 * train_label_counts[label]) for label in LABELS],
        dtype=torch.float32, device=resolved_device,
    )
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        seen = 0
        for batch in loader:
            batch = {key: value.to(resolved_device) for key, value in batch.items()}
            labels = batch.pop("labels")
            optimizer.zero_grad(set_to_none=True)
            logits = model(**batch).logits
            loss = torch.nn.functional.cross_entropy(
                logits, labels, weight=class_weights,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
            loss_sum += float(loss.detach().cpu()) * len(labels)
            seen += len(labels)
        train_probabilities = _predict_probabilities(
            model, tokenizer, train_examples,
            batch_size=batch_size, max_length=max_length,
            device=resolved_device, torch=torch,
        )
        train_predictions = [max(range(2), key=lambda index: row[index]) for row in train_probabilities]
        epoch_result = {
            "epoch": epoch,
            "train_loss": loss_sum / seen,
            "train": binary_metrics(
                [LABEL_TO_ID[item.label] for item in train_examples], train_predictions,
            ),
        }
        if val_examples:
            val_probabilities = _predict_probabilities(
                model, tokenizer, val_examples,
                batch_size=batch_size, max_length=max_length,
                device=resolved_device, torch=torch,
            )
            val_predictions = [max(range(2), key=lambda index: row[index]) for row in val_probabilities]
            epoch_result["validation"] = binary_metrics(
                [LABEL_TO_ID[item.label] for item in val_examples], val_predictions,
            )
        history.append(epoch_result)

    output_path.mkdir(parents=True, exist_ok=False)
    model.save_pretrained(output_path, safe_serialization=True)
    tokenizer.save_pretrained(output_path)
    summary = {
        "schema_version": "heading-classifier-training.v1",
        "task": "binary_heading_body",
        "labels": list(LABELS),
        "base_model": base_model,
        "device": resolved_device,
        "features": "text",
        "hyperparameters": {
            "epochs": epochs, "batch_size": batch_size,
            "learning_rate": learning_rate, "max_length": max_length,
            "seed": seed, "max_grad_norm": max_grad_norm,
        },
        "train_document_ids": sorted({item.document_id for item in train_examples}),
        "validation_document_ids": sorted({item.document_id for item in val_examples}),
        "train_label_counts": dict(train_label_counts),
        "validation_label_counts": dict(Counter(item.label for item in val_examples)),
        "class_weights": {label: float(class_weights[index].cpu()) for index, label in enumerate(LABELS)},
        "history": history,
    }
    (output_path / "training_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    return summary
