"""微调小型中文编码器做标题／正文二分类。

图题／表题（raw_label ∈ figure_title / figure_caption / image_* / table_*）即使最终标签是
heading 也整块排除并单独记账：它们不是章节标题，学进模型只会把"图5 ……"当标题。
标签是 body 的图题仍保留——那正好是"图题不是标题"的负例。

标签来源（优先级从高到低）：
  1. --annotations 里的人工结论（同一块取最后一条；uncertain 的块整块排除）
  2. --label-policy 指定的自动规则：
       consensus   投票方一致判 heading → heading，一致判 body → body，分歧则丢弃。
                   投票方默认包含 OCR（raw_label 标题类判定）和全部 --predictions 来源；
                   --consensus-voters models 可以只让模型来源投票。
                   只给一份模型预测时必须保留 OCR 投票，否则会退化成"全信这一份预测"，
                   分歧块不再被留出。
       ocr         直接用 raw_label 的标题类判定
       source:NAME 只信某一份预测

输入特征（--features）：
  text                      当前块 + 前一块 + 后一块
  text+raw_label            再加上游版面标签
  text+raw_label+geometry   再加行数／行高中位数／块顶边

注意：特征不是 text 时，src/chapter_tree/heading_classifier.py 的
format_model_input 与本脚本不一致，TransformerHeadingClassifier 不能直接加载
本脚本产出的模型；推理端必须复用本脚本的 build_input_text。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

BODY_LABEL = "body"
HEADING_LABEL = "heading"
LABELS = (BODY_LABEL, HEADING_LABEL)
LABEL_TO_ID = {label: index for index, label in enumerate(LABELS)}
ID_TO_LABEL = {index: label for label, index in LABEL_TO_ID.items()}
TITLE_RAW_LABELS = frozenset({
    "title", "doc_title", "document_title", "paragraph_title", "section_heading",
})
HEADING_KINDS = frozenset({"heading", "title", "doc_title", "document_title"})
# 图题／表题不是章节标题。OCR 对这一类给 figure_title，通用模型（如 DeepSeek）常把
# "图5 组网拓扑"这种行判成标题；带 heading 标签的这类块必须排除，否则模型会学成
# "图题 = 标题"，正好复制上游的过判。带 body 标签的保留作负例。
CAPTION_RAW_LABELS = frozenset({
    "caption",
    "figure_title", "figure_caption", "image_title", "image_caption",
    "table_title", "table_caption",
})
FURNITURE_LABELS = frozenset({
    "header", "page_header", "header_image",
    "footer", "page_footer", "footer_image",
    "page_number", "number", "watermark",
})
OCR_SOURCE = "OCR"


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def block_label(block: dict) -> str:
    raw_label = block.get("raw_label")
    if isinstance(raw_label, str) and raw_label:
        return raw_label
    kind = block.get("block_type")
    return kind if isinstance(kind, str) and kind else "unknown"


def ocr_says_heading(block: dict) -> bool:
    if block_label(block) in TITLE_RAW_LABELS:
        return True
    kind = block.get("block_type")
    return isinstance(kind, str) and kind in HEADING_KINDS


def parse_source(value: str) -> tuple[str, Path]:
    if "=" in value:
        name, _, path = value.partition("=")
        name, path = name.strip(), path.strip()
        if not name or not path:
            raise ValueError(f"--predictions 需要 NAME=PATH 形式：{value!r}")
        return name, Path(path)
    path = Path(value)
    return path.stem, path


def load_blocks(root: Path) -> dict[tuple[str, str], dict]:
    if root.is_file():
        documents = [root]
    else:
        documents = sorted(root.rglob("document.json"))
    if not documents:
        raise ValueError(f"未找到 document.json：{root}")
    blocks: dict[tuple[str, str], dict] = {}
    for path in documents:
        payload = read_json(path)
        document_id = payload.get("document_id")
        if not isinstance(document_id, str):
            raise ValueError(f"{path}: 缺少 document_id")
        ordered = []
        for page in payload.get("pages") or []:
            page_no = page.get("page_no")
            for position, block in enumerate(page.get("blocks") or []):
                block_id = block.get("block_id")
                if not isinstance(block_id, str):
                    continue
                metadata = block.get("metadata") or {}
                ordered.append({
                    "block_id": block_id,
                    "page_no": page_no if isinstance(page_no, int) else 0,
                    "order": block.get("reading_order")
                    if isinstance(block.get("reading_order"), int) else position,
                    "text": str(block.get("text") or ""),
                    "raw_label": metadata.get("raw_label"),
                    "block_type": block.get("block_type"),
                    "metadata": metadata,
                })
        ordered.sort(key=lambda item: (item["page_no"], item["order"]))
        for index, item in enumerate(ordered):
            item["previous_text"] = ordered[index - 1]["text"] if index else ""
            item["next_text"] = ordered[index + 1]["text"] if index + 1 < len(ordered) else ""
            blocks[(document_id, item["block_id"])] = item
    return blocks


def load_sources(values: list[str]) -> dict[str, dict[tuple[str, str], str]]:
    sources: dict[str, dict[tuple[str, str], str]] = {}
    for value in values:
        name, path = parse_source(value)
        if name in sources:
            raise ValueError(f"来源名重复：{name}")
        rows: dict[tuple[str, str], str] = {}
        with path.open("r", encoding="utf-8-sig") as stream:
            for number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                key = (row.get("document_id"), row.get("block_id"))
                if not isinstance(key[0], str) or not isinstance(key[1], str):
                    raise ValueError(f"{path}:{number}: 预测行需要 document_id 和 block_id")
                if row.get("mode") == "native" or row.get("decision_source") == "docx_native_trust":
                    continue
                rows[key] = str(row.get("label"))
        sources[name] = rows
    return sources


def load_annotations(
    path: Path | None,
    blocks: dict[tuple[str, str], dict] | None = None,
) -> tuple[dict[tuple[str, str], str], set[tuple[str, str]], set[tuple[str, str]]]:
    """append-only：同一块取最后一条。

    返回 (有明确结论的块 → 标签, 最后一条是 uncertain 的块, 正文已变的块)。
    uncertain 的块整块排除，不回退到自动标签——人工看了还拿不准的块，
    不该让 consensus 替它做主。无法识别的 decision 取值忽略，不覆盖历史。

    传入 blocks 时按标注里的 text_sha256 复核正文：重新解析后 block_id 稳定、
    正文却可能变，旧结论不能静默套到新正文上；指纹缺失或对不上都整块排除，
    交给调用方记账，不退回 consensus。
    """
    latest: dict[tuple[str, str], dict] = {}
    if path is None or not path.is_file():
        return {}, set(), set()
    with path.open("r", encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            key = (record.get("document_id"), record.get("block_id"))
            if not isinstance(key[0], str) or not isinstance(key[1], str):
                raise ValueError(f"{path}:{number}: 标注行需要 document_id 和 block_id")
            if record.get("decision") in (BODY_LABEL, HEADING_LABEL, "uncertain"):
                latest[key] = record

    decided: dict[tuple[str, str], str] = {}
    uncertain: set[tuple[str, str]] = set()
    stale: set[tuple[str, str]] = set()
    for key, record in latest.items():
        if blocks is not None:
            expected = record.get("text_sha256")
            block = blocks.get(key)
            if not isinstance(expected, str) or not expected or block is None:
                stale.add(key)
                continue
            current = hashlib.sha256(
                str(block.get("text") or "").encode("utf-8")
            ).hexdigest()
            if current != expected:
                stale.add(key)
                continue
        decision = record.get("decision")
        if decision == "uncertain":
            uncertain.add(key)
        else:
            decided[key] = decision
    return decided, uncertain, stale


def _box_coords(box) -> tuple[float, float, float, float] | None:
    if isinstance(box, (list, tuple)) and len(box) >= 4:
        values = box[:4]
    elif isinstance(box, dict):
        for keys in (
            ("x0", "y0", "x1", "y1"), ("left", "top", "right", "bottom"),
            ("x_min", "y_min", "x_max", "y_max"),
        ):
            if all(name in box for name in keys):
                values = [box[name] for name in keys]
                break
        else:
            inner = box.get("bbox")
            if isinstance(inner, (list, tuple)) and len(inner) >= 4:
                values = inner[:4]
            else:
                return None
    else:
        return None
    try:
        return tuple(float(value) for value in values)  # type: ignore[return-value]
    except (TypeError, ValueError):
        return None


def geometry_tokens(metadata: dict) -> str:
    boxes = metadata.get("line_boxes")
    if not isinstance(boxes, list) or not boxes:
        return "[行数] unknown [行高] unknown [顶边] unknown"
    heights: list[float] = []
    top: float | None = None
    for box in boxes:
        coords = _box_coords(box)
        if coords is None:
            continue
        _, y0, _, y1 = coords
        heights.append(abs(y1 - y0))
        top = y0 if top is None else min(top, y0)
    if not heights:
        return "[行数] unknown [行高] unknown [顶边] unknown"
    heights.sort()
    median = heights[len(heights) // 2]
    return f"[行数] {len(heights)} [行高] {median:.1f} [顶边] {top:.0f}"


def build_input_text(block: dict, features: str) -> str:
    parts = []
    if features != "text":
        parts.append(f"[上游标签] {block_label(block)}")
    if features == "text+raw_label+geometry":
        parts.append(geometry_tokens(block.get("metadata") or {}))
    parts.append(f"[当前块]\n{block['text']}")
    parts.append(f"[前一块]\n{block['previous_text']}")
    parts.append(f"[后一块]\n{block['next_text']}")
    return "\n".join(parts)


def resolve_label(
    key, block, sources, annotations, policy: str, ocr_vote: bool = False,
) -> tuple[str | None, str]:
    if key in annotations:
        return annotations[key], "annotation"
    if policy == "ocr":
        return (HEADING_LABEL if ocr_says_heading(block) else BODY_LABEL), "ocr"
    if policy.startswith("source:"):
        name = policy.split(":", 1)[1]
        if name not in sources:
            raise ValueError(f"--label-policy 指定的来源不存在：{name}（可选：{list(sources)}）")
        label = sources[name].get(key)
        return (label if label in LABELS else None), f"source:{name}"
    votes = {
        name: source[key] for name, source in sources.items() if key in source
    }
    if not votes:
        return None, "no_prediction"
    if ocr_vote:
        votes[OCR_SOURCE] = HEADING_LABEL if ocr_says_heading(block) else BODY_LABEL
    values = set(votes.values())
    if len(values) != 1:
        return None, "disagreement"
    only = values.pop()
    return (only if only in LABELS else None), "consensus"


def split_examples(examples, split: str, val_ratio: float, seed: int):
    if not 0 <= val_ratio < 1:
        raise ValueError("--val-ratio 必须在 [0, 1)")
    rng = random.Random(seed)
    if split == "document":
        documents = sorted({item["key"][0] for item in examples})
        rng.shuffle(documents)
        count = min(len(documents) - 1, max(1, round(len(documents) * val_ratio)))
        val_documents = set(documents[:count])
        train = [item for item in examples if item["key"][0] not in val_documents]
        val = [item for item in examples if item["key"][0] in val_documents]
    else:
        pool = list(examples)
        rng.shuffle(pool)
        count = max(1, round(len(pool) * val_ratio)) if val_ratio else 0
        val, train = pool[:count], pool[count:]
    if not train or (val_ratio and not val):
        raise ValueError("切分后训练集或验证集为空")
    return train, val


def binary_metrics(labels, predictions) -> dict:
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parsed", required=True, type=Path)
    parser.add_argument("--predictions", action="append", default=[], metavar="NAME=PATH",
                        help="标题预测 JSONL，可重复；consensus 策略至少需要一份")
    parser.add_argument("--annotations", type=Path, help="人工标注 JSONL（优先级最高）")
    parser.add_argument("--base-model", default="hfl/rbt3",
                        help="预训练编码器；本地目录或 Hub 名。默认 hfl/rbt3（3 层）")
    parser.add_argument("--output", type=Path, help="模型输出目录，必须是新的空目录")
    parser.add_argument("--features", default="text+raw_label",
                        choices=("text", "text+raw_label", "text+raw_label+geometry"))
    parser.add_argument("--label-policy", default="consensus",
                        help="consensus / ocr / source:NAME")
    parser.add_argument("--consensus-voters", default="models+ocr",
                        choices=("models", "models+ocr"),
                        help="consensus 的投票方；默认把 OCR 也算进去，分歧块留作评测")
    parser.add_argument("--split", default="random", choices=("random", "document"),
                        help="random 按块随机切；document 按文档切（防同篇泄漏）")
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--include-furniture", action="store_true",
                        help="保留页眉／页脚／页码（默认排除，它们建树前就被剥掉）")
    parser.add_argument("--freeze-embeddings", action="store_true")
    parser.add_argument("--freeze-layers", type=int, default=0,
                        help="冻结底部 N 层 encoder")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--allow-download", action="store_true",
                        help="允许联网拉取基座模型（默认写入 HF 离线开关）")
    parser.add_argument("--dry-run", action="store_true", help="只构造数据集并打印统计")
    args = parser.parse_args()

    blocks = load_blocks(args.parsed)
    sources = load_sources(args.predictions)
    annotations, uncertain_keys, stale_keys = load_annotations(args.annotations, blocks)

    examples = []
    dropped: Counter[str] = Counter()
    caption_headings: list[tuple[tuple[str, str], str]] = []
    for key, block in blocks.items():
        if not args.include_furniture and block_label(block) in FURNITURE_LABELS:
            dropped["furniture"] += 1
            continue
        if key in uncertain_keys:
            dropped["uncertain"] += 1
            continue
        if key in stale_keys:
            # 正文已变，人工结论不再适用；排除而不是退回 consensus，避免静默改写标签。
            dropped["stale_annotation"] += 1
            continue
        label, origin = resolve_label(
            key, block, sources, annotations, args.label_policy,
            ocr_vote=(args.label_policy == "consensus"
                      and args.consensus_voters == "models+ocr"),
        )
        if label is None:
            dropped[origin] += 1
            continue
        if label == HEADING_LABEL and block_label(block) in CAPTION_RAW_LABELS:
            # 图题/表题被打上 heading：是标注笔误或上游模型过判，标签本身就与章节语义
            # 冲突。硬改成 body 会覆盖人工结论，所以整块排除、单独记账，交给人去改。
            dropped["caption_heading"] += 1
            caption_headings.append((key, origin))
            continue
        examples.append({
            "key": key, "label": label, "origin": origin,
            "input": build_input_text(block, args.features),
        })
    examples.sort(key=lambda item: item["key"])

    label_counts = Counter(item["label"] for item in examples)
    origin_counts = Counter(item["origin"] for item in examples)
    print(f"parsed 块 {len(blocks)} / 可用样本 {len(examples)}")
    print(f"标签分布：{dict(label_counts)}")
    print(f"标签来源：{dict(origin_counts)}")
    print(f"丢弃：{dict(dropped)}")
    if caption_headings:
        shown = ", ".join(f"{key[0]}/{key[1]}" for key, _ in sorted(caption_headings)[:5])
        more = "" if len(caption_headings) <= 5 else f" 等 {len(caption_headings)} 条"
        origins = dict(Counter(origin for _, origin in caption_headings))
        print(f"警告：{len(caption_headings)} 块图题／表题被打成 heading，已整块排除（{shown}{more}，"
              f"标签来源 {origins}）。学下去等于教模型把'图5 ……'当章节标题；"
              "要保留就先把标注改成 body。")
    if stale_keys:
        shown = ", ".join(f"{key[0]}/{key[1]}" for key in sorted(stale_keys)[:5])
        more = "" if len(stale_keys) <= 5 else f" 等 {len(stale_keys)} 条"
        print(f"警告：{len(stale_keys)} 条人工标注的 text_sha256 与当前正文不符（{shown}{more}），"
              "已整块排除，不退回 consensus——旧结论不能覆盖新正文，需要重新标注。")
    if args.label_policy == "consensus":
        voters = list(sources) + ([OCR_SOURCE] if args.consensus_voters == "models+ocr" else [])
        print(f"consensus 投票方：{voters}")
        if args.consensus_voters == "models" and len(sources) < 2:
            print("  警告：只有一份模型预测且 OCR 不参与投票，consensus 会退化成全信这一份预测，"
                  "分歧块不会被留出。")
    if set(label_counts) != set(LABELS):
        print("训练集缺少某一类，无法训练。")
        return 1
    train, val = split_examples(examples, args.split, args.val_ratio, args.seed)
    print(f"切分 {args.split}：训练 {len(train)} / 验证 {len(val)}")
    print(f"  训练文档 {len({item['key'][0] for item in train})} 篇，"
          f"验证文档 {len({item['key'][0] for item in val})} 篇")
    if args.split == "random":
        print("  警告：随机切分会让同篇文档的相邻块同时出现在训练集和验证集，"
              "验证指标偏乐观；要评估泛化请用 --split document。")
    if args.dry_run:
        return 0
    if args.output is None:
        parser.error("训练需要 --output")
    output_path = args.output
    if output_path.exists() and (not output_path.is_dir() or any(output_path.iterdir())):
        raise ValueError("--output 必须是新的空目录")

    if not args.allow_download:
        from local_model_env import configure_local_hf_offline, hf_offline_env_applied_too_late
        if hf_offline_env_applied_too_late():
            print("警告：transformers/huggingface_hub 已导入，离线开关可能不生效。")
        configure_local_hf_offline()

    import torch
    from transformers import (
        AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup,
    )

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.base_model, num_labels=2, id2label=ID_TO_LABEL, label2id=LABEL_TO_ID,
    )
    max_positions = getattr(model.config, "max_position_embeddings", args.max_length)
    if args.max_length > max_positions:
        raise ValueError(f"--max-length {args.max_length} 超过模型上限 {max_positions}")

    base = getattr(model, "base_model", None)
    frozen_parameters = 0
    if args.freeze_embeddings and base is not None and hasattr(base, "embeddings"):
        base.embeddings.requires_grad_(False)
    encoder = getattr(base, "encoder", None) if base is not None else None
    layers = getattr(encoder, "layer", None) if encoder is not None else None
    if args.freeze_layers and layers is None:
        raise ValueError("当前基座没有 encoder.layer，无法按层冻结；请去掉 --freeze-layers")
    for layer in list(layers)[:args.freeze_layers] if layers is not None else []:
        layer.requires_grad_(False)
    for parameter in model.parameters():
        if not parameter.requires_grad:
            frozen_parameters += parameter.numel()
    total_parameters = sum(parameter.numel() for parameter in model.parameters())
    print(f"参数量 {total_parameters}，冻结 {frozen_parameters}，"
          f"可训练 {total_parameters - frozen_parameters}")
    model.to(device)

    def encode(batch):
        encoded = tokenizer(
            [item["input"] for item in batch], padding=True, truncation=True,
            max_length=args.max_length, return_tensors="pt",
        )
        encoded = {name: value.to(device) for name, value in encoded.items()}
        encoded["labels"] = torch.tensor(
            [LABEL_TO_ID[item["label"]] for item in batch], dtype=torch.long,
            device=device,
        )
        return encoded

    def predict(items, batch_size):
        model.eval()
        outputs = []
        with torch.no_grad():
            for start in range(0, len(items), batch_size):
                batch = items[start:start + batch_size]
                encoded = tokenizer(
                    [item["input"] for item in batch], padding=True, truncation=True,
                    max_length=args.max_length, return_tensors="pt",
                )
                encoded = {name: value.to(device) for name, value in encoded.items()}
                logits = model(**encoded).logits
                outputs.extend(torch.softmax(logits, dim=-1).cpu().tolist())
        return [max(range(2), key=lambda index: row[index]) for row in outputs]

    train_counts = Counter(item["label"] for item in train)
    total = sum(train_counts.values())
    class_weights = torch.tensor(
        [total / (2 * train_counts[label]) for label in LABELS],
        dtype=torch.float32, device=device,
    )
    loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights)

    no_decay = ("bias", "LayerNorm.weight")
    grouped = [
        {"params": [p for n, p in model.named_parameters()
                    if p.requires_grad and not any(k in n for k in no_decay)],
         "weight_decay": args.weight_decay},
        {"params": [p for n, p in model.named_parameters()
                    if p.requires_grad and any(k in n for k in no_decay)],
         "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(grouped, lr=args.learning_rate)
    generator = torch.Generator()
    generator.manual_seed(args.seed)
    loader = torch.utils.data.DataLoader(
        list(train), batch_size=args.batch_size, shuffle=True,
        collate_fn=encode, generator=generator,
    )
    total_steps = max(1, len(loader) * args.epochs)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(total_steps * args.warmup_ratio), total_steps,
    )

    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum, seen = 0.0, 0
        for batch in loader:
            labels = batch.pop("labels")
            optimizer.zero_grad()
            logits = model(**batch).logits
            loss = loss_fn(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], args.max_grad_norm,
            )
            optimizer.step()
            scheduler.step()
            loss_sum += float(loss.detach()) * len(labels)
            seen += len(labels)
        train_predictions = predict(train, args.batch_size)
        epoch_result = {
            "epoch": epoch, "train_loss": loss_sum / max(seen, 1),
            "train": binary_metrics(
                [LABEL_TO_ID[item["label"]] for item in train], train_predictions,
            ),
        }
        if val:
            epoch_result["validation"] = binary_metrics(
                [LABEL_TO_ID[item["label"]] for item in val], predict(val, args.batch_size),
            )
        history.append(epoch_result)
        print(f"epoch {epoch}: loss={epoch_result['train_loss']:.4f} "
              f"train_f1={epoch_result['train']['heading_f1']:.3f}"
              + (f" val_f1={epoch_result['validation']['heading_f1']:.3f}" if val else ""))

    val_predictions = predict(val, args.batch_size) if val else []
    final_validation = (
        binary_metrics([LABEL_TO_ID[item["label"]] for item in val], val_predictions)
        if val else None
    )
    if final_validation:
        print(f"验证集（对照训练标签）：acc={final_validation['accuracy']:.3f} "
              f"prec={final_validation['heading_precision']:.3f} "
              f"rec={final_validation['heading_recall']:.3f} "
              f"f1={final_validation['heading_f1']:.3f} "
              f"混淆={final_validation['confusion_matrix']}")
    val_by_key = {
        item["key"]: ID_TO_LABEL[prediction]
        for item, prediction in zip(val, val_predictions)
    }
    source_agreement = {}
    ocr_baseline_meaningful = False
    for name, source in sources.items():
        compared = [key for key in val_by_key if key in source]
        if not compared:
            continue
        ocr_disagreements = sum(
            1 for key in compared
            if (HEADING_LABEL if ocr_says_heading(blocks[key]) else BODY_LABEL) != source[key]
        )
        if ocr_disagreements:
            ocr_baseline_meaningful = True
        source_agreement[name] = {
            "compared": len(compared),
            "model_disagreements": sum(
                1 for key in compared if val_by_key[key] != source[key]
            ),
            "ocr_disagreements": ocr_disagreements,
        }
    if source_agreement:
        print("")
        if ocr_baseline_meaningful:
            print("验证集上与各来源的分歧块数（OCR 一列是只信 OCR 的基线，越低越好）：")
        else:
            print("验证集上与各来源的分歧块数（等价于验证集错误数，标签就是这些来源的一致结论）：")
            print("  注意：验证集全部来自 consensus，OCR 与各来源在这些块上按定义一致，")
            print("  所以 OCR 一列恒为 0，这个对比没有意义。")
            print("  要验收模型能否解开分歧，必须拿留出的分歧块 + 人工标注单独评；训练脚本做不到。")
        for name, row in source_agreement.items():
            print(f"  {name:<20} 比较 {row['compared']:>5}  "
                  f"模型 {row['model_disagreements']:>5}  OCR {row['ocr_disagreements']:>5}")

    output_path.mkdir(parents=True, exist_ok=False)
    model.save_pretrained(output_path, safe_serialization=True)
    tokenizer.save_pretrained(output_path)
    summary = {
        "schema_version": "heading-classifier-training.v2",
        "task": "binary_heading_body",
        "labels": list(LABELS),
        "base_model": args.base_model,
        "device": device,
        "features": args.features,
        "feature_note": (
            "features 不是 text 时，heading_classifier.format_model_input 与本脚本不一致，"
            "推理端必须复用本脚本的 build_input_text。"
        ),
        "label_policy": args.label_policy,
        "consensus_voters": (
            list(sources) + ([OCR_SOURCE] if args.consensus_voters == "models+ocr" else [])
            if args.label_policy == "consensus" else []
        ),
        "split": args.split,
        "hyperparameters": {
            "epochs": args.epochs, "batch_size": args.batch_size,
            "learning_rate": args.learning_rate, "max_length": args.max_length,
            "seed": args.seed, "max_grad_norm": args.max_grad_norm,
            "warmup_ratio": args.warmup_ratio, "weight_decay": args.weight_decay,
            "freeze_embeddings": args.freeze_embeddings,
            "freeze_layers": args.freeze_layers,
        },
        "parameters": {
            "total": total_parameters, "frozen": frozen_parameters,
            "trainable": total_parameters - frozen_parameters,
        },
        "train_document_ids": sorted({item["key"][0] for item in train}),
        "validation_document_ids": sorted({item["key"][0] for item in val}),
        "train_label_counts": dict(train_counts),
        "validation_label_counts": dict(Counter(item["label"] for item in val)),
        "label_origin_counts": dict(origin_counts),
        "excluded_caption_headings": [
            {"document_id": key[0], "block_id": key[1], "origin": origin}
            for key, origin in sorted(caption_headings)
        ],
        "excluded_caption_heading_note": (
            "raw_label 属于图题／表题（figure_title 等）且标签为 heading 的块整块排除，"
            "防止模型把图题学成章节标题；标签为 body 的图题保留作负例。"
        ),
        "class_weights": {label: float(class_weights[index]) for index, label in enumerate(LABELS)},
        "validation": final_validation,
        "validation_source_agreement": source_agreement,
        "validation_source_agreement_note": (
            "验证集来自 consensus 时，ocr_disagreements 恒为 0，只说明模型与一致标签的差距；"
            "不代表模型在分歧块上的表现。"
        ),
        "history": history,
        "trained_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    (output_path / "training_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    print("")
    print(f"模型已保存到 {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
