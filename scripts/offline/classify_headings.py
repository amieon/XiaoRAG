r"""预测 heading/body，不覆盖原始 page_result 或 DocumentIR。

原生模式（默认，无需训练）：
python scripts/offline/classify_headings.py --input var/parsed --mode native --output var/heading-native.jsonl
零样本通用模型模式（密钥只从 HEADING_MODEL_API_KEY 环境变量读取）：
python scripts/offline/classify_headings.py --input var/parsed --mode zero-shot --base-url http://127.0.0.1:8000/v1 --model Qwen --output var/heading-zero-shot.jsonl
微调模型模式：
python scripts/offline/classify_headings.py --input var/parsed --mode transformer --model var/heading-model-exp01 --output var/heading-model.jsonl
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from chapter_tree.heading_classifier import (
    TransformerHeadingClassifier, heading_input_fingerprint, load_heading_examples,
)
from chapter_tree.heading_hierarchy import HIERARCHY_MODES, predict_document_structure
from chapter_tree.local_hf_classifier import LocalHFHeadingClassifier
from chapter_tree.native_classifier import NativeHeadingClassifier
from chapter_tree.zero_shot_classifier import (
    RESPONSE_FORMAT_MODES, OpenAICompatibleHeadingClassifier,
)
from doc_parser.native_text import reflow_native_documents


CHECKPOINT_CONTRACT = "heading-checkpoint.v2"


def _run_fingerprint(classifier, args) -> str:
    endpoint = args.base_url or os.environ.get("HEADING_MODEL_BASE_URL", "")
    payload = {
        "contract": CHECKPOINT_CONTRACT,
        "mode": args.mode,
        "classifier": type(classifier).__name__,
        "model": getattr(classifier, "model", args.model),
        "local_model": str(Path(args.local_model).resolve()) if args.local_model else None,
        "remote_endpoint_sha256": hashlib.sha256(endpoint.encode("utf-8")).hexdigest() if endpoint else None,
        "max_tokens": args.max_tokens,
        "max_length": args.max_length,
        "disable_thinking": args.disable_thinking,
        "use_response_format": not args.without_response_format,
        # 缺省只用于外部构造的参数替身；main() 的 argparse 总会给出该字段。
        "response_format_mode": getattr(args, "response_format_mode", "json_object"),
        "hierarchy_mode": args.hierarchy_mode,
    }
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _completed_checkpoint_documents(resumed, grouped, run_fingerprint: str) -> set[str]:
    """只跳过完整且输入／模型配置完全一致的文档；其余一律失败关闭。"""
    rows_by_document = defaultdict(list)
    for row in resumed:
        rows_by_document[row["document_id"]].append(row)
    completed = set()
    for document_id, rows in rows_by_document.items():
        current = grouped.get(document_id)
        if not current:
            raise ValueError(f"heading_resume_document_not_in_current_input:{document_id}")
        input_fingerprint = heading_input_fingerprint(current)
        if any(
            row.get("input_fingerprint") != input_fingerprint
            or row.get("run_fingerprint") != run_fingerprint
            for row in rows
        ):
            raise ValueError(f"heading_resume_stale_input_or_model:{document_id}")
        expected_ids = [item.block_id for item in current]
        actual_ids = [row.get("block_id") for row in rows]
        if len(actual_ids) != len(set(actual_ids)) or set(actual_ids) != set(expected_ids):
            raise ValueError(f"heading_resume_incomplete_or_duplicate_document:{document_id}")
        completed.add(document_id)
    return completed


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict binary heading/body labels")
    parser.add_argument("--input", required=True, help="page_result.json or a directory containing them")
    parser.add_argument("--mode", choices=("native", "transformer", "zero-shot"), default="native")
    parser.add_argument("--model", help="transformer 的模型目录，或远程 zero-shot 的模型名；也可用 HEADING_MODEL_NAME")
    parser.add_argument("--local-model", help="zero-shot 的 HF 本地模型目录，直接由 Transformers 加载")
    parser.add_argument("--base-url", help="远程 zero-shot 的 OpenAI 兼容 /v1 地址；也可用 HEADING_MODEL_BASE_URL")
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument("--without-response-format", action="store_true")
    parser.add_argument(
        "--response-format-mode", choices=RESPONSE_FORMAT_MODES, default="json_object",
        help=(
            "远程 zero-shot 的输出约束：json_object 只保证合法 JSON；"
            "json_schema 额外把字段与取值交给服务端 grammar 约束"
        ),
    )
    parser.add_argument("--output", required=True, help="New prediction JSONL path")
    parser.add_argument(
        "--resume", action="store_true",
        help="从同一输入、模型和层级模式的按文档 JSONL 检查点续跑",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--hierarchy-mode", choices=HIERARCHY_MODES,
        help="zero-shot 分类后继续用同一模型恢复 parent_id；按文档隔离标题栈",
    )
    parser.add_argument("--max-length", type=int)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    output = Path(args.output)
    if args.local_model and args.mode != "zero-shot":
        raise ValueError("--local-model 只用于 --mode zero-shot")
    if args.local_model and args.response_format_mode != "json_object":
        raise ValueError(
            "--local-model 走 token 级约束解码，不接受 --response-format-mode json_schema"
        )
    if args.hierarchy_mode and args.mode != "zero-shot":
        raise ValueError("--hierarchy-mode 需要与 --mode zero-shot 一起使用")
    if args.resume and not args.hierarchy_mode:
        raise ValueError("--resume 目前需要与 --hierarchy-mode 一起使用")
    if output.exists() and not args.resume:
        raise ValueError("Prediction output already exists; use a new file or --resume")
    # 新 IR 已由 parser 分段；这里仅自动迁移旧版超长的 native_only IR。
    # 必须在读取续跑检查点之前完成，以便移除受影响文档的陈旧块预测。
    reflow = reflow_native_documents(
        args.input,
        predictions=output if args.resume and output.exists() else None,
    )
    if reflow["changed_document_count"]:
        print(
            f"[native-reflow] migrated={reflow['changed_document_count']}; "
            f"stale_predictions_removed={reflow['removed_stale_prediction_count']}",
            file=sys.stderr, flush=True,
        )
    resumed_predictions = []
    if args.resume and output.exists():
        with output.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                if not isinstance(row, dict) or not isinstance(row.get("document_id"), str):
                    raise ValueError(f"Invalid resume prediction at line {line_number}")
                resumed_predictions.append(row)
    examples = load_heading_examples(args.input)
    if args.mode == "native":
        classifier = NativeHeadingClassifier()
    elif args.mode == "zero-shot":
        if args.local_model:
            classifier = LocalHFHeadingClassifier(
                args.local_model,
                device=args.device,
                max_tokens=args.max_tokens,
                disable_thinking=args.disable_thinking,
                use_response_format=not args.without_response_format,
                response_format_mode=args.response_format_mode,
            )
        else:
            classifier = OpenAICompatibleHeadingClassifier(
                base_url=args.base_url or os.environ.get("HEADING_MODEL_BASE_URL", ""),
                model=args.model or os.environ.get("HEADING_MODEL_NAME", ""),
                timeout=args.timeout,
                max_tokens=args.max_tokens,
                disable_thinking=args.disable_thinking,
                use_response_format=not args.without_response_format,
                response_format_mode=args.response_format_mode,
            )
    else:
        if not args.model:
            raise ValueError("--model is required in transformer mode")
        classifier = TransformerHeadingClassifier(
            args.model, device=args.device, max_length=args.max_length,
        )
    grouped = defaultdict(list)
    for example in examples:
        grouped[example.document_id].append(example)
    run_fingerprint = _run_fingerprint(classifier, args)
    completed_document_ids = _completed_checkpoint_documents(
        resumed_predictions, grouped, run_fingerprint,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    predictions = list(resumed_predictions)
    if args.hierarchy_mode:
        with output.open("a" if args.resume else "x", encoding="utf-8") as stream:
            for document_id, document_examples in grouped.items():
                if document_id in completed_document_ids:
                    print(f"[structure] resume skip completed document: {document_id}", flush=True)
                    continue
                try:
                    document_predictions = predict_document_structure(
                        document_examples, classifier,
                        batch_size=args.batch_size, hierarchy_mode=args.hierarchy_mode,
                    )
                    input_fingerprint = heading_input_fingerprint(document_examples)
                    for prediction in document_predictions:
                        prediction.update({
                            "input_fingerprint": input_fingerprint,
                            "run_fingerprint": run_fingerprint,
                        })
                        stream.write(json.dumps(prediction, ensure_ascii=False) + "\n")
                    stream.flush()
                finally:
                    # 文档间只清空未使用的 CUDA 缓存，不卸载模型，也不影响检查点续跑。
                    release_memory = getattr(classifier, "release_memory", None)
                    if callable(release_memory):
                        release_memory()
                predictions.extend(document_predictions)
                print(
                    f"[structure] checkpoint saved: document={document_id}; "
                    f"blocks={len(document_predictions)}",
                    flush=True,
                )
    else:
        predictions = classifier.predict(examples, batch_size=args.batch_size)
        for prediction in predictions:
            prediction.update({
                "input_fingerprint": heading_input_fingerprint(grouped[prediction["document_id"]]),
                "run_fingerprint": run_fingerprint,
            })
        with output.open("x", encoding="utf-8") as stream:
            for prediction in predictions:
                stream.write(json.dumps(prediction, ensure_ascii=False) + "\n")
    print(json.dumps({
        "status": "success", "mode": args.mode, "count": len(predictions),
        "heading_count": sum(item["label"] == "heading" for item in predictions),
        "body_count": sum(item["label"] == "body" for item in predictions),
        "document_count": len({item.document_id for item in examples}),
        "resumed_document_count": len(completed_document_ids),
        "hierarchy_mode": args.hierarchy_mode,
        "hierarchy_model_decision_count": sum(
            item.get("hierarchy_source") in {
                "streaming_model", "streaming_context_model", "global_model",
            } for item in predictions
        ),
        "output": str(output.resolve()),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
