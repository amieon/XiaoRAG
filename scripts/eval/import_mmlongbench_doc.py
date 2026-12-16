"""把 MMLongBench-Doc 转换为 XiaoRAG eval-task.v1。

示例：
  python scripts/eval/import_mmlongbench_doc.py \
      --samples datasets/MMLongBench-Doc/data/samples.json \
      --documents datasets/MMLongBench-Doc/data/documents \
      --output-dir outputs/eval/mmlong-dev --split dev --limit 30

原始数据只读，输出目录必须为空。文档 ID 按当前机器上的规范化绝对源路径生成，
与 XiaoRAG 解析／索引链一致；移动文档后需重新导入任务并重建对应索引。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from evaluation.adapters import import_mmlongbench_doc
from evaluation.io import require_sha256
from evaluation.tasks import SPLITS, TASK_TYPES


def _expected_hash(value: str) -> tuple[str, str]:
    name, separator, digest = value.rpartition("=")
    if not separator or not name:
        raise ValueError("--document-sha256 需要 SOURCE_NAME=LOWERCASE_SHA256")
    return name, require_sha256(digest, "expected_document_sha256")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, required=True, help="上游 samples.json")
    parser.add_argument("--documents", type=Path, required=True, help="上游 PDF 根目录")
    parser.add_argument("--output-dir", type=Path, required=True, help="新的空输出目录")
    parser.add_argument("--dataset-version", help="上游版本／commit；缺省用 samples SHA-256")
    parser.add_argument("--split", choices=sorted(SPLITS), default="dev")
    parser.add_argument("--page-index-base", type=int, choices=(0, 1), default=1)
    parser.add_argument(
        "--invalid-evidence-policy", choices=("mark_unavailable", "error"), default="mark_unavailable",
        help="非法页码默认保留审计并禁用该项 Page Recall；error 则立即失败",
    )
    parser.add_argument("--doc-id", action="append", default=[], help="只导入指定上游 doc_id，可重复")
    parser.add_argument("--limit", type=int, help="筛选后最多导入多少题")
    parser.add_argument("--task-type", choices=sorted(TASK_TYPES), default="semantic")
    parser.add_argument(
        "--document-sha256", action="append", default=[], metavar="DOC_ID=SHA256",
        help="可选的上游 PDF 固定哈希，可重复；不一致即失败",
    )
    args = parser.parse_args()
    try:
        expected = dict(_expected_hash(item) for item in args.document_sha256)
        if len(expected) != len(args.document_sha256):
            raise ValueError("duplicate_document_sha256_source_name")
        manifest = import_mmlongbench_doc(
            args.output_dir,
            args.samples,
            args.documents,
            dataset_version=args.dataset_version,
            split=args.split,
            page_index_base=args.page_index_base,
            invalid_evidence_policy=args.invalid_evidence_policy,
            selected_doc_ids=args.doc_id,
            limit=args.limit,
            task_type=args.task_type,
            expected_document_hashes=expected,
        )
        print(json.dumps({
            "task_count": manifest["task_count"],
            "document_count": manifest["document_count"],
            "task_set_sha256": manifest["task_set_sha256"],
        }, ensure_ascii=False))
        return 0
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
