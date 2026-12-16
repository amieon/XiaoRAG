"""严格校验标准化 eval-task.v1 JSONL，可选复核 PDF 哈希与路径身份。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from document_identity import document_key_for_source
from evaluation.io import read_jsonl, sha256_file
from evaluation.tasks import validate_eval_tasks


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--documents-root", type=Path, help="可选：tasks 中 source_path 的共同根目录")
    args = parser.parse_args()
    try:
        tasks = validate_eval_tasks(read_jsonl(args.tasks))
        if args.documents_root:
            root = args.documents_root.resolve()
            checked = set()
            for task in tasks:
                for document in task["documents"]:
                    if document["document_id"] in checked:
                        continue
                    path = (root / document["source_path"]).resolve()
                    try:
                        path.relative_to(root)
                    except ValueError as exc:
                        raise ValueError("document_path_escapes_root") from exc
                    if not path.is_file():
                        raise ValueError(f"document_missing:{document['source_path']}")
                    if sha256_file(path) != document["sha256"]:
                        raise ValueError(f"document_sha256_mismatch:{document['source_path']}")
                    if document_key_for_source(path) != document["document_id"]:
                        raise ValueError(f"document_identity_mismatch:{document['source_path']}")
                    checked.add(document["document_id"])
        print(json.dumps({"valid": True, "task_count": len(tasks)}, ensure_ascii=False))
        return 0
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
