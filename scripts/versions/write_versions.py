"""从产物与配置写出六类版本对象，并可与上一份版本集合比较。

示例：
  python scripts/versions/write_versions.py --document-ir var/parsed/results/document.json \
      --chunks-dir var/chunks --index-dir var/index \
      --extraction-manifest var/extraction/manifest.json \
      --parser-config config/parser.json --output var/versions.json
  python scripts/versions/write_versions.py ... --output var/versions.new.json --compare var/versions.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from versions import compare_version_sets
from versions.collectors import collect_from_artifacts


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--document-ir", type=Path)
    parser.add_argument("--chunks-dir", type=Path)
    parser.add_argument("--index-dir", type=Path)
    parser.add_argument("--extraction-manifest", type=Path)
    parser.add_argument("--parser-config", type=Path)
    parser.add_argument("--task-context", type=Path, help="可选 TaskContext JSON，用于任务版本")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--compare", type=Path, help="与该版本集合比较并输出变化")
    args = parser.parse_args()
    try:
        parser_config = _read_json(args.parser_config) if args.parser_config else None
        task = _read_json(args.task_context) if args.task_context else None
        versions = collect_from_artifacts(
            document_ir_path=args.document_ir, chunks_dir=args.chunks_dir,
            index_dir=args.index_dir, extraction_manifest=args.extraction_manifest,
            parser_config=parser_config if isinstance(parser_config, dict) else None,
            task=task if isinstance(task, dict) else None,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(versions, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        print(json.dumps({
            "output": str(args.output),
            "kinds": sorted(versions["versions"]),
        }, ensure_ascii=False))
        if args.compare:
            report = compare_version_sets(_read_json(args.compare), versions)
            for row in report:
                if row["changed"]:
                    print(f"  变化 {row['kind']}: {row['changed_components']}")
            return 0
    except (ValueError, OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
