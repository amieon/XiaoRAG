"""按审核决策执行局部重跑，并写入执行记录。

示例：
  python scripts/feedback/apply_updates.py --issues var/feedback/issues.jsonl \
      --updates var/feedback/updates.jsonl --executions var/feedback/review_issues.jsonl \
      --executor 张三 --dry-run
  python scripts/feedback/apply_updates.py ... --executor 张三        # 真正执行

rebuild_facts 内置处理器需要 action_scope 提供 chunks、previous_snapshot、
extraction_out 与 unit_ids；其余动作产出明确命令（planned）或标记为人工动作（skipped）。
"""
from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
import sys
from typing import Any, Callable, Mapping

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from feedback import apply_updates, read_jsonl
from knowledge_extraction import ExtractionUnit, build_extractor
from knowledge_extraction.models import SCHEMA_VERSION
from knowledge_extraction.reextract import reextract_units


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text(
        "".join(json.dumps({"schema_version": SCHEMA_VERSION, **row}, ensure_ascii=False, allow_nan=False) + "\n"
                for row in rows),
        encoding="utf-8",
    )


def _chunk_rows(path: Path) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if not rows or any(not isinstance(row, dict) for row in rows):
        raise ValueError("rebuild_facts_requires_nonempty_chunk_rows")
    return rows


def _facts_handler(config_path: Path) -> Callable[[Mapping[str, Any]], Mapping[str, Any]]:
    def handler(update: Mapping[str, Any]) -> Mapping[str, Any]:
        scope = dict(update.get("action_scope") or {})
        for key in ("chunks", "previous_snapshot", "extraction_out"):
            if not isinstance(scope.get(key), str) or not scope[key]:
                raise ValueError(f"rebuild_facts_requires_action_scope_{key}")
        unit_ids = scope.get("unit_ids")
        if not isinstance(unit_ids, list) or not unit_ids or any(not isinstance(item, str) for item in unit_ids):
            raise ValueError("rebuild_facts_requires_action_scope_unit_ids")
        output = Path(scope["extraction_out"])
        if output.exists() and any(output.iterdir()):
            raise ValueError("rebuild_facts_output_must_be_empty")
        units = [ExtractionUnit.from_dict(row) for row in _chunk_rows(Path(scope["chunks"]))]
        previous = _read_json(Path(scope["previous_snapshot"]))
        config = _read_json(config_path)
        settings = dict(config.get("extractor") or {}) if isinstance(config, dict) else {}
        extractor = build_extractor(settings) if settings else None
        snapshot = reextract_units(
            previous=previous, units=units, affected_unit_ids=unit_ids, extractor=extractor,
        )
        output.mkdir(parents=True, exist_ok=True)
        _write_json(output / "snapshot.json", snapshot)
        facts = [item for row in snapshot["units"] for item in row["facts"]]
        relations = [item for row in snapshot["units"] for item in row["relations"]]
        relations.extend(snapshot["structural"]["relations"])
        evidence: dict[str, dict[str, Any]] = {}
        for row in snapshot["units"]:
            for item in row["evidence"]:
                evidence[item["evidence_id"]] = item
        for item in snapshot["structural"]["evidence"]:
            evidence[item["evidence_id"]] = item
        rejected = [
            {"unit_id": row["unit_id"], **item}
            for row in snapshot["units"] for item in row["rejected"]
        ]
        _write_jsonl(output / "facts.jsonl", facts)
        _write_jsonl(output / "relations.jsonl", relations)
        _write_jsonl(output / "evidence.jsonl", list(evidence.values()))
        _write_json(output / "rejected.json", {"schema_version": SCHEMA_VERSION, "candidates": rejected})
        return {
            "snapshot": str(output / "snapshot.json"),
            "reextraction": snapshot["reextraction"],
            "fact_count": len(facts),
        }

    return handler


def _load_handler(spec: str) -> tuple[str, Callable[[Mapping[str, Any]], Mapping[str, Any]]]:
    if "=" not in spec or ":" not in spec:
        raise ValueError("handler_spec_requires_ACTION=module:function")
    action, target = spec.split("=", 1)
    module_name, function_name = target.split(":", 1)
    module = importlib.import_module(module_name)
    function = getattr(module, function_name)
    if not callable(function):
        raise ValueError("handler_target_must_be_callable")
    return action.strip(), function


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--issues", type=Path, required=True)
    parser.add_argument("--updates", type=Path, required=True)
    parser.add_argument("--executions", type=Path, required=True, help="执行记录 review_issues.jsonl")
    parser.add_argument("--executor", required=True, help="执行人标识")
    parser.add_argument("--dry-run", action="store_true", help="只输出计划，不执行也不写记录")
    parser.add_argument("--json", action="store_true", help="输出 JSON")
    parser.add_argument(
        "--facts-config", type=Path, default=ROOT / "config" / "knowledge_extraction.json",
        help="rebuild_facts 内置处理器使用的提取器配置",
    )
    parser.add_argument(
        "--handler", action="append", default=[],
        help="自定义处理器 ACTION=module:function，可重复",
    )
    args = parser.parse_args()
    try:
        handlers: dict[str, Callable[[Mapping[str, Any]], Mapping[str, Any]]] = {
            "rebuild_facts": _facts_handler(args.facts_config),
        }
        for spec in args.handler:
            action, function = _load_handler(spec)
            handlers[action] = function
        result = apply_updates(
            read_jsonl(args.issues), read_jsonl(args.updates), args.executions,
            executor=args.executor, handlers=handlers, dry_run=args.dry_run,
        )
    except (ValueError, OSError, KeyError, TypeError, json.JSONDecodeError, ImportError) as exc:
        parser.error(str(exc))
        return 2
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    print(f"待处理更新 {result['pending_count']} 条" + ("（dry-run，未执行）" if result["dry_run"] else ""))
    for plan in result["plans"]:
        print(f"  {plan['update_id']}  {plan['action']}  → {plan['mode']}"
              + (f"  命令: {plan['command']}" if plan.get("command") else "")
              + (f"  原因: {plan['reason']}" if plan.get("reason") else ""))
    for record in result.get("executions", []):
        print(f"  [{record['status']}] {record['update_id']} {record['action']}"
              + (f"  {record['note']}" if record["note"] else "")
              + (f"  错误: {record['error']}" if record["error"] else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
