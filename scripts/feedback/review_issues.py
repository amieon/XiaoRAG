"""列出问题单并记录审核决策。

示例：
  python scripts/feedback/review_issues.py --issues var/feedback/issues.jsonl --updates var/feedback/updates.jsonl
  python scripts/feedback/review_issues.py --issues ... --updates ... --all --json
  python scripts/feedback/review_issues.py --issues ... --updates ... \
      --decide issue_xxx --decision accepted --reviewer 张三 \
      --conclusion "确认第 3 页表格结构缺失" --action reprocess_pages \
      --action-scope '{"page_numbers": [3]}'

issues.jsonl 只追加不修改；决策写入 updates.jsonl，状态由最新决策推导。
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

from feedback import (
    ACTIONS,
    DECISIONS,
    append_jsonl,
    build_update,
    issue_states,
    open_issues,
    read_jsonl,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--issues", type=Path, required=True, help="issues.jsonl 路径")
    parser.add_argument("--updates", type=Path, required=True, help="updates.jsonl 路径")
    parser.add_argument("--all", action="store_true", help="列出全部问题单而不仅是待审核")
    parser.add_argument("--json", action="store_true", help="输出 JSON")
    parser.add_argument("--decide", help="要决策的 issue_id")
    parser.add_argument("--decision", choices=sorted(DECISIONS))
    parser.add_argument("--reviewer")
    parser.add_argument("--conclusion")
    parser.add_argument("--action", choices=sorted(ACTIONS), default="none")
    parser.add_argument("--action-scope", default="{}", help="更新动作范围的 JSON 对象")
    parser.add_argument("--adopted-version", help="采用的版本标识，可留空")
    parser.add_argument("--notes", default="")
    args = parser.parse_args()

    try:
        issues = read_jsonl(args.issues)
        updates = read_jsonl(args.updates)
        if args.decide:
            if not args.decision or not args.reviewer or not args.conclusion:
                parser.error("--decide 需要同时给出 --decision、--reviewer 和 --conclusion")
            known = {row.get("issue_id") for row in issues}
            if args.decide not in known:
                parser.error(f"未知 issue_id：{args.decide}")
            action_scope = json.loads(args.action_scope)
            if not isinstance(action_scope, dict):
                parser.error("--action-scope 必须是 JSON 对象")
            update = build_update(
                issue_id=args.decide, reviewer=args.reviewer, decision=args.decision,
                conclusion=args.conclusion, action=args.action, action_scope=action_scope,
                adopted_version=args.adopted_version, notes=args.notes,
            )
            appended = append_jsonl(args.updates, [update], key="update_id")
            print(json.dumps({
                "update_id": update["update_id"], "issue_id": args.decide,
                "decision": args.decision, "appended": appended,
            }, ensure_ascii=False))
            return 0

        rows = issue_states(issues, updates)
        visible = rows if args.all else open_issues(issues, updates)
        if args.json:
            print(json.dumps({"total": len(rows), "visible": visible}, ensure_ascii=False, indent=2))
            return 0
        counts: dict[str, int] = {}
        for row in rows:
            counts[row["status"]] = counts.get(row["status"], 0) + 1
        print(f"问题单共 {len(rows)} 条：" + "，".join(f"{key}={value}" for key, value in sorted(counts.items())))
        for row in visible:
            scope = row.get("scope") or {}
            print(f"\n[{row['status']}] {row['issue_id']}  {row['kind']}/{row['category']} → {row['target_layer']}")
            print(f"    描述: {row['summary']}")
            print(f"    原因: {row['why']}")
            print(f"    报告人: {row['reporter']['kind']}:{row['reporter']['id']}  时间: {row['created_at']}")
            print(f"    定位: 文档={scope.get('document_ids')} 页={scope.get('page_numbers')} "
                  f"块={scope.get('block_ids')} 单元={scope.get('unit_ids')}")
        return 0
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
