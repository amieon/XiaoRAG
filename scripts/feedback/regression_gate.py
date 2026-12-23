"""回归门禁：改动在采用前必须通过测试、issue 消除与指标不劣化三道检查。

示例：
  python scripts/feedback/regression_gate.py --test-command "python -m pytest -q" \
      --issue-checks var/feedback/issue-checks.json \
      --baseline-metrics var/eval/baseline.json --candidate-metrics var/eval/candidate.json \
      --report var/feedback/gate-report.json --gates var/feedback/gates.jsonl

退出码：0 通过；3 被阻断；2 参数或输入错误。
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from feedback import append_jsonl
from feedback.gate import GatePolicy, evaluate_gate


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _split_command(command: str) -> list[str]:
    """拆分 --test-command。Windows 路径含反斜杠，不能用 POSIX 模式 shlex 吃掉它。"""
    stripped = command.strip()
    if not stripped:
        raise ValueError("test_command_must_be_nonempty")
    if os.path.exists(stripped.strip('"')):
        return [stripped.strip('"')]
    if os.name != "nt":
        return shlex.split(stripped)
    parts = shlex.split(stripped, posix=False)
    return [
        part[1:-1] if len(part) >= 2 and part[0] == part[-1] and part[0] in "\"'" else part
        for part in parts
    ]


def _decode_process_output(data: bytes) -> str:
    """子进程输出可能是 UTF-8（PYTHONIOENCODING/UTF-8 模式）或本地代码页（GBK）。"""
    if not data:
        return ""
    encodings = ("utf-8-sig", "gbk") if os.name == "nt" else ("utf-8",)
    for encoding in encodings:
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def _metric_rows(baseline, candidate):
    if not isinstance(baseline, dict) or not isinstance(candidate, dict):
        raise ValueError("metrics_files_require_objects")
    base_values = baseline.get("metrics") or {}
    cand_values = candidate.get("metrics") or {}
    directions = {**(baseline.get("directions") or {}), **(candidate.get("directions") or {})}
    rows = []
    for name in sorted(set(base_values) & set(cand_values)):
        rows.append({
            "name": name, "baseline": base_values[name], "candidate": cand_values[name],
            "direction": directions.get(name, "higher_better"),
        })
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-command", help="要执行的测试命令；省略则测试记为未验证")
    parser.add_argument("--test-timeout", type=int, default=1800)
    parser.add_argument("--issue-checks", type=Path, help="issue 复核结果 JSON 数组")
    parser.add_argument("--baseline-metrics", type=Path)
    parser.add_argument("--candidate-metrics", type=Path)
    parser.add_argument("--policy", type=Path, help="策略覆盖 JSON")
    parser.add_argument("--report", type=Path, help="把报告写入该路径")
    parser.add_argument("--gates", type=Path, help="追加写入的门禁日志")
    parser.add_argument("--candidate-label", default="")
    parser.add_argument("--baseline-label", default="")
    args = parser.parse_args()

    try:
        tests = None
        if args.test_command:
            completed = subprocess.run(
                _split_command(args.test_command), capture_output=True,
                timeout=args.test_timeout, cwd=str(ROOT),
            )
            tests = {
                "command": args.test_command, "exit_code": completed.returncode,
                "passed": completed.returncode == 0,
                "output_tail": _decode_process_output(
                    (completed.stdout or b"") + (completed.stderr or b"")
                )[-2000:],
            }
        issue_checks = _read_json(args.issue_checks) if args.issue_checks else []
        if not isinstance(issue_checks, list):
            parser.error("--issue-checks 必须是 JSON 数组")
        metrics = []
        if args.baseline_metrics and args.candidate_metrics:
            metrics = _metric_rows(
                _read_json(args.baseline_metrics), _read_json(args.candidate_metrics),
            )
        elif args.baseline_metrics or args.candidate_metrics:
            parser.error("指标对比需要同时给出 --baseline-metrics 与 --candidate-metrics")
        policy = GatePolicy()
        if args.policy:
            overrides = _read_json(args.policy)
            if not isinstance(overrides, dict):
                parser.error("--policy 必须是 JSON 对象")
            policy = GatePolicy(**overrides)
        report = evaluate_gate(
            tests=tests, issue_checks=issue_checks, metrics=metrics, policy=policy,
            candidate_label=args.candidate_label, baseline_label=args.baseline_label,
        )
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(
                json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )
        if args.gates:
            append_jsonl(args.gates, [report], key="gate_id")
    except (ValueError, OSError, json.JSONDecodeError, subprocess.TimeoutExpired) as exc:
        parser.error(str(exc))
        return 2

    print(json.dumps({
        "gate_id": report["gate_id"], "passed": report["passed"],
        "blocking": report["blocking"],
    }, ensure_ascii=False))
    for row in report["checks"]:
        print(f"  [{row['status']}] {row['name']}  {row['detail']}")
    return 0 if report["passed"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
