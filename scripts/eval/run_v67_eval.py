#!/usr/bin/env python3
"""v6.7 验证脚本（在纯净 v6.6 参数之上只开启 kNN 页序扩展 + 最终视图整页原子装填）。

归因设计：若同 scope 的默认 v6.6 产物（mmlong-holdout-v66-clean-* 或 holdout-v66-full-*）已跑完，
自动与 v6.6 做同题配对；否则回退与 v6.3 improved 配对并在终端注明。

用法（PowerShell，需已设置 $env:XIAORAG_LLM_API_KEY；建议先跑完同 scope 的 v6.6）：
  # 0 API 预检
  .venv\\Scripts\\python.exe scripts\\eval\\run_v67_eval.py --dry-run
  # 52 题子集
  .venv\\Scripts\\python.exe scripts\\eval\\run_v67_eval.py
  # 全量 Holdout-100
  .venv\\Scripts\\python.exe scripts\\eval\\run_v67_eval.py --scope full
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "eval"))

from enum_pack_eval_common import run_pack  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(run_pack("v67"))
