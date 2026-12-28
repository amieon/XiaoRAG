#!/usr/bin/env python3
"""v6.6 纯净验证脚本（枚举预算装满 + 父块补全 + 覆盖不全拒答拦截；不含 v6.7 页扩展）。

用法（PowerShell，需已设置 $env:XIAORAG_LLM_API_KEY；先确认 DeepSeek 处于半价时段）：
  # 0 API 预检（不花一分钱）
  .venv\\Scripts\\python.exe scripts\\eval\\run_v66_eval.py --dry-run
  # 默认跑 52 题高信号子集（付费主跑 + 本地评分 + deepseek-flash 官方评分 + 与 v6.3 配对报告）
  .venv\\Scripts\\python.exe scripts\\eval\\run_v66_eval.py
  # 跑全量 Holdout-100（100 题）
  .venv\\Scripts\\python.exe scripts\\eval\\run_v66_eval.py --scope full
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "eval"))

from enum_pack_eval_common import run_pack  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(run_pack("v66"))
