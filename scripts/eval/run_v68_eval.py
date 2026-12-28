#!/usr/bin/env python3
"""v6.8 验证脚本：在 v6.7-listonly（仅 List 整页视图）基础上叠加四个通用模块。

四个模块（各自独立开关，本脚本默认全开）：
1. --v68-scope-page-lock on：题面显式限定页码（如 on pages 10 and 11）时整页候选只装指定页，不拉范围外页面。
2. --v68-footer-page-labels on：从版面解析页脚 number 块提取真实页码（含罗马数字 i–iv），修正全局线性偏移估算。
3. --v68-aligned-page-images on：视觉图表题优先装填图注相关页，并把关键整页原图同步交付给视觉回答器（deepseek-flash 原生支持看图）。
4. --v68-ledger-discipline on：审稿侧候选登记纪律（禁常识覆盖原文、区分脚注与主体）+ 回答器侧 unsure 候选原文线索卡。

归因与配对：默认配对同 scope 已出分的 v6.7-listonly 产物（mmlong-holdout-v67-listonly-official-flash），
未找到则回退 v6.6 → v6.3。支持 --dry-run 0 API 预检与同命令中断续跑。

用法（PowerShell，需已设置 $env:XIAORAG_LLM_API_KEY）：
  # 0 API 预检
  .venv\\Scripts\\python.exe scripts\\eval\\run_v68_eval.py --dry-run
  # 52 题子集（默认）
  .venv\\Scripts\\python.exe scripts\\eval\\run_v68_eval.py
  # 全量 Holdout-100
  .venv\\Scripts\\python.exe scripts\\eval\\run_v68_eval.py --scope full
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "eval"))

from enum_pack_eval_common import run_pack  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(run_pack("v68"))
