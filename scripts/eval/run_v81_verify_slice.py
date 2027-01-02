"""v8.1 契约补丁 15 题定向验证切片（全部取自老 116 题，与 v7/v8 同题、同索引、同模型、同官方评分）。

切片构成（按 v8 相对 v7 的真实涨跌自动圈定固定题号，覆盖本次补丁的全部作用面）：
- v8 跌分题（7 题，v8 均 0 分或微分，检验 3 处契约补丁能否救回机制性误伤）：
  000371（董事人数 29 vs 30 算术）、000395（Science 被按最自然口径换 Health，UNA 误答地址）、
  000450（GPT-4o 计数金标 0 被误判 missing/impossible 拒答）、000512（Green box UNA 看图后硬猜邻近词）、
  000730（logo 颜色波动）、000910（图内人数波动）、000372（Mr. 前缀省略 ANLS 掉分）。
- v8 涨分保护对照组（8 题，v8 已涨分，检验补丁是否把 v8 已拿到的收益碰掉）：
  000384、000520、000906（UNA 门控稳定救回 3 题）、000418（E 条 million 救回）、
  000412（Final Open 开图误吞修复救回）、000519（补检找到 eMarketer）、
  000393（红字开图 94.44 分）、000526（Target 0.857→1.0）。

省钱设计：v7 与 v8 在这 15 题上的历史官方分均已落盘（0 元免费双基线），只需跑 1 个 15 题小臂
（主跑约 35~45 万 Token，约为全量 116 题的 1/7 量级），跑完自动官方评分并输出三方逐题对比。

用法（PowerShell，项目根目录）：
  # 0 API 预检（生成切片输入、核对哈希、打印命令与 v7/v8 双免费基线）：
  .\\.venv\\Scripts\\python.exe scripts\\eval\\run_v81_verify_slice.py --dry-run
  # 正式跑 15 题（跑完自动官方评分与三方对比）：
  .\\.venv\\Scripts\\python.exe scripts\\eval\\run_v81_verify_slice.py
  # 跑完随时 0 API 重看报告：
  .\\.venv\\Scripts\\python.exe scripts\\eval\\run_v81_verify_slice.py --summarize-only
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/eval"))
sys.path.insert(0, str(ROOT / "src"))

from evaluation.io import canonical_json, jsonl_bytes  # noqa: E402
from evaluation.tasks import validate_eval_tasks  # noqa: E402
from run_qlinear_main import _scan_run_errors  # noqa: E402
from run_fusion_ab30 import load_official_scores, load_token_usage  # noqa: E402
from run_v7_exp116 import build_v7_run_cmd, preset_116_paths  # noqa: E402


LOSS_SUFFIXES = ("000371", "000395", "000450", "000512", "000730", "000910", "000372")
WIN_KEEP_SUFFIXES = ("000384", "000412", "000418", "000519", "000520", "000906", "000393", "000526")
ALL_SUFFIXES = LOSS_SUFFIXES + WIN_KEEP_SUFFIXES


def prepare_slice_inputs(src_tasks: Path, src_manifest: Path, out_dir: Path) -> tuple[Path, Path, list[dict]]:
    all_tasks = [json.loads(l) for l in src_tasks.read_text(encoding="utf-8").splitlines() if l.strip()]
    by_short: dict[str, list[dict]] = {}
    for t in all_tasks:
        by_short.setdefault(str(t["task_id"])[-6:], []).append(t)
    sub = []
    for short in ALL_SUFFIXES:
        matches = by_short.get(short, [])
        if len(matches) != 1:
            raise SystemExit(f"切片短号 {short} 匹配到 {len(matches)} 条（预期 1 条）")
        sub.append(matches[0])
    sub = validate_eval_tasks(sub)
    man = deepcopy(json.loads(src_manifest.read_text(encoding="utf-8")))
    docs_set = {d["document_id"] for t in sub for d in t["documents"]}
    docs = [d for d in man.get("documents", []) if d.get("document_id") in docs_set]
    man["task_count"] = len(sub)
    man["document_count"] = len(docs)
    man["documents"] = docs
    man["task_set_sha256"] = hashlib.sha256(jsonl_bytes(sub)).hexdigest()
    man["documents_sha256"] = hashlib.sha256(canonical_json(docs).encode("utf-8")).hexdigest()
    out_dir.mkdir(parents=True, exist_ok=True)
    tp, mp = out_dir / "tasks.jsonl", out_dir / "manifest.json"
    tp.write_bytes(jsonl_bytes(sub))
    mp.write_text(json.dumps(man, ensure_ascii=False, indent=2), encoding="utf-8")
    return tp, mp, sub


def _load_scores_by_short(off_dir: Path) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    p = off_dir / "official_scores.jsonl"
    if not p.is_file():
        return out
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            sc = float(r["score"]) if r.get("status") == "scored" and r.get("score") is not None else None
            out[str(r["task_id"])[-6:]] = sc
    return out


def print_summary(run_dir: Path, off_dir: Path, v7_off_dir: Path, v8_off_dir: Path) -> dict:
    s_cur = _load_scores_by_short(off_dir)
    s7 = _load_scores_by_short(v7_off_dir)
    s8 = _load_scores_by_short(v8_off_dir)

    def mean_group(suffixes, mp):
        vals = [mp[x] for x in suffixes if mp.get(x) is not None]
        return sum(vals) / len(vals) * 100 if vals else None

    def fmt(v):
        return f"{v:.2f}%" if v is not None else "未跑/未评分"

    print("\n=== v8.1 15 题定向切片三方对比（0 API 汇总） ===")
    print(f"{'组':<14}{'v7 基线':<12}{'v8 基线':<12}{'本次 v8.1':<12}")
    for name, grp in [
        ("跌分目标(7)", LOSS_SUFFIXES),
        ("涨分保护(8)", WIN_KEEP_SUFFIXES),
        ("15题合计", ALL_SUFFIXES),
    ]:
        print(f"{name:<14}{fmt(mean_group(grp, s7)):<12}{fmt(mean_group(grp, s8)):<12}{fmt(mean_group(grp, s_cur)):<12}")

    print("\n逐题明细：")
    for short in ALL_SUFFIXES:
        grp = "跌分" if short in LOSS_SUFFIXES else "保护"
        print(f"  {short} [{grp}] v7={fmt(s7.get(short))} -> v8={fmt(s8.get(short))} -> 本次={fmt(s_cur.get(short))}")

    # 审稿与门控审计
    turns_dir = run_dir / "turns"
    trig_cnt = 0
    una_rescued_checks = {}
    if turns_dir.is_dir():
        for fp in sorted(turns_dir.glob("*.json")):
            d = json.loads(fp.read_text(encoding="utf-8"))
            tid_short = str(d.get("task_id", ""))[-6:]
            r = d.get("result") or {}
            evs = r.get("review_condition_gate_events") or []
            nt = sum(1 for e in evs if isinstance(e, dict) and e.get("triggered"))
            trig_cnt += nt
            revs = r.get("reviews") or []
            last_st = revs[-1].get("status") if revs else None
            print(f"    审计 {tid_short}: 审稿轮次={[rv.get('status') for rv in revs]} 末轮={last_st} 门控强翻={nt}")
    print(f"门控代码强翻总触发次数: {trig_cnt} 次")

    u = load_token_usage(run_dir)
    print(f"主跑 Token 消耗: {u['tokens']} | 模型调用次数: {u['calls']}")
    return {"scores": s_cur}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p = preset_116_paths()
    ap.add_argument("--tag", default="v81-verify-slice15", help="运行标识（决定输出目录名，每次新验证请换新 tag）")
    ap.add_argument("--base-url", default=os.environ.get("XIAORAG_LLM_BASE_URL", "https://api.deepseek.com/v1"))
    ap.add_argument("--model", default=os.environ.get("XIAORAG_LLM_MODEL", "deepseek-flash"))
    ap.add_argument("--extractor-model", default="deepseek-flash")
    ap.add_argument("--api-key-env", default="XIAORAG_LLM_API_KEY")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--no-auto-resume", action="store_true")
    ap.add_argument("--skip-main", action="store_true")
    ap.add_argument("--skip-official", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args()

    slice_in_dir = (ROOT / "outputs/eval/v81-verify-slice15-inputs").resolve()
    eff_tasks, eff_manifest, sub = prepare_slice_inputs(p["tasks"], p["manifest"], slice_in_dir)
    task_ids = [t["task_id"] for t in sub]

    out_root = (ROOT / "outputs/eval").resolve()
    run_dir = out_root / f"{args.tag}-run"
    off_dir = out_root / f"{args.tag}-official-flash"
    v7_off_dir = out_root / "v7-full-exp116-official-flash"
    v8_off_dir = out_root / "v8-full-exp116-official-flash"

    do_resume = bool(
        (args.resume or not args.no_auto_resume)
        and (run_dir / "run-manifest.json").is_file()
    )
    run_cmd = build_v7_run_cmd(
        tasks=eff_tasks, task_manifest=eff_manifest, index_dir=p["index"].resolve(), run_dir=run_dir,
        vision_page_root=p["vision_page_root"].resolve(), base_url=args.base_url, model=args.model,
        api_key_env=args.api_key_env, fusion_kernel="quantile_linear", content_page_cap=1,
        search_scope_boost=False, visual_answer_crop_delivery=True,
        answer_view_filter_max_extra=8, review_condition_gate=True, resume=do_resume,
    )
    score_cmd = [
        sys.executable, str(ROOT / "scripts/eval/score_official_mmlong.py"),
        "--tasks", str(eff_tasks), "--task-manifest", str(eff_manifest),
        "--runs", str(run_dir / "runs.jsonl"), "--output-dir", str(off_dir),
        "--base-url", args.base_url, "--model", args.extractor_model,
        "--api-key-env", args.api_key_env, "--resume",
    ]

    s7 = _load_scores_by_short(v7_off_dir)
    s8 = _load_scores_by_short(v8_off_dir)
    m7 = sum(s7[x] for x in ALL_SUFFIXES if s7.get(x) is not None) / len(ALL_SUFFIXES) * 100
    m8 = sum(s8[x] for x in ALL_SUFFIXES if s8.get(x) is not None) / len(ALL_SUFFIXES) * 100
    print(f"=== v8.1 契约补丁 15 题定向切片（tag={args.tag}，题数={len(sub)}） ===")
    print(f"v7 基线（免费历史）：{m7:.2f}% | v8 基线（免费历史）：{m8:.2f}% —— 本次跑完直接跟 v8 同 15 题对比！")
    print(f"预算粗估：主跑约 35~45 万 Token（约为 116 题全量的 1/7 量级）外加 15 次极短抽取评分。")
    print("[主跑]", subprocess.list2cmdline(run_cmd))
    print("[官方评分]", subprocess.list2cmdline(score_cmd))

    if args.dry_run:
        print(f"\n--dry-run 预检全部通过（0 API 调用）：run_dir={run_dir}，off_dir={off_dir}")
        return 0
    if args.summarize_only:
        print_summary(run_dir, off_dir, v7_off_dir, v8_off_dir)
        return 0

    need_key = (not args.skip_main) or (not args.skip_official)
    if need_key and not os.environ.get(args.api_key_env):
        raise SystemExit(
            f"未检测到环境变量 {args.api_key_env}。请先在当前 PowerShell 会话设置：\n"
            f'  $env:{args.api_key_env}="你的DeepSeek密钥"'
        )

    if not args.skip_main:
        subprocess.run(run_cmd, check=True, cwd=str(ROOT))
        rscan = _scan_run_errors(run_dir, task_ids)
        if rscan["n_turns_with_402"] > 0 or rscan["n_fatal_402_401"] > 0:
            raise SystemExit(
                f"\n[止损中止] 检测到 {max(rscan['n_turns_with_402'], rscan['n_fatal_402_401'])} 道题出现 "
                "HTTP 402 余额不足或 401 密钥错误！已停止后续评分避免继续浪费。"
            )
    if args.skip_official:
        return 0
    subprocess.run(score_cmd, check=True, cwd=str(ROOT))
    print_summary(run_dir, off_dir, v7_off_dir, v8_off_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
