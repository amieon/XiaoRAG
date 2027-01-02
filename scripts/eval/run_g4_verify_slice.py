"""G4 视觉交付 + G3 契约修复 15 题定向验证切片（取自老 116 题，与 v7/v8 同题、同索引、同模型、同官方评分）。

切片构成（4 + 2 + 5 + 4 = 15 题）：
- G4 视觉目标（4 题，v8 全 0 分，检验补图选页与原图核对是否把它们答对）：
  000377（财年区间按题面四位年份示例拆分，走契约 C2）、000527（补 p20 整页图核对 50%+12%=62）、
  000736（补 p18 整页图读 18 Blogs）、000738（用审稿点名的 p13 整页图替换无关 p12，数清 1+3=4 个官网实例）。
- G3 契约目标（2 题，v8 全 0 分，顺带在线验收上轮已离线证明的修复）：
  000373（155.98 lower 纯代码剥尾方向词）、000397（E 条与 C 条 0 值数组冲突消歧）。
- M3 触页满分保护（5 题，v8 全满分，离线回放中 M3 仅纯追加整页图的题，检验是否被新图干扰）：
  000387、000726、000728、000740、000907。
- 非 ready 补图链路保护（4 题，v8 全满分，均走 candidate_pages 补图且离线回放 0 改动，检验补图链路稳定性）：
  000388、000413、000452、000510。

省钱设计：v8 在这 15 题上的历史官方分已落盘（0 元免费基线），只需跑 1 个 15 题小臂
（规模与 v81-verify-slice15 完全相同，主跑约 35~45 万 Token），跑完自动官方评分（--resume 缓存）并逐题对比。
本脚本带 HTTP 402/401 自动止损；在资金不足时只碰评分缓存或本地汇总，不盲目重试。

用法（PowerShell，项目根目录）：
  # 0 API 预检（生成切片输入、核对哈希、打印命令与免费基线）：
  .\\.venv\\Scripts\\python.exe scripts\\eval\\run_g4_verify_slice.py --dry-run
  # 正式跑 15 题（跑完自动官方评分与对比；含崩溃恢复 --resume 原子落盘）：
  .\\.venv\\Scripts\\python.exe scripts\\eval\\run_g4_verify_slice.py
  # 跑完随时 0 API 重看报告：
  .\\.venv\\Scripts\\python.exe scripts\\eval\\run_g4_verify_slice.py --summarize-only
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
from run_fusion_ab30 import load_token_usage  # noqa: E402
from run_v7_exp116 import build_v7_run_cmd, preset_116_paths  # noqa: E402


G4_TARGET_SUFFIXES = ("000377", "000527", "000736", "000738")
G3_TARGET_SUFFIXES = ("000373", "000397")
M3_KEEP_SUFFIXES = ("000387", "000726", "000728", "000740", "000907")
DLV_GUARD_SUFFIXES = ("000388", "000413", "000452", "000510")
ALL_SUFFIXES = G4_TARGET_SUFFIXES + G3_TARGET_SUFFIXES + M3_KEEP_SUFFIXES + DLV_GUARD_SUFFIXES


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


def _load_raw_by_short(off_dir: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    p = off_dir / "official_scores.jsonl"
    if p.is_file():
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                out[str(r["task_id"])[-6:]] = str(r.get("prediction") or "")
    return out


def print_summary(run_dir: Path, off_dir: Path, v8_off_dir: Path) -> dict:
    s_cur = _load_scores_by_short(off_dir)
    s8 = _load_scores_by_short(v8_off_dir)
    raw_cur = _load_raw_by_short(off_dir)
    raw_v8 = _load_raw_by_short(v8_off_dir)

    def mean_group(suffixes, mp):
        vals = [mp[x] for x in suffixes if mp.get(x) is not None]
        return sum(vals) / len(vals) * 100 if vals else None

    def fmt(v):
        return f"{v:.2f}%" if v is not None else "未跑/未评分"

    print("\n=== G4+G3 15 题定向切片对比 v8 基线（0 API 汇总） ===")
    print(f"{'组':<22}{'v8 基线':<12}{'本次':<12}{'Δ(pp)':<10}")
    groups = [
        ("G4 视觉目标(4)", G4_TARGET_SUFFIXES),
        ("G3 契约目标(2)", G3_TARGET_SUFFIXES),
        ("M3 触页满分保护(5)", M3_KEEP_SUFFIXES),
        ("非ready补图保护(4)", DLV_GUARD_SUFFIXES),
        ("15题合计（拼盘）", ALL_SUFFIXES),
    ]
    summary_groups = {}
    for name, grp in groups:
        m8, mc = mean_group(grp, s8), mean_group(grp, s_cur)
        dlt = f"{mc - m8:+.2f}" if (m8 is not None and mc is not None) else "-"
        print(f"{name:<22}{fmt(m8):<12}{fmt(mc):<12}{dlt:<10}")
        summary_groups[name] = {"v8": m8, "current": mc}

    print("\n逐题明细（含官方抽取原文与补图审计）：")
    turns_map = {}
    turns_dir = run_dir / "turns"
    if turns_dir.is_dir():
        for fp in turns_dir.glob("*.json"):
            d = json.loads(fp.read_text(encoding="utf-8"))
            turns_map[str(d.get("task_id", ""))[-6:]] = d.get("result") or {}

    for short in ALL_SUFFIXES:
        grp = (
            "G4" if short in G4_TARGET_SUFFIXES
            else "G3" if short in G3_TARGET_SUFFIXES
            else "M3保护" if short in M3_KEEP_SUFFIXES else "补图保护"
        )
        r = turns_map.get(short) or {}
        d = r.get("answer_context_page_delivery") or {}
        avc = (r.get("answer_view_filter") or {}).get("answer_visual_crops") or {}
        print(
            f"  {short} [{grp}] v8={fmt(s8.get(short))} -> 本次={fmt(s_cur.get(short))} | "
            f"status={r.get('status')} | 补图整页={d.get('attached_delivery_pages')} | 追加整页图={avc.get('added_full_pages', 0)}"
        )
        print(f"      v8 抽取原文: {raw_v8.get(short, '')[:100]!r}")
        print(f"      本次抽取原文: {raw_cur.get(short, '')[:100]!r}")

    u = load_token_usage(run_dir)
    print(f"\n主跑 Token 消耗: {u['tokens']} | 模型调用次数: {u['calls']}")
    print("提醒：保护组基线全为 100%，若保护组跌分需结合原始答案判断是机制误伤还是模型固有随机波动。")
    return {"groups": summary_groups, "scores": s_cur}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p = preset_116_paths()
    ap.add_argument("--tag", default="g4-verify-slice15", help="运行标识（决定输出目录名，每次新验证建议换新 tag）")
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

    slice_in_dir = (ROOT / "outputs/eval/g4-verify-slice15-inputs").resolve()
    eff_tasks, eff_manifest, sub = prepare_slice_inputs(p["tasks"], p["manifest"], slice_in_dir)
    task_ids = [t["task_id"] for t in sub]

    out_root = (ROOT / "outputs/eval").resolve()
    run_dir = out_root / f"{args.tag}-run"
    off_dir = out_root / f"{args.tag}-official-flash"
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

    s8 = _load_scores_by_short(v8_off_dir)
    m8 = sum(s8[x] for x in ALL_SUFFIXES if s8.get(x) is not None) / len(ALL_SUFFIXES) * 100
    print(f"=== G4+G3 15 题定向切片（tag={args.tag}，题数={len(sub)}） ===")
    print(f"v8 同 15 题免费历史基线均分：{m8:.2f}%（其中 G4 目标 0%、G3 目标 0%、两组保护共 9 题均 100%）")
    print(f"预算粗估：与上次 v8.1 15 题切片同量级（主跑约 35~45 万 Token + 15 次极短抽取评分）。")
    print("[主跑]", subprocess.list2cmdline(run_cmd))
    print("[官方评分]", subprocess.list2cmdline(score_cmd))

    if args.dry_run:
        print(f"\n--dry-run 预检全部通过（0 API 调用）：run_dir={run_dir}，off_dir={off_dir}")
        return 0
    if args.summarize_only:
        print_summary(run_dir, off_dir, v8_off_dir)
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
                "HTTP 402 余额不足或 401 密钥错误！已停止后续评分避免继续浪费（已完成的题目已原子落盘，可用 --resume 续跑）。"
            )
    if args.skip_official:
        return 0
    subprocess.run(score_cmd, check=True, cwd=str(ROOT))
    print_summary(run_dir, off_dir, v8_off_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
