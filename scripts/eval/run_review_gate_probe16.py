"""审稿条件槽位核验 + 通用按需开图（review_condition_gate）16 题小诊断切片评测脚本。

切片构成（全部取自老 116 题，与 v7 历史结果同题、同索引、同模型、同官方抽取评分口径）：
- UNA 条件/概念陷阱组（6 题，金标均为 Not answerable，v7 均 0 分）：
  000384（改 May 2018 版本日期）、000374（改 2003 股息差值区间）、000447（car 改 aircraft）、
  000392（指定页不存在的图拿别页 SWOT 顶替）、000520（测量工具冒充数据来源）、000906（张冠李戴办公室电话）。
- 缺图视觉未开图组（3 题，非 UNA，v7 发图数为 0 且均 0 分）：
  000393（问红字 top2 texts，审稿 impossible 无图）、000412（ebay 图商品描述答成人名）、000422（图内计数金标 20 答 9）。
- 非 UNA 误伤对照组（7 题，v7 官方分全部满分 1.0，且带各类易误伤条件）：
  000366（2002 to 2003 区间比较）、000413（隐式年份条件：网民数 330 million 那一年）、000414（2015 比 2014 人数差）、
  000524（2013-2014 两年区间）、000511（Orange box on page 17 颜色+页码+开图风险）、
  000730（logo 颜色与 90/120 分钟时间窗）、000739（日期列表 YYYY-MM-DD 格式条件）。

省钱设计：默认只跑 1 个开启条件门控的小臂（16 题），用 v7 已在同 16 题上落盘的历史官方分做 **0 API 免费基线**；
如需严格单变量对照（排除源码里契约 E/G 修订的影响），可加 `--review-condition-gate off --tag review-gate-probe16-off` 再跑一臂关闭基线。

用法（PowerShell，项目根目录）：
  # 0 API 预检（自动生成切片 tasks/manifest、核对哈希、打印命令与免费基线）：
  .\\.venv\\Scripts\\python.exe scripts\\eval\\run_review_gate_probe16.py --dry-run
  # 正式跑 16 题（开启条件门控）：
  .\\.venv\\Scripts\\python.exe scripts\\eval\\run_review_gate_probe16.py
  # 0 API 重新打印诊断报告（跑完后随时可看）：
  .\\.venv\\Scripts\\python.exe scripts\\eval\\run_review_gate_probe16.py --summarize-only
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
from run_v7_exp116 import V68_FULL_FLAGS, preset_116_paths  # noqa: E402
import run_holdout100 as hrun  # noqa: E402


UNA_TRAP_SUFFIXES = ("000384", "000374", "000447", "000392", "000520", "000906")
VISUAL_SUFFIXES = ("000393", "000412", "000422")
CONTROL_SUFFIXES = ("000366", "000413", "000414", "000524", "000511", "000730", "000739")

GROUP_LABELS = {
    "una_trap": "UNA 条件/概念陷阱（6）",
    "visual_unopened": "缺图视觉未开图（3）",
    "non_una_control": "非 UNA 误伤对照（7）",
}
ALL_SUFFIXES = UNA_TRAP_SUFFIXES + VISUAL_SUFFIXES + CONTROL_SUFFIXES


def group_of_short(short_id: str) -> str:
    if short_id in UNA_TRAP_SUFFIXES:
        return "una_trap"
    if short_id in VISUAL_SUFFIXES:
        return "visual_unopened"
    if short_id in CONTROL_SUFFIXES:
        return "non_una_control"
    return "unknown"


def prepare_probe_inputs(src_tasks: Path, src_manifest: Path, out_dir: Path) -> tuple[Path, Path, list[dict]]:
    """从老 116 题生成 16 题切片并写 tasks.jsonl / manifest.json（哈希口径与官方评测完全一致）。"""
    all_tasks = [json.loads(l) for l in src_tasks.read_text(encoding="utf-8").splitlines() if l.strip()]
    by_short: dict[str, list[dict]] = {}
    for t in all_tasks:
        by_short.setdefault(str(t["task_id"])[-6:], []).append(t)

    sub: list[dict] = []
    for short in ALL_SUFFIXES:
        matches = by_short.get(short, [])
        if len(matches) != 1:
            raise SystemExit(f"切片目标短号 {short} 在源任务集中匹配到 {len(matches)} 条（预期 1 条）")
        sub.append(matches[0])

    # 复用官方校验，确保 16 条任务 schema 全部合法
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
    tp = out_dir / "tasks.jsonl"
    mp = out_dir / "manifest.json"
    tp.write_bytes(jsonl_bytes(sub))
    mp.write_text(json.dumps(man, ensure_ascii=False, indent=2), encoding="utf-8")
    return tp, mp, sub


def build_probe_run_cmd(
    *, tasks: Path, task_manifest: Path, index_dir: Path, run_dir: Path,
    vision_page_root: Path, base_url: str, model: str, api_key_env: str,
    review_condition_gate: bool = True, max_extra: int = 8, resume: bool = False,
) -> list[str]:
    if not 0 <= max_extra <= 50:
        raise ValueError("answer_view_filter_max_extra_invalid")
    extra = [
        *V68_FULL_FLAGS,
        "--fusion-kernel", "quantile_linear",
        "--search-scope-boost", "off",
        "--visual-answer-crop-delivery", "on",
        "--review-condition-gate", "on" if review_condition_gate else "off",
        "--api-key-env", api_key_env,
    ]
    extra += ["--context-view-content-page-cap", "1"]
    if max_extra != 8:
        extra += ["--answer-view-filter-max-extra", str(max_extra)]
    raw = hrun.build_holdout_run_args(
        tasks=tasks, task_manifest=task_manifest, index_dir=index_dir, run_dir=run_dir,
        vision_page_root=vision_page_root, arm="improved", model=model, base_url=base_url,
        resume=resume, enum_page_boost=True, enum_page_view_chars=40000, enum_page_max_pages=80,
        extra_args=extra,
    )
    return [sys.executable, *raw]


def _load_turn_results(run_dir: Path) -> dict[str, dict]:
    out = {}
    tdir = run_dir / "turns"
    if not tdir.is_dir():
        return out
    for f in sorted(tdir.glob("*.json")):
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
            if isinstance(d.get("result"), dict) and d.get("task_id"):
                out[str(d["task_id"])] = d["result"]
        except (OSError, json.JSONDecodeError, KeyError):
            continue
    return out


def print_probe_summary(run_dir: Path, off_dir: Path, src_v7_official: Path, task_ids: list[str]) -> dict:
    """0 API 打印分组对比、逐题涨跌、条件槽位与开图审计。"""
    cur_scores = load_official_scores(off_dir)
    v7_all = load_official_scores(src_v7_official.parent)
    v7_scores = {t: v7_all[t] for t in task_ids if t in v7_all}
    runs = {}
    runs_path = run_dir / "runs.jsonl"
    if runs_path.is_file():
        for l in runs_path.read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                runs[r["task_id"]] = r
    turns = _load_turn_results(run_dir)

    def _score(scores: dict, tid: str) -> float | None:
        row = scores.get(tid)
        if not row or row.get("status") != "scored":
            return None
        return float(row.get("score") or 0.0)

    print("\n================ 16 题分组官方评分对比（0 API 汇总） ================")
    print("| 分组 | 题数 | v7 历史均分 | 本次均分 | Δ（pp） | v7 满分题数 → 本次满分题数 |")
    print("|---|---:|---:|---:|---:|---:|")

    def _group_line(label: str, ids: list[str]) -> tuple[float, float]:
        v7_vals = [v for t in ids if (v := _score(v7_scores, t)) is not None]
        cur_vals = [v for t in ids if (v := _score(cur_scores, t)) is not None]
        v7_m = (sum(v7_vals) / len(v7_vals) * 100) if v7_vals else 0.0
        c_m = (sum(cur_vals) / len(cur_vals) * 100) if cur_vals else 0.0
        v7_full = sum(1 for v in v7_vals if v >= 0.999)
        c_full = sum(1 for v in cur_vals if v >= 0.999)
        print(f"| {label} | {len(ids)} | {v7_m:.2f}%（{len(v7_vals)}/{len(ids)}题有效） | {c_m:.2f}%（{len(cur_vals)}/{len(ids)}题有效） | {c_m - v7_m:+.2f} | {v7_full} → {c_full} |")
        return v7_m, c_m

    ordered_short = list(ALL_SUFFIXES)
    tid_by_short = {t[-6:]: t for t in task_ids}
    _group_line(GROUP_LABELS["una_trap"], [tid_by_short[s] for s in UNA_TRAP_SUFFIXES if s in tid_by_short])
    _group_line(GROUP_LABELS["visual_unopened"], [tid_by_short[s] for s in VISUAL_SUFFIXES if s in tid_by_short])
    _group_line(GROUP_LABELS["non_una_control"], [tid_by_short[s] for s in CONTROL_SUFFIXES if s in tid_by_short])
    _group_line("全部 16 题合计", [t for t in task_ids if t in tid_by_short.values()])

    usage = load_token_usage(run_dir)
    print(f"\n本次主跑 Token 消耗: {int(usage['tokens']):,} | 模型调用次数: {int(usage['calls'])}")

    print("\n================ 逐题明细与审稿门控审计（0 API） ================")
    cg_flips_on_control = 0
    score_drops_on_control = 0
    cg_flips_on_una = 0
    opened_img_gain = 0
    for short in ordered_short:
        tid = tid_by_short.get(short)
        if not tid:
            continue
        grp = group_of_short(short)
        s7 = _score(v7_scores, tid)
        sc = _score(cur_scores, tid)
        run = runs.get(tid, {})
        res = turns.get(tid, {})
        reviews = res.get("reviews") or []
        last_rev = reviews[-1] if reviews else {}
        cg_events = res.get("review_condition_gate_events") or []
        triggered = any(e.get("triggered") for e in cg_events)
        cg_trace_latest = cg_events[-1] if cg_events else {}

        cond_n = cg_trace_latest.get("condition_count", 0)
        sup_n = cg_trace_latest.get("supported_verified_count", 0)
        mis_n = cg_trace_latest.get("missing_condition_count", 0)
        span_bad = cg_trace_latest.get("span_unverified_count", 0)
        cond_str = f"{sup_n}过/{mis_n}缺" + (f"(span未过{span_bad})" if span_bad else "") if cond_n else "-"

        open_req = len(last_rev.get("open_evidence_ids") or [])
        img_n = (res.get("vision_final_open") or {}).get("image_count")
        if img_n is None:
            img_n = 0
        pred = str(run.get("prediction") or (cur_scores.get(tid) or {}).get("prediction") or "")
        gold = str((cur_scores.get(tid) or v7_scores.get(tid) or {}).get("answer") or "")

        s7_txt = f"{s7*100:.0f}" if s7 is not None else "-"
        sc_txt = f"{sc*100:.0f}" if sc is not None else "未评分"
        flag = ""
        if s7 is not None and sc is not None:
            if sc < s7 - 0.001:
                flag = " ⬇跌"
            elif sc > s7 + 0.001:
                flag = " ⬆涨"
        if grp == "non_una_control":
            if triggered:
                cg_flips_on_control += 1
            if s7 is not None and sc is not None and sc < s7 - 0.001:
                score_drops_on_control += 1
        if grp == "una_trap" and triggered:
            cg_flips_on_una += 1

        print(
            f"- {short} [{grp}] v7={s7_txt} → 本次={sc_txt}{flag} | 审稿={last_rev.get('status')}/触发翻转={triggered} "
            f"| 槽位={cond_str} | open请求={open_req} 发图={img_n}"
        )
        print(f"    金标: {gold[:90]}")
        print(f"    本次 prediction: {pred[:150]!r}")
        if triggered:
            miss = cg_trace_latest.get("missing_conditions") or []
            print(f"    门控未确认条件: {miss}")

    print("\n================ 关键结论指标速读 ================")
    print(f"1. UNA 陷阱组（6 题）：门控触发翻转了 {cg_flips_on_una}/6 题（v7 在这 6 题全错得 0 分）。")
    print(f"2. 非 UNA 误伤对照组（7 题，v7 全满分）：门控误触发 {cg_flips_on_control}/7 题，官方分实际下跌 {score_drops_on_control}/7 题。")
    print("   （注意：若未触发门控但分数有变，属于 LLM 抽样波动或契约 E/G 差异；触发门控且下跌才是条件槽位误伤。）")
    print(f"3. 开图请求与发图情况请见上方逐题 'open请求 / 发图' 两列，核对 000393/000412/000422 是否让审稿器主动要了原图。")

    return {
        "cg_flips_on_una": cg_flips_on_una,
        "cg_flips_on_control": cg_flips_on_control,
        "score_drops_on_control": score_drops_on_control,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p = preset_116_paths()
    ap.add_argument("--tasks", type=Path, default=p["tasks"])
    ap.add_argument("--task-manifest", type=Path, default=p["manifest"])
    ap.add_argument("--index", type=Path, default=p["index"])
    ap.add_argument("--vision-page-root", type=Path, default=p["vision_page_root"])
    ap.add_argument("--tag", default="review-gate-probe16-cg", help="运行标识（决定输出目录名）")
    ap.add_argument("--review-condition-gate", choices=("on", "off"), default="on",
                    help="默认 on（跑新条件门控）；off 可用于跑严格关闭基线臂（配 --tag review-gate-probe16-off）")
    ap.add_argument("--max-extra", type=int, default=8,
                    help="非点名补位名额上限，默认 8（与 v7 基线一致，使 v7 历史 16 题分可作免费对照）")
    ap.add_argument("--base-url", default=os.environ.get("XIAORAG_LLM_BASE_URL", "https://api.deepseek.com/v1"))
    ap.add_argument("--model", default=os.environ.get("XIAORAG_LLM_MODEL", "deepseek-flash"))
    ap.add_argument("--extractor-model", default="deepseek-flash")
    ap.add_argument("--api-key-env", default="XIAORAG_LLM_API_KEY")
    ap.add_argument("--resume", action="store_true", help="显式指定续跑（存在未完成 manifest 时也会自动续跑）")
    ap.add_argument("--no-auto-resume", action="store_true")
    ap.add_argument("--skip-main", action="store_true")
    ap.add_argument("--skip-official", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="0 API：生成并校验切片输入、打印命令与 v7 免费基线，不跑模型")
    ap.add_argument("--summarize-only", action="store_true", help="0 API：不跑模型，只读已有 runs/评分落盘打印诊断汇总")
    args = ap.parse_args()

    p_src = preset_116_paths()
    tasks_src = args.tasks.resolve()
    manifest_src = args.task_manifest.resolve()
    index_dir = args.index.resolve()
    vision_page_root = args.vision_page_root.resolve()

    for fp in (tasks_src, manifest_src, index_dir / "embeddings.npy", index_dir / "bm25-index.json"):
        if not fp.is_file():
            raise SystemExit(f"缺少必要文件: {fp}")
    if not vision_page_root.is_dir():
        raise SystemExit(f"vision_page_root 不存在: {vision_page_root}")

    out_root = (ROOT / "outputs/eval").resolve()
    run_dir = out_root / f"{args.tag}-run"
    off_dir = out_root / f"{args.tag}-official-flash"
    slice_dir = (ROOT / "outputs/eval/review-gate-probe16-inputs").resolve()

    eff_tasks, eff_manifest, sub_tasks = prepare_probe_inputs(tasks_src, manifest_src, slice_dir)
    task_ids = [t["task_id"] for t in sub_tasks]

    v7_off_scores_path = ROOT / "outputs/eval/v7-full-exp116-official-flash/official_scores.jsonl"
    v7_scores = load_official_scores(v7_off_scores_path.parent) if v7_off_scores_path.is_file() else {}
    v7_sub = [float(v7_scores[t]["score"]) for t in task_ids if t in v7_scores and v7_scores[t].get("status") == "scored"]

    print(f"=== 16 题条件门控诊断切片：tag={args.tag}，review_condition_gate={args.review_condition_gate}，max_extra={args.max_extra} ===")
    print(f"切片输入: {eff_tasks}（16 题，task_set_sha256 已按官方规则生成）")
    if v7_sub:
        una_vals = [
            float(v7_scores[t]["score"]) for t in task_ids
            if t[-6:] in UNA_TRAP_SUFFIXES and t in v7_scores and v7_scores[t].get("status") == "scored"
        ]
        una_mean_txt = f"{sum(una_vals)/len(una_vals)*100:.2f}%" if una_vals else "无数据"
        print(f"免费历史基线：v7 在同 16 题上的历史官方均分 = {sum(v7_sub)/len(v7_sub)*100:.2f}%"
              f"（满分 {sum(1 for v in v7_sub if v >= 0.999)}/{len(v7_sub)} 题；"
              f"UNA 6 题均 {una_mean_txt}，对照 7 题均 100.00%）——本次正式跑只需 1 臂，基线 0 元对比！")
    print("预算粗估：16 题主跑约 40~50 万 Token（约为 v7 整轮 116 题的 1/7 量级），外加 16 次极短官方抽取评分。")

    if args.summarize_only:
        print_probe_summary(run_dir, off_dir, v7_off_scores_path, task_ids)
        return 0

    do_resume = bool(
        (args.resume or not args.no_auto_resume)
        and (run_dir / "run-manifest.json").is_file()
    )
    run_cmd = build_probe_run_cmd(
        tasks=eff_tasks, task_manifest=eff_manifest, index_dir=index_dir, run_dir=run_dir,
        vision_page_root=vision_page_root, base_url=args.base_url, model=args.model,
        api_key_env=args.api_key_env, review_condition_gate=(args.review_condition_gate == "on"),
        max_extra=args.max_extra, resume=do_resume,
    )
    score_cmd = [
        sys.executable, str(ROOT / "scripts/eval/score_official_mmlong.py"),
        "--tasks", str(eff_tasks), "--task-manifest", str(eff_manifest),
        "--runs", str(run_dir / "runs.jsonl"), "--output-dir", str(off_dir),
        "--base-url", args.base_url, "--model", args.extractor_model,
        "--api-key-env", args.api_key_env, "--resume",
    ]

    print("[主跑]", subprocess.list2cmdline(run_cmd))
    if not args.skip_official:
        print("[官方评分]", subprocess.list2cmdline(score_cmd))

    if args.dry_run:
        print(f"\n--dry-run 预检全部通过（0 API 调用）：题数 {len(task_ids)}，run_dir={run_dir}，off_dir={off_dir}")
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
    print_probe_summary(run_dir, off_dir, v7_off_scores_path, task_ids)
    return 0


if __name__ == "__main__":
    sys.exit(main())
