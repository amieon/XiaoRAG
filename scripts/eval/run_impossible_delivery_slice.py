"""审稿原生 impossible 放开补图 17 题定向验证切片（取自老 116 题，与 v7/v8 同题、同索引、同模型、同官方评分）。

背景（详见总文档 12.20 / 12.21 节）：
旧代码在 promotion_gate == "strict_image_citation" 且审稿原生判 impossible 时，直接跳过候选页补图
（reason=promotion_gate_impossible_no_delivery）。后续代码已改为「即便晋升被拦也保留模型原 answer 文本送官方评分」，
使该禁图特判「防硬答洗白」的前提失效，却留下了扣住候选页原图的副作用。现已删除该特判：
- 审稿原生 impossible：与 need_more 一样走统一非 ready candidate_pages 补图管线（只增不减）；
- 仅当 review_self_consistency_gate 自证冲突护栏主动把 ready 改判为 impossible 时，才不补候选页图
  （reason=self_consistency_guard_no_delivery），保护护栏拦下的替代条件 UNA（全库仅 000228、000906 两道）。

切片构成（5 + 12 = 17 题，全部属于 v8 审稿原生 impossible）：
- A 组「零满分可掉收益组」（5 题，v8 均未满分）：
  000391（第9页图标题，金标非UNA，v8=0）、000393（红字top2，v8=0.9444）、000450（GPT-4o例子数金标0，v8=0）、
  000512（绿框词金标Not answerable，但v8幻觉答错得0）、000910（18-19页人数金标9，v8答8得0）。
- B 组「真 UNA 满分保护组」（12 题，v8 全满分且全部原生 impossible，历史满分率均 ≥7/10，覆盖 6 个不同文档）：
  000365(8/10)、000369(7/10)、000384(7/10)、000394(9/10，与红字000393孪生的黄字UNA)、000415(8/10)、000417(8/10)、
  000421(8/10)、000445(8/10)、000523(8/10)、000528(7/10)、000737(7/10，与目标000736同文档blogs UNA)、000741(8/10)。

省钱设计：v8 在这 17 题上的历史官方分已落盘（0 元免费基线），只需跑 1 个 17 题小臂（预算约 1 元量级）。
本脚本带 HTTP 402/401 自动止损；支持 --resume 断点续跑与 --summarize-only 纯本地汇总。

用法（PowerShell / Git Bash，项目根目录）：
  # 0 API 预检（生成切片输入、核对与 v8 frozen 参数一致、打印命令）：
  ./.venv/Scripts/python.exe scripts/eval/run_impossible_delivery_slice.py --dry-run
  # 正式跑 17 题并自动官方评分（中断后可加 --resume 续跑）：
  ./.venv/Scripts/python.exe scripts/eval/run_impossible_delivery_slice.py
  # 跑完后随时 0 API 重看报告：
  ./.venv/Scripts/python.exe scripts/eval/run_impossible_delivery_slice.py --summarize-only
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


A_GAIN_SUFFIXES = ("000391", "000393", "000450", "000512", "000910")
B_UNA_GUARD_SUFFIXES = (
    "000365", "000369", "000384", "000394", "000415", "000417",
    "000421", "000445", "000523", "000528", "000737", "000741",
)
ALL_SUFFIXES = A_GAIN_SUFFIXES + B_UNA_GUARD_SUFFIXES

# 历史 10 次 >=100 题全量运行中的满分次数（用于区分代码误伤与历史硬币波动）
HIST_FULL_COUNTS = {
    "000391": 0, "000393": 0, "000450": 0, "000512": 0, "000910": 0,
    "000365": 8, "000369": 7, "000384": 7, "000394": 9, "000415": 8, "000417": 8,
    "000421": 8, "000445": 8, "000523": 8, "000528": 7, "000737": 7, "000741": 8,
}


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


def verify_cmd_matches_v8_frozen(run_cmd: list[str]) -> list[str]:
    """纯本地解析命令行 flag 并与 v8 run-manifest.json 的 frozen 参数核对，返回差异列表（应为空）。"""
    flags: dict[str, str | bool] = {}
    i = 0
    while i < len(run_cmd):
        item = run_cmd[i]
        if item.startswith("--"):
            key = item[2:]
            if i + 1 < len(run_cmd) and not run_cmd[i + 1].startswith("--"):
                flags[key] = run_cmd[i + 1]
                i += 2
            else:
                flags[key] = True
                i += 1
        else:
            i += 1
    man_p = ROOT / "outputs/eval/v8-full-exp116-run/run-manifest.json"
    frozen = json.loads(man_p.read_text(encoding="utf-8"))["frozen"]
    mapping = {
        "model": "model",
        "fusion-kernel": "retrieval_fusion_kernel",
        "context-view-content-page-cap": "context_view_content_page_cap",
        "answer-context-page-delivery": "answer_context_page_delivery",
        "delivery-page-mode": "delivery_page_mode",
        "promotion-gate": "promotion_gate",
        "ready-list-count-delivery": "ready_list_count_delivery",
        "review-condition-gate": "review_condition_gate",
        "review-self-consistency-gate": "review_self_consistency_gate",
        "vision-max-pages": "vision_max_pages",
        "vision-max-crops": "vision_max_crops",
        "evidence-view-chars": "chat.evidence_view_chars",
        "answer-max-tokens": "answer_max_tokens",
        "evidence-pool-mode": "evidence_pool_mode",
    }
    diffs = []
    for flag, fkey in mapping.items():
        got = flags.get(flag, "<missing>")
        node: object = frozen
        for part in fkey.split("."):
            node = node.get(part, "<missing>") if isinstance(node, dict) else "<missing>"
        want = node
        if str(got) != str(want):
            diffs.append(f"--{flag}={got} != frozen.{fkey}={want}")
    return diffs


def _load_scores_by_short(off_dir: Path) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    p = off_dir / "official_scores.jsonl"
    if p.is_file():
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                sc = float(r["score"]) if r.get("status") == "scored" and r.get("score") is not None else None
                out[str(r["task_id"])[-6:]] = sc
    return out


def _load_pred_by_short(off_dir: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    p = off_dir / "official_scores.jsonl"
    if p.is_file():
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                out[str(r["task_id"])[-6:]] = str(r.get("pred") or "")
    return out


def print_summary(run_dir: Path, off_dir: Path, v8_off_dir: Path) -> dict:
    s_cur = _load_scores_by_short(off_dir)
    s8 = _load_scores_by_short(v8_off_dir)
    p_cur = _load_pred_by_short(off_dir)
    p_v8 = _load_pred_by_short(v8_off_dir)

    def mean_group(suffixes, mp):
        vals = [mp[x] for x in suffixes if mp.get(x) is not None]
        return sum(vals) / len(vals) * 100 if vals else None

    def fmt(v):
        return f"{v:.2f}%" if v is not None else "未跑/未评分"

    print("\n=== 原生 impossible 放开补图 17 题切片对比 v8 基线（0 API 汇总） ===")
    print(f"{'组':<26}{'v8 基线':<12}{'本次':<12}{'Δ(pp)':<10}{'满分题数(v8->本次)':<20}")
    groups = [
        ("A 收益组(5,原生imp非满分)", A_GAIN_SUFFIXES),
        ("B 真UNA满分保护组(12)", B_UNA_GUARD_SUFFIXES),
        ("17题拼盘合计（勿外推）", ALL_SUFFIXES),
    ]
    summary_groups = {}
    for name, grp in groups:
        m8, mc = mean_group(grp, s8), mean_group(grp, s_cur)
        dlt = f"{mc - m8:+.2f}" if (m8 is not None and mc is not None) else "-"
        full8 = sum(1 for x in grp if (s8.get(x) or 0) >= 0.999)
        fullc = sum(1 for x in grp if (s_cur.get(x) or 0) >= 0.999)
        print(f"{name:<26}{fmt(m8):<12}{fmt(mc):<12}{dlt:<10}{f'{full8} -> {fullc}':<20}")
        summary_groups[name] = {"v8": m8, "current": mc, "v8_full": full8, "current_full": fullc}

    print("\n逐题明细（含历史满分率、补图状态与官方抽取结果）：")
    turns_map = {}
    turns_dir = run_dir / "turns"
    if turns_dir.is_dir():
        for fp in turns_dir.glob("*.json"):
            d = json.loads(fp.read_text(encoding="utf-8"))
            turns_map[str(d.get("task_id", ""))[-6:]] = d.get("result") or {}

    for short in ALL_SUFFIXES:
        grp = "A收益" if short in A_GAIN_SUFFIXES else "B保护"
        r = turns_map.get(short) or {}
        d = r.get("answer_context_page_delivery") or {}
        pages = d.get("attached_delivery_pages")
        print(
            f"  {short} [{grp}] 历史满分率={HIST_FULL_COUNTS[short]}/10 | "
            f"v8={fmt(s8.get(short))} -> 本次={fmt(s_cur.get(short))} | "
            f"stop={r.get('stop_reason')} | 补图={d.get('status')}/{d.get('reason')} 页={pages}"
        )
        print(f"      v8 抽取 pred: {p_v8.get(short, '')[:100]!r}")
        print(f"      本次抽取 pred: {p_cur.get(short, '')[:100]!r}")

    u = load_token_usage(run_dir)
    print(f"\n主跑 Token 消耗: {u['tokens']} | 模型调用次数: {u['calls']}")
    print(
        "判定参考：A 组 v8 基线均分 18.89%（无满分题）；B 组为历史 >=7/10 满分且原生 impossible 的 UNA，"
        "若 B 组满分题数 >=11/12 且 A 组均分显著提升，则支持保留该去特判改动；若 B 组掉到 <=10/12 需警惕补图诱导 UNA 硬答。"
    )
    return {"groups": summary_groups, "scores": s_cur}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p = preset_116_paths()
    ap.add_argument("--tag", default="impossible-delivery-slice17", help="运行标识（决定输出目录名，每次新验证建议换新 tag）")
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

    slice_in_dir = (ROOT / "outputs/eval/impossible-delivery-slice17-inputs").resolve()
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

    diffs = verify_cmd_matches_v8_frozen(run_cmd)
    if diffs:
        raise SystemExit("命令行参数与 v8 frozen 不一致，拒绝运行：\n  " + "\n  ".join(diffs))

    s8 = _load_scores_by_short(v8_off_dir)
    m8_a = sum(s8[x] for x in A_GAIN_SUFFIXES if s8.get(x) is not None) / len(A_GAIN_SUFFIXES) * 100
    print(f"=== 原生 impossible 放开补图 17 题定向切片（tag={args.tag}，题数={len(sub)}） ===")
    print(f"v8 免费历史基线：A 收益组(5题)均分 {m8_a:.2f}%（无满分题），B 保护组(12题)均分 100.00%。")
    print("已核对：14 项关键运行参数与 v8 run-manifest.json 的 frozen 完全一致（0 差异）。")
    print("预算粗估：17 题主跑约 45~55 万 Token，费用约 1 元量级（含 17 次极短抽取评分）。")
    print("[主跑]", subprocess.list2cmdline(run_cmd))
    print("[官方评分]", subprocess.list2cmdline(score_cmd))

    if args.dry_run:
        print(f"\n--dry-run 预检全部通过（0 API 调用）：run_dir={run_dir}，off_dir={off_dir}")
        return 0
    if args.summarize_only:
        print_summary(run_dir, off_dir, v8_off_dir)
        return 0

    # 防误跑保护：该脚本对应的去特判代码已经 17 题实验证伪并干净回退（见总文档 12.22 节）。
    # 当前代码已恢复 v8 原门禁，若直接重跑主跑只会重复测量基线、白白花 API 费用，故硬拦截。
    raise SystemExit(
        "本切片对应的去特判代码已实验证伪并回退（结果已落盘于 outputs/eval/impossible-delivery-slice17-*）。\n"
        "为防止浪费 API 费用，脚本已禁止重新执行主跑；如需查看当时落盘结果，请使用 --summarize-only（0 API）。"
    )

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
