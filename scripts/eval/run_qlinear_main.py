"""在线主实验便捷封装：RRF 基线 vs quantile_linear（或其它融合核）。

底座档位（--base-config）：
- best_scope（默认）：对齐 v68view-scope（52 题 70.51% 同款满配增强底座），使用原版构造函数
  run_holdout100.build_holdout_run_args(arm="improved", ...) + 7 个增强开关全开（candidate_ledger、
  retrieval_enumeration_boost、enum_page_boost 及四个 v68 模块开关），在其上仅切换融合核。
- v63：老 v6.3 冻结参数（candidate_ledger off / enum 全关），仅用于需要与 v63 历史跑分严格对齐的兼容场景。

预设（--preset）：
- new100（默认）：100 道严格零历史新题 + 终版 114 篇索引 + ready_parsed 视觉页面根。
- 116：老 116 题 + var/mmlong-exp-116-v4-hfix/unit-index。

用法（PowerShell，在项目根目录执行）：
  # 0 API 预检：
  .\\.venv\\Scripts\\python.exe scripts\\eval\\run_qlinear_main.py --preset new100 --dry-run
  # 满配底座下两臂正式跑（默认输出到带 -best-scope 后缀的新目录，不覆盖旧 v63 结果）：
  .\\.venv\\Scripts\\python.exe scripts\\eval\\run_qlinear_main.py --preset new100 --resume
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/eval"))

from evaluation.io import canonical_json, jsonl_bytes  # noqa: E402
from run_fusion_ab30 import (  # noqa: E402
    _sign_test_p,
    build_common_args,
    load_official_scores,
    load_token_usage,
)
import run_holdout100 as hrun  # noqa: E402

KERNEL_MAP = {"rrf": "rrf", "qlinear": "quantile_linear", "exp": "exp_decay"}

# 与 mmlong-holdout-v68view-scope（52 题 70.51%）逐键核对一致的 4 个 v6.8 模块参数
BEST_SCOPE_V68_EXTRA = [
    "--v68-scope-page-lock", "on",
    "--v68-footer-page-labels", "on",
    "--v68-aligned-page-images", "on",
    "--v68-ledger-discipline", "on",
    "--v68-image-max-pages", "10",
]


def preset_defaults(preset: str) -> dict:
    if preset == "new100":
        idx_meta = json.loads((ROOT / "var/mmlong-full-offline/FINAL_COMPLETE_INDEX.json").read_text(encoding="utf-8"))
        return {
            "tasks": ROOT / "outputs/eval/mmlong-new100-unseen/tasks.jsonl",
            "manifest": ROOT / "outputs/eval/mmlong-new100-unseen/manifest.json",
            "index": Path(idx_meta["index_dir"]),
            "vision_page_root": ROOT / "var/mmlong-full-offline/ready_parsed",
        }
    if preset == "116":
        return {
            "tasks": ROOT / "outputs/eval/mmlong-exp-116/tasks.jsonl",
            "manifest": ROOT / "outputs/eval/mmlong-exp-116/manifest.json",
            "index": ROOT / "var/mmlong-exp-116-v4-hfix/unit-index",
            "vision_page_root": ROOT / "var/mmlong-exp-116-v2/parsed/documents",
        }
    raise ValueError(f"unknown_preset:{preset}")


def build_arm_run_cmd(
    *, base_config: str, tasks: Path, task_manifest: Path, index_dir: Path,
    run_dir: Path, vision_page_root: Path, base_url: str, model: str, api_key_env: str,
    fusion_kernel: str, content_page_cap: int = 0, resume: bool = False,
) -> list[str]:
    """构造单臂主跑命令（best_scope 走原版 improved 满配构造函数，v63 走历史冻结函数）。"""
    cap_flags = (
        ["--context-view-content-page-cap", str(content_page_cap)]
        if content_page_cap > 0 else []
    )
    if base_config in ("best_scope", "v67_listonly"):
        extra = list(BEST_SCOPE_V68_EXTRA) if base_config == "best_scope" else []
        raw = hrun.build_holdout_run_args(
            tasks=tasks, task_manifest=task_manifest, index_dir=index_dir, run_dir=run_dir,
            vision_page_root=vision_page_root, arm="improved", model=model, base_url=base_url,
            resume=resume, enum_page_boost=True, enum_page_view_chars=40000, enum_page_max_pages=80,
            extra_args=[
                *extra,
                "--fusion-kernel", fusion_kernel,
                "--api-key-env", api_key_env,
                *cap_flags,
            ],
        )
        # raw[0] 是 run_xiaorag.py 脚本路径，前面补当前解释器
        return [sys.executable, *raw]
    if base_config == "v63":
        sel = {
            "tasks_path": str(tasks), "manifest_path": str(task_manifest),
            "index_dir": str(index_dir), "vision_page_root": str(vision_page_root),
        }
        common = build_common_args(sel, base_url, model, api_key_env)
        return [
            sys.executable, str(ROOT / "scripts/eval/run_xiaorag.py"),
            *common, "--output-dir", str(run_dir), "--fusion-kernel", fusion_kernel,
            *cap_flags,
        ] + (["--resume"] if resume else [])
    raise ValueError(f"unknown_base_config:{base_config}")


def write_sliced_inputs(tasks_src: Path, manifest_src: Path, limit: int, dst_dir: Path) -> tuple[Path, Path]:
    all_tasks = [json.loads(l) for l in tasks_src.read_text(encoding="utf-8").splitlines() if l.strip()]
    sub = all_tasks[:limit]
    if not sub:
        raise SystemExit(f"任务文件为空: {tasks_src}")
    man = json.loads(manifest_src.read_text(encoding="utf-8"))
    docs_set = {d["document_id"] for t in sub for d in t["documents"]}
    docs = [d for d in man.get("documents", []) if d.get("document_id") in docs_set]
    man["task_count"] = len(sub)
    man["document_count"] = len(docs)
    man["documents"] = docs
    man["task_set_sha256"] = hashlib.sha256(jsonl_bytes(sub)).hexdigest()
    man["documents_sha256"] = hashlib.sha256(canonical_json(docs).encode("utf-8")).hexdigest()
    dst_dir.mkdir(parents=True, exist_ok=True)
    tp = dst_dir / "tasks.jsonl"
    mp = dst_dir / "manifest.json"
    tp.write_bytes(jsonl_bytes(sub))
    mp.write_text(json.dumps(man, ensure_ascii=False, indent=2), encoding="utf-8")
    return tp, mp


def _scan_run_errors(run_dir: Path, task_ids: list[str]) -> dict:
    """扫描 runs.jsonl 中的运行失败记录（含 402 余额不足 / 401 密钥无效等致命错误）。"""
    path = Path(run_dir) / "runs.jsonl"
    out = {"n_run_rows": 0, "n_run_error": 0, "n_fatal_402_401": 0, "sample_error": ""}
    if not path.is_file():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        out["n_run_rows"] += 1
        err = str(r.get("error") or "")
        if r.get("status") == "error" or err:
            out["n_run_error"] += 1
            if not out["sample_error"]:
                out["sample_error"] = err[:200]
            low = (err + " " + str(r.get("prediction") or "")).lower()
            if "http_402" in low or "insufficient balance" in low or "http_401" in low or "authentication" in low:
                out["n_fatal_402_401"] += 1
    # turns 内也可能存在部分轮次 402 降级（状态虽非 error，但回答质量已受污染）
    tdir = Path(run_dir) / "turns"
    n_turn_402 = 0
    if tdir.is_dir():
        for f in tdir.glob("*.json"):
            t = f.read_text(encoding="utf-8")
            if "chat_model_http_402" in t or "Insufficient Balance" in t:
                n_turn_402 += 1
    out["n_turns_with_402"] = n_turn_402
    return out


def build_report(arm_dirs: dict[str, dict], task_ids: list[str]) -> tuple[dict, str]:
    n_total = len(task_ids)
    per_arm = {}
    for arm, p in arm_dirs.items():
        scores = load_official_scores(p["official"])
        valid = {t: s for t, s in scores.items() if s.get("status") == "scored"}
        obs = [float(valid[t]["score"] or 0.0) for t in task_ids if t in valid]
        all_scores = [float(scores[t]["score"] or 0.0) for t in task_ids if t in scores]
        usage = load_token_usage(p["run"])
        rscan = _scan_run_errors(p["run"], task_ids)
        n_failed_official = len([t for t in task_ids if t not in valid])
        per_arm[arm] = {
            "n_scored": len(obs), "n_expected": n_total,
            "n_failed_or_invalid": max(n_failed_official, n_total - len(obs)),
            "mean_over_scored_pct": round(sum(obs) / len(obs) * 100, 4) if obs else None,
            "mean_over_all_tasks_missing_as_zero_pct": round(
                (sum(all_scores) / n_total * 100) if all_scores else 0.0, 4
            ),
            "token_usage": usage,
            "official_dir": str(p["official"]),
            "run_scan": rscan,
        }

    pairwise = {}
    if "rrf" in arm_dirs:
        r_all = load_official_scores(arm_dirs["rrf"]["official"])
        r_scores = {t: s for t, s in r_all.items() if s.get("status") == "scored"}
        for arm, p in arm_dirs.items():
            if arm == "rrf":
                continue
            a_all = load_official_scores(p["official"])
            a_scores = {t: s for t, s in a_all.items() if s.get("status") == "scored"}
            common = [t for t in task_ids if t in r_scores and t in a_scores]
            n_excluded = n_total - len(common)
            if not common:
                continue
            wins = sum(1 for t in common if float(a_scores[t]["score"] or 0) > float(r_scores[t]["score"] or 0) + 1e-9)
            losses = sum(1 for t in common if float(a_scores[t]["score"] or 0) < float(r_scores[t]["score"] or 0) - 1e-9)
            sr = sum(float(r_scores[t]["score"] or 0) for t in common) / len(common) * 100
            sa = sum(float(a_scores[t]["score"] or 0) for t in common) / len(common) * 100
            pairwise[f"{arm}_vs_rrf"] = {
                "common_tasks": len(common), "excluded_invalid_tasks": n_excluded,
                "rrf_mean_pct": round(sr, 4), "arm_mean_pct": round(sa, 4),
                "delta_pp": round(sa - sr, 4), "wins": wins, "losses": losses,
                "sign_test_p": round(_sign_test_p(wins, losses), 4),
            }

    lines = ["# 在线融合主实验官方评分汇总", ""]

    warnings = []
    for arm, v in per_arm.items():
        rscan = v["run_scan"]
        if v["n_scored"] < n_total or rscan["n_turns_with_402"] > 0:
            reasons = []
            if v["n_scored"] < n_total:
                reasons.append(f"仅 {v['n_scored']}/{n_total} 题官方评分状态为 scored（{n_total - v['n_scored']} 题为运行或抽取失败）")
            if rscan["n_run_error"]:
                reasons.append(f"runs.jsonl 中有 {rscan['n_run_error']} 条 error 记录")
            if rscan["n_turns_with_402"]:
                reasons.append(f"{rscan['n_turns_with_402']} 题的中间轮次出现 HTTP 402 余额不足降级")
            elif rscan["n_fatal_402_401"]:
                reasons.append("错误信息包含 HTTP 402（余额不足）或 401（密钥无效）")
            warnings.append(f"> - **{arm} 臂数据无效/不完整**：" + "；".join(reasons))

    if warnings:
        lines += [
            "> **⚠️ 有效性警告（必读）：检测到运行/评分报错（极可能是 DeepSeek 余额不足 HTTP 402 或密钥问题），失败题被按 0 分计入总分，下表均分不可作为融合策略效果的结论！**",
            ">",
            *warnings,
            "> - 处理方法：先充值并确认平台余额已到账，将该臂的 `*-run` 与 `*-official-flash` 目录改名备份后，加 `--arms <臂名>` 重新运行本脚本即可干净重跑，并自动合并其他已完成臂的结果。",
            "",
        ]

    lines += [
        "| 臂 | 成功评分题数/预期 | 均分（仅按成功题）% | 全部题口径均分（失败记0）% | Token 消耗 | 模型调用次数 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for arm, v in per_arm.items():
        lines.append(
            f"| {arm} | {v['n_scored']}/{v['n_expected']} | "
            f"{v['mean_over_scored_pct'] if v['mean_over_scored_pct'] is not None else '—'} | "
            f"{v['mean_over_all_tasks_missing_as_zero_pct']} | "
            f"{v['token_usage']['tokens']} | {v['token_usage']['calls']} |"
        )
    if pairwise:
        lines += ["", "## 与 RRF 基线配对对比（仅统计双方均成功评分的题目）", ""]
        for k, v in pairwise.items():
            extra = f"，另有 {v['excluded_invalid_tasks']} 题因一方或双方报错被剔除" if v["excluded_invalid_tasks"] else ""
            lines.append(
                f"- **{k}**：共同有效完成 {v['common_tasks']} 题{extra}，均分 {v['rrf_mean_pct']}% → {v['arm_mean_pct']}%"
                f"（Δ = {v['delta_pp']:+.4f}pp），胜/负 = {v['wins']}/{v['losses']}，符号检验 p = {v['sign_test_p']}"
            )
    text = "\n".join(lines) + "\n"
    return {"per_arm": per_arm, "pairwise_vs_rrf": pairwise}, text


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", choices=("new100", "116"), default="new100")
    ap.add_argument("--base-config", choices=("best_scope", "v67_listonly", "v63"), default="best_scope",
                    help="底座档位：best_scope=v68view-scope满配（默认）；v67_listonly=v6.7整页List底座（不开v68模块）；v63=老v6.3裸参数")
    ap.add_argument("--tasks", type=Path, help="自定义任务 jsonl（覆盖预设）")
    ap.add_argument("--task-manifest", type=Path, help="自定义 manifest.json（覆盖预设）")
    ap.add_argument("--index", type=Path, help="自定义索引目录（覆盖预设）")
    ap.add_argument("--vision-page-root", type=Path, help="自定义解析页面根目录（覆盖预设）")
    ap.add_argument("--arms", default="rrf,qlinear", help="逗号分隔：rrf / qlinear / exp 的组合，默认 rrf,qlinear")
    ap.add_argument("--limit", type=int, help="只跑任务列表前 N 题（用于小规模试跑）")
    ap.add_argument("--out-root", type=Path, help="输出根目录（默认 outputs/eval/qlinear-main-<preset>[-limitN]）")
    ap.add_argument("--base-url", default=os.environ.get("XIAORAG_LLM_BASE_URL", "https://api.deepseek.com/v1"))
    ap.add_argument("--model", default=os.environ.get("XIAORAG_LLM_MODEL", "deepseek-flash"),
                    help="主模型名（默认沿用 v6.3 冻结的 deepseek-flash；两臂必须保持一致）")
    ap.add_argument("--extractor-model", default="deepseek-flash", help="官方评分抽取器模型")
    ap.add_argument("--api-key-env", default="XIAORAG_LLM_API_KEY")
    ap.add_argument("--resume", action="store_true", help="中断后从已存在 run-manifest 的目录续跑")
    ap.add_argument("--skip-main", action="store_true", help="跳过主跑，只补官方评分与报告")
    ap.add_argument("--skip-official", action="store_true", help="只主跑不跑官方评分")
    ap.add_argument("--report-only", action="store_true", help="0 API：只读已有 official_scores.jsonl 汇总对比")
    ap.add_argument("--dry-run", action="store_true", help="0 API：预检路径/哈希并打印将执行的完整命令")
    ap.add_argument("--content-page-cap", type=int, default=0,
                    help="非点名正文回答视图页级装填上限（0=默认关闭保持原行为；>0 时两臂同时加 --context-view-content-page-cap）")
    args = ap.parse_args()
    if args.content_page_cap < 0:
        raise SystemExit("--content-page-cap 必须是非负整数")

    defs = preset_defaults(args.preset)
    tasks_src = (args.tasks or defs["tasks"]).resolve()
    manifest_src = (args.task_manifest or defs["manifest"]).resolve()
    index_dir = (args.index or defs["index"]).resolve()
    vision_page_root = (args.vision_page_root or defs["vision_page_root"]).resolve()

    base_tag = "" if args.base_config == "v63" else f"-{args.base_config.replace('_', '-')}"
    suffix = f"-limit{args.limit}" if args.limit else ""
    if args.content_page_cap > 0:
        suffix += f"-cpc{args.content_page_cap}"
    out_root = (args.out_root or (ROOT / f"outputs/eval/qlinear-main-{args.preset}{base_tag}{suffix}")).resolve()

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for a in arms:
        if a not in KERNEL_MAP:
            raise SystemExit(f"未知臂名 {a}，可选: {list(KERNEL_MAP)}")

    for p in (tasks_src, manifest_src):
        if not p.is_file():
            raise SystemExit(f"缺少任务/清单文件: {p}")
    for p in (index_dir / "embeddings.npy", index_dir / "bm25-index.json"):
        if not p.is_file():
            raise SystemExit(f"索引文件缺失: {p}")
    if not vision_page_root.is_dir():
        raise SystemExit(f"vision_page_root 不存在: {vision_page_root}")

    # 准备实际任务文件（若指定 --limit 则切片并重新计算合法哈希）
    if args.limit:
        eff_tasks, eff_manifest = write_sliced_inputs(tasks_src, manifest_src, args.limit, out_root / "inputs")
    else:
        eff_tasks, eff_manifest = tasks_src, manifest_src

    # 校验任务文件与 manifest 哈希一致（离线 0 API）
    t_objs = [json.loads(l) for l in eff_tasks.read_text(encoding="utf-8").splitlines() if l.strip()]
    t_hash = hashlib.sha256(jsonl_bytes(t_objs)).hexdigest()
    m_hash = json.loads(eff_manifest.read_text(encoding="utf-8")).get("task_set_sha256")
    if t_hash != m_hash:
        raise SystemExit(f"任务文件与 manifest 的 task_set_sha256 不一致: {t_hash[:12]} vs {str(m_hash)[:12]}")

    arm_dirs = {a: {"run": out_root / f"{a}-run", "official": out_root / f"{a}-official-flash"} for a in arms}
    task_ids = [t["task_id"] for t in t_objs]

    if not args.report_only:
        need_key = (not args.skip_main) or (not args.skip_official)
        if not args.dry_run and need_key and not os.environ.get(args.api_key_env):
            raise SystemExit(
                f"未检测到环境变量 {args.api_key_env}。请先在当前 PowerShell 会话设置：\n"
                f'  $env:{args.api_key_env}="你的DeepSeek密钥"\n'
                "如需先免费预检命令，请加 --dry-run。"
            )

        for a in arms:
            fk = KERNEL_MAP[a]
            run_dir = arm_dirs[a]["run"]
            off_dir = arm_dirs[a]["official"]
            do_resume = bool(args.resume and (run_dir / "run-manifest.json").is_file())
            run_cmd = build_arm_run_cmd(
                base_config=args.base_config, tasks=eff_tasks, task_manifest=eff_manifest,
                index_dir=index_dir, run_dir=run_dir, vision_page_root=vision_page_root,
                base_url=args.base_url, model=args.model, api_key_env=args.api_key_env,
                fusion_kernel=fk, content_page_cap=args.content_page_cap, resume=do_resume,
            )
            score_cmd = [
                sys.executable, str(ROOT / "scripts/eval/score_official_mmlong.py"),
                "--tasks", str(eff_tasks), "--task-manifest", str(eff_manifest),
                "--runs", str(run_dir / "runs.jsonl"), "--output-dir", str(off_dir),
                "--base-url", args.base_url, "--model", args.extractor_model,
                "--api-key-env", args.api_key_env, "--resume",
            ]
            print(f"\n=== 臂 {a}（--fusion-kernel {fk}，共 {len(t_objs)} 题） ===")
            if args.dry_run:
                print("[主跑]", subprocess.list2cmdline(run_cmd) if not args.skip_main else "（--skip-main 跳过）")
                print("[官方评分]", subprocess.list2cmdline(score_cmd) if not args.skip_official else "（--skip-official 跳过）")
                continue
            if not args.skip_main:
                subprocess.run(run_cmd, check=True, cwd=str(ROOT))
                # 主跑结束后立即扫描致命 API 错误（402 欠费 / 401 密钥错误），防止继续烧钱空跑
                rscan = _scan_run_errors(run_dir, task_ids)
                if rscan["n_turns_with_402"] > 0 or rscan["n_fatal_402_401"] > 0:
                    raise SystemExit(
                        f"\n[止损中止] 臂 {a} 检测到 {max(rscan['n_turns_with_402'], rscan['n_fatal_402_401'])} 道题出现 "
                        "HTTP 402 余额不足或 401 密钥/鉴权错误！\n"
                        "已立即停止后续官方评分与剩余臂的运行，避免产生无效结果和浪费调用。\n"
                        f"原始记录保留在：{run_dir}\n"
                        "请前往 DeepSeek 平台充值并确认余额到账后，将该目录改名备份（勿直接沿用含 402 的旧目录续跑），"
                        "再重新执行本命令即可干净重跑该臂；已正常跑完的其他臂目录不受影响。"
                    )
            if not args.skip_official:
                subprocess.run(score_cmd, check=True, cwd=str(ROOT))

    if args.dry_run:
        print(f"\n--dry-run 预检全部通过（0 API 调用）：题数 {len(t_objs)}，臂 {arms}，输出根目录 {out_root}")
        return 0

    # 生成汇总（自动合并 out_root 下所有已存在 official_scores.jsonl 的臂，支持分次补跑）
    all_arm_dirs = dict(arm_dirs)
    for a in KERNEL_MAP.keys():
        ad = {"run": out_root / f"{a}-run", "official": out_root / f"{a}-official-flash"}
        if (ad["official"] / "official_scores.jsonl").is_file():
            all_arm_dirs[a] = ad
    report, text = build_report(all_arm_dirs, task_ids)
    report["config"] = {
        "preset": args.preset, "base_config": args.base_config, "tasks": str(eff_tasks), "index": str(index_dir),
        "arms": arms, "kernels": {a: KERNEL_MAP[a] for a in arms}, "model": args.model,
    }
    (out_root / "comparison_summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_root / "comparison_report.txt").write_text(text, encoding="utf-8")
    print("\n" + text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
