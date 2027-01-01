"""陌生新题 30 题在线两臂 A/B：RRF 基线 vs exp_decay 指数核（exp_t5_d30）。

设计要点：
- 两臂共享完全相同的 v6.3 上下文管线参数、索引、任务文件与视觉开关，唯一差异为 --fusion-kernel。
- 30 题来自严格零历史新题（剔除 116/100 与早期 dev 摸过的文档），分三层：
  A 层 5 题（首轮完整页覆盖翻转全部题）、B 层 15 题（其余有金标题随机抽样）、C 层 10 题（UNA 随机抽样）。
- 报告既给各层分数变化，也按各层在 177 道严格零历史总体中的真实占比做分层加权，还原总体均分变化（无偏估计），
  避免把“页覆盖翻转富集层”当普通随机样本虚报收益。

用法（PowerShell）：
  $env:XIAORAG_LLM_API_KEY="你的key"
  $env:XIAORAG_LLM_BASE_URL="https://api.deepseek.com/v1"
  # 0 API 预检（不花一分钱）：
  .venv\\Scripts\\python.exe scripts\\eval\\run_fusion_ab30.py --dry-run
  # 正式两臂跑批 + 官方评分 + 分层加权报告（中断后加 --resume 可续跑已完成题）：
  .venv\\Scripts\\python.exe scripts\\eval\\run_fusion_ab30.py --resume
  # 只根据已有 official_scores.jsonl 离线重算报告（0 API）：
  .venv\\Scripts\\python.exe scripts\\eval\\run_fusion_ab30.py --report-only
  # 只补跑分位数线性核 quantile_linear（A）单臂（不碰已跑好的 RRF 和 exp 目录），并自动生成三方报告：
  .venv\\Scripts\\python.exe scripts\\eval\\run_fusion_ab30.py --arm qlinear --resume
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

AB_DIR = ROOT / "outputs/eval/mmlong-fusion-ab30"
SELECTION_JSON = AB_DIR / "ab30_selection.json"
V63_MANIFEST = ROOT / "outputs/eval/v63-full-exp116-v6fix-run/run-manifest.json"


def build_common_args(sel: dict, base_url: str, model: str, api_key_env: str) -> list[str]:
    frozen = json.loads(V63_MANIFEST.read_text(encoding="utf-8"))["frozen"]
    args: list[str] = [
        "--tasks", sel["tasks_path"],
        "--task-manifest", sel["manifest_path"],
        "--index", sel["index_dir"],
        "--retrieval-backend", "local_hybrid",
        "--base-url", base_url,
        "--model", model,
        "--api-key-env", api_key_env,
        "--vision-page-root", sel["vision_page_root"],
    ]
    for p in frozen["principals"]:
        args += ["--principal", str(p)]
    for q in frozen["accepted_quality_statuses"]:
        args += ["--accept-quality", str(q)]

    simple_map = {
        "rrf_k": "--rrf-k", "dense_weight": "--dense-weight", "bm25_weight": "--bm25-weight",
    }
    args += ["--rrf-k", str(frozen["retrieval_rrf_k"])]
    args += ["--dense-weight", str(frozen["retrieval_dense_weight"])]
    args += ["--bm25-weight", str(frozen["retrieval_bm25_weight"])]

    val_map = {
        "timeout": "--timeout",
        "planner_max_tokens": "--planner-max-tokens",
        "reviewer_max_tokens": "--reviewer-max-tokens",
        "answer_max_tokens": "--answer-max-tokens",
        "vision_max_crops": "--vision-max-crops",
        "vision_max_pages": "--vision-max-pages",
        "vision_cascade_mode": "--vision-cascade-mode",
        "vision_cascade_max_images": "--vision-cascade-max-images",
        "vision_cascade_max_calls": "--vision-cascade-max-calls",
        "vision_cascade_max_tokens": "--vision-cascade-max-tokens",
        "vision_cascade_unresolved": "--vision-cascade-unresolved",
        "neighbor_expansion": "--neighbor-expansion",
        "answer_context_page_delivery": "--answer-context-page-delivery",
        "answer_view_filter_mode": "--answer-view-filter-mode",
        "answer_view_filter_max_extra": "--answer-view-filter-max-extra",
        "evidence_pool_mode": "--evidence-pool-mode",
        "asset_card_max_items": "--asset-card-max-items",
        "asset_card_char_ratio": "--asset-card-char-ratio",
        "citation_repair": "--citation-repair",
        "promotion_gate": "--promotion-gate",
        "page_hint_mode": "--page-hint-mode",
        "page_direct_max_units": "--page-direct-max-units",
        "delivery_page_mode": "--delivery-page-mode",
        "review_handoff": "--review-handoff",
        "review_self_consistency_gate": "--review-self-consistency-gate",
        "ready_list_count_delivery": "--ready-list-count-delivery",
    }
    for k, flag in val_map.items():
        args += [flag, str(frozen[k])]

    args += [
        "--protect-full-scan-inventory", "on" if frozen["protect_full_scan_inventory"] else "off",
    ] if "protect_full_scan_inventory" in frozen else ["--protect-full-scan-inventory", "on"]

    for bkey, flag in (("concise_answers", "--concise-answers"), ("direct_plan", "--direct-plan"), ("vision_final_open", "--vision-final-open")):
        if frozen[bkey]:
            args.append(flag)
    if not frozen.get("response_format", True):
        args.append("--without-response-format")
    if frozen.get("disable_thinking", False):
        args.append("--disable-thinking")

    for bkey, pos_flag, neg_flag in (
        ("eval_contract_v2", "--eval-contract-v2", "--no-eval-contract-v2"),
        ("eval_contract_v3", "--eval-contract-v3", "--no-eval-contract-v3"),
    ):
        args.append(pos_flag if frozen.get(bkey) else neg_flag)

    g = frozen["guardrails"]
    args += [
        "--max-groups", str(g["max_groups"]),
        "--max-top-k", str(g["max_top_k"]),
        "--max-candidate-k", str(g["max_candidate_k"]),
        "--max-context-budget-chars", str(g["max_context_budget_chars"]),
        "--max-refill-rounds", str(g["max_refill_rounds"]),
    ]
    ch = frozen["chat"]
    args += [
        "--max-replan-rounds", str(ch["max_replan_rounds"]),
        "--max-search-calls", str(ch["max_search_calls"]),
        "--max-model-calls", str(ch["max_model_calls"]),
        "--max-model-tokens", str(ch["max_model_tokens"]),
        "--evidence-view-chars", str(ch["evidence_view_chars"]),
    ]
    # 确保枚举类增强在两臂一致关闭（纯融合归因，与离线 0/191 复现环境一致）
    args += [
        "--candidate-ledger", "off",
        "--retrieval-enumeration-boost", "off",
        "--enum-page-boost", "off",
    ]
    return args


def arm_paths(arm_key: str) -> dict[str, Path]:
    tag = f"mmlong-fusion-ab30-{arm_key}"
    out = ROOT / "outputs/eval"
    return {
        "run": out / f"{tag}-run",
        "score": out / f"{tag}-score",
        "official": out / f"{tag}-official-flash",
    }


def load_official_scores(official_dir: Path) -> dict[str, dict]:
    p = official_dir / "official_scores.jsonl"
    if not p.is_file():
        return {}
    out = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            out[r["task_id"]] = r
    return out


def load_token_usage(run_dir: Path) -> dict[str, float]:
    tokens, calls = 0, 0
    tdir = run_dir / "turns"
    if tdir.is_dir():
        for f in tdir.glob("*.json"):
            try:
                r = json.loads(f.read_text(encoding="utf-8"))["result"]
            except Exception:
                continue
            mu = r.get("model_usage") or {}
            tokens += int(mu.get("used_tokens") or 0)
            calls += int(mu.get("used_calls") or 0)
    return {"tokens": tokens, "calls": calls}


def build_report(sel: dict, scores_a: dict[str, dict], scores_b: dict[str, dict]) -> dict:
    task_ids = [json.loads(l)["task_id"] for l in Path(sel["tasks_path"]).read_text(encoding="utf-8").splitlines() if l.strip()]
    strat_of = {}
    for sname, key in (("A", "stratum_a_tids"), ("B", "stratum_b_tids"), ("C", "stratum_c_tids")):
        for tid in sel[key]:
            # sel 里存的是 task_id 还是完整 id？统一按末尾 6 位对齐
            full_tid = next(t for t in task_ids if t[-6:] == str(tid)[-6:]) if not str(tid).startswith("mmlong") else tid
            strat_of[full_tid] = sname

    pop_map = {s: sel["strata"][s]["pop"] for s in ("A", "B", "C")}
    pop_total = sel["pop_total_strict"]

    per_stratum = {}
    changes = []
    for tid in task_ids:
        ra, rb = scores_a.get(tid), scores_b.get(tid)
        if ra is None or rb is None:
            continue
        sa, sb = float(ra.get("score") or 0.0), float(rb.get("score") or 0.0)
        sname = strat_of[tid]
        per_stratum.setdefault(sname, []).append((sa, sb))
        if abs(sa - sb) > 1e-9:
            changes.append({
                "tid6": tid[-6:], "stratum": sname, "score_rrf": sa, "score_exp": sb,
                "gold": ra.get("answer"), "pred_rrf": ra.get("pred"), "pred_exp": rb.get("pred"),
                "question": next((json.loads(l)["question"] for l in Path(sel["tasks_path"]).read_text(encoding="utf-8").splitlines() if json.loads(l)["task_id"] == tid), ""),
            })

    stratum_stats = {}
    weighted_a = 0.0
    weighted_b = 0.0
    for s in ("A", "B", "C"):
        rows = per_stratum.get(s, [])
        n_pop = pop_map[s]
        n_expected_sample = int(sel["strata"][s]["n"])
        n_obs = len(rows)
        ma = sum(r[0] for r in rows) / n_obs if n_obs else 0.0
        mb = sum(r[1] for r in rows) / n_obs if n_obs else 0.0
        is_complete = n_obs == n_expected_sample
        stratum_stats[s] = {
            "n_obs": n_obs, "n_expected_sample": n_expected_sample, "n_pop": n_pop,
            "complete": is_complete,
            "mean_rrf": round(ma * 100, 4), "mean_exp": round(mb * 100, 4),
            "delta_pp": round((mb - ma) * 100, 4),
            "wins": sum(1 for a_, b_ in rows if b_ > a_ + 1e-9),
            "losses": sum(1 for a_, b_ in rows if b_ < a_ - 1e-9),
        }
        if is_complete:
            weighted_a += ma * n_pop
            weighted_b += mb * n_pop

    full_complete = all(v["complete"] for v in stratum_stats.values())
    overall = {
        "complete_for_unbiased_pop_est": full_complete,
        "weighted_mean_rrf": round(weighted_a / pop_total * 100, 4) if full_complete else None,
        "weighted_mean_exp": round(weighted_b / pop_total * 100, 4) if full_complete else None,
        "weighted_delta_pp": round((weighted_b - weighted_a) / pop_total * 100, 4) if full_complete else None,
    }
    return {
        "strata": stratum_stats, "overall_weighted_pop177": overall,
        "changed_tasks": changes,
        "usage_rrf": load_token_usage(arm_paths("rrf")["run"]),
        "usage_exp": load_token_usage(arm_paths("exp")["run"]),
    }


def _sign_test_p(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def build_three_way_report(sel: dict, scores_rrf: dict, scores_exp: dict, scores_q: dict) -> dict:
    task_ids = [json.loads(l)["task_id"] for l in Path(sel["tasks_path"]).read_text(encoding="utf-8").splitlines() if l.strip()]
    q_map = {
        json.loads(l)["task_id"]: json.loads(l).get("question", "")
        for l in Path(sel["tasks_path"]).read_text(encoding="utf-8").splitlines() if l.strip()
    }
    strat_of = {}
    for sname, key in (("A", "stratum_a_tids"), ("B", "stratum_b_tids"), ("C", "stratum_c_tids")):
        for tid in sel[key]:
            full_tid = next(t for t in task_ids if t[-6:] == str(tid)[-6:]) if not str(tid).startswith("mmlong") else tid
            strat_of[full_tid] = sname

    pop_map = {s: int(sel["strata"][s]["pop"]) for s in ("A", "B", "C")}
    pop_total = int(sel["pop_total_strict"])

    per_stratum = {}
    changed = []
    wins_r, losses_r, wins_e, losses_e = 0, 0, 0, 0
    for tid in task_ids:
        if tid not in scores_rrf or tid not in scores_exp or tid not in scores_q:
            continue
        sr = float(scores_rrf[tid].get("score") or 0.0)
        se = float(scores_exp[tid].get("score") or 0.0)
        sq = float(scores_q[tid].get("score") or 0.0)
        sname = strat_of[tid]
        per_stratum.setdefault(sname, []).append((sr, se, sq))
        wins_r += int(sq > sr + 1e-9)
        losses_r += int(sq < sr - 1e-9)
        wins_e += int(sq > se + 1e-9)
        losses_e += int(sq < se - 1e-9)
        if max(sr, se, sq) - min(sr, se, sq) > 1e-9:
            changed.append({
                "tid6": tid[-6:], "stratum": sname,
                "score_rrf": sr, "score_exp": se, "score_q": sq,
                "gold": scores_rrf[tid].get("answer") or scores_q[tid].get("answer"),
                "pred_rrf": scores_rrf[tid].get("pred"),
                "pred_exp": scores_exp[tid].get("pred"),
                "pred_q": scores_q[tid].get("pred"),
                "question": q_map.get(tid, ""),
            })

    strata_stats = {}
    weighted = {"rrf": 0.0, "exp": 0.0, "q": 0.0}
    full_complete = True
    for s in ("A", "B", "C"):
        rows = per_stratum.get(s, [])
        n_obs = len(rows)
        n_exp = int(sel["strata"][s]["n"])
        n_pop = pop_map[s]
        if n_obs != n_exp or n_obs == 0:
            full_complete = False
        mr = sum(r[0] for r in rows) / n_obs if n_obs else 0.0
        me = sum(r[1] for r in rows) / n_obs if n_obs else 0.0
        mq = sum(r[2] for r in rows) / n_obs if n_obs else 0.0
        strata_stats[s] = {
            "n_obs": n_obs, "n_expected_sample": n_exp, "n_pop": n_pop,
            "complete": (n_obs == n_exp and n_obs > 0),
            "mean_rrf": round(mr * 100, 4), "mean_exp": round(me * 100, 4), "mean_q": round(mq * 100, 4),
            "q_minus_rrf_pp": round((mq - mr) * 100, 4), "q_minus_exp_pp": round((mq - me) * 100, 4),
            "q_wins_vs_rrf": sum(1 for r in rows if r[2] > r[0] + 1e-9),
            "q_losses_vs_rrf": sum(1 for r in rows if r[2] < r[0] - 1e-9),
            "q_wins_vs_exp": sum(1 for r in rows if r[2] > r[1] + 1e-9),
            "q_losses_vs_exp": sum(1 for r in rows if r[2] < r[1] - 1e-9),
        }
        weighted["rrf"] += mr * n_pop
        weighted["exp"] += me * n_pop
        weighted["q"] += mq * n_pop

    ci = {}
    if full_complete:
        n_boot = 20000
        rng = np.random.default_rng(20261231)
        d_qr = np.zeros(n_boot)
        d_qe = np.zeros(n_boot)
        for s in ("A", "B", "C"):
            arr = np.array(per_stratum[s], dtype=np.float64)
            idx = rng.integers(0, arr.shape[0], size=(n_boot, int(sel["strata"][s]["n"])))
            d_qr += (pop_map[s] / pop_total) * (arr[idx, 2].mean(axis=1) - arr[idx, 0].mean(axis=1))
            d_qe += (pop_map[s] / pop_total) * (arr[idx, 2].mean(axis=1) - arr[idx, 1].mean(axis=1))
        for key, arr in (("q_vs_rrf_ci95_pp", d_qr * 100), ("q_vs_exp_ci95_pp", d_qe * 100)):
            lo, hi = np.percentile(arr, [2.5, 97.5])
            ci[key] = [round(float(lo), 2), round(float(hi), 2)]
            ci[key + "_pos_rate"] = round(float(np.mean(arr > 0)) * 100, 2)
        overall = {
            "complete_for_unbiased_pop_est": True,
            "weighted_rrf": round(weighted["rrf"] / pop_total * 100, 4),
            "weighted_exp": round(weighted["exp"] / pop_total * 100, 4),
            "weighted_q": round(weighted["q"] / pop_total * 100, 4),
            "weighted_q_minus_rrf_pp": round((weighted["q"] - weighted["rrf"]) / pop_total * 100, 4),
            "weighted_q_minus_exp_pp": round((weighted["q"] - weighted["exp"]) / pop_total * 100, 4),
        }
    else:
        overall = {"complete_for_unbiased_pop_est": False}

    return {
        "strata": strata_stats, "overall": overall, "bootstrap_ci": ci,
        "pairwise_sign_test": {
            "q_vs_rrf": {"wins": wins_r, "losses": losses_r, "p": round(_sign_test_p(wins_r, losses_r), 4)},
            "q_vs_exp": {"wins": wins_e, "losses": losses_e, "p": round(_sign_test_p(wins_e, losses_e), 4)},
        },
        "usage_rrf": load_token_usage(arm_paths("rrf")["run"]),
        "usage_exp": load_token_usage(arm_paths("exp")["run"]),
        "usage_q": load_token_usage(arm_paths("qlinear")["run"]),
        "changed_tasks": changed,
    }


def render_three_way_report(rep: dict) -> str:
    lines = ["=" * 96, "陌生新题 30 题在线三方对比（RRF 基线 vs exp_decay vs quantile_linear A）", "=" * 96]
    for s in ("A", "B", "C"):
        st = rep["strata"].get(s)
        if not st:
            continue
        label = {"A": "A 层(页覆盖翻转)", "B": "B 层(其余有金标)", "C": "C 层(UNA 抽样)"}[s]
        lines.append(
            f"{label} | 实评 {st['n_obs']}/{st['n_expected_sample']}（代表 {st['n_pop']} 题） | "
            f"RRF {st['mean_rrf']:.2f}% / exp {st['mean_exp']:.2f}% / A {st['mean_q']:.2f}% | "
            f"A-RRF {st['q_minus_rrf_pp']:+.2f}pp（涨{st['q_wins_vs_rrf']}/跌{st['q_losses_vs_rrf']}），"
            f"A-exp {st['q_minus_exp_pp']:+.2f}pp（涨{st['q_wins_vs_exp']}/跌{st['q_losses_vs_exp']}）"
        )
    ov = rep["overall"]
    if ov.get("complete_for_unbiased_pop_est"):
        ci = rep["bootstrap_ci"]
        lines.append(
            f"\n【分层加权还原严格零历史总体】RRF {ov['weighted_rrf']:.2f}% | exp {ov['weighted_exp']:.2f}% | A {ov['weighted_q']:.2f}%"
        )
        lines.append(
            f"  A - RRF = {ov['weighted_q_minus_rrf_pp']:+.2f}pp（95% CI {ci['q_vs_rrf_ci95_pp']}pp，bootstrap P(A>RRF)={ci['q_vs_rrf_ci95_pp_pos_rate']:.1f}%）"
        )
        lines.append(
            f"  A - exp = {ov['weighted_q_minus_exp_pp']:+.2f}pp（95% CI {ci['q_vs_exp_ci95_pp']}pp，bootstrap P(A>exp)={ci['q_vs_exp_ci95_pp_pos_rate']:.1f}%）"
        )
    else:
        lines.append("\n【提示】三层尚未满员（或未对齐），暂不输出分层加权总体估计；可用 --resume 补跑。")

    st = rep["pairwise_sign_test"]
    lines.append(
        f"\n精确符号检验：A vs RRF 涨 {st['q_vs_rrf']['wins']}/跌 {st['q_vs_rrf']['losses']}（p={st['q_vs_rrf']['p']}）；"
        f"A vs exp 涨 {st['q_vs_exp']['wins']}/跌 {st['q_vs_exp']['losses']}（p={st['q_vs_exp']['p']}）"
    )
    u = rep
    lines.append(
        f"Token 消耗（不含官方评分器）：RRF {u['usage_rrf']['calls']}次/{u['usage_rrf']['tokens']:,} | "
        f"exp {u['usage_exp']['calls']}次/{u['usage_exp']['tokens']:,} | A {u['usage_q']['calls']}次/{u['usage_q']['tokens']:,}"
    )
    lines.append("\n三方存在分数差异的题目明细：")
    if not rep["changed_tasks"]:
        lines.append("  （所有已评分题分数完全一致）")
    for c in rep["changed_tasks"]:
        lines.append(
            f"  [{c['stratum']}] {c['tid6']} | 分 RRF={c['score_rrf']:.2f} exp={c['score_exp']:.2f} A={c['score_q']:.2f} | "
            f"金标={str(c['gold'])[:35]} | RRF答={str(c['pred_rrf'])[:28]} | exp答={str(c['pred_exp'])[:28]} | A答={str(c['pred_q'])[:28]}"
        )
    lines.append("\n注：30 题为抽样估计，标准误不为 0；正式结论应以全量封存陌生题集的同题配对结果为准。")
    return "\n".join(lines)


def render_report(rep: dict) -> str:
    lines = ["=" * 86, "陌生新题 30 题在线 A/B（RRF 基线 vs exp_decay exp_t5_d30）", "=" * 86]
    for s in ("A", "B", "C"):
        st = rep["strata"].get(s)
        if not st:
            continue
        label = {"A": "A 层：首轮完整页覆盖翻转题（富集层）", "B": "B 层：其余有金标题随机样本", "C": "C 层：UNA 不可回答随机样本"}[s]
        lines.append(
            f"{label} | 实评 {st['n_obs']}/{st['n_expected_sample']}（代表总体 {st['n_pop']} 题） | RRF {st['mean_rrf']:.2f}% → exp {st['mean_exp']:.2f}% "
            f"(Δ {st['delta_pp']:+.2f}pp) | 涨 {st['wins']} / 跌 {st['losses']}"
        )
    ov = rep["overall_weighted_pop177"]
    if ov["complete_for_unbiased_pop_est"]:
        lines.append(
            f"\n【分层加权还原 177 题严格零历史总体】RRF {ov['weighted_mean_rrf']:.2f}% → exp {ov['weighted_mean_exp']:.2f}% "
            f"→ 总体均分净变化 {ov['weighted_delta_pp']:+.2f}pp（无偏估计）"
        )
    else:
        lines.append("\n【提示】尚有三层未满员，暂不输出总体加权无偏估计（可用 --resume 补跑后续跑）。")

    lines.append("\n两臂有分数差异的题目明细：")
    if not rep["changed_tasks"]:
        lines.append("  （所有已评分题分数完全一致）")
    for c in rep["changed_tasks"]:
        lines.append(f"  [{c['stratum']}] {c['tid6']}: {c['score_rrf']:.2f} → {c['score_exp']:.2f} | 金标={str(c['gold'])[:40]} | RRF答={str(c['pred_rrf'])[:40]} | exp答={str(c['pred_exp'])[:40]}")

    lines.append(f"\n模型调用消耗（不含官方抽取器）: RRF {rep['usage_rrf']['calls']} 次 / {rep['usage_rrf']['tokens']:,} tokens；exp {rep['usage_exp']['calls']} 次 / {rep['usage_exp']['tokens']:,} tokens")
    lines.append("注：分层加权估计仅为 30 题抽样对 177 题总体的统计估计，标准误不为 0；结论应结合 Stratum A 的具体转化明细一起判读。")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", default=os.environ.get("XIAORAG_LLM_BASE_URL", "https://api.deepseek.com/v1"))
    ap.add_argument("--model", default=os.environ.get("XIAORAG_LLM_MODEL", "deepseek-flash"))
    ap.add_argument("--extractor-model", default="deepseek-flash")
    ap.add_argument("--api-key-env", default="XIAORAG_LLM_API_KEY")
    ap.add_argument("--arm", choices=("both", "rrf", "exp", "qlinear"), default="both",
                        help="both 为原 RRF+exp 两臂；qlinear 只跑分位数线性核 A 单臂（输出到独立 qlinear 目录）")
    ap.add_argument("--resume", action="store_true", help="续跑已部分完成的 run 目录（按 frozen 严格匹配）")
    ap.add_argument("--skip-main", action="store_true", help="跳过主跑，只重跑官方评分与报告")
    ap.add_argument("--skip-official", action="store_true")
    ap.add_argument("--report-only", action="store_true", help="0 API：只读取已有 official_scores.jsonl 输出报告")
    ap.add_argument("--dry-run", action="store_true", help="0 API：只做路径/参数检查并打印将执行的命令")
    args = ap.parse_args()

    sel = json.loads(SELECTION_JSON.read_text(encoding="utf-8"))
    common = build_common_args(sel, args.base_url, args.model, args.api_key_env)

    # 0 API 路径自检
    required_files = [
        Path(sel["tasks_path"]), Path(sel["manifest_path"]),
        Path(sel["index_dir"]) / "embeddings.npy", Path(sel["index_dir"]) / "bm25-index.json",
    ]
    for p in required_files:
        if not p.is_file():
            raise SystemExit(f"缺少必要文件: {p}")
    if not Path(sel["vision_page_root"]).is_dir():
        raise SystemExit(f"vision_page_root 不存在: {sel['vision_page_root']}")

    arms_to_run = ["rrf", "exp"] if args.arm == "both" else [args.arm]
    fk_by_arm = {"rrf": "rrf", "exp": "exp_decay", "qlinear": "quantile_linear"}
    for arm in arms_to_run:
        paths = arm_paths(arm)
        fk = fk_by_arm[arm]
        # run_xiaorag.py 的 --resume 要求 run-manifest.json 已存在；首次运行自动忽略 --resume，续跑自动带上
        resume_flags = ["--resume"] if (args.resume and (paths["run"] / "run-manifest.json").is_file()) else []
        run_cmd = [
            sys.executable, str(ROOT / "scripts/eval/run_xiaorag.py"),
            *common, "--output-dir", str(paths["run"]), "--fusion-kernel", fk,
        ] + resume_flags
        score_cmd = [
            sys.executable, str(ROOT / "scripts/eval/score_official_mmlong.py"),
            "--tasks", sel["tasks_path"], "--task-manifest", sel["manifest_path"],
            "--runs", str(paths["run"] / "runs.jsonl"),
            "--output-dir", str(paths["official"]),
            "--base-url", args.base_url, "--model", args.extractor_model,
            "--api-key-env", args.api_key_env, "--resume",
        ]
        print(f"\n=== 臂 {arm}（--fusion-kernel {fk}） ===")
        if args.dry_run:
            print("[主跑]", subprocess.list2cmdline(run_cmd))
            print("[官方评分]", subprocess.list2cmdline(score_cmd))
            continue
        if not args.report_only:
            if not args.skip_main:
                subprocess.run(run_cmd, check=True, cwd=str(ROOT))
            if not args.skip_official:
                subprocess.run(score_cmd, check=True, cwd=str(ROOT))

    if args.dry_run:
        # 用假数据自测报告渲染函数是否正常
        dummy_a = {f"t{i}": {"score": 1.0, "answer": "x", "pred": "x"} for i in range(30)}
        dummy_b = dict(dummy_a)
        _ = build_report(sel, dummy_a, dummy_b)
        dummy_q = {f"t{i}": {"score": (1.0 if i % 3 else 0.0), "answer": "x", "pred": "x"} for i in range(30)}
        dummy_t = {f"t{i}": {"score": (0.5 if i % 5 == 0 else 1.0), "answer": "x", "pred": "x"} for i in range(30)}
        # dry-run 自测三方统计时用临时 key 映射到真实 task_id 格式
        real_tids = [json.loads(l)["task_id"] for l in Path(sel["tasks_path"]).read_text(encoding="utf-8").splitlines() if l.strip()][:30]
        mk = lambda src: {real_tids[i]: src[f"t{i}"] for i in range(30)}
        rep3_dummy = build_three_way_report(sel, mk(dummy_a), mk(dummy_t), mk(dummy_q))
        _ = render_three_way_report(rep3_dummy)
        print("\n--dry-run 完成：0 API 调用，所有路径、命令参数与三方报告统计函数已验证通过。")
        return 0

    scores_a = load_official_scores(arm_paths("rrf")["official"])
    scores_b = load_official_scores(arm_paths("exp")["official"])
    if scores_a and scores_b:
        rep = build_report(sel, scores_a, scores_b)
        text = render_report(rep)
        print("\n" + text, flush=True)
        (AB_DIR / "comparison_summary.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
        (AB_DIR / "comparison_report.txt").write_text(text + "\n", encoding="utf-8")

    scores_q = load_official_scores(arm_paths("qlinear")["official"])
    if scores_q and scores_a and scores_b:
        rep3 = build_three_way_report(sel, scores_a, scores_b, scores_q)
        text3 = render_three_way_report(rep3)
        print("\n" + text3, flush=True)
        (AB_DIR / "comparison_3way_summary.json").write_text(json.dumps(rep3, ensure_ascii=False, indent=2), encoding="utf-8")
        (AB_DIR / "comparison_3way_report.txt").write_text(text3 + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
