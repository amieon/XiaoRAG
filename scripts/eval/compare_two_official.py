"""0 API 离线对比任意两份官方评分 official_scores.jsonl（按 task_id 配对，仅统计双方 status=scored 的题）。

用法示例：
  python scripts/eval/compare_two_official.py \
      --base-a outputs/eval/qlinear-main-new100/qlinear-official-flash/official_scores.jsonl \
      --base-b outputs/eval/qlinear-main-new100-cap1/ql-cap1-official/official_scores.jsonl
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def load_scores(path: Path) -> dict[str, dict]:
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            rows[str(r["task_id"])] = r
    return rows


def sign_test_p(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n))


def bootstrap_ci(a_vals: list[float], b_vals: list[float], n_boot: int = 10000, seed: int = 20270101) -> tuple[list[float], float]:
    import numpy as np
    a = np.asarray(a_vals, dtype=float)
    b = np.asarray(b_vals, dtype=float)
    d = a - b
    if len(d) == 0:
        return [0.0, 0.0], 0.0
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    for st in range(0, n_boot, 1000):
        sz = min(1000, n_boot - st)
        idx = rng.integers(0, len(d), size=(sz, len(d)))
        means[st:st + sz] = d[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    p_pos = float(np.mean(means > 0))
    return [float(lo * 100), float(hi * 100)], p_pos


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-a", type=Path, required=True, help="基线臂 official_scores.jsonl（A）")
    ap.add_argument("--base-b", type=Path, required=True, help="对比臂 official_scores.jsonl（B）")
    ap.add_argument("--label-a", default="A", help="基线臂显示名")
    ap.add_argument("--label-b", default="B", help="对比臂显示名")
    args = ap.parse_args()

    a_map, b_map = load_scores(args.base_a), load_scores(args.base_b)
    common = sorted(t for t in (set(a_map) & set(b_map)) if a_map[t].get("status") == "scored" and b_map[t].get("status") == "scored")
    skipped = sorted((set(a_map) | set(b_map)) - set(common))
    if not common:
        raise SystemExit("两份文件中没有任何双方均 status=scored 的共同题目，无法配对比较。")

    av = [float(a_map[t]["score"] or 0.0) for t in common]
    bv = [float(b_map[t]["score"] or 0.0) for t in common]
    wins = sum(1 for x, y in zip(av, bv) if y > x + 1e-9)
    losses = sum(1 for x, y in zip(av, bv) if y < x - 1e-9)
    ties = len(common) - wins - losses
    ma, mb = sum(av) / len(av) * 100, sum(bv) / len(bv) * 100
    ci, p_pos = bootstrap_ci(bv, av)

    lines = [
        "# 官方分数配对对比（0 API 离线计算）",
        "",
        f"- 基线 A：`{args.base_a}`",
        f"- 对比 B：`{args.base_b}`",
        f"- 双方均成功评分（scored）的共同题数：**{len(common)}**" + (f"（另有 {len(skipped)} 题未参与配对，已排除）" if skipped else ""),
        "",
        f"| 臂 | 共同题均分 % |",
        "|---|---:|",
        f"| {args.label_a} | {ma:.4f} |",
        f"| {args.label_b} | {mb:.4f} |",
        "",
        f"- **均分变化（B − A）**：**{mb - ma:+.4f}pp**，配对 Bootstrap 95% CI **[{ci[0]:+.2f}, {ci[1]:+.2f}]pp**，P(B > A) = {p_pos * 100:.1f}%",
        f"- **逐题胜负（{args.label_b} vs {args.label_a}）**：胜 {wins} / 负 {losses} / 平 {ties}，符号检验精确 p = {sign_test_p(wins, losses):.4f}",
        "",
        "## 分数发生变化的题目明细",
        "",
        "| task_id | 格式 | A 得分 | B 得分 | 差值 | A 提取答案 | B 提取答案 | 金标 |",
        "|---|---|---:|---:|---:|---|---|---|",
    ]
    for t, x, y in zip(common, av, bv):
        if abs(x - y) < 1e-9:
            continue
        ra, rb = a_map[t], b_map[t]
        pa = str(ra.get("pred"))[:60].replace("|", "/").replace("\n", " ")
        pb = str(rb.get("pred"))[:60].replace("|", "/").replace("\n", " ")
        gold = str(ra.get("answer"))[:50].replace("|", "/").replace("\n", " ")
        lines.append(f"| {t} | {ra.get('answer_format')} | {x:.3f} | {y:.3f} | {y - x:+.3f} | {pa} | {pb} | {gold} |")

    text = "\n".join(lines) + "\n"
    out_path = args.base_b.parent / f"pairwise_vs_{args.label_a}.md"
    out_path.write_text(text, encoding="utf-8")
    print(text)
    print(f"[已保存到] {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
