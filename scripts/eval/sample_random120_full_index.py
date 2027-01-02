"""从 MMLongBench-Doc 全量题库随机抽取 120 题（适配终版 114 篇完整索引与原图目录，0 API 纯本地）。

特点：
- 用官方适配器 adapt_mmlongbench_doc 直接从 samples.json 全量转换 eval-task.v1（不手工拼装字段）；
- 只从「终版 114 篇索引中存在检索单元 且 ready_parsed 中存在受管原图页目录」的题目池里随机抽取，
  保证抽中的每一道题都能直接用现成索引与视觉目录运行，无需重新离线建索引；
- 不刻意排除老 116 题或 new100（按用户要求随机抽样、覆盖更多文档），固定随机种子可复现；
- 输出独立目录（tasks.jsonl / manifest.json / documents.jsonl / sampling-report.json），可直接喂给
  run_xiaorag.py --task-manifest。

用法：
  ./.venv/Scripts/python.exe scripts/eval/sample_random120_full_index.py
  ./.venv/Scripts/python.exe scripts/eval/sample_random120_full_index.py --seed 20270102 --count 120
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from evaluation.adapters.mmlongbench_doc import adapt_mmlongbench_doc  # noqa: E402
from evaluation.io import canonical_json, jsonl_bytes  # noqa: E402
from evaluation.tasks import validate_eval_tasks  # noqa: E402
from online.vision import _page_roots  # noqa: E402


DEFAULT_SAMPLES = ROOT / "datasets/MMLongBench-Doc/data/samples.json"
DEFAULT_DOCS_ROOT = ROOT / "var/mmlong-full-offline/source_pdfs"
FINAL_INDEX_META = ROOT / "var/mmlong-full-offline/FINAL_COMPLETE_INDEX.json"
FINAL_PAGE_ROOT = ROOT / "var/mmlong-full-offline/ready_parsed"


def index_document_ids(index_dir: Path) -> set[str]:
    ids: set[str] = set()
    with (index_dir / "units.jsonl").open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                doc_id = json.loads(line).get("document_id")
                if isinstance(doc_id, str) and doc_id:
                    ids.add(doc_id)
    return ids


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=20270102)
    ap.add_argument("--count", type=int, default=120)
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args()

    idx_meta = json.loads(FINAL_INDEX_META.read_text(encoding="utf-8"))
    index_dir = Path(idx_meta["index_dir"])
    if not index_dir.is_dir():
        raise SystemExit(f"终版索引目录不存在：{index_dir}")
    if not FINAL_PAGE_ROOT.is_dir():
        raise SystemExit(f"原图页目录不存在：{FINAL_PAGE_ROOT}")

    out_dir = (args.out_dir or (ROOT / "outputs/eval" / f"random{args.count}-seed{args.seed}")).resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"输出目录非空，为避免覆盖请换 --out-dir 或先清理：{out_dir}")

    print("1) 转换终版 114 篇索引覆盖文档的全部任务 → eval-task.v1（纯本地）...")
    samples_raw = json.loads(DEFAULT_SAMPLES.read_text(encoding="utf-8"))
    upstream_doc_ids = {r.get("doc_id") for r in samples_raw if isinstance(r, dict)}
    available_pdfs = {p.name for p in DEFAULT_DOCS_ROOT.iterdir() if p.is_file() and p.suffix.lower() == ".pdf"}
    selected_doc_ids = sorted(available_pdfs & upstream_doc_ids)
    all_tasks, all_manifest = adapt_mmlongbench_doc(
        DEFAULT_SAMPLES, DEFAULT_DOCS_ROOT,
        selected_doc_ids=selected_doc_ids,
        page_index_base=1, invalid_evidence_policy="mark_unavailable",
    )
    all_tasks = validate_eval_tasks(all_tasks)
    print(f"   覆盖可用文档的任务数 = {len(all_tasks)}，文档数 = {len(all_manifest['documents'])}")

    idx_doc_ids = index_document_ids(index_dir)
    page_map = _page_roots(FINAL_PAGE_ROOT)
    page_doc_ids = set(page_map.keys())
    runnable_doc_ids = idx_doc_ids & page_doc_ids
    print(f"   终版索引文档数 = {len(idx_doc_ids)}，原图页目录文档数 = {len(page_doc_ids)}，交集可用文档数 = {len(runnable_doc_ids)}")

    # 只要题目涉及的全部 document_id 都在可运行集合内即可
    pool = []
    for t in all_tasks:
        t_docs = [d["document_id"] for d in (t.get("documents") or []) if isinstance(d, dict) and d.get("document_id")]
        if t_docs and all(did in runnable_doc_ids for did in t_docs):
            pool.append(t)
    print(f"   可运行抽样题池题数 = {len(pool)}")
    if len(pool) < args.count:
        raise SystemExit(f"可运行题池仅 {len(pool)} 题，不足 {args.count}")

    rng = random.Random(args.seed)
    sub = rng.sample(pool, args.count)
    sub = validate_eval_tasks(sub)

    # 构造该子集专属 manifest（沿用全量 manifest 元数据，仅更新数量、文档列表与哈希）
    sub_doc_ids = sorted({d["document_id"] for t in sub for d in t["documents"]})
    docs_by_id = {d["document_id"]: d for d in all_manifest["documents"]}
    sub_docs = [docs_by_id[did] for did in sub_doc_ids if did in docs_by_id]
    if len(sub_docs) != len(sub_doc_ids):
        raise SystemExit("子集部分文档未在全量 manifest.documents 中找到")

    man = deepcopy(all_manifest)
    man["task_count"] = len(sub)
    man["document_count"] = len(sub_docs)
    man["documents"] = sub_docs
    man["task_set_sha256"] = hashlib.sha256(jsonl_bytes(sub)).hexdigest()
    man["documents_sha256"] = hashlib.sha256(canonical_json(sub_docs).encode("utf-8")).hexdigest()
    man["selection_rule"] = (
        f"uniform random sample without replacement over tasks whose document_ids are all present "
        f"in final 114-doc index and ready_parsed page roots; seed={args.seed}; size={args.count}"
    )

    # 硬断言：索引检索单元与原图目录全部可用
    missing_in_index = [did for did in sub_doc_ids if did not in idx_doc_ids]
    missing_in_pages = [did for did in sub_doc_ids if did not in page_doc_ids]
    assert not missing_in_index, f"以下文档不在索引中：{missing_in_index}"
    assert not missing_in_pages, f"以下文档缺原图目录：{missing_in_pages}"
    assert len({t["task_id"] for t in sub}) == len(sub), "task_id 存在重复"

    # 与历史已知子集的重合情况统计（仅作信息记录）
    hist116_tasks = [json.loads(l) for l in (ROOT / "outputs/eval/mmlong-exp-116/tasks.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    hist116_ids = {t["task_id"] for t in hist116_tasks}
    hist116_doc_ids = {d["document_id"] for t in hist116_tasks for d in t["documents"]}
    new100_tasks = [json.loads(l) for l in (ROOT / "outputs/eval/mmlong-new100-unseen/tasks.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    new100_ids = {t["task_id"] for t in new100_tasks}

    overlap_116 = sum(1 for t in sub if t["task_id"] in hist116_ids)
    overlap_new100 = sum(1 for t in sub if t["task_id"] in new100_ids)
    overlap_116_docs = sum(1 for did in sub_doc_ids if did in hist116_doc_ids)

    fmt_dist = Counter(str((t.get("answer_spec") or {}).get("type") or "?") for t in sub)
    una_count = int(fmt_dist.get("unanswerable", 0))

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "tasks.jsonl").write_bytes(jsonl_bytes(sub))
    (out_dir / "documents.jsonl").write_bytes(jsonl_bytes(sub_docs))
    (out_dir / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=2), encoding="utf-8")
    report = {
        "seed": args.seed,
        "sample_size": len(sub),
        "pool_size": len(pool),
        "full_task_count": len(all_tasks),
        "index_dir": str(index_dir),
        "vision_page_root": str(FINAL_PAGE_ROOT.resolve()),
        "document_count_in_sample": len(sub_doc_ids),
        "unanswerable_count": una_count,
        "overlap_with_old116_tasks": overlap_116,
        "overlap_with_new100_tasks": overlap_new100,
        "sample_docs_also_in_old116_9docs": overlap_116_docs,
        "answer_format_distribution": dict(fmt_dist),
        "task_set_sha256": man["task_set_sha256"],
        "document_ids": sub_doc_ids,
    }
    (out_dir / "sampling-report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== 随机抽样完成（0 API） ===")
    print(f"输出目录: {out_dir}")
    print(f"抽中题数: {len(sub)}，覆盖不同文档数: {len(sub_doc_ids)} 篇")
    print(f"与老 116 题重合题数: {overlap_116}；与 new100 重合题数: {overlap_new100}；覆盖老 116 那 9 篇文档中的 {overlap_116_docs} 篇")
    print(f"金标 unanswerable（不可回答）题数: {una_count}（占 {una_count/len(sub)*100:.1f}%）")
    print(f"答案格式分布: {dict(fmt_dist)}")
    print("全部文档硬断言通过：100% 在终版 114 索引中有检索单元，且在 ready_parsed 中有原图页目录。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
