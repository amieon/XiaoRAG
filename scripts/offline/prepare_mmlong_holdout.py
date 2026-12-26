#!/usr/bin/env python3
"""MMLongBench-Doc 留出测试集 Holdout-100 离线构建（跨文档零重叠，0 在线 LLM API）。

设计目的：exp-116 的 116 题已在其 9 篇文档上做多轮迭代，存在题级过拟合风险。
本脚本从数据集中排除所有历史评测（outputs/eval 与 var 下已解析/已导入清单）出现过的
source_name（共 14 篇），按固定随机种子从未用过的文档中选出若干篇、恰好 100 题、
UNA 比例贴近全库自然分布（约 20%）且覆盖 >=6 个文档大类的子集，在独立目录中：
  1) 将选中的 PDF 硬链接（失败回退复制）到固定目录 var/mmlong-holdout100/source_pdfs；
     解析与任务导入都以该目录为源路径，保证 document_key_for_source 完全一致；
  2) 用独立 OCR 环境 .venv-ocr 跑本地 Paddle 解析（0 API，GPU 约 25~35 分钟）；
  3) 用 .venv 依次跑 native 标题分类 -> chapter_tree 切块 -> bge-m3 向量导出与资产清单
     -> 印刷页码偏移推导 -> 本地稠密+BM25 索引构建（索引只含这 12 篇新文档）；
  4) 用 adapt_mmlongbench_doc 从同一 source_pdfs 目录导入 100 题评测任务并写出 manifest；
  5) 执行硬断言：任务数=100、新文档数=12、与历史文档/题目零重叠、任务 document_id 集合
     == 解析 document.json document_id 集合 == 索引 units.jsonl document_id 集合，
     且 vision._page_roots 能为全部 12 篇文档定位整页图片目录。

用法（在仓库根目录，0 API）：
  # 先空跑检查计划与抽样结果（秒级，不解析不建索引）
  .venv/Scripts/python.exe scripts/offline/prepare_mmlong_holdout.py --dry-run
  # 完整离线构建（内部自动调用 .venv-ocr 做解析，其余步骤用当前 .venv）
  .venv/Scripts/python.exe scripts/offline/prepare_mmlong_holdout.py
  # 若解析已跑完，只重做切块/索引/任务
  .venv/Scripts/python.exe scripts/offline/prepare_mmlong_holdout.py --skip-parse
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
from typing import Any, Iterable, Mapping

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from document_identity import document_key_for_source  # noqa: E402

SEED = 20261227
TARGET_QUESTIONS = 100
MAX_DOC_PAGES = 60
MIN_DOC_QUESTIONS = 3
MAX_TOTAL_PAGES = 340
MIN_UNA = 16
MAX_UNA = 25
TARGET_UNA = 21
MIN_COARSE_TYPES = 6
TRIALS = 20000

DEFAULT_SAMPLES = Path("datasets/MMLongBench-Doc/data/samples.json")
DEFAULT_PDF_DIR = Path("datasets/MMLongBench-Doc/data/documents")
DEFAULT_WORK = Path("var/mmlong-holdout100")
DEFAULT_TASK_OUT = Path("outputs/eval/mmlong-holdout100")
DEFAULT_SELECTION_COPY = Path("outputs/eval/mmlong-holdout100-selection.json")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def coarse_doc_type(value: Any) -> str:
    return str(value or "Unknown").split("/")[0].strip()


def collect_historical_doc_ids(*roots: Path) -> set[str]:
    """收集历史评测 manifest、任务文档和已解析文档清单里出现过的上游 PDF 文件名。"""
    found: set[str] = set()
    for root in roots:
        if not root.is_dir():
            continue
        for p in root.rglob("manifest.json"):
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
            except (OSError, UnicodeError, json.JSONDecodeError):
                continue
            if not isinstance(data, dict):
                continue
            for key in ("source_name", "upstream_document_id"):
                val = data.get(key)
                if isinstance(val, str) and val.endswith(".pdf"):
                    found.add(val)
            docs = data.get("documents")
            if isinstance(docs, list):
                for item in docs:
                    if isinstance(item, str) and item.endswith(".pdf"):
                        found.add(item)
                    elif isinstance(item, dict):
                        for key in ("source_name", "doc_id", "upstream_document_id"):
                            val = item.get(key)
                            if isinstance(val, str) and val.endswith(".pdf"):
                                found.add(val)
        for p in root.rglob("tasks.jsonl"):
            try:
                lines = p.read_text(encoding="utf-8").splitlines()
            except (OSError, UnicodeError):
                continue
            for line in lines:
                if not line.strip():
                    continue
                try:
                    task = json.loads(line)
                except json.JSONDecodeError:
                    continue
                sm = task.get("source_metadata") or {}
                val = sm.get("upstream_document_id")
                if isinstance(val, str) and val.endswith(".pdf"):
                    found.add(val)
    return found


def load_pdf_page_count(pdf_path: Path) -> int:
    import pymupdf
    with pymupdf.open(pdf_path) as doc:
        return int(doc.page_count)


def compute_holdout_selection(
    samples: list[Mapping[str, Any]], page_counts: Mapping[str, int],
    excluded_doc_ids: Iterable[str], *, seed: int = SEED,
    target_questions: int = TARGET_QUESTIONS,
) -> dict[str, Any]:
    """纯函数：固定种子确定性选出满足约束的文档子集，不写文件、不读盘。"""
    excluded = set(excluded_doc_ids)
    by_doc: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in samples:
        by_doc[str(row["doc_id"])].append(row)

    info: dict[str, dict[str, Any]] = {}
    for doc_id in sorted(by_doc):
        if doc_id in excluded or doc_id not in page_counts:
            continue
        rows = by_doc[doc_id]
        npages = page_counts[doc_id]
        if npages > MAX_DOC_PAGES or len(rows) < MIN_DOC_QUESTIONS:
            continue
        una = sum(1 for r in rows if r["answer_format"] == "None")
        info[doc_id] = {
            "doc_id": doc_id,
            "pages": npages,
            "question_count": len(rows),
            "unanswerable_count": una,
            "coarse_doc_type": Counter(coarse_doc_type(r.get("doc_type")) for r in rows).most_common(1)[0][0],
            "doc_type_counts": dict(sorted(Counter(str(r.get("doc_type")) for r in rows).items())),
            "answer_format_counts": dict(sorted(Counter(str(r.get("answer_format")) for r in rows).items())),
        }

    names = sorted(info)
    rng = random.Random(seed)
    best_key: tuple | None = None
    best_picked: tuple[str, ...] | None = None
    valid_count = 0
    for _ in range(TRIALS):
        k = rng.choice((10, 11, 12))
        if k > len(names):
            continue
        picked = tuple(sorted(rng.sample(names, k)))
        nq = sum(info[d]["question_count"] for d in picked)
        if nq != target_questions:
            continue
        npages = sum(info[d]["pages"] for d in picked)
        if npages > MAX_TOTAL_PAGES:
            continue
        una = sum(info[d]["unanswerable_count"] for d in picked)
        if not (MIN_UNA <= una <= MAX_UNA):
            continue
        dt = len({info[d]["coarse_doc_type"] for d in picked})
        if dt < MIN_COARSE_TYPES:
            continue
        valid_count += 1
        digest = hashlib.sha256("|".join(picked).encode("utf-8")).hexdigest()
        key = (-dt, abs(una - TARGET_UNA), npages, digest)
        if best_key is None or key < best_key:
            best_key = key
            best_picked = picked

    if best_picked is None:
        raise ValueError(
            f"no_valid_holdout_selection_found: valid_trials={valid_count}, candidates={len(names)}"
        )

    doc_entries = []
    fmt_total: Counter[str] = Counter()
    dtype_total: Counter[str] = Counter()
    for d in best_picked:
        doc_entries.append(info[d])
        fmt_total.update(info[d]["answer_format_counts"])
        dtype_total[info[d]["coarse_doc_type"]] += 1

    return {
        "schema_version": "mmlong-holdout-selection.v1",
        "seed": seed,
        "rule": {
            "excluded_all_historical_documents": True,
            "max_doc_pages": MAX_DOC_PAGES,
            "min_doc_questions": MIN_DOC_QUESTIONS,
            "target_questions": target_questions,
            "doc_count_range": [10, 12],
            "max_total_pages": MAX_TOTAL_PAGES,
            "unanswerable_range": [MIN_UNA, MAX_UNA],
            "min_coarse_doc_types": MIN_COARSE_TYPES,
            "trials": TRIALS,
            "objective": "maximize (-coarse_doc_type_count, abs(una - 21), total_pages, sha256(sorted_doc_ids))",
        },
        "excluded_doc_ids": sorted(excluded),
        "doc_ids": list(best_picked),
        "documents": doc_entries,
        "totals": {
            "document_count": len(doc_entries),
            "question_count": sum(info[d]["question_count"] for d in best_picked),
            "page_count": sum(info[d]["pages"] for d in best_picked),
            "unanswerable_count": sum(info[d]["unanswerable_count"] for d in best_picked),
            "coarse_doc_type_count": len(dtype_total),
            "answer_format_counts": dict(sorted(fmt_total.items())),
            "coarse_doc_type_counts": dict(sorted(dtype_total.items())),
        },
    }


def link_source_pdfs(
    doc_ids: Iterable[str], source_dir: Path, target_dir: Path, *,
    expected_sha256: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """在固定 target_dir 中建立 PDF 硬链接（回退复制），返回 source_name -> 绝对路径字符串。"""
    target_dir.mkdir(parents=True, exist_ok=True)
    result: dict[str, str] = {}
    for doc_id in doc_ids:
        src = (source_dir / doc_id).resolve()
        if not src.is_file():
            raise FileNotFoundError(f"source_pdf_missing:{src}")
        dst = target_dir / doc_id
        if dst.exists():
            if dst.stat().st_size != src.stat().st_size:
                raise ValueError(f"target_pdf_size_mismatch:{dst}")
        else:
            try:
                os.link(src, dst)
            except OSError:
                shutil.copy2(src, dst)
        if expected_sha256 and doc_id in expected_sha256:
            actual = sha256_file(dst)
            if actual != expected_sha256[doc_id]:
                raise ValueError(f"source_pdf_sha256_mismatch:{doc_id}:{actual}")
        result[doc_id] = str(dst.resolve())
    return result


def _run_cmd(cmd: list[str], *, label: str, dry_run: bool) -> None:
    printable = " ".join(f'"{c}"' if any(ch in c for ch in " \t") else c for c in cmd)
    print(f"\n[{label}]\n{printable}", flush=True)
    if not dry_run:
        subprocess.run(cmd, cwd=str(ROOT), check=True)


def _archive_partial_dir(path: Path, *, label: str) -> None:
    """非空但未完成产物不删除，改名归档为 *.partial-时间戳，保证重跑可在干净目录自愈启动。"""
    from datetime import datetime
    if path.exists() and any(path.iterdir()):
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        archived = path.with_name(f"{path.name}.partial-{stamp}")
        path.rename(archived)
        print(f"[{label}] 检测到未完成的旧产物，已非破坏性归档至：{archived}", flush=True)


def _parsed_document_jsons(parsed_root: Path) -> dict[str, Path]:
    out: dict[str, Path] = {}
    docs_dir = parsed_root / "documents"
    if not docs_dir.is_dir():
        return out
    for p in sorted(docs_dir.rglob("document.json")):
        if p.is_file():
            data = json.loads(p.read_text(encoding="utf-8"))
            did = str(data.get("document_id") or "")
            if did:
                out[did] = p
    return out


def _normalized_question(text: str) -> str:
    return re.sub(r"\W+", " ", text.lower()).strip()


def verify_holdout_consistency(
    *, tasks: list[dict[str, Any]], selection: Mapping[str, Any],
    expected_doc_ids: set[str],
    parsed_root: Path, index_dir: Path, vision_page_root: Path,
    historical_doc_ids: set[str], historical_questions: set[str],
) -> dict[str, Any]:
    """跨任务/解析/索引/页图目录的四向一致性硬断言；返回核验摘要。"""
    from online.vision import _page_roots

    doc_ids = list(selection["doc_ids"])
    if set(doc_ids) & set(historical_doc_ids):
        raise ValueError(f"holdout_doc_overlap_with_history:{set(doc_ids) & set(historical_doc_ids)}")

    task_doc_ids = {doc["document_id"] for t in tasks for doc in t.get("documents") or []}
    task_upstream = {
        (t.get("source_metadata") or {}).get("upstream_document_id") for t in tasks
    }
    task_qnorm = {_normalized_question(str(t.get("question") or "")) for t in tasks}
    parsed_doc_ids = set(_parsed_document_jsons(parsed_root))

    units_path = index_dir / "units.jsonl"
    if not units_path.is_file():
        raise ValueError(f"index_units_missing:{units_path}")
    index_doc_ids = set()
    with units_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                index_doc_ids.add(str(json.loads(line).get("document_id")))

    problems: list[str] = []
    if len(tasks) != selection["totals"]["question_count"]:
        problems.append(f"task_count={len(tasks)} expected={selection['totals']['question_count']}")
    if task_upstream != set(doc_ids):
        problems.append(f"task_upstream_mismatch:{task_upstream ^ set(doc_ids)}")
    if len(task_doc_ids) != len(doc_ids):
        problems.append(f"task_document_count={len(task_doc_ids)} expected={len(doc_ids)}")
    if task_doc_ids != expected_doc_ids:
        problems.append("task_document_ids_differ_from_source_pdfs_hash")
    if parsed_doc_ids != task_doc_ids:
        problems.append(f"parsed_document_ids_mismatch:{parsed_doc_ids ^ task_doc_ids}")
    if index_doc_ids != task_doc_ids:
        problems.append(f"index_document_ids_mismatch:{index_doc_ids ^ task_doc_ids}")
    q_overlap = task_qnorm & historical_questions
    if q_overlap:
        problems.append(f"holdout_question_text_overlap_with_history_count={len(q_overlap)}")

    page_roots = _page_roots(vision_page_root)
    missing_page_roots = sorted(d for d in task_doc_ids if d not in page_roots)
    if missing_page_roots:
        problems.append(f"vision_page_roots_missing_count={len(missing_page_roots)}")

    im = json.loads((index_dir / "manifest.json").read_text(encoding="utf-8"))
    if not im.get("index_complete"):
        problems.append("index_manifest_index_complete_false")

    if problems:
        raise ValueError("holdout_verification_failed:\n- " + "\n- ".join(problems))

    return {
        "task_count": len(tasks),
        "document_count": len(task_doc_ids),
        "task_document_ids": sorted(task_doc_ids),
        "parsed_document_count": len(parsed_doc_ids),
        "index_unit_count": im.get("unit_count"),
        "index_embedding_model": im.get("embedding_model"),
        "vision_page_roots_matched": len(task_doc_ids) - len(missing_page_roots),
        "historical_doc_overlap": 0,
        "historical_question_text_overlap": 0,
        "vision_page_root": str(vision_page_root.resolve()),
        "index_dir": str(index_dir.resolve()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, default=DEFAULT_SAMPLES)
    parser.add_argument("--pdf-dir", type=Path, default=DEFAULT_PDF_DIR)
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK)
    parser.add_argument("--task-output-dir", type=Path, default=DEFAULT_TASK_OUT)
    parser.add_argument("--ocr-python", type=Path, default=Path(".venv-ocr/Scripts/python.exe"))
    parser.add_argument("--bge-model", type=Path, default=Path("models/bge-m3"))
    parser.add_argument("--security", type=Path, default=Path("config/security.json"))
    parser.add_argument("--skip-parse", action="store_true", help="跳过本地 PDF 解析（要求解析产物已完整存在）")
    parser.add_argument("--dry-run", action="store_true", help="只冻结/核对选集并打印命令，不执行子进程或写大型产物")
    args = parser.parse_args()

    for p in (args.samples, args.pdf_dir, args.ocr_python, args.bge_model, args.security):
        if not p.exists():
            raise SystemExit(f"依赖路径不存在：{p}")

    samples = json.loads(args.samples.read_text(encoding="utf-8"))
    historical_doc_ids = collect_historical_doc_ids(Path("outputs/eval"), Path("var"))
    print(f"[历史已用文档] 排除 {len(historical_doc_ids)} 篇：{sorted(historical_doc_ids)}")

    work_dir = args.work_dir
    selection_path = work_dir / "selection.json"
    work_dir.mkdir(parents=True, exist_ok=True)

    if selection_path.is_file():
        selection = json.loads(selection_path.read_text(encoding="utf-8"))
        # 已冻结的选集绝不因后续新 manifest 改变而重抽；但校验其仍不在历史集合中
        overlap = set(selection["doc_ids"]) & set(historical_doc_ids)
        if overlap:
            raise SystemExit(f"已冻结选集与历史已用文档冲突（拒绝自动重抽）：{sorted(overlap)}")
        print(f"[选集] 读取已冻结 {selection_path}：{selection['totals']}")
    else:
        candidates = []
        for doc_id in sorted({r["doc_id"] for r in samples}):
            if doc_id in historical_doc_ids:
                continue
            p = args.pdf_dir / doc_id
            if not p.is_file():
                continue
            npages = load_pdf_page_count(p)
            qcount = sum(1 for r in samples if r["doc_id"] == doc_id)
            if npages <= MAX_DOC_PAGES and qcount >= MIN_DOC_QUESTIONS:
                candidates.append((doc_id, npages))
        page_counts = {d: n for d, n in candidates}
        selection = compute_holdout_selection(
            samples, page_counts, historical_doc_ids,
            seed=SEED, target_questions=TARGET_QUESTIONS,
        )
        selection["source_samples_sha256"] = sha256_file(args.samples)
        selection["pdf_sha256"] = {
            d: sha256_file(args.pdf_dir / d) for d in selection["doc_ids"]
        }
        selection_path.write_text(
            json.dumps(selection, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
        )
        DEFAULT_SELECTION_COPY.parent.mkdir(parents=True, exist_ok=True)
        DEFAULT_SELECTION_COPY.write_text(
            json.dumps(selection, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
        )
        print(f"[选集] 已冻结写入 {selection_path}（并备份到 {DEFAULT_SELECTION_COPY}）")

    print(json.dumps(selection["totals"], ensure_ascii=False, indent=2))
    for d in selection["documents"]:
        print(f"  - {d['pages']:2d}p {d['question_count']:2d}q UNA={d['unanswerable_count']:2d} [{d['coarse_doc_type']}] {d['doc_id']}")

    source_pdfs_dir = (work_dir / "source_pdfs").resolve()
    parsed_root = work_dir / "parsed"
    headings_path = work_dir / "headings.jsonl"
    chunks_dir = work_dir / "chunks"
    retrieval_dir = work_dir / "retrieval"
    offsets_path = work_dir / "page-offsets.json"
    index_dir = work_dir / "unit-index"

    links = link_source_pdfs(
        selection["doc_ids"], args.pdf_dir, source_pdfs_dir,
        expected_sha256=selection.get("pdf_sha256"),
    )
    print(f"[硬链接] 12 篇源 PDF 已就绪于 {source_pdfs_dir}（样例：{next(iter(links.values()))}）")

    if args.dry_run:
        print("\n[dry-run] 不执行解析/切块/索引/任务写入，流程命令预览：")
    # 1. 解析（.venv-ocr）
    expected_doc_ids_from_links = {document_key_for_source(Path(p)) for p in links.values()}
    parsed_docs = _parsed_document_jsons(parsed_root)
    if args.skip_parse or set(parsed_docs) == expected_doc_ids_from_links:
        if set(parsed_docs) != expected_doc_ids_from_links:
            raise SystemExit(f"--skip-parse 指定但解析产物不完整：已有 {len(parsed_docs)}/12")
        print("[1/5 解析] 已完整存在（document_id 匹配），跳过。")
    else:
        _archive_partial_dir(parsed_root, label="1/5 解析")
        # cpu_workers=1：避免 Windows 下多线程并发 PyMuPDF/pdfium 原生渲染触发堆损坏（0xC0000374）；
        # 单文档内部各视觉页仍提交给共享 GPU 页池。gpu_cache_cleanup(parent) 与 exp-116-v2 成功运行配置一致。
        _run_cmd([
            str(args.ocr_python.resolve()), str(ROOT / "scripts/offline/run_parser.py"),
            "--input", str(source_pdfs_dir), "--output", str(parsed_root.resolve()),
            "--cpu-workers", "1", "--gpu-cache-cleanup", "--gpu-cache-cleanup-scope", "parent",
        ], label="1/5 本地 Paddle 解析（.venv-ocr，GPU，cpu-workers=1，0 API）", dry_run=args.dry_run)

    py = Path(sys.executable).resolve()
    # 2. 标题分类 + 切块
    if headings_path.is_file() and headings_path.stat().st_size > 0:
        print("[2a 标题分类] headings.jsonl 已存在，跳过。")
    else:
        _run_cmd([
            str(py), str(ROOT / "scripts/offline/classify_headings.py"),
            "--input", str(parsed_root.resolve()), "--mode", "native",
            "--output", str(headings_path.resolve()),
        ], label="2a native 版面标题分类（0 API）", dry_run=args.dry_run)

    cbm = chunks_dir / "batch-manifest.json"
    if cbm.is_file() and json.loads(cbm.read_text(encoding="utf-8")).get("failure_count") == 0 \
            and json.loads(cbm.read_text(encoding="utf-8")).get("success_count") == len(selection["doc_ids"]):
        print("[2b 切块] chunks 已完成，跳过。")
    else:
        _archive_partial_dir(chunks_dir, label="2b 切块")
        _run_cmd([
            str(py), str(ROOT / "scripts/offline/build_chunks_batch.py"),
            "--input", str(parsed_root.resolve()), "--output-root", str(chunks_dir.resolve()),
            "--predictions", str(headings_path.resolve()),
            "--structure-strategy", "chapter_tree", "--mode", "hybrid",
        ], label="2b chapter_tree 切块（0 API）", dry_run=args.dry_run)

    # 3. 检索单元导出 + 页码偏移 + 建索引
    rm = retrieval_dir / "batch-manifest.json"
    if rm.is_file() and json.loads(rm.read_text(encoding="utf-8")).get("merge", {}).get("document_count") == len(selection["doc_ids"]):
        print("[3a 向量导出] retrieval/merged 已完成，跳过。")
    else:
        _archive_partial_dir(retrieval_dir, label="3a 向量导出")
        _run_cmd([
            str(py), str(ROOT / "scripts/offline/export_retrieval_units.py"),
            "--input", str(chunks_dir.resolve()), "--security", str(args.security.resolve()),
            "--producer", "chapter_tree", "--model", str(args.bge_model),
            "--asset-inventory", "--device", "cpu", "--output", str(retrieval_dir.resolve()),
        ], label="3a bge-m3 向量与资产清单导出（CPU，0 API）", dry_run=args.dry_run)

    _run_cmd([
        str(py), str(ROOT / "scripts/offline/page_number_offsets.py"),
        "--parsed-dir", str((parsed_root / "documents").resolve()),
        "--output", str(offsets_path.resolve()),
    ], label="3b 印刷页码偏移推导（0 API）", dry_run=args.dry_run)

    im = index_dir / "manifest.json"
    if im.is_file() and json.loads(im.read_text(encoding="utf-8")).get("index_complete"):
        print("[3c 建索引] unit-index 已完成，跳过。")
    else:
        _archive_partial_dir(index_dir, label="3c 建索引")
        _run_cmd([
            str(py), str(ROOT / "scripts/offline/build_retrieval_index.py"),
            "--export", str((retrieval_dir / "merged").resolve()),
            "--output", str(index_dir.resolve()),
            "--page-offsets", str(offsets_path.resolve()),
        ], label="3c 本地稠密+BM25 索引构建（0 API）", dry_run=args.dry_run)

    if args.dry_run:
        print("\n[dry-run 完成] 选集与硬链接已就绪，未调用任何 API。")
        return 0

    # 4. 导入任务（幂等覆盖同一输出目录的三个产物文件）
    from evaluation.adapters import adapt_mmlongbench_doc
    from evaluation.io import write_json, write_jsonl

    tasks, manifest = adapt_mmlongbench_doc(
        args.samples, source_pdfs_dir,
        split="test", page_index_base=1, invalid_evidence_policy="mark_unavailable",
        selected_doc_ids=selection["doc_ids"], limit=None, task_type="semantic",
    )
    task_out = args.task_output_dir
    task_out.mkdir(parents=True, exist_ok=True)
    write_jsonl(task_out / "tasks.jsonl", tasks)
    write_jsonl(task_out / "documents.jsonl", manifest["documents"])
    write_json(task_out / "manifest.json", manifest)
    print(f"[4/5 任务导入] 写出 {len(tasks)} 题到 {task_out}，sha256={manifest['task_set_sha256']}")

    # 5. 历史问题集合（仅离线核验，不进入运行/提示）
    hist_q: set[str] = set()
    for tpath in Path("outputs/eval").rglob("tasks.jsonl"):
        if tpath.resolve() == (task_out / "tasks.jsonl").resolve():
            continue
        for line in tpath.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    hist_q.add(_normalized_question(json.loads(line)["question"]))
                except (json.JSONDecodeError, KeyError):
                    pass

    report = verify_holdout_consistency(
        tasks=tasks, selection=selection, expected_doc_ids=expected_doc_ids_from_links,
        parsed_root=parsed_root, index_dir=index_dir,
        vision_page_root=parsed_root / "documents",
        historical_doc_ids=historical_doc_ids, historical_questions=hist_q,
    )
    report["task_set_sha256"] = manifest["task_set_sha256"]
    report["selection"] = selection["totals"]
    (work_dir / "build-report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    print("\n[5/5 一致性硬核验通过] " + json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
