from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "offline"))
sys.path.insert(0, str(ROOT / "scripts" / "eval"))
sys.path.insert(0, str(ROOT / "src"))

from document_identity import document_key_for_source
import prepare_mmlong_holdout as prep
import run_holdout100 as hrun


def _synthetic_samples() -> tuple[list[dict], dict[str, int]]:
    samples = []
    pages = {}
    # 30 篇候选 + 2 篇历史已用；每篇 10 题、UNA 2 题、20 页
    for i in range(32):
        d = f"doc_{i:02d}.pdf"
        pages[d] = 20
        for j in range(10):
            samples.append({
                "doc_id": d,
                "doc_type": ["Research report / Introduction", "Academic paper", "Brochure",
                             "Guidebook", "Tutorial/Workshop", "Financial report", "Administration / HR"][i % 7],
                "question": f"Question {i}-{j} for {d}?",
                "answer_format": "None" if j < 2 else "Int",
            })
    return samples, pages


def test_compute_holdout_selection_is_deterministic_and_excludes_history(tmp_path):
    samples, pages = _synthetic_samples()
    excluded = {"doc_00.pdf", "doc_01.pdf"}
    s1 = prep.compute_holdout_selection(samples, pages, excluded, seed=20261227, target_questions=100)
    s2 = prep.compute_holdout_selection(samples, pages, excluded, seed=20261227, target_questions=100)
    assert s1["doc_ids"] == s2["doc_ids"]
    assert len(s1["doc_ids"]) == len(set(s1["doc_ids"]))
    assert not (set(s1["doc_ids"]) & excluded)
    assert s1["totals"]["question_count"] == 100
    assert s1["totals"]["unanswerable_count"] == 20
    assert s1["totals"]["coarse_doc_type_count"] >= 6
    # 抽样过程不改动输入 excluded 集合
    assert excluded == {"doc_00.pdf", "doc_01.pdf"}


def test_collect_historical_doc_ids_from_manifests_and_tasks(tmp_path):
    out = tmp_path / "outputs"
    (out / "exp1").mkdir(parents=True)
    (out / "exp1" / "manifest.json").write_text(json.dumps({"documents": ["a.pdf"]}), encoding="utf-8")
    (out / "exp1" / "tasks.jsonl").write_text(
        json.dumps({"source_metadata": {"upstream_document_id": "b.pdf"}}) + "\n", encoding="utf-8",
    )
    var = tmp_path / "var"
    (var / "p" / "documents" / "d1" / "results").mkdir(parents=True)
    (var / "p" / "documents" / "d1" / "results" / "manifest.json").write_text(
        json.dumps({"source_name": "c.pdf"}), encoding="utf-8",
    )
    assert prep.collect_historical_doc_ids(out, var) == {"a.pdf", "b.pdf", "c.pdf"}


def test_link_source_pdfs_and_verify_consistency(tmp_path):
    src_dir = tmp_path / "src_pdfs"
    src_dir.mkdir()
    pdf = src_dir / "new_a.pdf"
    pdf.write_bytes(b"%PDF-1.4 fake content")
    link_dir = tmp_path / "work" / "source_pdfs"
    links = prep.link_source_pdfs(["new_a.pdf"], src_dir, link_dir)
    linked_path = Path(links["new_a.pdf"])
    expected_doc_id = document_key_for_source(linked_path)

    parsed_root = tmp_path / "work" / "parsed"
    (parsed_root / "documents" / "new_a.pdf" / "results").mkdir(parents=True)
    (parsed_root / "documents" / "new_a.pdf" / "results" / "document.json").write_text(
        json.dumps({"document_id": expected_doc_id}), encoding="utf-8",
    )
    (parsed_root / "documents" / "new_a.pdf" / "results" / "manifest.json").write_text(
        json.dumps({"document_id": expected_doc_id}), encoding="utf-8",
    )
    index_dir = tmp_path / "work" / "unit-index"
    index_dir.mkdir()
    (index_dir / "units.jsonl").write_text(
        json.dumps({"document_id": expected_doc_id, "unit_id": "u1"}) + "\n", encoding="utf-8",
    )
    (index_dir / "manifest.json").write_text(
        json.dumps({"index_complete": True, "unit_count": 1, "embedding_model": "models/bge-m3"}),
        encoding="utf-8",
    )
    tasks = [{
        "task_id": "t1", "question": "Q1?",
        "documents": [{"document_id": expected_doc_id}],
        "source_metadata": {"upstream_document_id": "new_a.pdf"},
    }]
    selection = {"doc_ids": ["new_a.pdf"], "totals": {"question_count": 1}}
    rep = prep.verify_holdout_consistency(
        tasks=tasks, selection=selection, expected_doc_ids={expected_doc_id},
        parsed_root=parsed_root, index_dir=index_dir,
        vision_page_root=parsed_root / "documents",
        historical_doc_ids={"other.pdf"}, historical_questions={"unrelated question"},
    )
    assert rep["task_count"] == 1 and rep["vision_page_roots_matched"] == 1

    # 任务文档 ID 与索引不一致时必须硬报错
    (index_dir / "units.jsonl").write_text(
        json.dumps({"document_id": "doc_wrong", "unit_id": "u2"}) + "\n", encoding="utf-8",
    )
    with pytest.raises(ValueError, match="index_document_ids_mismatch"):
        prep.verify_holdout_consistency(
            tasks=tasks, selection=selection, expected_doc_ids={expected_doc_id},
            parsed_root=parsed_root, index_dir=index_dir,
            vision_page_root=parsed_root / "documents",
            historical_doc_ids=set(), historical_questions=set(),
        )


def test_build_holdout_run_args_arm_isolation_and_sign_test():
    base = hrun.build_holdout_run_args(
        tasks=Path("t.jsonl"), task_manifest=Path("m.json"), index_dir=Path("idx"),
        run_dir=Path("runA"), vision_page_root=Path("vp"), arm="baseline", resume=False,
    )
    improved = hrun.build_holdout_run_args(
        tasks=Path("t.jsonl"), task_manifest=Path("m.json"), index_dir=Path("idx"),
        run_dir=Path("runB"), vision_page_root=Path("vp"), arm="improved", resume=True,
    )
    assert base[base.index("--evidence-pool-mode") + 1] == "baseline"
    assert base[base.index("--page-hint-mode") + 1] == "hard"
    assert base[base.index("--delivery-page-mode") + 1] == "baseline"
    assert base[base.index("--promotion-gate") + 1] == "baseline"
    assert base[base.index("--review-handoff") + 1] == "off"
    assert "--eval-contract-v2" not in base and "--resume" not in base

    assert improved[improved.index("--evidence-pool-mode") + 1] == "content_first"
    assert improved[improved.index("--page-hint-mode") + 1] == "soft_union"
    assert improved[improved.index("--delivery-page-mode") + 1] == "candidate_pages"
    assert improved[improved.index("--promotion-gate") + 1] == "strict_image_citation"
    assert improved[improved.index("--review-handoff") + 1] == "on"
    assert base[base.index("--review-self-consistency-gate") + 1] == "off"
    assert improved[improved.index("--review-self-consistency-gate") + 1] == "on"
    assert base[base.index("--ready-list-count-delivery") + 1] == "off"
    assert improved[improved.index("--ready-list-count-delivery") + 1] == "on"
    assert base[base.index("--protect-full-scan-inventory") + 1] == "off"
    assert improved[improved.index("--protect-full-scan-inventory") + 1] == "on"
    assert base[base.index("--candidate-ledger") + 1] == "off"
    assert improved[improved.index("--candidate-ledger") + 1] == "on"
    assert base[base.index("--retrieval-enumeration-boost") + 1] == "off"
    assert improved[improved.index("--retrieval-enumeration-boost") + 1] == "on"
    assert "--eval-contract-v3" in improved and "--eval-contract-v3" not in base
    assert "--eval-contract-v2" in improved and improved[-1] == "--resume"

    # 除实验开关、输出目录、resume 外，两臂共享完全相同的检索/预算/视觉参数
    diff_flags = {
        "--output-dir", "--evidence-pool-mode", "--citation-repair",
        "--promotion-gate", "--page-hint-mode", "--page-direct-max-units",
        "--delivery-page-mode", "--review-handoff", "--review-self-consistency-gate",
        "--ready-list-count-delivery", "--protect-full-scan-inventory",
        "--candidate-ledger", "--retrieval-enumeration-boost",
    }

    def pairs_of(argv):
        out = {}
        i = 0
        while i < len(argv):
            tok = argv[i]
            if tok in diff_flags:
                i += 2
                continue
            if tok in ("--eval-contract-v2", "--eval-contract-v3", "--resume"):
                i += 1
                continue
            nxt = argv[i + 1] if i + 1 < len(argv) and not argv[i + 1].startswith("--") else None
            out[tok] = nxt
            i += 2 if nxt is not None else 1
        return out

    assert pairs_of(base) == pairs_of(improved)

    assert hrun.sign_test_p_value(0, 0) == 1.0
    assert hrun.sign_test_p_value(10, 0) < 0.01
    assert hrun.sign_test_p_value(5, 5) == 1.0


def test_holdout_preflight_and_paired_report(tmp_path):
    tasks_p = tmp_path / "tasks.jsonl"
    trows = [{"task_id": "t1"}, {"task_id": "t2"}]
    tasks_p.write_text("".join(json.dumps(r) + "\n" for r in trows), encoding="utf-8")
    digest = hashlib.sha256(tasks_p.read_bytes()).hexdigest()
    tm_p = tmp_path / "manifest.json"
    tm_p.write_text(json.dumps({"task_count": 2, "task_set_sha256": digest}), encoding="utf-8")
    idx = tmp_path / "idx"
    idx.mkdir()
    (idx / "manifest.json").write_text(json.dumps({"index_complete": True}), encoding="utf-8")
    vp = tmp_path / "vp"
    vp.mkdir()
    model = tmp_path / "model"
    model.mkdir()

    info = hrun.preflight(
        tasks=tasks_p, task_manifest=tm_p, index_dir=idx, model_dir=model,
        vision_page_root=vp, dry_run=True,
    )
    assert info["task_count"] == 2

    # 伪造官方分产物测试配对报告与 p 值字段
    def write_bundle(folder, scores):
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "official_summary.json").write_text(json.dumps({
            "overall_acc": sum(scores.values()) / len(scores), "overall_f1": 0.5,
            "overall_strict_full_score_rate": 0.5,
            "single_page": {"accuracy": 0.5}, "cross_page": {"accuracy": 0.5},
            "unanswerable": {"accuracy": 1.0}, "evidence_sources": {},
            "protocol_meta": {"extractor_model": "deepseek-flash", "extractor_is_official_default_gpt4o": False},
        }), encoding="utf-8")
        (folder / "official_scores.jsonl").write_text(
            "".join(json.dumps({
                "task_id": k, "score": v, "answer_format": "Int", "answer": "1", "pred": "1",
            }) + "\n" for k, v in scores.items()), encoding="utf-8",
        )

    b_off = tmp_path / "b_off"
    n_off = tmp_path / "n_off"
    write_bundle(b_off, {"t1": 0.0, "t2": 1.0})
    write_bundle(n_off, {"t1": 1.0, "t2": 1.0})
    rep = hrun.write_standalone_or_ab_report(
        arm_label="improved", new_official_dir=n_off, new_run_dir=tmp_path / "n_run",
        baseline_official_dir=b_off, baseline_run_dir=tmp_path / "b_run",
        output_dir=tmp_path / "cmp",
    )
    assert rep["paired"]["improved_tasks"] == 1 and rep["paired"]["degraded_tasks"] == 0
    assert (tmp_path / "cmp" / "summary.md").is_file()
