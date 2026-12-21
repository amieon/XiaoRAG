#!/usr/bin/env python3
"""识别后校验补丁：整页轻量 OCR 补未覆盖文字 + 视觉块数值接地校验。

不重跑版面检测、不重跑 VLM：只读已有解析产物，把补出来的文字与校验结果写进
一份新的 DocumentIR，输出目录必须是新的空目录，原目录保持只读。
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "offline"))

import light_ocr_worker  # noqa: E402
from doc_parser.document_ir import Block, DocumentIR, SourceRef  # noqa: E402
from doc_parser.visual_verification import (  # noqa: E402
    DEFAULT_BBOX_TOLERANCE,
    DEFAULT_MIN_COVERAGE,
    group_lines,
    is_noise_line,
    merged_block,
    uncovered_lines,
    verification_record,
)


def _resolve_document(input_path: Path) -> tuple[Path, Path]:
    """返回 (文档目录, document.json)。文档目录是含 pages/ 与 results/ 的那一层。"""
    if (input_path / "results" / "document.json").is_file():
        return input_path, input_path / "results" / "document.json"
    if (input_path / "document.json").is_file():
        document_json = input_path / "document.json"
        doc_dir = document_json.parent.parent if document_json.parent.name == "results" else document_json.parent
        return doc_dir, document_json
    raise ValueError("document_json_not_found")


def _page_image(doc_dir: Path, page) -> Path:
    ref = getattr(page, "image_ref", None)
    if isinstance(ref, str) and ref:
        candidate = doc_dir / ref
        if candidate.is_file():
            return candidate
    return doc_dir / "pages" / f"{page.page_no:04d}.png"


def _predict(model, array):
    started = time.perf_counter()
    result = next(iter(model.predict(array)), None)
    payload = light_ocr_worker._extract_result(result) if result is not None else {
        "result": "", "line_scores": [], "line_boxes": [],
    }
    return payload, time.perf_counter() - started


def _lines(payload) -> list[dict]:
    boxes = payload.get("line_boxes") or []
    if not boxes:
        return []
    texts = (payload.get("result") or "").split("\n")
    scores = payload.get("line_scores") or []
    if len(texts) != len(boxes):
        raise ValueError("light_ocr_line_count_mismatch")
    if scores and len(scores) != len(boxes):
        raise ValueError("light_ocr_score_count_mismatch")
    return [
        {"text": texts[index], "box": boxes[index], "score": scores[index] if scores else None}
        for index in range(len(boxes))
    ]


def _has_text_layer(doc_dir: Path, page_no: int) -> bool:
    """页包里有原生文字块才算有 PDF 文字层；元数据缺失时按"要扫"处理，不静默跳过。"""
    package = doc_dir / "page_packages" / f"{page_no:04d}" / "page.json"
    if not package.is_file():
        return False
    data = json.loads(package.read_text(encoding="utf-8"))
    return bool(data.get("native_blocks"))


def _parse_pages(value: str | None) -> set[int] | None:
    if not value:
        return None
    pages: set[int] = set()
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start, end = part.split("-", 1)
            pages.update(range(int(start), int(end) + 1))
        else:
            pages.add(int(part))
    return pages or None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="文档目录（含 results/document.json）或 results 目录")
    parser.add_argument("--output", required=True, type=Path, help="新的空输出目录")
    parser.add_argument("--device", default=os.environ.get("PADDLEOCR_DEVICE", "gpu:0"))
    parser.add_argument("--min-coverage", type=float, default=DEFAULT_MIN_COVERAGE)
    parser.add_argument("--bbox-tolerance", type=float, default=DEFAULT_BBOX_TOLERANCE)
    parser.add_argument("--unverified-policy", choices=("annotate", "drop"), default="annotate",
                        help="annotate 只标注；drop 把有未校验数值的视觉块正文换成 OCR 文本")
    parser.add_argument("--pages", help="只处理这些页，例如 20 或 1-5,20")
    parser.add_argument("--page-scan-policy", choices=("all", "skip-text-layer"), default="all",
                        help="all 每页都整页扫描；skip-text-layer 跳过有 PDF 文字层的页（裁图校验照常）")
    parser.add_argument("--skip-figures", action="store_true", help="只做整页补字，不做裁图接地校验")
    args = parser.parse_args()

    doc_dir, document_json = _resolve_document(args.input)
    if args.output.exists():
        if any(args.output.iterdir()):
            raise ValueError("output_directory_must_be_empty")
    else:
        args.output.mkdir(parents=True)
    shutil.copytree(doc_dir, args.output, dirs_exist_ok=True)
    output_json = args.output / document_json.relative_to(doc_dir)

    document = DocumentIR.from_dict(json.loads(document_json.read_text(encoding="utf-8")))
    selected = _parse_pages(args.pages)

    os.environ["PADDLEOCR_DEVICE"] = args.device
    light_ocr_worker._configure_environment(ROOT)
    import numpy as np
    from PIL import Image
    model = light_ocr_worker.build_model(ROOT)

    existing_ids = {block.block_id for page in document.pages for block in page.blocks}
    metrics = {
        "pages_processed": 0, "pages_scanned": 0, "pages_skipped": 0,
        "page_ocr_seconds": 0.0, "figure_ocr_seconds": 0.0,
        "lines_detected": 0, "uncovered_lines": 0, "noise_lines": 0, "duplicate_lines": 0,
        "new_blocks": 0, "new_characters": 0,
        "figures_verified": 0, "figures_with_unverified_numbers": 0, "figures_inconclusive": 0,
        "figures_text_replaced": 0,
        "unverified": [], "inconclusive": [], "pages": [],
    }
    characters_before = sum(len(block.text or "") for page in document.pages for block in page.blocks)
    blocks_before = sum(len(page.blocks) for page in document.pages)

    for page in document.pages:
        if selected is not None and page.page_no not in selected:
            continue
        page_started = time.perf_counter()
        scan_page = not (
            args.page_scan_policy == "skip-text-layer" and _has_text_layer(doc_dir, page.page_no)
        )
        if scan_page:
            image_path = _page_image(doc_dir, page)
            if not image_path.is_file():
                raise ValueError(f"page_image_missing:{page.page_no}")
            with Image.open(image_path) as image:
                array = np.asarray(image.convert("RGB"))
            payload, seconds = _predict(model, array)
            lines = _lines(payload)
        else:
            seconds, lines = 0.0, []
        candidates = uncovered_lines(
            lines, [block.bbox for block in page.blocks],
            min_coverage=args.min_coverage, tolerance=args.bbox_tolerance,
        )
        existing_compact = "".join(
            "".join(str(block.text or "").split()).casefold() for block in page.blocks
        )
        kept, noise, duplicate = [], 0, 0
        for line in candidates:
            if is_noise_line(line["text"]):
                noise += 1
                continue
            compact = "".join(line["text"].split()).casefold()
            if len(compact) >= 6 and compact in existing_compact:
                duplicate += 1
                continue
            kept.append(line)
        base_order = max((block.reading_order or 0) for block in page.blocks) + 1 if page.blocks else 0
        added = 0
        for index, members in enumerate(group_lines(kept)):
            merged = merged_block(members)
            block_id = f"{page.page_id}_v{index:04d}"
            if block_id in existing_ids:
                raise ValueError(f"patch_block_id_conflict:{block_id}")
            existing_ids.add(block_id)
            page.blocks.append(Block(
                block_id=block_id,
                page_id=page.page_id,
                block_type="paragraph",
                bbox=merged["bbox"],
                polygon=None,
                text=merged["text"],
                reading_order=base_order + index,
                confidence=merged["confidence"],
                parent_id=None,
                source=SourceRef(
                    engine="light_ocr_whole_page",
                    raw_page=page.page_no,
                    raw_path=document.source_path,
                    extra={"patch": "uncovered_text_lines"},
                ),
                metadata={
                    "raw_label": "light_ocr_uncovered",
                    "query": None,
                    "engine": "light_ocr_whole_page",
                    "route_reason": ["light_ocr_line_not_covered_by_layout"],
                    "risk_score": None,
                    "gate": None,
                    "line_scores": None,
                    "line_boxes": None,
                    "asset_path": None,
                    "context": "",
                    "patch": {
                        "tool": "patch_visual_text",
                        "line_count": merged["line_count"],
                        "min_coverage": args.min_coverage,
                        "bbox_tolerance": args.bbox_tolerance,
                    },
                },
            ))
            added += 1
            metrics["new_characters"] += len(merged["text"])

        figure_seconds = 0.0
        if not args.skip_figures:
            for block in page.blocks:
                if block.block_type != "figure":
                    continue
                asset_path = (block.metadata or {}).get("asset_path")
                crop_path = document_json.parent / asset_path if isinstance(asset_path, str) else None
                if crop_path is None or not crop_path.is_file():
                    continue
                with Image.open(crop_path) as image:
                    crop = np.asarray(image.convert("RGB"))
                crop_payload, crop_seconds = _predict(model, crop)
                figure_seconds += crop_seconds
                record = verification_record(block.text, crop_payload.get("result") or "")
                record["seconds"] = round(crop_seconds, 4)
                if record["verdict"] == "unverified" and args.unverified_policy == "drop":
                    record["replaced_text"] = block.text
                    block.text = record["ocr_text"]
                    metrics["figures_text_replaced"] += 1
                block.metadata["visual_verification"] = record
                metrics["figures_verified"] += 1
                if record["verdict"] == "unverified":
                    metrics["figures_with_unverified_numbers"] += 1
                    metrics["unverified"].append({
                        "block_id": block.block_id,
                        "page_no": page.page_no,
                        "verdict": record["verdict"],
                        "ocr_characters": record["ocr_characters"],
                        "unverified_numbers": record["unverified_numbers"],
                        "vlm_text": record.get("replaced_text", block.text),
                        "ocr_text": record["ocr_text"],
                    })
                elif record["verdict"] == "inconclusive":
                    metrics["figures_inconclusive"] += 1
                    metrics["inconclusive"].append({
                        "block_id": block.block_id,
                        "page_no": page.page_no,
                        "ocr_characters": record["ocr_characters"],
                        "unverified_numbers": record["unverified_numbers"],
                        "vlm_text": block.text,
                        "ocr_text": record["ocr_text"],
                    })

        metrics["pages_processed"] += 1
        if scan_page:
            metrics["pages_scanned"] += 1
        else:
            metrics["pages_skipped"] += 1
        metrics["page_ocr_seconds"] += seconds
        metrics["figure_ocr_seconds"] += figure_seconds
        metrics["lines_detected"] += len(lines)
        metrics["uncovered_lines"] += len(candidates)
        metrics["noise_lines"] += noise
        metrics["duplicate_lines"] += duplicate
        metrics["new_blocks"] += added
        metrics["pages"].append({
            "page_no": page.page_no,
            "scanned": scan_page,
            "lines": len(lines),
            "uncovered": len(candidates),
            "noise": noise,
            "duplicate": duplicate,
            "new_blocks": added,
            "page_ocr_seconds": round(seconds, 4),
            "figure_ocr_seconds": round(figure_seconds, 4),
            "page_seconds": round(time.perf_counter() - page_started, 4),
        })

    document.validate()
    output_json.write_text(
        json.dumps(document.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    characters_after = sum(len(block.text or "") for page in document.pages for block in page.blocks)
    metrics["blocks_before"] = blocks_before
    metrics["blocks_after"] = sum(len(page.blocks) for page in document.pages)
    metrics["characters_before"] = characters_before
    metrics["characters_after"] = characters_after
    metrics["page_ocr_seconds"] = round(metrics["page_ocr_seconds"], 3)
    metrics["figure_ocr_seconds"] = round(metrics["figure_ocr_seconds"], 3)
    metrics["config"] = {
        "device": args.device,
        "min_coverage": args.min_coverage,
        "bbox_tolerance": args.bbox_tolerance,
        "unverified_policy": args.unverified_policy,
        "page_scan_policy": args.page_scan_policy,
        "pages": args.pages,
        "skip_figures": args.skip_figures,
    }
    metrics["source_document_json"] = str(document_json)
    (args.output / "patch-manifest.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    print(json.dumps({
        "pages_processed": metrics["pages_processed"],
        "pages_scanned": metrics["pages_scanned"],
        "pages_skipped": metrics["pages_skipped"],
        "new_blocks": metrics["new_blocks"],
        "new_characters": metrics["new_characters"],
        "characters_before": characters_before,
        "characters_after": characters_after,
        "figures_verified": metrics["figures_verified"],
        "figures_with_unverified_numbers": metrics["figures_with_unverified_numbers"],
        "figures_inconclusive": metrics["figures_inconclusive"],
        "page_ocr_seconds": metrics["page_ocr_seconds"],
        "figure_ocr_seconds": metrics["figure_ocr_seconds"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()