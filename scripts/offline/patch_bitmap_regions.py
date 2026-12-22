#!/usr/bin/env python3
"""位图框驱动的视觉区域识别：VLM 结果进 IR，轻量 OCR 结果单独成产物。

设计约束（当前阶段）：
- 视觉区域边界取 PDF 位图对象（page.get_image_info()），不取版面检测框；
- VLM 只用通用 "OCR:" 提示词（实测 chart/table 专用提示词会诱导补全表格而编造数值）；
- 轻量 OCR **不进入 IR 正文**，只写独立产物 bitmap-ocr.jsonl，用于检测 VLM 漏读；
- 默认不删除、不标注任何已有块（--supersede none）；删除与合并留待后续决策；
- 两阶段执行：先跑完全部轻 OCR 并关闭其子进程，再加载 VLM。
  两者同进程会让 VLM 每页慢约 5 倍；两者同时驻留 GPU 又会在整页推理时 OOM。

只读源 PDF 与解析产物；输出目录必须是新的空目录，原目录保持只读。
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "offline"))

import light_ocr_worker  # noqa: E402
from doc_parser.document_ir import Block, DocumentIR, SourceRef  # noqa: E402
from doc_parser.model_backend import _read_response  # noqa: E402
from doc_parser.pipeline import public_result_dict  # noqa: E402
from doc_parser.visual_verification import (  # noqa: E402
    LOOP_REPEATS,
    STRUCTURAL_LOOP_REPEATS,
    box_area,
    box_intersection,
    compact_characters,
    cut_repetition_loop,
    is_noise_line,
    is_number_flood,
    is_underread,
    line_absent_from,
    line_box,
    verification_record,
)

MIN_PIXELS = 112896
MAX_PIXELS = 1003520
DEFAULT_MIN_AREA_RATIO = 0.001
DEFAULT_FULL_PAGE_RATIO = 0.9
SUPERSEDE_IOU = 0.5
SUPERSEDE_CONTAINED = 0.9
DEDUPE_IOU = 0.9
OCR_ARTIFACT = "bitmap-ocr.jsonl"
MISSED_ARTIFACT = "vlm-missed.jsonl"


def _resolve_document(input_path: Path) -> tuple[Path, Path]:
    if (input_path / "results" / "document.json").is_file():
        return input_path, input_path / "results" / "document.json"
    if (input_path / "document.json").is_file():
        document_json = input_path / "document.json"
        doc_dir = document_json.parent.parent if document_json.parent.name == "results" else document_json.parent
        return doc_dir, document_json
    raise ValueError("document_json_not_found")


def _source_pdf(doc_dir: Path) -> Path:
    worker = doc_dir / "native" / "mupdf-worker.json"
    if not worker.is_file():
        raise ValueError(f"native_worker_manifest_missing:{doc_dir}")
    source = Path(json.loads(worker.read_text(encoding="utf-8"))["source_path"])
    if not source.is_file():
        raise ValueError(f"source_pdf_missing:{source}")
    return source


def _page_image(doc_dir: Path, page) -> Path:
    ref = getattr(page, "image_ref", None)
    if isinstance(ref, str) and ref:
        candidate = doc_dir / ref
        if candidate.is_file():
            return candidate
    return doc_dir / "pages" / f"{page.page_no:04d}.png"


def _iou(first, second) -> float:
    inter = box_intersection(first, second)
    union = box_area(first) + box_area(second) - inter
    return inter / union if union > 0 else 0.0


def _contained(inner, outer) -> float:
    area = box_area(inner)
    return box_intersection(inner, outer) / area if area > 0 else 0.0


def _compact(text) -> str:
    return "".join(str(text or "").split()).casefold()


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


def _image_rects(pdf_page, scale_x: float, scale_y: float) -> list[list[float]]:
    rects = []
    for info in pdf_page.get_image_info():
        box = info.get("bbox")
        if not box:
            continue
        rects.append([box[0] * scale_x, box[1] * scale_y, box[2] * scale_x, box[3] * scale_y])
    return rects


def _dedupe(rects: list[list[float]]) -> tuple[list[list[float]], int]:
    kept: list[list[float]] = []
    dropped = 0
    for rect in sorted(rects, key=box_area, reverse=True):
        if any(_iou(rect, other) >= DEDUPE_IOU for other in kept):
            dropped += 1
            continue
        kept.append(rect)
    return kept, dropped


def _crop_box(rect, width: int, height: int) -> tuple[int, int, int, int] | None:
    x0 = max(0, min(width, int(round(rect[0]))))
    x1 = max(0, min(width, int(round(rect[2]))))
    y0 = max(0, min(height, int(round(rect[1]))))
    y1 = max(0, min(height, int(round(rect[3]))))
    if x1 <= x0 or y1 <= y0:
        return None
    return x0, y0, x1, y1


def _vlm_text(result) -> str:
    data = public_result_dict(result)
    value = data.get("result")
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        for key in ("text", "rec_text", "result", "markdown"):
            if isinstance(value.get(key), str):
                return value[key]
    return ""


def _missed_lines(ocr_text: str, vlm_text: str) -> list[str]:
    """轻 OCR 读到、但 VLM 文本里找不到的行；这是漏读检测，不是合并。

    匹配口径是「两档折叠 + 数字边界对齐」（见 line_absent_from），不是裸子串：
    裸子串会跨数字边界偶然命中（`16%` 命中 `2016`），也会因标点差异误报
    （`9.339.686.244` 与 `9,339,686.244` 是同一个值）。
    """
    missed = []
    for line in (ocr_text or "").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if line_absent_from(stripped, vlm_text):
            missed.append(stripped)
    return missed


def _truncate_to_compact(text: str, limit: int) -> str:
    """按紧凑字符数截断；保留截断点之前的原始空白与换行。"""
    count = 0
    for index, char in enumerate(text):
        if not char.isspace():
            count += 1
            if count > limit:
                return text[:index]
    return text


def _load_reuse(path: Path) -> dict[str, dict]:
    document_json = path / "results" / "document.json"
    if not document_json.is_file():
        document_json = path / "document.json"
    if not document_json.is_file():
        raise ValueError(f"reuse_document_json_not_found:{path}")
    data = json.loads(document_json.read_text(encoding="utf-8"))
    reuse: dict[str, dict] = {}
    for page in data.get("pages", []):
        for block in page.get("blocks", []):
            if (block.get("metadata") or {}).get("bitmap_rect_source"):
                reuse[block["block_id"]] = block
    # 块 metadata 里的 visual_verification 可能来自旧口径（也可能不含 ocr_text），
    # 因此两套原始结果一律从 bitmap-ocr.jsonl 取，校验按当前归一化规则重算。
    artifact = path / OCR_ARTIFACT
    if artifact.is_file():
        for line in artifact.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            block_id = row.get("block_id")
            if block_id in reuse:
                reuse[block_id]["ocr_artifact_record"] = row
    return reuse


class LightOcrClient:
    """轻量 OCR 走独立子进程（light_ocr_worker.py 的 JSON Lines 协议）。"""

    def __init__(self, device: str):
        self.process = subprocess.Popen(
            [sys.executable, str(ROOT / "scripts" / "offline" / "light_ocr_worker.py")],
            cwd=ROOT,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            bufsize=0,
            env=dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8",
                     PADDLEOCR_DEVICE=device),
        )
        ready = _read_response(
            self.process.stdout,
            float(os.environ.get("PADDLEOCR_WORKER_READY_TIMEOUT", "600")),
        )
        if ready.get("event") != "READY":
            raise RuntimeError(f"light OCR worker did not become ready: {ready}")

    def predict(self, images: list) -> list[dict]:
        import numpy as np

        with tempfile.TemporaryDirectory(prefix="light-ocr-") as temp_dir:
            paths = []
            for index, image in enumerate(images):
                path = Path(temp_dir) / f"{index:04d}.npy"
                np.save(path, image, allow_pickle=False)
                paths.append(str(path))
            self.process.stdin.write((json.dumps({"images": paths}) + "\n").encode("utf-8"))
            self.process.stdin.flush()
            response = _read_response(
                self.process.stdout,
                float(os.environ.get("PADDLEOCR_WORKER_INFER_TIMEOUT", "600")),
            )
        if "error" in response:
            raise RuntimeError(response["error"])
        outputs = response.get("outputs")
        if not isinstance(outputs, list) or len(outputs) != len(images):
            raise RuntimeError("light OCR result count mismatch")
        return outputs

    def close(self) -> None:
        process = self.process
        if process is None:
            return
        if process.poll() is None:
            try:
                process.stdin.write(b'{"stop":true}\n')
                process.stdin.flush()
                process.wait(timeout=10)
            except (BrokenPipeError, OSError, subprocess.TimeoutExpired):
                process.kill()
                process.wait()
        self.process = None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="文档目录（含 results/document.json）或 results 目录")
    parser.add_argument("--output", required=True, type=Path, help="新的空输出目录")
    parser.add_argument("--device", default=os.environ.get("PADDLEOCR_DEVICE", "gpu:0"))
    parser.add_argument("--ocr-device", help="轻 OCR 子进程设备；默认与 --device 相同")
    parser.add_argument("--min-area-ratio", type=float, default=DEFAULT_MIN_AREA_RATIO,
                        help="位图框面积占页面积低于该比例视为小图标，直接丢弃")
    parser.add_argument("--full-page-ratio", type=float, default=DEFAULT_FULL_PAGE_RATIO,
                        help="位图框面积占页面积达到该比例视为整页位图")
    parser.add_argument("--supersede", choices=("none", "annotate", "remove"), default="none",
                        help="none 不改动任何已有块（默认）；annotate 只标注；remove 删除被覆盖或重复的旧块")
    parser.add_argument("--vlm-query", default="OCR:", help="VLM 提示词；默认通用 OCR，不用 chart/table 专用提示词")
    parser.add_argument("--max-new-tokens", type=int, default=4096)
    parser.add_argument("--skip-vlm", action="store_true", help="不跑 VLM，只产出轻 OCR 独立结果")
    parser.add_argument("--reuse-from", type=Path, help="复用已有补丁目录里的 VLM/OCR 结果，不重新跑模型")
    parser.add_argument("--pages", help="只处理这些页，例如 20 或 1-5,20")
    parser.add_argument("--drop-zero-ocr-chars", type=int, default=512,
                        help="轻 OCR 读到 0 行且 VLM 文本超过该字符数时丢弃该块；0 关闭")
    parser.add_argument("--max-inflation", type=float, default=3.0,
                        help="VLM/OCR 紧凑字符膨胀比上限；0 关闭")
    parser.add_argument("--slow-seconds", type=float, default=60.0,
                        help="VLM 单块耗时超过该值视为撞满 max_new_tokens")
    parser.add_argument("--photo-max-ocr-chars", type=int, default=20,
                        help="轻 OCR 紧凑字符不超过该值视为「几乎没读到文字」（照片/插画）")
    parser.add_argument("--photo-min-ungrounded", type=int, default=10,
                        help="照片类位图上未接地数字达到该个数时丢弃该块；0 关闭")
    parser.add_argument("--underread-action", choices=("merge", "drop"), default="merge",
                        help="VLM 欠读时的处理：merge 用漏读行补全正文（默认），drop 丢弃该块")
    parser.add_argument("--underread-ratio", type=float, default=0.2,
                        help="欠读判据：VLM/OCR 紧凑字符比低于该值")
    parser.add_argument("--underread-min-ocr-chars", type=int, default=100,
                        help="欠读判据：轻 OCR 紧凑字符至少这么多才比")
    parser.add_argument("--loop-repeats", type=int, default=LOOP_REPEATS,
                        help="尾部连续这么多个相同周期就判复读并截断；0 关闭")
    parser.add_argument("--struct-loop-repeats", type=int, default=STRUCTURAL_LOOP_REPEATS,
                        help="周期单元只含表格结构字符（| - : 与空白）时要求这么多次重复")
    parser.add_argument("--zero-ocr-max-new-tokens", type=int, default=640,
                        help="轻 OCR 读到 0 行时把 max_new_tokens 压到该值；这类块超过 "
                             "--drop-zero-ocr-chars 本来就会被丢弃。0 关闭")
    args = parser.parse_args()

    doc_dir, document_json = _resolve_document(args.input)
    if args.output.exists():
        if any(args.output.iterdir()):
            raise ValueError("output_directory_must_be_empty")
    else:
        args.output.mkdir(parents=True)
    shutil.copytree(doc_dir, args.output, dirs_exist_ok=True)
    output_json = args.output / document_json.relative_to(doc_dir)
    output_root = output_json.parent

    document = DocumentIR.from_dict(json.loads(document_json.read_text(encoding="utf-8")))
    pdf_path = _source_pdf(doc_dir)
    selected = _parse_pages(args.pages)
    reuse = _load_reuse(args.reuse_from) if args.reuse_from else {}

    os.environ["PADDLEOCR_DEVICE"] = args.device
    light_ocr_worker._configure_environment(ROOT)
    import numpy as np
    from PIL import Image
    import fitz

    metrics = {
        "pages_processed": 0, "pages_with_rects": 0, "rects_total": 0,
        "rects_deduped": 0, "rects_filtered_small": 0, "new_blocks": 0,
        "new_characters": 0, "vlm_empty_blocks": 0, "reused_blocks": 0,
        "ocr_lines_total": 0, "vlm_missed_lines": 0, "vlm_missed_characters": 0,
        "vlm_missed_noise_lines": 0,
        "would_supersede_figure": 0, "would_supersede_duplicate": 0,
        "superseded_blocks": 0, "ocr_seconds": 0.0, "vlm_seconds": 0.0,
        "dropped_blocks": 0, "truncated_blocks": 0,
        "drop_zero_ocr_chars": args.drop_zero_ocr_chars,
        "max_inflation": args.max_inflation, "slow_seconds": args.slow_seconds,
        "photo_max_ocr_chars": args.photo_max_ocr_chars,
        "photo_min_ungrounded": args.photo_min_ungrounded,
        "underread_action": args.underread_action, "underread_ratio": args.underread_ratio,
        "underread_min_ocr_chars": args.underread_min_ocr_chars,
        "underread_blocks": 0, "underread_merged_lines": 0, "underread": [],
        "loop_truncated_blocks": 0, "loop": [], "zero_ocr_capped_blocks": 0,
        "loop_repeats": args.loop_repeats, "struct_loop_repeats": args.struct_loop_repeats,
        "zero_ocr_max_new_tokens": args.zero_ocr_max_new_tokens,
        "supersede_policy": args.supersede,
        "unverified": [], "inconclusive": [], "would_supersede": [], "dropped": [], "pages": [],
    }
    characters_before = sum(len(block.text or "") for page in document.pages for block in page.blocks)
    ocr_records: list[dict] = []
    missed_records: list[dict] = []

    # ---------- 阶段 0：算好每页的位图框（只算一次，避免两趟重复计数） ----------
    page_info: dict[int, dict] = {}
    with fitz.open(pdf_path) as pdf:
        for page in document.pages:
            if selected is not None and page.page_no not in selected:
                continue
            metrics["pages_processed"] += 1
            image_path = _page_image(doc_dir, page)
            if not image_path.is_file():
                raise ValueError(f"page_image_missing:{page.page_no}")
            if page.page_no > pdf.page_count:
                raise ValueError(f"page_out_of_pdf_range:{page.page_no}")
            with Image.open(image_path) as im:
                width, height = im.size
            pdf_page = pdf[page.page_no - 1]
            raw = _image_rects(pdf_page, width / pdf_page.rect.width, height / pdf_page.rect.height)
            metrics["rects_total"] += len(raw)
            deduped, dropped = _dedupe(raw)
            metrics["rects_deduped"] += dropped
            kept = []
            for rect in deduped:
                if box_area(rect) < args.min_area_ratio * width * height:
                    metrics["rects_filtered_small"] += 1
                    continue
                kept.append(rect)
            if kept:
                metrics["pages_with_rects"] += 1
            page_info[page.page_no] = {
                "image_path": image_path, "width": width, "height": height, "kept": kept,
            }

    # ---------- 阶段 1：轻量 OCR（独立子进程，跑完即关闭） ----------
    ocr_payloads: dict[str, dict] = {}
    ocr_client = None
    try:
        for page in document.pages:
            info = page_info.get(page.page_no)
            if not info or not info["kept"]:
                continue
            block_ids, crops = [], []
            with Image.open(info["image_path"]) as im:
                array = np.array(im.convert("RGB"))
            for index, rect in enumerate(info["kept"]):
                block_id = f"{page.page_id}_i{index:04d}"
                if reuse.get(block_id):
                    continue
                box = _crop_box(rect, info["width"], info["height"])
                if box is None:
                    continue
                x0, y0, x1, y1 = box
                block_ids.append(block_id)
                crops.append(array[y0:y1, x0:x1].copy())
            if not crops:
                continue
            if ocr_client is None:
                ocr_client = LightOcrClient(args.ocr_device or args.device)
            started = time.perf_counter()
            outputs = ocr_client.predict(crops)
            metrics["ocr_seconds"] += time.perf_counter() - started
            for block_id, output in zip(block_ids, outputs):
                ocr_payloads[block_id] = output
            print(f"[ocr] p{page.page_no}: {len(crops)} crops", file=sys.stderr, flush=True)
    finally:
        if ocr_client is not None:
            ocr_client.close()

    # ---------- 阶段 2：VLM + 组装（此时 GPU 上只有 VLM） ----------
    vlm_state: dict[str, object] = {"model": None, "loaded": False}

    def get_vlm():
        if vlm_state["loaded"]:
            return vlm_state["model"]
        import torch  # noqa: F401  # Windows 下 CPU Torch 必须先于 Paddle/PaddleX 加载
        import paddle  # noqa: F401
        import paddlex
        vlm_state["model"] = None
        if not args.skip_vlm:
            vlm_state["model"] = paddlex.create_model(
                model_name="PaddleOCR-VL-1.6-0.9B",
                model_dir=str(ROOT / "models" / "PaddleOCR-VL-1.6"),
                device=args.device,
                engine=os.environ.get("PADDLEOCR_VLM_ENGINE", "paddle_dynamic"),
                batch_size=1,
            )
        vlm_state["loaded"] = True
        return vlm_state["model"]

    for page in document.pages:
        info = page_info.get(page.page_no)
        if not info or not info["kept"]:
            continue
        kept = info["kept"]
        width, height = info["width"], info["height"]
        page_area = float(width * height)
        with Image.open(info["image_path"]) as im:
            array = np.array(im.convert("RGB"))

        page_record = {
            "page_no": page.page_no, "page_id": page.page_id,
            "rects": len(kept), "kept": len(kept),
            "full_page_bitmap": any(box_area(r) >= args.full_page_ratio * page_area for r in kept),
            "new_blocks": [], "would_supersede": [], "superseded": [],
        }

        new_blocks: list[Block] = []
        new_texts: list[str] = []
        surviving_rects: list[list[float]] = []
        for index, rect in enumerate(kept):
            block_id = f"{page.page_id}_i{index:04d}"
            box = _crop_box(rect, width, height)
            if box is None:
                continue
            x0, y0, x1, y1 = box
            crop = array[y0:y1, x0:x1].copy()

            reused = reuse.get(block_id)
            if reused:
                reused_meta = reused.get("metadata") or {}
                artifact = reused.get("ocr_artifact_record") or {}
                vlm_text = artifact.get("vlm_text") or reused.get("text") or ""
                ocr_text = artifact.get("ocr_text") or reused_meta.get("ocr_text") or ""
                line_boxes = artifact.get("line_boxes") or reused_meta.get("line_boxes") or []
                line_scores = artifact.get("line_scores") or reused_meta.get("line_scores") or []
                seconds = artifact.get("seconds") or reused_meta.get("seconds") or {}
                ocr_seconds = float(seconds.get("ocr", 0.0))
                vlm_seconds = float(seconds.get("vlm", 0.0))
                metrics["reused_blocks"] += 1
            else:
                payload = ocr_payloads.get(block_id, {"result": "", "line_scores": [], "line_boxes": []})
                ocr_text = payload.get("result") or ""
                line_boxes = []
                for raw_box in payload.get("line_boxes") or []:
                    local = line_box(raw_box)
                    if local is not None:
                        line_boxes.append([local[0] + x0, local[1] + y0, local[2] + x0, local[3] + y0])
                line_scores = payload.get("line_scores") or []
                ocr_seconds = 0.0
                vlm_text = ""
                vlm_seconds = 0.0
                # OCR 读到 0 行时，输出超过 --drop-zero-ocr-chars 本来就会被丢弃，
                # 所以先把生成上限压下来，别等它刷满 max_new_tokens。
                block_max_new_tokens = args.max_new_tokens
                if args.zero_ocr_max_new_tokens and not [
                    line for line in (ocr_text or "").splitlines() if line.strip()
                ]:
                    block_max_new_tokens = min(block_max_new_tokens, args.zero_ocr_max_new_tokens)
                    metrics["zero_ocr_capped_blocks"] += 1
                vlm_model = get_vlm()
                if vlm_model is not None:
                    started = time.perf_counter()
                    results = list(vlm_model.predict(
                        [{"image": crop, "query": args.vlm_query}],
                        use_cache=True,
                        min_pixels=MIN_PIXELS,
                        max_pixels=MAX_PIXELS,
                        max_new_tokens=block_max_new_tokens,
                        skip_special_tokens=True,
                    ))
                    vlm_seconds = time.perf_counter() - started
                    metrics["vlm_seconds"] += vlm_seconds
                    if results:
                        vlm_text = _vlm_text(results[0])

            # ---- 拦截规则 ----
            # 实测：轻 OCR 不会无中生有（没文字就是 0 行），VLM 会在无文字的图上编造文本并
            # 刷满 max_new_tokens。接地校验只管数值，对这类非数值幻觉判 verified，拦不住。
            ocr_lines = [line for line in (ocr_text or "").splitlines() if line.strip()]
            vlm_chars = len(vlm_text.strip())
            dropped_reason = None
            if args.drop_zero_ocr_chars and not ocr_lines and vlm_chars > args.drop_zero_ocr_chars:
                dropped_reason = "vlm_text_without_ocr_support"
            # 照片上编造数字：上一条只覆盖「OCR 读到 0 行」，而照片上 OCR 常读到几个招牌
            # 字符（e09 p16 读到 4 个），此时 VLM 吐出的 1..85 编号序列上一条拦不住。
            if dropped_reason is None and args.photo_min_ungrounded and is_number_flood(
                vlm_text, ocr_text,
                max_ocr_chars=args.photo_max_ocr_chars,
                min_numbers=args.photo_min_ungrounded,
            ):
                dropped_reason = "vlm_number_flood_without_ocr_support"
            # 逐字复读：尾部进入严格周期循环时切到循环起点，只留前面的真实内容。
            # 回放（0.9B 第一遍 251 条）：命中 9 块，切掉后丢失的接地数字为 0。
            loop_period = None
            loop_start_index = None
            if dropped_reason is None and args.loop_repeats:
                cut_text, loop_period, loop_start_index = cut_repetition_loop(
                    vlm_text,
                    repeats=args.loop_repeats,
                    structural_repeats=args.struct_loop_repeats,
                )
                if loop_period is not None:
                    metrics["loop_truncated_blocks"] += 1
                    metrics["loop"].append({
                        "block_id": block_id, "page_no": page.page_no,
                        "period": loop_period, "start": loop_start_index,
                        "characters_before": len(vlm_text),
                        "characters_after": len(cut_text),
                    })
                    vlm_text = cut_text
            truncated = False
            if dropped_reason is None and args.max_inflation and args.slow_seconds:
                ocr_compact = len(_compact(ocr_text))
                vlm_compact = len(_compact(vlm_text))
                if (ocr_compact > 0 and vlm_seconds > args.slow_seconds
                        and vlm_compact > args.max_inflation * ocr_compact):
                    vlm_text = _truncate_to_compact(vlm_text, int(args.max_inflation * ocr_compact))
                    truncated = True
                    metrics["truncated_blocks"] += 1
            # 欠读：VLM 只吐了个标题，轻 OCR 却读到了整页正文（e04 p24 膨胀比 0.066）。
            underread = False
            if dropped_reason is None and args.underread_action and is_underread(
                vlm_text, ocr_text,
                min_ocr_chars=args.underread_min_ocr_chars,
                max_ratio=args.underread_ratio,
            ):
                underread = True
                metrics["underread_blocks"] += 1
                metrics["underread"].append({
                    "block_id": block_id, "page_no": page.page_no,
                    "action": args.underread_action,
                    "ocr_compact": compact_characters(ocr_text),
                    "vlm_compact": compact_characters(vlm_text),
                })
                if args.underread_action == "drop":
                    dropped_reason = "vlm_underread_against_ocr"
            record = verification_record(vlm_text, ocr_text)
            if dropped_reason is not None:
                metrics["dropped_blocks"] += 1
                metrics["dropped"].append({
                    "block_id": block_id, "page_no": page.page_no,
                    "reason": dropped_reason, "vlm_characters": vlm_chars,
                    "ocr_lines": len(ocr_lines),
                    "ocr_compact": compact_characters(ocr_text),
                    "vlm_compact": compact_characters(vlm_text),
                })
                ocr_records.append({
                    "document_id": document.document_id, "page_no": page.page_no,
                    "page_id": page.page_id, "block_id": block_id,
                    "bbox": [float(x0), float(y0), float(x1), float(y1)],
                    "pdf_image_rect": [float(v) for v in rect],
                    "full_page_bitmap": box_area(rect) >= args.full_page_ratio * page_area,
                    "line_count": len(ocr_lines), "line_boxes": line_boxes,
                    "line_scores": line_scores, "lines": ocr_lines,
                    "ocr_text": ocr_text, "vlm_text": vlm_text,
                    "dropped": dropped_reason, "underread": underread,
                    "seconds": {"ocr": round(ocr_seconds, 3), "vlm": round(vlm_seconds, 3)},
                })
                page_record["new_blocks"].append({
                    "block_id": block_id, "characters": 0, "ocr_lines": len(ocr_lines),
                    "missed_lines": 0, "verdict": "dropped", "full_page": False,
                    "reused": bool(reused), "dropped": dropped_reason,
                })
                continue

            missed = _missed_lines(ocr_text, vlm_text)
            missed_noise = [line for line in missed if is_noise_line(line)]
            metrics["ocr_lines_total"] += len(ocr_lines)
            metrics["vlm_missed_lines"] += len(missed)
            metrics["vlm_missed_characters"] += sum(len(line) for line in missed)
            metrics["vlm_missed_noise_lines"] += len(missed_noise)

            # 欠读块用漏读行补全正文：VLM 已读到的部分保留，缺的部分按 OCR 行序追加。
            # 不套 is_noise_line 过滤——它要求 2 个以上字母数字，会误杀 `8%`、`0%`、`2.9`。
            block_text = vlm_text.strip()
            merged_lines: list[str] = []
            if underread and args.underread_action == "merge":
                merged_lines = list(missed)
                if merged_lines:
                    block_text = "\n".join([block_text, *merged_lines]) if block_text else "\n".join(merged_lines)
                metrics["underread_merged_lines"] += len(merged_lines)

            verdict = record.get("verdict")
            if verdict == "unverified":
                metrics["unverified"].append({
                    "block_id": block_id, "page_no": page.page_no,
                    "unverified_numbers": record.get("unverified_numbers", []),
                })
            elif verdict == "inconclusive":
                metrics["inconclusive"].append({"block_id": block_id, "page_no": page.page_no})
            if not vlm_text.strip():
                metrics["vlm_empty_blocks"] += 1

            asset_rel = f"pages/{page.page_no:04d}/assets/{block_id}.png"
            asset_path = output_root / asset_rel
            asset_path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(crop).save(asset_path)

            full_page = box_area(rect) >= args.full_page_ratio * page_area
            new_blocks.append(Block(
                block_id=block_id,
                page_id=page.page_id,
                block_type="figure",
                bbox=[float(x0), float(y0), float(x1), float(y1)],
                text=block_text,
                reading_order=None,
                source=SourceRef(
                    engine="bitmap_rect_vlm" if not args.skip_vlm else "bitmap_rect_light_ocr",
                    raw_page=page.page_no,
                    raw_block_id=str(index),
                    raw_path=str(pdf_path),
                    extra={"pipeline": "bitmap-rect-v2"},
                ),
                metadata={
                    "raw_label": "image",
                    "query": args.vlm_query if not args.skip_vlm else None,
                    "engine": "vlm" if not args.skip_vlm else "light_ocr",
                    "bitmap_rect_source": "pdf_full_page_image" if full_page else "pdf_image_rect",
                    "pdf_image_rect": [float(v) for v in rect],
                    "page_area_ratio": round(box_area(rect) / page_area, 6),
                    "ocr_line_count": len(ocr_lines),
                    "vlm_missed_line_count": len(missed),
                    "vlm_truncated": truncated,
                    "vlm_loop_period": loop_period,
                    "vlm_loop_start": loop_start_index,
                    "vlm_underread": underread,
                    "vlm_underread_merged_lines": len(merged_lines),
                    "vlm_characters_before_guard": vlm_chars,
                    "visual_verification": {
                        "verdict": verdict,
                        "unverified_numbers": record.get("unverified_numbers", []),
                        "ocr_characters": record.get("ocr_characters"),
                    },
                    "ocr_artifact": OCR_ARTIFACT,
                    "asset_path": asset_rel,
                    "seconds": {"ocr": round(ocr_seconds, 3), "vlm": round(vlm_seconds, 3)},
                },
            ))
            new_texts.append(block_text)
            surviving_rects.append(rect)

            ocr_records.append({
                "document_id": document.document_id,
                "page_no": page.page_no,
                "page_id": page.page_id,
                "block_id": block_id,
                "bbox": [float(x0), float(y0), float(x1), float(y1)],
                "pdf_image_rect": [float(v) for v in rect],
                "full_page_bitmap": full_page,
                "line_count": len(ocr_lines),
                "line_boxes": line_boxes,
                "line_scores": line_scores,
                "lines": ocr_lines,
                "ocr_text": ocr_text,
                "vlm_text": vlm_text,
                "underread": underread,
                "merged_lines": len(merged_lines),
                "seconds": {"ocr": round(ocr_seconds, 3), "vlm": round(vlm_seconds, 3)},
            })
            missed_records.append({
                "block_id": block_id, "page_no": page.page_no,
                "ocr_lines": len(ocr_lines),
                "missed_lines": missed,
                "missed_characters": sum(len(line) for line in missed),
                "noise_lines": missed_noise,
            })
            page_record["new_blocks"].append({
                "block_id": block_id, "characters": len(block_text),
                "ocr_lines": len(ocr_lines), "missed_lines": len(missed),
                "verdict": verdict, "full_page": full_page, "reused": bool(reused),
                "underread": underread, "merged_lines": len(merged_lines),
            })

        if not new_blocks:
            metrics["pages"].append(page_record)
            continue

        compact_new = [_compact(text) for text in new_texts if text]
        survivors: list[Block] = []
        for block in page.blocks:
            reason = None
            box = block.bbox
            if block.block_type == "figure" and any(
                _iou(box, rect) >= SUPERSEDE_IOU or _contained(box, rect) >= SUPERSEDE_CONTAINED
                for rect in surviving_rects
            ):
                reason = "covered_by_bitmap_rect"
                metrics["would_supersede_figure"] += 1
            else:
                compact_old = _compact(block.text)
                if compact_old and any(compact_old in text for text in compact_new):
                    reason = "text_duplicated_by_bitmap_block"
                    metrics["would_supersede_duplicate"] += 1
            if reason is None:
                survivors.append(block)
                continue
            entry = {"block_id": block.block_id, "reason": reason, "page_no": page.page_no}
            metrics["would_supersede"].append(entry)
            page_record["would_supersede"].append(entry)
            if args.supersede == "none":
                survivors.append(block)
            elif args.supersede == "annotate":
                block.metadata["superseded_by"] = new_blocks[0].block_id
                block.metadata["superseded_reason"] = reason
                survivors.append(block)
            else:
                metrics["superseded_blocks"] += 1
                page_record["superseded"].append(entry)

        next_order = max((block.reading_order or -1) for block in survivors) + 1 if survivors else 0
        for offset, block in enumerate(new_blocks):
            block.reading_order = next_order + offset

        page.blocks = survivors + new_blocks
        reading = page.metadata.get("reading_order")
        if isinstance(reading, dict):
            surviving_ids = {block.block_id for block in survivors}
            ordered = [bid for bid in reading.get("ordered_block_ids", []) if bid in surviving_ids]
            ordered.extend(block.block_id for block in new_blocks)
            reading["ordered_block_ids"] = ordered
            if args.supersede != "none":
                reading["status"] = "bitmap_rect_patched"

        metrics["new_blocks"] += len(new_blocks)
        metrics["new_characters"] += sum(len(block.text or "") for block in new_blocks)
        metrics["pages"].append(page_record)
        print(f"[vlm] p{page.page_no}: new={len(new_blocks)} "
              f"missed={sum(item['missed_lines'] for item in page_record['new_blocks'])} "
              f"vlm_total={metrics['vlm_seconds']:.1f}s", file=sys.stderr, flush=True)

    characters_after = sum(len(block.text or "") for page in document.pages for block in page.blocks)
    metrics["characters_before"] = characters_before
    metrics["characters_after"] = characters_after
    metrics["blocks_after"] = sum(len(page.blocks) for page in document.pages)

    document.to_json(output_json)
    (args.output / "patch-manifest.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    with (args.output / OCR_ARTIFACT).open("w", encoding="utf-8") as handle:
        for record in ocr_records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    with (args.output / MISSED_ARTIFACT).open("w", encoding="utf-8") as handle:
        for record in missed_records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(json.dumps({k: v for k, v in metrics.items()
                      if k not in {"unverified", "inconclusive", "would_supersede", "underread", "pages"}},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
