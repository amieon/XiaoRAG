"""Prepare multi-format documents as auditable page packages for single-page parsing."""
from __future__ import annotations

import hashlib
import json
import mimetypes
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any
import zipfile

from .archive_security import iter_archive_documents_safely
from .docx_tables import table_structure as docx_table_structure
from .native_tables import (
    pptx_table_structure,
    xlsx_data_regions,
    xlsx_sheet_structure,
)
from .process_output import decode_process_output


SCHEMA_VERSION = "page-package.v1"
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".gif", ".webp"}
MUPDF_WORKER_TIMEOUT_SECONDS = 600


class NativeProcessError(RuntimeError):
    """A native worker exited instead of returning a Python parsing result."""

    def __init__(
        self,
        stage: str,
        source_path: str,
        *,
        page_no: int | None = None,
        exit_code: int | None = None,
        timed_out: bool = False,
        detail: str = "",
    ) -> None:
        self.stage = stage
        self.source_path = source_path
        self.page_no = page_no
        self.exit_code = exit_code
        self.returncode = exit_code
        self.timed_out = timed_out
        parts = [f"native_process_failed:{stage}", f"source={source_path}"]
        if page_no is not None:
            parts.append(f"page={page_no}")
        if timed_out:
            parts.append(f"timeout={MUPDF_WORKER_TIMEOUT_SECONDS}s")
        elif exit_code is not None:
            parts.append(f"exit={exit_code}")
            parts.append(f"hex=0x{exit_code & 0xFFFFFFFF:08X}")
        normalized_detail = " ".join(detail.split())[-1000:]
        if normalized_detail:
            parts.append(f"detail={normalized_detail}")
        super().__init__(":".join(parts))


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def detect_format(path: str | Path) -> str:
    """Identify supported formats from content where practical, extension otherwise."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(source)
    suffix = source.suffix.lower()
    with source.open("rb") as stream:
        head = stream.read(16)
    if head.startswith(b"%PDF-"):
        return "pdf"
    if head.startswith((b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff", b"GIF8", b"BM", b"II*\x00", b"MM\x00*", b"RIFF")):
        return "image"
    if zipfile.is_zipfile(source):
        with zipfile.ZipFile(source) as archive:
            names = set(archive.namelist())
        if "word/document.xml" in names:
            return "docx"
        if "ppt/presentation.xml" in names:
            return "pptx"
        if "xl/workbook.xml" in names:
            return "xlsx"
        return "zip"
    if suffix in {".tar", ".tgz", ".gz", ".bz2", ".xz"}:
        if tarfile.is_tarfile(source):
            return "tar"
    if suffix in {".7z", ".rar", ".iso", ".ofd"}:
        return suffix[1:]
    if suffix in {".doc", ".ppt", ".pps", ".xls"}:
        return suffix[1:]
    if suffix in IMAGE_SUFFIXES:
        return "image"
    if suffix == ".pdf":
        return "pdf"
    if suffix == ".json":
        return "json"
    if suffix in {".txt", ".csv", ".md", ".xml", ".html", ".htm"}:
        return "text"
    raise ValueError(f"Unsupported input format: {source.suffix or '(no extension)'}")


def _docx_native_heading(paragraph, native_id: str) -> dict | None:
    """只接受 OOXML 大纲级别或显式 Heading/Title 样式，不猜字体和短文本。"""
    from docx.oxml.ns import qn

    style_name = str(paragraph.style.name if paragraph.style is not None else "")
    for owner, source in ((paragraph, "docx_outline"), (paragraph.style, "docx_style_outline")):
        properties = getattr(getattr(owner, "_p", None), "pPr", None)
        if properties is None:
            properties = getattr(getattr(owner, "element", None), "pPr", None)
        outline = properties.find(qn("w:outlineLvl")) if properties is not None else None
        if outline is not None:
            try:
                level = int(outline.get(qn("w:val"))) + 1
            except (TypeError, ValueError):
                continue
            if 1 <= level <= 9:
                return {
                    "source": source, "role": "heading", "heading_level": level,
                    "style_name": style_name, "native_id": native_id,
                    "text": paragraph.text,
                }
    normalized = style_name.strip().casefold()
    match = re.fullmatch(r"(?:heading|标题)\s*([1-9])", normalized)
    if match:
        return {
            "source": "docx_style", "role": "heading",
            "heading_level": int(match.group(1)), "style_name": style_name,
            "native_id": native_id, "text": paragraph.text,
        }
    if normalized in {"title", "标题"}:
        return {
            "source": "docx_style", "role": "document_title", "heading_level": 1,
            "style_name": style_name, "native_id": native_id, "text": paragraph.text,
        }
    return None


def _extract_docx(path: Path) -> dict:
    from docx import Document

    from .docx_numbering import DocxNumbering

    document = Document(path)
    numbering = DocxNumbering(document)
    sections = []
    for index, section in enumerate(document.sections):
        sections.append({
            "section": index + 1,
            "header": [p.text for p in section.header.paragraphs if p.text.strip()],
            "footer": [p.text for p in section.footer.paragraphs if p.text.strip()],
        })
    paragraphs, structure, lists = [], [], []
    for index, paragraph in enumerate(document.paragraphs):
        if not paragraph.text.strip():
            continue
        native_id = f"word/document.xml/body/paragraph/{index}"
        heading = _docx_native_heading(paragraph, native_id)
        item = {
            "index": index, "native_id": native_id,
            "style": paragraph.style.name, "text": paragraph.text,
        }
        list_structure = numbering.list_structure(paragraph, native_id)
        if heading is not None:
            item["native_structure"] = heading
            structure.append(heading)
        if list_structure is not None:
            item["list_structure"] = list_structure
            lists.append(list_structure)
        paragraphs.append(item)
    return {
        "format": "docx",
        "paragraphs": paragraphs,
        "structure": structure,
        "lists": lists,
        "tables": [[[[p.text for p in cell.paragraphs] for cell in row.cells]
                    for row in table.rows] for table in document.tables],
        "table_structures": [docx_table_structure(table) for table in document.tables],
        "sections": sections,
        "images": [part.partname for part in document.part.related_parts.values()
                   if "image/" in str(part.content_type)],
    }


def _extract_pptx(path: Path) -> dict:
    from pptx import Presentation

    presentation = Presentation(path)
    slides = []
    for index, slide in enumerate(presentation.slides):
        shapes = []
        for shape_index, shape in enumerate(slide.shapes):
            item = {"index": shape_index, "type": str(shape.shape_type), "name": shape.name}
            if getattr(shape, "has_text_frame", False):
                item["text"] = shape.text
            if getattr(shape, "has_table", False):
                item["table"] = [[cell.text for cell in row.cells] for row in shape.table.rows]
                item["table_structure"] = pptx_table_structure(shape.table)
            shapes.append(item)
        slides.append({"slide": index + 1, "shapes": shapes})
    return {"format": "pptx", "slides": slides}


def _extract_xlsx(path: Path) -> dict:
    from openpyxl import load_workbook

    workbook = load_workbook(path, data_only=False, read_only=False)
    sheets = []
    for sheet in workbook.worksheets:
        rows = []
        for row in sheet.iter_rows():
            values = [cell.value for cell in row]
            if any(value is not None for value in values):
                # 行必须带 row_number 与单元格坐标，切块层的表格通道依赖它们。
                rows.append({
                    "row_number": row[0].row,
                    "values": values,
                    "cells": [
                        {"coordinate": cell.coordinate, "column": cell.column, "value": cell.value}
                        for cell in row
                    ],
                })
        entry = {"name": sheet.title, "state": sheet.sheet_state,
                 "max_row": sheet.max_row, "max_column": sheet.max_column,
                 "merged_cells": [str(rng) for rng in sheet.merged_cells.ranges],
                 "rows": rows}
        entry["data_regions"] = xlsx_data_regions(entry)
        entry["table_structure"] = xlsx_sheet_structure(entry)
        sheets.append(entry)
    workbook.close()
    return {"format": "xlsx", "sheets": sheets}


def _read_fallback_text(path: Path) -> tuple[str, str]:
    """文本严格按 BOM／UTF-8／GB18030 解码；不把替换字符静默写进知识库。"""
    data = path.read_bytes()
    # UTF-32LE 的 BOM 也以 FF FE 开头，必须先于 UTF-16 判断。
    if data.startswith((b"\xff\xfe\x00\x00", b"\x00\x00\xfe\xff")):
        return data.decode("utf-32"), "utf-32"
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16"), "utf-16"
    for encoding in ("utf-8-sig", "gb18030"):
        try:
            return data.decode(encoding), encoding
        except UnicodeDecodeError:
            continue
    # 保留明确失败：未知编码不能用 errors=replace 伪装成成功解析。
    return data.decode("utf-8"), "utf-8"


def _extract_native(path: Path, kind: str) -> dict:
    if kind == "docx":
        return _extract_docx(path)
    if kind == "pptx":
        return _extract_pptx(path)
    if kind == "xlsx":
        return _extract_xlsx(path)
    if kind == "json":
        return {"format": "json", "value": json.loads(path.read_text(encoding="utf-8-sig"))}
    if kind == "text":
        text, encoding = _read_fallback_text(path)
        return {"format": "text", "text": text, "encoding": encoding}
    if kind in {"doc", "ppt", "pps", "xls"}:
        return {"format": kind, "extraction": "office_to_pdf_text_layer"}
    return {"format": kind}


def _render_pdf(path: Path, pages_dir: Path, dpi: int, max_pages: int | None = None) -> list[dict]:
    import pypdfium2 as pdfium
    from PIL import Image

    if not 72 <= dpi <= 400:
        raise ValueError("dpi must be between 72 and 400")
    pages_dir.mkdir(parents=True, exist_ok=True)
    scale = dpi / 72.0
    rendered = []
    with pdfium.PdfDocument(str(path)) as document:
        if max_pages is not None and len(document) > max_pages:
            raise ValueError(f"Document page count exceeds configured limit of {max_pages}")
        for index in range(len(document)):
            page = document[index]
            target = pages_dir / f"{index + 1:04d}.png"
            try:
                bitmap = page.render(scale=scale)
                try:
                    with bitmap.to_pil() as image:
                        image.convert("RGB").save(target)
                        width, height = image.size
                finally:
                    bitmap.close()
            finally:
                page.close()
            rendered.append({"page_no": index + 1, "path": target, "width": width, "height": height})
    if not rendered:
        raise ValueError(f"PDF has no pages: {path}")
    return rendered


def _office_visible_blocks(pdf_path: Path, page_no: int, scale: float) -> list[dict]:
    """Extract text boxes from a PDF generated locally from an Office source."""
    import fitz

    with fitz.open(pdf_path) as document:
        if page_no >= len(document):
            return []
        page = document[page_no]
        result = []
        for block_index, block in enumerate(page.get_text("blocks")):
            text = str(block[4]).strip()
            if not text:
                continue
            result.append({"block_id": f"rendered_text_p{page_no + 1:04d}_{block_index:04d}",
                           "block_type": "native_visible_text", "text": text,
                           "bbox": [round(float(block[0]) * scale, 2), round(float(block[1]) * scale, 2),
                                    round(float(block[2]) * scale, 2), round(float(block[3]) * scale, 2)],
                           "source": {"engine": "office_render_pdf_text", "path": f"page:{page_no + 1}"}})
        return result


def _office_visible_blocks_isolated(
    pdf_path: Path,
    page_numbers: list[int],
    scale: float,
    *,
    source_path: str,
    artifact_dir: Path,
) -> dict[int, list[dict]]:
    """Extract all Office PDF pages in one disposable native worker.

    MuPDF diagnostics are preserved even when extraction succeeds. A native
    fail-fast cannot be caught in-process, so a non-zero worker exit is turned
    into a Python exception with the original source and last started page.
    """
    artifact_dir.mkdir(parents=True, exist_ok=True)
    log_path = artifact_dir / "mupdf-worker.log"
    report_path = artifact_dir / "mupdf-worker.json"
    worker = Path(__file__).with_name("mupdf_worker.py")
    with tempfile.TemporaryDirectory(prefix="mupdf-request-") as request_dir:
        request_path = Path(request_dir) / "request.json"
        events_path = Path(request_dir) / "events.jsonl"
        _write_json(request_path, {
            "pdf_path": str(pdf_path),
            "page_numbers": page_numbers,
            "scale": scale,
        })
        timed_out = False
        try:
            completed = subprocess.run(
                [sys.executable, str(worker), str(request_path), str(events_path)],
                capture_output=True,
                timeout=MUPDF_WORKER_TIMEOUT_SECONDS,
                check=False,
            )
            returncode = completed.returncode
            stdout = completed.stdout
            stderr = completed.stderr
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            returncode = None
            stdout = exc.stdout
            stderr = exc.stderr
        event_output = (
            events_path.read_text(encoding="utf-8") if events_path.is_file() else ""
        )

    stdout_diagnostics = _decode_process_output(stdout)
    stderr_diagnostics = _decode_process_output(stderr)
    diagnostics = stdout_diagnostics
    if stderr_diagnostics:
        if diagnostics and not diagnostics.endswith("\n"):
            diagnostics += "\n"
        diagnostics += stderr_diagnostics
    log_path.write_text(diagnostics, encoding="utf-8")
    events = []
    malformed_output = []
    for line in event_output.splitlines():
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            malformed_output.append(line)
            continue
        if isinstance(event, dict):
            events.append(event)
        else:
            malformed_output.append(line)
    current_page = next(
        (
            int(event["page_no"])
            for event in reversed(events)
            if event.get("event") == "page_start" and isinstance(event.get("page_no"), int)
        ),
        None,
    )
    results = {
        int(event["page_no"]): event["blocks"]
        for event in events
        if event.get("event") == "page_result"
        and isinstance(event.get("page_no"), int)
        and isinstance(event.get("blocks"), list)
    }
    report = {
        "schema_version": "office-text-extraction.v1",
        "engine": "MuPDF",
        "isolation": "subprocess",
        "source_path": source_path,
        "requested_pages": page_numbers,
        "completed_pages": sorted(results),
        "last_started_page": current_page,
        "status": "failed" if timed_out or returncode else "success",
        "exit_code": returncode,
        "timed_out": timed_out,
        "diagnostic_log": log_path.name,
        "diagnostic_count": sum(bool(line.strip()) for line in diagnostics.splitlines()),
    }
    if timed_out or returncode:
        _write_json(report_path, report)
        raise NativeProcessError(
            "office_text_extraction",
            source_path,
            page_no=current_page,
            exit_code=returncode,
            timed_out=timed_out,
            detail=diagnostics[-2000:],
        )

    expected_pages = set(page_numbers)
    done = any(event.get("event") == "done" for event in events)
    if malformed_output or not done or set(results) != expected_pages:
        report.update({
            "status": "failed",
            "error_type": "NativeWorkerProtocolError",
            "malformed_output": malformed_output[-10:],
        })
        _write_json(report_path, report)
        raise RuntimeError(
            "native_worker_protocol_failed:office_text_extraction:"
            f"source={source_path}:page={current_page or 'unknown'}"
        )

    _write_json(report_path, report)
    if diagnostics.strip():
        print(
            f"[mupdf] diagnostics preserved for {source_path}:\n{diagnostics.rstrip()}",
            file=sys.stderr,
            flush=True,
        )
    return results


def _attach_docx_native_structure(native_blocks: list[dict], native: dict) -> list[dict]:
    """唯一同文对齐标题和列表；自动编号允许去掉已解析的渲染前缀后匹配。"""
    if native.get("format") != "docx":
        return native_blocks
    candidates_by_text = {}
    source_items = native.get("paragraphs")
    if not isinstance(source_items, list):
        # 兼容只保存 structure 清单的早期 native/objects.json。
        source_items = [
            {"native_structure": item, "text": item.get("text")}
            for item in native.get("structure", []) or [] if isinstance(item, dict)
        ]
    for item in source_items:
        # 普通正文也保留 native_id；否则模型新增标题后无法准确回写原段落。
        if not isinstance(item, dict):
            continue
        text = " ".join(str(item.get("text") or "").split()).casefold()
        if not text:
            continue
        keys = {text}
        list_structure = item.get("list_structure") or {}
        marker = list_structure.get("rendered_marker")
        if isinstance(marker, str) and marker.strip():
            keys.add(" ".join((marker.strip() + " " + text).split()).casefold())
        for key in keys:
            candidates_by_text.setdefault(key, []).append(item)
    for block in native_blocks:
        key = " ".join(str(block.get("text") or "").split()).casefold()
        candidates = candidates_by_text.get(key, [])
        if len(candidates) == 1:
            item = candidates[0]
            block["native_id"] = item.get("native_id") or (item.get("native_structure") or {}).get("native_id")
            if isinstance(item.get("native_structure"), dict):
                block["native_structure"] = item["native_structure"]
            if isinstance(item.get("list_structure"), dict):
                block["list_structure"] = item["list_structure"]
            block["native_structure_match"] = "unique_exact_text"
        elif len(candidates) > 1:
            block["native_structure_match"] = "ambiguous_exact_text"
            block["native_structure_candidate_ids"] = [
                item.get("native_id") or (item.get("native_structure") or {}).get("native_id")
                for item in candidates
            ]
    return native_blocks


def _decode_process_output(value: bytes | str | None) -> str:
    """保留原有内部入口；替换字符只允许出现在诊断日志中。"""
    return decode_process_output(value)


def _render_office(source: Path, staging: Path, converter: str | None) -> Path:
    executable = converter or os.environ.get("DOCUMENT_OFFICE_CONVERTER") or shutil.which("libreoffice") or shutil.which("soffice")
    if not executable:
        raise RuntimeError("Office rendering requires LibreOffice; set DOCUMENT_OFFICE_CONVERTER to its executable")
    staging.mkdir(parents=True, exist_ok=True)
    # 并发转换必须隔离 LibreOffice 用户配置目录，否则多个 soffice 会争抢同一实例。
    profile = (staging / "libreoffice-profile").resolve()
    command = [
        executable, f"-env:UserInstallation={profile.as_uri()}", "--headless",
        "--convert-to", "pdf", "--outdir", str(staging), str(source),
    ]
    # 捕获原始字节，由 _decode_process_output 处理 Windows 本地编码。
    completed = subprocess.run(command, capture_output=True, timeout=180, check=False)
    target = staging / f"{source.stem}.pdf"
    if completed.returncode or not target.is_file():
        detail = (_decode_process_output(completed.stderr) or _decode_process_output(completed.stdout)).strip()
        raise RuntimeError(f"Office to PDF conversion failed for {source.name}: {detail or completed.returncode}")
    return target


def _render_image(path: Path, pages_dir: Path, max_pages: int | None = None) -> list[dict]:
    from PIL import Image, ImageSequence

    pages_dir.mkdir(parents=True, exist_ok=True)
    result = []
    with Image.open(path) as source:
        for index, frame in enumerate(ImageSequence.Iterator(source)):
            if max_pages is not None and index >= max_pages:
                raise ValueError(f"Document page count exceeds configured limit of {max_pages}")
            target = pages_dir / f"{index + 1:04d}.png"
            image = frame.convert("RGB")
            image.save(target)
            result.append({"page_no": index + 1, "path": target, "width": image.width, "height": image.height})
    return result


def prepare_document(source: str | Path, output: str | Path, *, dpi: int = 150,
                     office_converter: str | None = None, max_pages: int | None = None,
                     pdf_native_blocks: bool = True) -> dict:
    """预处理单个文档，或以惰性 BFS 展开并处理压缩包成员。"""
    source_path = Path(source).resolve()
    kind = detect_format(source_path)
    if kind in {"zip", "tar"}:
        return _prepare_archive(
            source_path, output, kind=kind, dpi=dpi,
            office_converter=office_converter, max_pages=max_pages,
            pdf_native_blocks=pdf_native_blocks,
        )
    return _prepare_leaf(
        source_path, output, dpi=dpi,
        office_converter=office_converter, max_pages=max_pages,
        pdf_native_blocks=pdf_native_blocks,
    )


def _prepare_archive(source: Path, output: str | Path, *, kind: str, dpi: int,
                     office_converter: str | None, max_pages: int | None,
                     pdf_native_blocks: bool = True) -> dict:
    output = Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError("Output directory must be empty; use a new job directory")
    output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "source_name": source.name,
        "source_sha256": _sha256(source),
        "detected_format": kind,
        "mime_type": mimetypes.guess_type(source.name)[0],
        "status": "success",
        "expansion": "breadth_first_streaming",
        "document_count": 0,
        "documents": [],
    }
    remaining_pages = max_pages
    ignored_suffixes = {".ini", ".db", ".ds_store"}
    try:
        expanded = iter_archive_documents_safely(
            source, output / "_extracted", classify=detect_format,
        )
        for item in expanded:
            if Path(item.relative_path).suffix.lower() in ignored_suffixes:
                continue
            index = len(manifest["documents"]) + 1
            leaf_name = Path(item.relative_path).stem or "document"
            child_output = output / "documents" / f"{index:04d}-{leaf_name}"
            summary = {
                "path": child_output.relative_to(output).as_posix(),
                "source_path": item.source_path,
                "archive_path": item.archive_path,
                "relative_path": item.relative_path,
            }
            try:
                document_key = "archive_" + hashlib.sha256(
                    item.source_path.encode("utf-8"),
                ).hexdigest()[:16]
                child = _prepare_leaf(
                    item.path, child_output, dpi=dpi, office_converter=office_converter,
                    max_pages=remaining_pages, document_key=document_key,
                    source_name=item.source_path, archive_path=item.archive_path,
                    pdf_native_blocks=pdf_native_blocks,
                )
                if remaining_pages is not None:
                    remaining_pages -= child["page_count"]
                summary.update({
                    "status": "success",
                    "document_id": document_key,
                    "source_sha256": child["source_sha256"],
                    "detected_format": child["detected_format"],
                    "page_count": child["page_count"],
                })
            except (ValueError, RuntimeError) as exc:
                summary.update({"status": "unsupported", "error": str(exc)})
                _write_json(child_output / "manifest.json", summary)
            manifest["documents"].append(summary)
        manifest["document_count"] = len(manifest["documents"])
        manifest["counts"] = {
            status: sum(item["status"] == status for item in manifest["documents"])
            for status in ("success", "unsupported")
        }
        _write_json(output / "manifest.json", manifest)
        return manifest
    except Exception as exc:
        manifest.update(status="failed", error_type=type(exc).__name__, error=str(exc))
        _write_json(output / "manifest.json", manifest)
        raise


def _prepare_leaf(source: str | Path, output: str | Path, *, dpi: int = 150,
                  office_converter: str | None = None, max_pages: int | None = None,
                  document_key: str | None = None, source_name: str | None = None,
                  archive_path: str | None = None, pdf_native_blocks: bool = True) -> dict:
    """Create native artifacts and stable page packages for one non-archive file."""
    source, output = Path(source).resolve(), Path(output).resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Output directory must be empty; use a new job directory")
    output.mkdir(parents=True, exist_ok=True)
    kind = detect_format(source)
    manifest = {"schema_version": SCHEMA_VERSION, "source_name": source_name or source.name,
                "source_sha256": _sha256(source), "detected_format": kind,
                "mime_type": mimetypes.guess_type(source.name)[0], "status": "success",
                "page_count": 0, "pages": []}
    if archive_path is not None:
        manifest["archive_path"] = archive_path
    try:
        if kind in {"txt", "text", "json"}:
            native = _extract_native(source, kind)
            _write_json(output / "native" / "objects.json", native)
            manifest["native_only"] = True
            manifest["native_path"] = "native/objects.json"
        else:
            native = _extract_native(source, kind)
            _write_json(output / "native" / "objects.json", native)
            pdf_for_pages = source
            office_generated = False
            with tempfile.TemporaryDirectory(prefix="document-orchestrator-") as temp_dir:
                if kind in {"docx", "pptx", "xlsx", "doc", "ppt", "pps", "xls"}:
                    pdf_for_pages = _render_office(source, Path(temp_dir), office_converter)
                    office_generated = True
                if kind == "pdf" or office_generated or kind in {"doc", "ppt", "xls"}:
                    rendered = _render_pdf(
                        pdf_for_pages, output / "pages", dpi, max_pages=max_pages,
                    )
                    scale = dpi / 72.0
                    page_numbers = [page["page_no"] for page in rendered]
                    extraction: dict[str, Any] | None = None
                    if office_generated:
                        office_native_blocks = _office_visible_blocks_isolated(
                            pdf_for_pages, page_numbers, scale,
                            source_path=source_name or str(source),
                            artifact_dir=output / "native",
                        )
                        extraction = {
                            "engine": "MuPDF",
                            "isolation": "subprocess",
                            "report": "native/mupdf-worker.json",
                            "diagnostic_log": "native/mupdf-worker.log",
                        }
                    elif kind == "pdf" and pdf_native_blocks:
                        # 原生 PDF 文字层比 OCR 更准，且能补回版面检测漏框的整段文字；
                        # 抽取失败只降级为"无原生块"，不阻断解析。
                        try:
                            office_native_blocks = _office_visible_blocks_isolated(
                                pdf_for_pages, page_numbers, scale,
                                source_path=source_name or str(source),
                                artifact_dir=output / "native",
                            )
                            extraction = {
                                "engine": "MuPDF",
                                "isolation": "subprocess",
                                "scope": "pdf_text_layer",
                                "status": "success",
                                "report": "native/mupdf-worker.json",
                                "diagnostic_log": "native/mupdf-worker.log",
                                "block_count": sum(
                                    len(blocks) for blocks in office_native_blocks.values()
                                ),
                            }
                        except (NativeProcessError, RuntimeError, OSError) as exc:
                            office_native_blocks = {}
                            extraction = {
                                "engine": "MuPDF",
                                "isolation": "subprocess",
                                "scope": "pdf_text_layer",
                                "status": "failed",
                                "error": str(exc)[:500],
                            }
                    else:
                        office_native_blocks = {}
                    if extraction is not None:
                        manifest["native_text_extraction"] = extraction
                    for page in rendered:
                        native_blocks = (_attach_docx_native_structure(
                            office_native_blocks.get(page["page_no"], []), native,
                        ) if office_generated else list(
                            office_native_blocks.get(page["page_no"], [])
                        ))
                        page_no = page["page_no"]
                        page_id = f"p{page_no:04d}"
                        relative_image = page["path"].relative_to(output).as_posix()
                        package = {"schema_version": SCHEMA_VERSION, "document_id": document_key or source.stem,
                                   "page_id": page_id, "page_no": page_no,
                                   "image": {"path": relative_image, "width": page["width"],
                                             "height": page["height"], "dpi": dpi,
                                             "coordinate_system": "pixel_top_left"},
                                   "native_blocks": native_blocks,
                                   "visual_tasks": [{"task_id": f"layout_{page_id}", "task_type": "page_layout",
                                                     "bbox": [0, 0, page["width"], page["height"]],
                                                     "preferred_engine": "paddleocr_vl"}],
                                   "policy": {"native_text_preferred": True,
                                              "native_skip_requires_bbox_overlap": 0.9,
                                              "pdf_text_layer_policy": (
                                                  "use" if (kind == "pdf" and native_blocks) else
                                                  ("ignore" if kind == "pdf" else None)
                                              ),
                                              "visual_fallback": True}}
                        page_dir = output / "page_packages" / f"{page_no:04d}"
                        _write_json(page_dir / "page.json", package)
                        manifest["pages"].append({"page_no": page_no, "page_id": page_id,
                                                  "image": relative_image,
                                                  "package": (page_dir / "page.json").relative_to(output).as_posix(),
                                                  "native_block_count": len(native_blocks)})
                elif kind == "image":
                    rendered = _render_image(
                        source, output / "pages", max_pages=max_pages,
                    )
                    for page in rendered:
                        page_no = page["page_no"]
                        page_id = f"p{page_no:04d}"
                        relative_image = page["path"].relative_to(output).as_posix()
                        package = {"schema_version": SCHEMA_VERSION, "document_id": document_key or source.stem,
                                   "page_id": page_id, "page_no": page_no,
                                   "image": {"path": relative_image, "width": page["width"],
                                             "height": page["height"], "dpi": None,
                                             "coordinate_system": "pixel_top_left"},
                                   "native_blocks": [],
                                   "visual_tasks": [{"task_id": f"layout_{page_id}", "task_type": "page_layout",
                                                     "bbox": [0, 0, page["width"], page["height"]],
                                                     "preferred_engine": "paddleocr_vl"}],
                                   "policy": {"native_text_preferred": False, "visual_fallback": True}}
                        page_dir = output / "page_packages" / f"{page_no:04d}"
                        _write_json(page_dir / "page.json", package)
                        manifest["pages"].append({"page_no": page_no, "page_id": page_id,
                                                  "image": relative_image,
                                                  "package": (page_dir / "page.json").relative_to(output).as_posix(),
                                                  "native_block_count": 0})
                elif kind not in {"pdf", "docx", "pptx", "xlsx", "doc", "ppt", "pps", "xls"}:
                    raise RuntimeError(f"Format {kind} has no configured page renderer")
            manifest["native_path"] = "native/objects.json"
        manifest["page_count"] = len(manifest["pages"])
        _write_json(output / "manifest.json", manifest)
        return manifest
    except Exception as exc:
        manifest.update(status="failed", error_type=type(exc).__name__, error=str(exc))
        _write_json(output / "manifest.json", manifest)
        raise

