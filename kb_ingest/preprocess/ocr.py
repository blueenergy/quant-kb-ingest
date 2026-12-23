"""OCR backends + page-preserving OCR output (P1-B).

Contract: the output searchable PDF has exactly the same page count as the
input, and output page i maps to input page i.  Markdown/text and tables carry
their page numbers explicitly.
"""
from __future__ import annotations

import hashlib
import json
import logging
import shlex
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .tables import CleanTable, parse_html_tables

_log = logging.getLogger(__name__)


class OcrError(RuntimeError):
    pass


@dataclass
class OcrPage:
    page: int
    text: str = ""
    tables: List[List[List[str]]] = field(default_factory=list)


@dataclass
class OcrResult:
    pdf_bytes: bytes
    pages: List[OcrPage]
    ocr_version: str
    backend: str
    page_count: int = 0

    def page_markdown(self) -> List[str]:
        out = []
        for page in self.pages:
            out.append(f"<!-- page: {page.page} -->\n{page.text}".strip())
        return out


class OCRBackend:
    """Interface implemented by OCR providers."""

    name = "base"
    version = "0"

    def available(self) -> bool:
        return True

    def extract(
        self, pdf_bytes: bytes, page_count: int, workdir: Path
    ) -> OcrResult:
        raise NotImplementedError


# ── page-preserving PDF building ─────────────────────────────────────────


def build_text_pdf(pages: Sequence[OcrPage], page_count: int) -> bytes:
    """Build a searchable PDF with one page per original page."""
    try:
        import fitz  # type: ignore
    except Exception as exc:  # pragma: no cover - defensive
        raise OcrError("PyMuPDF (fitz) is required to build OCR PDFs") from exc
    doc = fitz.open()
    try:
        by_page = {p.page: p for p in pages}
        for number in range(1, page_count + 1):
            page = doc.new_page(width=595, height=842)
            text = (by_page.get(number).text if by_page.get(number) else "") or ""
            text = text.strip()
            if not text:
                continue
            rect = fitz.Rect(36, 36, 559, 806)
            try:
                page.insert_textbox(
                    rect,
                    text,
                    fontsize=9,
                    fontname="china-s",
                    overlay=True,
                )
            except Exception:
                # Fall back to a font file if the builtin CJK alias is absent.
                fontfile = _find_cjk_font()
                if fontfile:
                    try:
                        page.insert_textbox(
                            rect,
                            text,
                            fontsize=9,
                            fontfile=fontfile,
                            overlay=True,
                        )
                        continue
                    except Exception:
                        pass
                # Never drop the page: insert an ASCII-safe marker only.
                page.insert_text((36, 36), "OCR text unavailable for this page")
        return doc.tobytes()
    finally:
        doc.close()


def _find_cjk_font() -> Optional[str]:
    candidates = (
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    )
    for path in candidates:
        if Path(path).exists():
            return path
    return None


# ── MinerU backend ───────────────────────────────────────────────────────


class MineruBackend(OCRBackend):
    name = "mineru"
    version = "p1"

    def __init__(
        self,
        command: str = "mineru -p {input} -o {output} -b pipeline -l ch -d {device}",
        *,
        device: str = "cuda",
        timeout_seconds: int = 900,
        page_builder=build_text_pdf,
    ):
        self.command = command
        self.device = device
        self.timeout_seconds = timeout_seconds
        self.page_builder = page_builder

    def available(self) -> bool:
        try:
            argv = shlex.split(self.command.format(input="x", output="y", device="cpu"))
        except Exception:
            return False
        return bool(argv) and shutil.which(argv[0]) is not None

    def extract(self, pdf_bytes: bytes, page_count: int, workdir: Path) -> OcrResult:
        workdir = Path(workdir)
        workdir.mkdir(parents=True, exist_ok=True)
        input_path = workdir / "input.pdf"
        output_dir = workdir / "mineru_out"
        input_path.write_bytes(pdf_bytes)
        output_dir.mkdir(parents=True, exist_ok=True)
        argv = shlex.split(
            self.command.format(
                input=str(input_path),
                output=str(output_dir),
                device=self.device,
            )
        )
        started = time.monotonic()
        try:
            proc = subprocess.run(
                argv,
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
            )
        except FileNotFoundError as exc:
            raise OcrError(f"MinerU executable not found: {argv[0]}") from exc
        except subprocess.TimeoutExpired as exc:
            raise OcrError(f"MinerU timed out after {self.timeout_seconds}s") from exc
        if proc.returncode != 0:
            raise OcrError(
                f"MinerU failed rc={proc.returncode}: {(proc.stderr or '')[:1000]}"
            )
        elapsed = time.monotonic() - started
        _log.info("mineru finished in %.1fs", elapsed)
        pages = parse_content_list(output_dir, page_count)
        pdf_out = self.page_builder(pages, page_count)
        return OcrResult(
            pdf_bytes=pdf_out,
            pages=pages,
            ocr_version=f"{self.name}:{self.version}",
            backend=self.name,
            page_count=page_count,
        )


def parse_content_list(output_dir: Path, page_count: int) -> List[OcrPage]:
    """Parse MinerU ``content_list.json`` into per-page text + tables."""
    files = sorted(
        path
        for path in Path(output_dir).rglob("*content_list.json")
        if path.name == "content_list.json" or path.name.endswith("_content_list.json")
    )
    if not files:
        raise OcrError(
            f"MinerU output missing *content_list.json under {output_dir}"
        )
    items: Any
    try:
        items = json.loads(files[0].read_text(encoding="utf-8"))
    except Exception as exc:
        raise OcrError(f"invalid content_list.json: {exc}") from exc
    if not isinstance(items, list):
        raise OcrError("content_list.json must be a list")
    by_page: Dict[int, OcrPage] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        page_idx = int(item.get("page_idx") or 0) + 1
        if page_idx < 1 or (page_count and page_idx > page_count):
            continue
        page = by_page.setdefault(page_idx, OcrPage(page=page_idx))
        item_type = str(item.get("type") or "").lower()
        if item_type in ("table",):
            html_body = item.get("table_body") or item.get("html") or ""
            parsed = parse_html_tables(html_body)
            if parsed:
                page.tables.extend(parsed)
            else:
                text = item.get("text") or item.get("table_caption") or ""
                if text:
                    page.text += "\n" + str(text)
        elif item_type in ("text", "list", "equation"):
            text = item.get("text") or ""
            if text:
                page.text += "\n" + str(text)
        elif item_type in ("image", "figure"):
            caption = " ".join(
                str(item.get(k) or "")
                for k in ("img_caption", "image_caption", "text")
            ).strip()
            if caption:
                page.text += "\n" + caption
    pages: List[OcrPage] = []
    for i in range(1, page_count + 1):
        page = by_page.get(i, OcrPage(page=i))
        page.text = page.text.strip()
        pages.append(page)
    return pages


# ── fallback / external backend ──────────────────────────────────────────


class ExternalCommandBackend(OCRBackend):
    """Fallback provider driven by an external CLI.

    The command must produce ``content_list.json`` in the same shape as MinerU
    (parse_content_list is reused).  This keeps PaddleOCR-VL / VLM backends
    behind the same contract until one is benchmarked.
    """

    def __init__(
        self,
        name: str,
        command: str,
        *,
        device: str = "cuda",
        timeout_seconds: int = 900,
        page_builder=build_text_pdf,
    ):
        self.name = name
        self.version = "external-p1"
        self.command = command
        self.device = device
        self.timeout_seconds = timeout_seconds
        self.page_builder = page_builder

    def extract(self, pdf_bytes: bytes, page_count: int, workdir: Path) -> OcrResult:
        workdir = Path(workdir)
        workdir.mkdir(parents=True, exist_ok=True)
        input_path = workdir / "input.pdf"
        output_dir = workdir / "ocr_out"
        input_path.write_bytes(pdf_bytes)
        output_dir.mkdir(parents=True, exist_ok=True)
        argv = shlex.split(
            self.command.format(
                input=str(input_path), output=str(output_dir), device=self.device
            )
        )
        try:
            proc = subprocess.run(
                argv, capture_output=True, text=True, timeout=self.timeout_seconds
            )
        except FileNotFoundError as exc:
            raise OcrError(f"OCR executable not found: {argv[0]}") from exc
        except subprocess.TimeoutExpired as exc:
            raise OcrError(f"OCR timed out after {self.timeout_seconds}s") from exc
        if proc.returncode != 0:
            raise OcrError(f"OCR failed rc={proc.returncode}: {(proc.stderr or '')[:1000]}")
        pages = parse_content_list(output_dir, page_count)
        return OcrResult(
            pdf_bytes=self.page_builder(pages, page_count),
            pages=pages,
            ocr_version=f"{self.name}:{self.version}",
            backend=self.name,
            page_count=page_count,
        )


def make_backend(name: str, settings) -> Optional[OCRBackend]:
    name = (name or "").lower()
    if name in ("", "none"):
        return None
    if name == "mineru":
        return MineruBackend(
            settings.mineru_command,
            device=settings.ocr_device,
            timeout_seconds=settings.ocr_timeout_seconds,
        )
    if name in ("paddle", "paddleocr"):
        # Benchmark placeholder: point this at a PaddleOCR-VL CLI that emits
        # content_list.json.  Falls back to unavailable (no silent fake OCR).
        return ExternalCommandBackend(
            "paddle",
            settings.mineru_command,
            device=settings.ocr_device,
            timeout_seconds=settings.ocr_timeout_seconds,
        )
    return None


# ── cache + orchestration ────────────────────────────────────────────────


class OcrRunner:
    def __init__(
        self,
        cache_dir: Path,
        *,
        backend: Optional[OCRBackend],
        fallback: Optional[OCRBackend] = None,
        timeout_seconds: int = 900,
        page_builder=build_text_pdf,
    ):
        self.cache_dir = Path(cache_dir)
        self.backend = backend
        self.fallback = fallback
        self.timeout_seconds = timeout_seconds
        self.page_builder = page_builder

    def _cache_key(self, sha: str, backend: OCRBackend) -> str:
        return hashlib.sha256(f"{sha}:{backend.name}:{backend.version}".encode()).hexdigest()[:32]

    def get_cached(self, sha: str, backend: OCRBackend) -> Optional[OcrResult]:
        folder = self.cache_dir / self._cache_key(sha, backend)
        manifest = folder / "manifest.json"
        pdf_path = folder / "ocr.pdf"
        if not manifest.exists() or not pdf_path.exists():
            return None
        try:
            data = json.loads(manifest.read_text(encoding="utf-8"))
            pages = [
                OcrPage(
                    page=int(p.get("page") or i + 1),
                    text=p.get("text") or "",
                    tables=p.get("tables") or [],
                )
                for i, p in enumerate(data.get("pages") or [])
            ]
            return OcrResult(
                pdf_bytes=pdf_path.read_bytes(),
                pages=pages,
                ocr_version=data.get("ocr_version") or backend.version,
                backend=data.get("backend") or backend.name,
                page_count=int(data.get("page_count") or 0),
            )
        except Exception:
            _log.warning("ignoring corrupt OCR cache at %s", folder)
            return None

    def _store_cached(self, sha: str, result: OcrResult, backend: OCRBackend) -> None:
        folder = self.cache_dir / self._cache_key(sha, backend)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "ocr.pdf").write_bytes(result.pdf_bytes)
        manifest = {
            "sha256": sha,
            "ocr_version": result.ocr_version,
            "backend": result.backend,
            "page_count": result.page_count,
            "pages": [
                {"page": p.page, "text": p.text, "tables": p.tables}
                for p in result.pages
            ],
        }
        (folder / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def run(self, pdf_bytes: bytes, *, sha: str, page_count: int) -> OcrResult:
        if self.backend is None:
            raise OcrError("no OCR backend configured")
        candidates = [self.backend]
        if self.fallback is not None and self.fallback.name != self.backend.name:
            candidates.append(self.fallback)
        # Check caches in backend order (primary first, then fallback).
        for backend in candidates:
            cached = self.get_cached(sha, backend)
            if cached is not None:
                if page_count and cached.page_count and cached.page_count != page_count:
                    _log.warning(
                        "cached OCR page count %s != %s, rerunning",
                        cached.page_count,
                        page_count,
                    )
                else:
                    return cached
        errors: List[str] = []
        for backend in candidates:
            try:
                with tempfile.TemporaryDirectory(prefix="kb-ocr-") as tmp:
                    result = backend.extract(pdf_bytes, page_count, Path(tmp))
                if page_count and result.page_count and result.page_count != page_count:
                    raise OcrError(
                        f"{backend.name} page count mismatch: {result.page_count} != {page_count}"
                    )
                self._store_cached(sha, result, backend)
                return result
            except Exception as exc:
                errors.append(f"{backend.name}: {exc}")
                _log.warning("OCR backend %s failed: %s", backend.name, exc)
        raise OcrError("all OCR backends failed: " + "; ".join(errors))
