"""PDF classification: text vs scanned pages, native tables, page count."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence


class PdfReadError(RuntimeError):
    pass


@dataclass(frozen=True)
class PageSignal:
    page: int
    text_chars: int
    has_images: bool = False
    table_count: int = 0

    def is_scan_like(self, min_text_chars: int) -> bool:
        return self.text_chars < min_text_chars and self.has_images


@dataclass
class DocClassification:
    sha256: str
    page_count: int
    text_chars: int
    text_chars_by_page: List[int]
    scanned_pages: List[int]
    table_pages: List[int]
    is_scanned: bool
    needs_ocr: bool
    ocr_pages: List[int]
    has_tables: bool
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sha256": self.sha256,
            "page_count": self.page_count,
            "text_chars": self.text_chars,
            "text_chars_by_page": list(self.text_chars_by_page),
            "scanned_pages": list(self.scanned_pages),
            "table_pages": list(self.table_pages),
            "is_scanned": self.is_scanned,
            "needs_ocr": self.needs_ocr,
            "ocr_pages": list(self.ocr_pages),
            "has_tables": self.has_tables,
            "warnings": list(self.warnings),
        }


def classify_signals(
    signals: Sequence[PageSignal],
    *,
    sha256: str = "",
    min_text_chars: int = 80,
    scanned_page_ratio: float = 0.6,
) -> DocClassification:
    signals = sorted(signals, key=lambda s: s.page)
    page_count = len(signals)
    chars = [max(0, int(s.text_chars)) for s in signals]
    total_chars = sum(chars)
    scan_pages = [s.page for s in signals if s.is_scan_like(min_text_chars)]
    table_pages = [s.page for s in signals if s.table_count > 0]
    ratio = (len(scan_pages) / page_count) if page_count else 0.0
    is_scanned = bool(
        page_count
        and (
            ratio >= scanned_page_ratio
            or (total_chars == 0 and any(s.has_images for s in signals))
        )
    )
    # OCR every page with too little text that has images; for a fully scanned
    # doc that is all scan-like pages. Pages with no text and no images (blank)
    # are left alone but still preserved by the OCR PDF builder.
    ocr_pages = scan_pages
    return DocClassification(
        sha256=sha256,
        page_count=page_count,
        text_chars=total_chars,
        text_chars_by_page=chars,
        scanned_pages=scan_pages,
        table_pages=table_pages,
        is_scanned=is_scanned,
        needs_ocr=bool(ocr_pages),
        ocr_pages=ocr_pages,
        has_tables=bool(table_pages),
    )


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# A reader turns PDF bytes into per-page signals. Injectable for tests and for
# alternative PDF engines.
PageReader = Callable[[bytes], List[PageSignal]]


def read_pdf_signals(pdf_bytes: bytes) -> List[PageSignal]:
    """Read page signals with PyMuPDF (lazy import)."""
    try:
        import fitz  # type: ignore
    except Exception as exc:  # pragma: no cover - exercised only without dep
        raise PdfReadError("PyMuPDF (fitz) is required to read PDFs") from exc
    try:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    except Exception as exc:
        raise PdfReadError(f"cannot open PDF: {exc}") from exc
    out: List[PageSignal] = []
    try:
        for index, page in enumerate(doc):
            text = page.get_text("text") or ""
            chars = len("".join(text.split()))
            has_images = bool(page.get_images(full=True))
            table_count = 0
            try:
                finder = page.find_tables()
                table_count = len(getattr(finder, "tables", []) or [])
            except Exception:
                table_count = 0
            out.append(
                PageSignal(
                    page=index + 1,
                    text_chars=chars,
                    has_images=has_images,
                    table_count=table_count,
                )
            )
    finally:
        doc.close()
    return out


def classify_pdf(
    pdf_bytes: bytes,
    *,
    reader: Optional[PageReader] = None,
    min_text_chars: int = 80,
    scanned_page_ratio: float = 0.6,
) -> DocClassification:
    sha = sha256_bytes(pdf_bytes)
    signals = (reader or read_pdf_signals)(pdf_bytes)
    return classify_signals(
        signals,
        sha256=sha,
        min_text_chars=min_text_chars,
        scanned_page_ratio=scanned_page_ratio,
    )


def infer_header_from_blocks(
    blocks: Sequence[Sequence[Any]],
    bbox: Sequence[float],
    col_count: int,
    *,
    max_gap: float = 30.0,
) -> List[str]:
    """Recover a table header that PyMuPDF left outside the detected bbox.

    Financial PDFs often place the column header row immediately above the
    ruled grid, so ``find_tables`` omits it.  Pick the closest text block
    above the table with horizontal overlap whose line/whitespace tokens fill
    exactly the table's columns and contain at least one period token.
    """
    if col_count < 2 or len(bbox) < 4:
        return []
    left, top, right, bottom = (float(v) for v in bbox[:4])
    candidates: List[tuple[float, str]] = []
    for block in blocks or []:
        if len(block) < 5:
            continue
        x0, y0, x1, y1 = (float(v) for v in block[:4])
        text = str(block[4] or "")
        if y1 > top + 2.0 or top - y1 > max_gap:
            continue
        overlap = min(x1, right) - max(x0, left)
        if overlap <= 0 or overlap < 0.4 * max(1.0, x1 - x0):
            continue
        if not text.strip():
            continue
        candidates.append((y1, text))
    candidates.sort(key=lambda item: item[0], reverse=True)
    for _, text in candidates:
        tokens: List[str] = []
        for line in text.splitlines():
            tokens.extend(line.split())
        if len(tokens) != col_count:
            continue
        if any(
            len(tok) >= 4
            and tok[:4].isdigit()
            and tok[:4].startswith(("19", "20"))
            for tok in tokens
        ):
            return [tok.strip() for tok in tokens]
    return []


def extract_native_tables(
    pdf_bytes: bytes, pages: Optional[Sequence[int]] = None
) -> List[Dict[str, Any]]:
    """Extract native PDF tables with PyMuPDF.

    Returns ``[{"page": int, "index": int, "rows": [[...]], "bbox": ...}]``.
    """
    try:
        import fitz  # type: ignore
    except Exception as exc:  # pragma: no cover - defensive
        raise PdfReadError("PyMuPDF (fitz) is required to extract tables") from exc
    wanted = set(pages or [])
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    out: List[Dict[str, Any]] = []
    try:
        for page_index, page in enumerate(doc):
            page_no = page_index + 1
            if wanted and page_no not in wanted:
                continue
            try:
                finder = page.find_tables()
            except Exception:
                continue
            for index, table in enumerate(getattr(finder, "tables", []) or []):
                try:
                    rows = table.extract() or []
                except Exception:
                    continue
                bbox = getattr(table, "bbox", None)
                header_hint: List[str] = []
                if bbox:
                    try:
                        blocks = page.get_text("blocks") or []
                        header_hint = infer_header_from_blocks(
                            blocks,
                            bbox,
                            int(getattr(table, "col_count", 0) or 0),
                        )
                    except Exception:
                        header_hint = []
                out.append(
                    {
                        "page": page_no,
                        "index": index,
                        "rows": rows,
                        "bbox": list(bbox) if bbox else None,
                        "page_header": header_hint,
                    }
                )
    finally:
        doc.close()
    return out
