"""Tests for PDF classification."""

from kb_ingest.preprocess.classify import (
    PageSignal,
    classify_pdf,
    classify_signals,
    sha256_bytes,
)


def test_text_document_is_not_scanned():
    signals = [PageSignal(page=i, text_chars=500) for i in range(1, 4)]
    result = classify_signals(signals)
    assert result.page_count == 3
    assert result.is_scanned is False
    assert result.needs_ocr is False
    assert result.text_chars == 1500


def test_scanned_document_needs_ocr_on_image_pages():
    signals = [
        PageSignal(page=1, text_chars=10, has_images=True),
        PageSignal(page=2, text_chars=5, has_images=True),
        PageSignal(page=3, text_chars=300),
    ]
    result = classify_signals(signals, min_text_chars=80)
    assert result.is_scanned is True
    assert result.ocr_pages == [1, 2]
    assert result.needs_ocr is True


def test_blank_pages_without_images_are_not_ocrd():
    signals = [PageSignal(page=1, text_chars=0, has_images=False)]
    result = classify_signals(signals)
    assert result.ocr_pages == []
    assert result.needs_ocr is False


def test_table_pages_are_reported():
    signals = [
        PageSignal(page=1, text_chars=300, table_count=2),
        PageSignal(page=2, text_chars=200),
    ]
    result = classify_signals(signals)
    assert result.table_pages == [1]
    assert result.has_tables is True


def test_classify_pdf_uses_injected_reader_and_sha():
    payload = b"%PDF-fake"
    signals = [PageSignal(page=1, text_chars=100)]
    result = classify_pdf(payload, reader=lambda _: signals)
    assert result.sha256 == sha256_bytes(payload)
    assert result.page_count == 1


def test_fully_empty_document_with_images_is_scanned():
    signals = [PageSignal(page=1, text_chars=0, has_images=True)]
    result = classify_signals(signals)
    assert result.is_scanned is True
