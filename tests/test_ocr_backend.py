"""Tests for OCR backends, parsing and caching."""

import json
from pathlib import Path

import pytest

from kb_ingest.preprocess.ocr import (
    ExternalCommandBackend,
    MineruBackend,
    OCRBackend,
    OcrError,
    OcrPage,
    OcrResult,
    OcrRunner,
    parse_content_list,
)


def _fake_builder(pages, page_count):
    return json.dumps(
        {"pages": [p.text for p in pages], "page_count": page_count}
    ).encode()


class FakeBackend(OCRBackend):
    name = "fake"
    version = "1"

    def __init__(self, *, fails=False):
        self.fails = fails
        self.calls = 0

    def extract(self, pdf_bytes, page_count, workdir):
        self.calls += 1
        if self.fails:
            raise OcrError("boom")
        return OcrResult(
            pdf_bytes=b"ocr-pdf",
            pages=[OcrPage(page=i, text=f"page {i}") for i in range(1, page_count + 1)],
            ocr_version="fake:1",
            backend=self.name,
            page_count=page_count,
        )


def test_parse_content_list_preserves_pages(tmp_path):
    output = tmp_path / "out"
    output.mkdir()
    items = [
        {"page_idx": 0, "type": "text", "text": "第一页"},
        {
            "page_idx": 1,
            "type": "table",
            "table_body": "<table><tr><th>项目</th><th>金额</th></tr>"
            "<tr><td>营收</td><td>1,000</td></tr></table>",
        },
        {"page_idx": 2, "type": "text", "text": "第三页"},
    ]
    (output / "content_list.json").write_text(
        json.dumps(items, ensure_ascii=False), encoding="utf-8"
    )
    pages = parse_content_list(output, 3)
    assert [p.page for p in pages] == [1, 2, 3]
    assert "第一页" in pages[0].text
    assert pages[1].tables == [
        [["项目", "金额"], ["营收", "1,000"]]
    ]
    assert "第三页" in pages[2].text


def test_parse_content_list_missing_file(tmp_path):
    with pytest.raises(OcrError):
        parse_content_list(tmp_path, 1)


def test_parse_content_list_accepts_mineru_prefixed_output(tmp_path):
    nested = tmp_path / "out" / "input" / "auto"
    nested.mkdir(parents=True)
    (nested / "input_content_list.json").write_text(
        json.dumps([{"page_idx": 0, "type": "text", "text": "prefixed"}], ensure_ascii=False),
        encoding="utf-8",
    )
    pages = parse_content_list(tmp_path / "out", 1)
    assert pages[0].text == "prefixed"


def test_cache_hit_skips_backend(tmp_path):
    backend = FakeBackend()
    runner = OcrRunner(tmp_path, backend=backend, page_builder=_fake_builder)
    first = runner.run(b"pdf", sha="sha-1", page_count=2)
    second = runner.run(b"pdf", sha="sha-1", page_count=2)
    assert backend.calls == 1
    assert second.pdf_bytes == first.pdf_bytes
    assert second.pages[1].text == "page 2"


def test_fallback_backend_used_and_cached(tmp_path):
    primary = FakeBackend(fails=True)
    fallback = FakeBackend()
    fallback.name = "fallback"
    runner = OcrRunner(
        tmp_path, backend=primary, fallback=fallback, page_builder=_fake_builder
    )
    result = runner.run(b"pdf", sha="sha-2", page_count=1)
    assert result.backend == "fallback"
    assert primary.calls == 1 and fallback.calls == 1
    # A second run reads the fallback cache (primary fails again first, then
    # fallback cache hit). No extra backend call.
    runner.run(b"pdf", sha="sha-2", page_count=1)
    assert fallback.calls == 1


def test_all_backends_fail_raises(tmp_path):
    runner = OcrRunner(tmp_path, backend=FakeBackend(fails=True), page_builder=_fake_builder)
    with pytest.raises(OcrError):
        runner.run(b"pdf", sha="x", page_count=1)


def test_page_count_mismatch_is_error(tmp_path):
    class BadBackend(FakeBackend):
        def extract(self, pdf_bytes, page_count, workdir):
            return OcrResult(
                pdf_bytes=b"x",
                pages=[OcrPage(page=1)],
                ocr_version="v",
                backend="fake",
                page_count=page_count + 1,
            )

    runner = OcrRunner(tmp_path, backend=BadBackend(), page_builder=_fake_builder)
    with pytest.raises(OcrError):
        runner.run(b"pdf", sha="z", page_count=2)


def test_mineru_availability_false_without_binary():
    backend = MineruBackend("definitely-not-a-real-binary-xyz {input}")
    assert backend.available() is False


def test_external_backend_runs_command(tmp_path):
    script = tmp_path / "fake_ocr.py"
    script.write_text(
        "import json, pathlib, sys\n"
        "out = pathlib.Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)\n"
        "(out / 'content_list.json').write_text(json.dumps("
        "[{'page_idx': 0, 'type': 'text', 'text': 'hello'}]))\n"
    )
    backend = ExternalCommandBackend(
        "paddle",
        f"python3 {script} {{input}} {{output}}",
        page_builder=_fake_builder,
    )
    result = backend.extract(b"%PDF", 1, tmp_path / "work")
    assert result.pages[0].text == "hello"
    assert result.ocr_version.startswith("paddle:")
