"""Tests for the ingest state machine, idempotency and queue leases."""

from datetime import timedelta
from pathlib import Path

import mongomock
import pytest

from kb_ingest.config import IngestSettings
from kb_ingest.mongo_repo import KbRepository, utcnow
from kb_ingest.preprocess.classify import DocClassification
from kb_ingest.preprocess.ocr import OcrPage, OcrResult
from kb_ingest.worker import IngestPipeline, IngestWorker

PDF = b"%PDF-1.4 fake content"


def _settings(tmp_path, **overrides):
    kwargs = dict(
        weknora_kb_id="kb-1",
        upload_dir=str(tmp_path / "uploads"),
        processed_dir=str(tmp_path / "processed"),
        parse_timeout_seconds=5,
        parse_poll_seconds=0.01,
        max_attempts=2,
        retry_backoff_seconds=1,
        table_min_rows=2,
        table_min_cols=2,
    )
    kwargs.update(overrides)
    return IngestSettings(**kwargs)


def _classification(needs_ocr=False, table_pages=None):
    table_pages = table_pages or []
    return DocClassification(
        sha256="",
        page_count=2,
        text_chars=0 if needs_ocr else 400,
        text_chars_by_page=[0, 0] if needs_ocr else [200, 200],
        scanned_pages=[1, 2] if needs_ocr else [],
        table_pages=table_pages,
        is_scanned=needs_ocr,
        needs_ocr=needs_ocr,
        ocr_pages=[1, 2] if needs_ocr else [],
        has_tables=bool(table_pages),
    )


class FakeWeKnora:
    def __init__(self):
        self.uploads = []
        self.reparsed = []
        self.waited = []
        self.deleted = []
        self.knowledge = {}
        self.counter = 0
        self.fail_upload = False

    def upload_file(self, file_bytes, filename, metadata, *, content_type="application/pdf", timeout=180.0):
        if self.fail_upload:
            raise RuntimeError("weknora upload failed")
        self.counter += 1
        kid = f"k-{self.counter}"
        self.knowledge[kid] = file_bytes
        self.uploads.append(
            {
                "id": kid,
                "filename": filename,
                "metadata": metadata,
                "content_type": content_type,
                "bytes": file_bytes,
            }
        )
        return {"id": kid}

    def download_knowledge(self, kid):
        if kid not in self.knowledge:
            raise RuntimeError("HTTP 404: not found")
        return self.knowledge[kid]

    def delete_knowledge(self, kid):
        self.deleted.append(kid)
        self.knowledge.pop(kid, None)

    def wait_for_ready(self, ids, **kwargs):
        self.waited.append(list(ids))
        return {
            kid: {"knowledge_id": kid, "parse_status": "completed", "summary_status": "completed"}
            for kid in ids
        }

    def reparse(self, kid):
        self.reparsed.append(kid)


class FakeOCRRunner:
    def __init__(self, result):
        self.result = result
        self.calls = 0

    def run(self, pdf_bytes, *, sha, page_count):
        self.calls += 1
        return self.result


def _seed(repo, tmp_path, *, needs_ocr=False):
    path = tmp_path / "source.pdf"
    path.write_bytes(PDF)
    from kb_ingest.preprocess.classify import sha256_bytes

    doc_id = "DOC1"
    repo.documents.insert_one(
        {
            "doc_id": doc_id,
            "kb_id": "kb-1",
            "title": "测试年报",
            "ticker": "600519",
            "doc_type": "annual_report",
            "report_period": "2025-12-31",
            "stored_path": str(path),
            "sha256": sha256_bytes(PDF),
            "status": "pending",
            "acl": "public",
            "knowledge_ids": [],
        }
    )
    job_id = repo.enqueue_job(doc_id, stored_path=str(path), sha256=sha256_bytes(PDF))
    return doc_id, job_id, path


def test_full_ingest_uploads_body_and_table_companions(tmp_path):
    db = mongomock.MongoClient()["finance"]
    repo = KbRepository(db)
    repo.ensure_indexes()
    doc_id, job_id, _ = _seed(repo, tmp_path)
    weknora = FakeWeKnora()
    settings = _settings(tmp_path)
    pipeline = IngestPipeline(
        repo,
        settings,
        weknora,
        classifier=lambda *a, **k: _classification(table_pages=[2]),
        table_extractor=lambda *a, **k: [
            {
                "page": 2,
                "index": 0,
                "rows": [["项目", "金额"], ["营收", "170,899,152,276.3 4"]],
                "source_kind": "native",
            }
        ],
    )
    worker = IngestWorker(repo, pipeline, settings)
    assert worker.run_once() is True

    doc = repo.get_document(doc_id)
    assert doc["status"] == "active"
    assert doc["parse_status"] == "completed"
    assert doc["summary_status"] == "completed"
    assert doc["is_scanned"] is False
    assert len(doc["knowledge_ids"]) == 2
    assert doc["knowledge_id"] == doc["knowledge_ids"][0]
    body_upload = weknora.uploads[0]
    assert body_upload["filename"] == "DOC1_body.pdf"
    assert body_upload["metadata"]["chunk_kind"] == "body"
    roles = doc["knowledge_roles"]
    assert roles["body"]["knowledge_id"] == doc["knowledge_id"]
    assert roles["body"]["sha256"]
    assert roles["tables"]["2"]["knowledge_id"] == doc["knowledge_ids"][1]
    assert roles["tables"]["2"]["sha256"]
    table_upload = weknora.uploads[1]
    assert table_upload["filename"] == "DOC1_table_p2.md"
    assert table_upload["metadata"]["chunk_kind"] == "table"
    assert table_upload["metadata"]["page"] == 2
    assert "170,899,152,276.34" in table_upload["bytes"].decode()
    assert weknora.waited[0] == doc["knowledge_ids"]

    tables = repo.list_tables(doc_id)
    assert len(tables) == 1
    assert tables[0]["page"] == 2
    assert tables[0]["rows"][0][1] == "170,899,152,276.34"

    job = db["kb_ingest_jobs"].find_one({"job_id": job_id})
    assert job["status"] == "done"
    assert "total_seconds" in job["timings"]


def test_retry_reuses_uploaded_knowledge_roles(tmp_path):
    db = mongomock.MongoClient()["finance"]
    repo = KbRepository(db)
    doc_id, _, _ = _seed(repo, tmp_path)
    weknora = FakeWeKnora()
    settings = _settings(tmp_path)
    pipeline = IngestPipeline(
        repo, settings, weknora, classifier=lambda *a, **k: _classification()
    )
    # Simulate a previous attempt that uploaded the body, then crashed before
    # writing back document status.
    from kb_ingest.preprocess.classify import sha256_bytes

    weknora.knowledge["k-existing"] = PDF
    repo.update_document(
        doc_id,
        {
            "knowledge_roles": {
                "body": {"knowledge_id": "k-existing", "sha256": sha256_bytes(PDF)},
                "tables": {},
            }
        },
    )
    job = repo.claim_next_job("w")
    result = pipeline.process(job)
    assert result["knowledge_ids"] == ["k-existing"]
    assert weknora.uploads == []
    doc = repo.get_document(doc_id)
    assert doc["status"] == "active"


def test_changed_table_companion_replaces_stale_knowledge(tmp_path):
    db = mongomock.MongoClient()["finance"]
    repo = KbRepository(db)
    repo.ensure_indexes()
    doc_id, _, _ = _seed(repo, tmp_path)
    from kb_ingest.preprocess.classify import sha256_bytes

    old_md = b"# old table markdown without header\n"
    weknora = FakeWeKnora()
    weknora.knowledge["k-old"] = old_md
    repo.update_document(
        doc_id,
        {
            "knowledge_roles": {
                "body": {"knowledge_id": "k-body", "sha256": sha256_bytes(PDF)},
                "tables": {
                    "2": {"knowledge_id": "k-old", "page": 2, "table_ids": ["tbl_old"]}
                },
            }
        },
    )
    weknora.knowledge["k-body"] = PDF
    settings = _settings(tmp_path)
    pipeline = IngestPipeline(
        repo,
        settings,
        weknora,
        classifier=lambda *a, **k: _classification(table_pages=[2]),
        table_extractor=lambda *a, **k: [
            {
                "page": 2,
                "index": 0,
                "rows": [["项目", "2025A"], ["营业收入(亿元)", "1721"]],
                "source_kind": "native",
            }
        ],
    )
    job = repo.claim_next_job("w")
    result = pipeline.process(job)
    assert weknora.deleted == ["k-old"]
    assert len(weknora.uploads) == 1
    new_id = result["knowledge_ids"][-1]
    assert new_id != "k-old"
    assert weknora.knowledge[new_id].decode().startswith("# 测试年报")


def test_scanned_document_uses_ocr_output_and_ocr_tables(tmp_path):
    db = mongomock.MongoClient()["finance"]
    repo = KbRepository(db)
    doc_id, _, _ = _seed(repo, tmp_path, needs_ocr=True)
    weknora = FakeWeKnora()
    settings = _settings(tmp_path)
    ocr_result = OcrResult(
        pdf_bytes=b"%PDF OCR",
        pages=[
            OcrPage(page=1, text="扫描页"),
            OcrPage(
                page=2,
                text="表格页",
                tables=[[["项目", "金额"], ["营收", "1,000"]]],
            ),
        ],
        ocr_version="mineru:p1",
        backend="mineru",
        page_count=2,
    )
    runner = FakeOCRRunner(ocr_result)
    pipeline = IngestPipeline(
        repo,
        settings,
        weknora,
        ocr_runner=runner,
        classifier=lambda *a, **k: _classification(needs_ocr=True, table_pages=[2]),
    )
    job = repo.claim_next_job("w")
    result = pipeline.process(job)
    assert runner.calls == 1
    assert result["ocr"] is True
    doc = repo.get_document(doc_id)
    assert doc["ocr_version"] == "mineru:p1"
    assert doc["is_scanned"] is True
    assert Path(doc["processed_pdf_path"]).read_bytes() == b"%PDF OCR"
    assert weknora.uploads[0]["bytes"] == b"%PDF OCR"
    assert len(repo.list_tables(doc_id)) == 1


def test_needs_ocr_without_runner_fails(tmp_path):
    repo = KbRepository(mongomock.MongoClient()["finance"])
    doc_id, _, _ = _seed(repo, tmp_path)
    pipeline = IngestPipeline(
        repo,
        _settings(tmp_path),
        FakeWeKnora(),
        ocr_runner=None,
        classifier=lambda *a, **k: _classification(needs_ocr=True),
    )
    with pytest.raises(Exception):
        pipeline.process(repo.claim_next_job("w"))


def test_worker_failure_requeues_then_marks_failed(tmp_path):
    db = mongomock.MongoClient()["finance"]
    repo = KbRepository(db)
    doc_id, job_id, _ = _seed(repo, tmp_path)
    weknora = FakeWeKnora()
    weknora.fail_upload = True
    settings = _settings(tmp_path, max_attempts=2, retry_backoff_seconds=0)
    pipeline = IngestPipeline(
        repo, settings, weknora, classifier=lambda *a, **k: _classification()
    )
    worker = IngestWorker(repo, pipeline, settings)

    assert worker.run_once() is True
    job = db["kb_ingest_jobs"].find_one({"job_id": job_id})
    assert job["status"] == "queued"
    assert job["attempts"] == 1
    assert repo.get_document(doc_id)["status"] == "pending"

    # Make the requeued job claimable immediately.
    db["kb_ingest_jobs"].update_one(
        {"job_id": job_id}, {"$set": {"next_attempt_at": utcnow() - timedelta(seconds=1)}}
    )
    assert worker.run_once() is True
    job = db["kb_ingest_jobs"].find_one({"job_id": job_id})
    assert job["status"] == "failed"
    assert repo.get_document(doc_id)["status"] == "failed"
    assert "weknora upload failed" in repo.get_document(doc_id)["ingest_error"]


def test_sha_mismatch_is_rejected(tmp_path):
    repo = KbRepository(mongomock.MongoClient()["finance"])
    _, _, path = _seed(repo, tmp_path)
    path.write_bytes(b"tampered")
    pipeline = IngestPipeline(
        repo, _settings(tmp_path), FakeWeKnora(), classifier=lambda *a, **k: _classification()
    )
    with pytest.raises(Exception, match="sha256 mismatch"):
        pipeline.process(repo.claim_next_job("w"))


def test_expired_lease_is_reclaimed(tmp_path):
    repo = KbRepository(mongomock.MongoClient()["finance"])
    doc_id, job_id, _ = _seed(repo, tmp_path)
    job = repo.claim_next_job("w1", lease_seconds=1)
    assert job["worker_id"] == "w1"
    assert repo.claim_next_job("w2", lease_seconds=1) is None
    repo.jobs.update_one(
        {"job_id": job_id},
        {"$set": {"lease_expires_at": utcnow() - timedelta(seconds=1)}},
    )
    reclaimed = repo.claim_next_job("w2", lease_seconds=60)
    assert reclaimed["worker_id"] == "w2"
    assert reclaimed["attempts"] == 2


def test_reparse_job_calls_weknora_reparse(tmp_path):
    db = mongomock.MongoClient()["finance"]
    repo = KbRepository(db)
    doc_id, _, _ = _seed(repo, tmp_path)
    repo.update_document(
        doc_id,
        {
            "knowledge_roles": {
                "body": {"knowledge_id": "k-body"},
                "tables": {"2": {"knowledge_id": "k-tbl", "page": 2}},
            }
        },
    )
    repo.jobs.update_many({}, {"$set": {"status": "cancelled"}})
    weknora = FakeWeKnora()
    job_id = repo.enqueue_job(doc_id, kind="reparse", stored_path="")
    pipeline = IngestPipeline(
        repo, _settings(tmp_path), weknora, classifier=lambda *a, **k: _classification()
    )
    job = repo.claim_next_job("w")
    result = pipeline.process(job)
    assert weknora.reparsed == ["k-body", "k-tbl"]
    assert result["reparsed"] == ["k-body", "k-tbl"]
    doc = repo.get_document(doc_id)
    assert doc["status"] == "active"
    assert doc["knowledge_ids"] == ["k-body", "k-tbl"]
