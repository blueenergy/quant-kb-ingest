"""Ingest worker: queue loop + document pipeline state machine.

States (job): queued → running (preprocess → uploading → parsing → done/failed).
``kb_documents.status`` mirrors the high-level state: ``pending`` →
``preprocess`` → ``uploading`` → ``parsing`` → ``active`` / ``failed``.

Idempotency: uploaded knowledge ids are persisted under
``kb_documents.knowledge_roles`` immediately, so a retried job reuses them
instead of creating duplicate knowledge entries.
"""
from __future__ import annotations

import argparse
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional

from .config import IngestSettings, get_settings
from .mongo_repo import KbRepository, make_db, utcnow
from .preprocess.classify import (
    DocClassification,
    classify_pdf,
    extract_native_tables,
    sha256_bytes,
)
from .preprocess.ocr import OcrRunner, make_backend
from .preprocess.tables import (
    CleanTable,
    clean_table,
    companion_metadata,
    tables_to_companion_markdown,
)
from .weknora_ingest import WeKnoraIngestClient

_log = logging.getLogger(__name__)


class IngestError(RuntimeError):
    pass


class IngestPipeline:
    def __init__(
        self,
        repo: KbRepository,
        settings: IngestSettings,
        weknora: WeKnoraIngestClient,
        *,
        ocr_runner: Optional[OcrRunner] = None,
        classifier: Callable[..., DocClassification] = classify_pdf,
        table_extractor: Callable[..., List[Dict[str, Any]]] = extract_native_tables,
        facts_runner=None,
    ):
        self.repo = repo
        self.settings = settings
        self.weknora = weknora
        self.ocr_runner = ocr_runner
        self.classifier = classifier
        self.table_extractor = table_extractor
        self.facts_runner = facts_runner

    # ── job entrypoint ──────────────────────────────────────────────────
    def process(self, job: Mapping[str, Any]) -> Dict[str, Any]:
        doc_id = str(job.get("doc_id") or "")
        job_id = str(job.get("job_id") or "")
        if not doc_id:
            raise IngestError("job has no doc_id")
        doc = self.repo.get_document(doc_id)
        if doc is None:
            raise IngestError(f"document not found: {doc_id}")
        if str(doc.get("status") or "") in ("deleted", "disabled"):
            return {"skipped": True, "reason": "document not active"}
        if str(job.get("kind") or "ingest") == "reparse" and self._existing_ids(doc):
            return self._reparse(doc, job)
        return self._ingest(doc, job, job_id=job_id)

    # ── reparse ─────────────────────────────────────────────────────────
    def _existing_ids(self, doc: Mapping[str, Any]) -> List[str]:
        roles = doc.get("knowledge_roles") or {}
        ids: List[str] = []
        body = (roles.get("body") or {}).get("knowledge_id")
        if body:
            ids.append(body)
        for entry in (roles.get("tables") or {}).values():
            kid = (entry or {}).get("knowledge_id")
            if kid:
                ids.append(kid)
        if not ids:
            raw = doc.get("knowledge_ids") or []
            if isinstance(raw, str):
                raw = [raw]
            ids = [str(k) for k in raw if k]
            if not ids and doc.get("knowledge_id"):
                ids = [str(doc["knowledge_id"])]
        return ids

    def _reparse(self, doc: Mapping[str, Any], job: Mapping[str, Any]) -> Dict[str, Any]:
        ids = self._existing_ids(doc)
        self.repo.update_document(
            doc["doc_id"], {"status": "uploading", "parse_status": "pending"}
        )
        for kid in ids:
            self.weknora.reparse(kid)
        self.repo.update_document(doc["doc_id"], {"status": "parsing"})
        final = self.weknora.wait_for_ready(
            ids,
            timeout_seconds=self.settings.parse_timeout_seconds,
            poll_seconds=self.settings.parse_poll_seconds,
        )
        self.repo.update_document(
            doc["doc_id"],
            {
                "status": "active",
                "parse_status": "completed",
                "summary_status": "completed",
                "knowledge_ids": ids,
                "knowledge_id": ids[0] if ids else "",
                "reparsed_at": utcnow(),
            },
        )
        return {"doc_id": doc["doc_id"], "reparsed": ids, "status": final}

    # ── ingest ──────────────────────────────────────────────────────────
    def _ingest(
        self, doc: Mapping[str, Any], job: Mapping[str, Any], *, job_id: str
    ) -> Dict[str, Any]:
        t0 = time.monotonic()
        timings: Dict[str, Any] = {}
        doc_id = str(doc["doc_id"])
        stored_path = str(job.get("stored_path") or doc.get("stored_path") or "")
        if not stored_path:
            raise IngestError("document has no stored_path")
        path = Path(stored_path)
        if not path.exists():
            # quant-api writes container paths (e.g. /app/kb_uploads/...);
            # the host worker sees the same bind-mounted files under its own
            # upload_dir. Resolve by filename as a fallback.
            candidate = Path(self.settings.upload_dir) / Path(stored_path).name
            if candidate.exists():
                path = candidate
            else:
                raise IngestError(f"stored file missing: {stored_path}")
        pdf_bytes = path.read_bytes()
        sha = sha256_bytes(pdf_bytes)
        expected = str(doc.get("sha256") or job.get("sha256") or "")
        if expected and expected != sha:
            raise IngestError(
                f"sha256 mismatch for {doc_id}: expected {expected}, got {sha}"
            )

        # 1) classify + OCR if needed
        self.repo.update_document(doc_id, {"status": "preprocess"})
        classification = self.classifier(
            pdf_bytes,
            min_text_chars=self.settings.min_text_chars_per_page,
            scanned_page_ratio=self.settings.scanned_page_ratio,
        )
        self.repo.update_document(
            doc_id,
            {
                "page_count": classification.page_count,
                "is_scanned": classification.is_scanned,
                "needs_ocr": classification.needs_ocr,
                "scanned_pages": classification.scanned_pages,
                "table_pages": classification.table_pages,
                "has_tables": classification.has_tables,
                "classification": classification.to_dict(),
            },
        )
        processed_bytes = pdf_bytes
        ocr_result = None
        if classification.needs_ocr:
            if self.ocr_runner is None:
                raise IngestError(
                    "document needs OCR but no OCR backend is configured"
                )
            self.repo.renew_lease(job_id, lease_seconds=self.settings.lease_seconds)
            ocr_result = self.ocr_runner.run(
                pdf_bytes, sha=sha, page_count=classification.page_count
            )
            processed_bytes = ocr_result.pdf_bytes
            self.repo.update_document(
                doc_id,
                {
                    "ocr_version": ocr_result.ocr_version,
                    "ocr_backend": ocr_result.backend,
                },
            )
        timings["preprocess_seconds"] = round(time.monotonic() - t0, 2)

        processed_dir = Path(self.settings.processed_dir) / doc_id
        processed_dir.mkdir(parents=True, exist_ok=True)
        processed_pdf = processed_dir / f"{sha[:12]}_processed.pdf"
        processed_pdf.write_bytes(processed_bytes)
        self.repo.set_document_paths(
            doc_id, processed_pdf=str(processed_pdf), source_pdf=str(path)
        )

        # 2) tables → Mongo + companion markdown per page
        raw_tables = self._collect_raw_tables(
            processed_bytes=processed_bytes,
            table_pages=classification.table_pages,
            ocr_result=ocr_result,
        )
        clean_tables = self._clean_tables(doc, raw_tables)
        self.repo.replace_tables(doc_id, [self._table_mongo(t) for t in clean_tables])
        companions = self._group_by_page(clean_tables)

        # 3) upload body + companions (idempotent via knowledge_roles)
        self.repo.update_document(doc_id, {"status": "uploading"})
        upload_t0 = time.monotonic()
        body_id = self._upload_body(doc, processed_pdf, processed_bytes, classification)
        table_roles = self._upload_companions(doc, companions)
        timings["upload_seconds"] = round(time.monotonic() - upload_t0, 2)

        all_ids = [body_id] + [
            r["knowledge_id"] for r in table_roles.values() if r.get("knowledge_id")
        ]
        self.repo.update_document(
            doc_id,
            {
                "status": "parsing",
                "parse_status": "pending",
                "summary_status": "pending",
                "knowledge_ids": all_ids,
                "knowledge_id": body_id,
            },
        )
        parse_t0 = time.monotonic()
        self.weknora.wait_for_ready(
            all_ids,
            timeout_seconds=self.settings.parse_timeout_seconds,
            poll_seconds=self.settings.parse_poll_seconds,
        )
        timings["parse_seconds"] = round(time.monotonic() - parse_t0, 2)

        self.repo.update_document(
            doc_id,
            {
                "status": "active",
                "parse_status": "completed",
                "summary_status": "completed",
                "knowledge_ids": all_ids,
                "knowledge_id": body_id,
                "ingested_at": utcnow(),
                "ingest_error": "",
            },
        )
        facts_info = self._run_facts(doc, clean_tables)
        timings["total_seconds"] = round(time.monotonic() - t0, 2)
        return {
            "doc_id": doc_id,
            "knowledge_ids": all_ids,
            "table_pages": sorted(companions),
            "table_count": len(clean_tables),
            "ocr": bool(ocr_result),
            "facts": facts_info,
            "timings": timings,
        }

    def _run_facts(self, doc: Mapping[str, Any], tables: List[CleanTable]) -> Dict[str, Any]:
        if self.facts_runner is None:
            return {}
        doc_id = str(doc["doc_id"])
        try:
            fresh = self.repo.get_document(doc_id) or dict(doc)
            result = self.facts_runner.run_for_doc(fresh, [t.to_mongo() for t in tables])
            count = int(result.get("stored") or len(result.get("facts") or []))
            self.repo.update_document(
                doc_id, {"facts_status": "completed", "facts_count": count}
            )
            return {
                "stored": count,
                "rule_count": result.get("rule_count", 0),
                "llm_count": result.get("llm_count", 0),
            }
        except Exception as exc:
            _log.exception("facts extraction failed for %s", doc_id)
            self.repo.update_document(
                doc_id, {"facts_status": "failed", "facts_error": str(exc)[:1000]}
            )
            return {"error": str(exc)[:300]}

    # ── table helpers ───────────────────────────────────────────────────
    def _collect_raw_tables(
        self,
        *,
        processed_bytes: bytes,
        table_pages: List[int],
        ocr_result,
    ) -> List[Dict[str, Any]]:
        if ocr_result is not None:
            out: List[Dict[str, Any]] = []
            for page in ocr_result.pages:
                for index, rows in enumerate(page.tables or []):
                    out.append(
                        {
                            "page": page.page,
                            "index": index,
                            "rows": rows,
                            "source_kind": "ocr",
                        }
                    )
            return out
        try:
            native = self.table_extractor(processed_bytes, table_pages)
        except Exception as exc:
            _log.warning("native table extraction failed: %s", exc)
            return []
        for item in native:
            item.setdefault("source_kind", "native")
        return native

    def _clean_tables(
        self, doc: Mapping[str, Any], raw_tables: List[Dict[str, Any]]
    ) -> List[CleanTable]:
        out: List[CleanTable] = []
        for item in raw_tables:
            table = clean_table(
                item.get("rows") or [],
                doc_id=str(doc["doc_id"]),
                page=int(item.get("page") or 1),
                table_index=int(item.get("index") or 0),
                caption=str(item.get("caption") or ""),
                header_hint=item.get("page_header") or None,
                source_kind=str(item.get("source_kind") or "native"),
                min_rows=self.settings.table_min_rows,
                min_cols=self.settings.table_min_cols,
            )
            if table is not None:
                out.append(table)
        return out

    @staticmethod
    def _table_mongo(table: CleanTable) -> Dict[str, Any]:
        payload = table.to_mongo()
        payload["created_at"] = utcnow()
        return payload

    @staticmethod
    def _group_by_page(tables: Iterable[CleanTable]) -> Dict[int, List[CleanTable]]:
        grouped: Dict[int, List[CleanTable]] = {}
        for table in tables:
            grouped.setdefault(table.page, []).append(table)
        return dict(sorted(grouped.items()))

    # ── uploads ─────────────────────────────────────────────────────────
    def _roles(self, doc: Mapping[str, Any]) -> Dict[str, Any]:
        # Reload the latest roles: body and table uploads save sequentially, so
        # reusing an older doc snapshot would overwrite earlier roles.
        doc_id = str(doc.get("doc_id") or "")
        fresh = self.repo.get_document(doc_id) if doc_id else None
        source = fresh if fresh is not None else doc
        roles = dict(source.get("knowledge_roles") or {})
        roles.setdefault("body", {})
        roles.setdefault("tables", {})
        return roles

    def _save_roles(self, doc_id: str, roles: Mapping[str, Any]) -> None:
        self.repo.update_document(doc_id, {"knowledge_roles": dict(roles)})

    def _existing_matches(
        self, role: Mapping[str, Any], file_bytes: bytes
    ) -> bool:
        """Check whether a previously uploaded knowledge still has this content."""
        kid = str(role.get("knowledge_id") or "")
        if not kid:
            return False
        digest = sha256_bytes(file_bytes)
        if str(role.get("sha256") or "") == digest:
            return True
        try:
            remote = self.weknora.download_knowledge(kid)
        except Exception as exc:
            text = str(exc)
            if "HTTP 404" in text or "not found" in text.lower():
                return False
            raise
        return sha256_bytes(remote) == digest

    def _upload_body(
        self,
        doc: Mapping[str, Any],
        processed_pdf: Path,
        processed_bytes: bytes,
        classification: DocClassification,
    ) -> str:
        doc_id = str(doc["doc_id"])
        roles = self._roles(doc)
        existing_role = dict(roles.get("body") or {})
        existing = existing_role.get("knowledge_id")
        digest = sha256_bytes(processed_bytes)
        if existing:
            if self._existing_matches(existing_role, processed_bytes):
                if str(existing_role.get("sha256") or "") != digest:
                    existing_role["sha256"] = digest
                    roles["body"] = existing_role
                    self._save_roles(doc_id, roles)
                return str(existing)
            self.weknora.delete_knowledge(str(existing))
        metadata = {
            "doc_id": doc_id,
            "title": doc.get("title", ""),
            "chunk_kind": "body",
            "ticker": doc.get("ticker", ""),
            "doc_type": doc.get("doc_type", ""),
            "report_period": doc.get("report_period", ""),
            "published_at": doc.get("published_at", ""),
            "industry_name": doc.get("industry_name", ""),
            "source": doc.get("source", ""),
            "page_count": classification.page_count,
            "is_scanned": classification.is_scanned,
        }
        data = self.weknora.upload_file(
            processed_bytes,
            f"{doc_id}_body.pdf",
            metadata,
            content_type="application/pdf",
        )
        kid = str(data["id"])
        roles["body"] = {
            "knowledge_id": kid,
            "filename": f"{doc_id}_body.pdf",
            "file": str(processed_pdf),
            "sha256": digest,
        }
        self._save_roles(doc_id, roles)
        return kid

    def _upload_companions(
        self,
        doc: Mapping[str, Any],
        companions: Mapping[int, List[CleanTable]],
    ) -> Dict[str, Dict[str, Any]]:
        doc_id = str(doc["doc_id"])
        roles = self._roles(doc)
        table_roles: Dict[str, Dict[str, Any]] = dict(roles.get("tables") or {})
        for page, tables in companions.items():
            key = str(page)
            existing_role = dict(table_roles.get(key) or {})
            table_ids = [t.table_id for t in tables]
            markdown = tables_to_companion_markdown(
                str(doc.get("title") or doc_id),
                page,
                tables,
                doc_id=doc_id,
            )
            markdown_bytes = markdown.encode("utf-8")
            digest = sha256_bytes(markdown_bytes)
            if existing_role.get("knowledge_id"):
                if self._existing_matches(existing_role, markdown_bytes):
                    if str(existing_role.get("sha256") or "") != digest:
                        existing_role["sha256"] = digest
                        table_roles[key] = existing_role
                        roles["tables"] = table_roles
                        self._save_roles(doc_id, roles)
                    continue
                self.weknora.delete_knowledge(str(existing_role["knowledge_id"]))
            filename = f"{doc_id}_table_p{page}.md"
            data = self.weknora.upload_file(
                markdown_bytes,
                filename,
                companion_metadata(doc, page=page, table_ids=table_ids),
                content_type="text/markdown",
            )
            kid = str(data["id"])
            table_roles[key] = {
                "knowledge_id": kid,
                "page": page,
                "table_ids": table_ids,
                "filename": filename,
                "sha256": digest,
            }
            roles["tables"] = table_roles
            self._save_roles(doc_id, roles)
        return table_roles


# ── worker loop ──────────────────────────────────────────────────────────


class IngestWorker:
    def __init__(self, repo: KbRepository, pipeline: IngestPipeline, settings: IngestSettings):
        self.repo = repo
        self.pipeline = pipeline
        self.settings = settings

    def run_once(self) -> bool:
        job = self.repo.claim_next_job(
            self.settings.worker_id, lease_seconds=self.settings.lease_seconds
        )
        if job is None:
            return False
        job_id = str(job.get("job_id") or "")
        doc_id = str(job.get("doc_id") or "")
        started = time.monotonic()
        _log.info("job %s claimed for doc %s", job_id, doc_id)
        try:
            result = self.pipeline.process(job)
            timings = dict(result.get("timings") or {})
            timings["worker_seconds"] = round(time.monotonic() - started, 2)
            self.repo.finish_job(job_id, timings=timings)
            _log.info("job %s done: %s", job_id, result)
            return True
        except Exception as exc:
            _log.exception("job %s failed", job_id)
            status = self.repo.fail_job(
                job_id,
                str(exc),
                max_attempts=self.settings.max_attempts,
                backoff_seconds=self.settings.retry_backoff_seconds,
            )
            final = status == "failed"
            self.repo.update_document(
                doc_id,
                {
                    "status": "failed" if final else "pending",
                    "ingest_error": str(exc)[:2000],
                },
            )
            return True

    def run_forever(self) -> None:  # pragma: no cover - needs live services
        _log.info("worker %s started", self.settings.worker_id)
        while True:
            try:
                worked = self.run_once()
            except Exception:
                _log.exception("worker loop error")
                worked = False
            if not worked:
                time.sleep(max(0.2, self.settings.poll_interval_seconds))


def build_pipeline(
    repo: KbRepository,
    settings: IngestSettings,
    *,
    weknora: Optional[WeKnoraIngestClient] = None,
    ocr_runner: Optional[OcrRunner] = None,
    facts_runner=None,
) -> IngestPipeline:
    client = weknora or WeKnoraIngestClient(
        settings.weknora_base_url,
        settings.weknora_kb_id,
        email=settings.weknora_admin_email,
        password=settings.weknora_admin_password,
        timeout=settings.weknora_timeout_seconds,
    )
    if ocr_runner is None:
        primary = make_backend(settings.ocr_backend, settings)
        fallback = make_backend(settings.ocr_fallback_backend, settings)
        ocr_runner = OcrRunner(
            Path(settings.processed_dir) / "ocr_cache",
            backend=primary,
            fallback=fallback,
            timeout_seconds=settings.ocr_timeout_seconds,
        )
    return IngestPipeline(
        repo, settings, client, ocr_runner=ocr_runner, facts_runner=facts_runner
    )


def main(argv: Optional[List[str]] = None) -> int:  # pragma: no cover - CLI glue
    parser = argparse.ArgumentParser(description="quant-kb-ingest worker")
    parser.add_argument("--once", action="store_true", help="process at most one job")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, str(args.log_level).upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    settings = get_settings()
    settings.ensure_dirs()
    db = make_db(settings.mongo_uri, settings.kb_db_name)
    repo = KbRepository(db)
    repo.ensure_indexes()
    from .facts.runner import FactsRunner
    from .facts.store import ResearchFactStore

    facts_db = make_db(settings.mongo_uri, settings.research_facts_db_name)
    facts_store = ResearchFactStore(facts_db)
    facts_store.ensure_indexes()
    facts_runner = FactsRunner(
        facts_store,
        extractor_version=settings.facts_extractor_version,
        confidence_auto=settings.facts_confidence_auto,
    )
    client = WeKnoraIngestClient(
        settings.weknora_base_url,
        settings.weknora_kb_id,
        email=settings.weknora_admin_email,
        password=settings.weknora_admin_password,
        timeout=settings.weknora_timeout_seconds,
    )
    try:
        pipeline = build_pipeline(
            repo, settings, weknora=client, facts_runner=facts_runner
        )
        worker = IngestWorker(repo, pipeline, settings)
        if args.once:
            worked = worker.run_once()
            return 0
        worker.run_forever()
        return 0
    finally:
        client.close()


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
