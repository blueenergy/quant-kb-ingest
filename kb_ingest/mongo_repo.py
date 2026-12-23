"""Mongo repositories for the KB ingest worker.

Collections (database ``finance`` by default):
  - ``kb_documents``: document metadata, knowledge_ids, ingest state
  - ``kb_ingest_jobs``: lease-based work queue shared with quant-api
  - ``kb_tables``: cleaned structured tables (P1-B)
  - ``research_facts`` lives in ``quant_data`` (P1-C)
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Mapping, Optional

from pymongo import ASCENDING, DESCENDING, ReturnDocument

KB_DOCUMENTS = "kb_documents"
KB_INGEST_JOBS = "kb_ingest_jobs"
KB_TABLES = "kb_tables"
RESEARCH_FACTS = "research_facts"


def utcnow() -> datetime:
    """Naive UTC timestamp (consistent with Mongo date comparisons here)."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _public(doc: Optional[Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
    if doc is None:
        return None
    row = dict(doc)
    row.pop("_id", None)
    return row


class KbRepository:
    def __init__(self, db):
        self.db = db
        self.documents = db[KB_DOCUMENTS]
        self.jobs = db[KB_INGEST_JOBS]
        self.tables = db[KB_TABLES]

    # ── indexes ─────────────────────────────────────────────────────────
    def ensure_indexes(self) -> None:
        self.documents.create_index([("doc_id", ASCENDING)], unique=True)
        self.documents.create_index([("sha256", ASCENDING)])
        self.documents.create_index([("status", ASCENDING), ("updated_at", DESCENDING)])
        self.jobs.create_index(
            [("status", ASCENDING), ("next_attempt_at", ASCENDING), ("created_at", ASCENDING)]
        )
        self.jobs.create_index([("doc_id", ASCENDING), ("created_at", DESCENDING)])
        self.jobs.create_index([("lease_expires_at", ASCENDING)])
        self.tables.create_index([("table_id", ASCENDING)], unique=True)
        self.tables.create_index([("doc_id", ASCENDING), ("page", ASCENDING)])

    # ── documents ───────────────────────────────────────────────────────
    def get_document(self, doc_id: str) -> Optional[Dict[str, Any]]:
        return _public(self.documents.find_one({"doc_id": doc_id}))

    def update_document(self, doc_id: str, fields: Mapping[str, Any]) -> None:
        payload = dict(fields)
        payload["updated_at"] = utcnow()
        self.documents.update_one({"doc_id": doc_id}, {"$set": payload})

    def set_document_paths(
        self, doc_id: str, *, processed_pdf: str, source_pdf: str
    ) -> None:
        self.update_document(
            doc_id, {"processed_pdf_path": processed_pdf, "source_pdf_path": source_pdf}
        )

    # ── queue ───────────────────────────────────────────────────────────
    def enqueue_job(
        self,
        doc_id: str,
        *,
        kind: str = "ingest",
        job_id: Optional[str] = None,
        stored_path: str = "",
        filename: str = "",
        sha256: str = "",
        requested_by: str = "system",
    ) -> str:
        jid = job_id or uuid.uuid4().hex
        now = utcnow()
        self.jobs.insert_one(
            {
                "job_id": jid,
                "doc_id": doc_id,
                "kind": kind,
                "status": "queued",
                "attempts": 0,
                "stored_path": stored_path,
                "filename": filename,
                "sha256": sha256,
                "requested_by": requested_by,
                "next_attempt_at": now,
                "created_at": now,
                "updated_at": now,
            }
        )
        return jid

    def claim_next_job(
        self, worker_id: str, *, lease_seconds: int = 600
    ) -> Optional[Dict[str, Any]]:
        """Atomically claim the next queued job or an expired lease."""
        now = utcnow()
        lease_until = now + timedelta(seconds=max(1, int(lease_seconds)))
        query = {
            "$or": [
                {
                    "$and": [
                        {"status": "queued"},
                        {
                            "$or": [
                                {"next_attempt_at": {"$exists": False}},
                                {"next_attempt_at": {"$lte": now}},
                            ]
                        },
                    ]
                },
                {"status": "running", "lease_expires_at": {"$lte": now}},
            ]
        }
        update = {
            "$set": {
                "status": "running",
                "worker_id": worker_id,
                "lease_expires_at": lease_until,
                "claimed_at": now,
                "updated_at": now,
            },
            "$inc": {"attempts": 1},
        }
        job = self.jobs.find_one_and_update(
            query,
            update,
            sort=[("next_attempt_at", ASCENDING), ("created_at", ASCENDING)],
            return_document=ReturnDocument.AFTER,
        )
        return _public(job)

    def renew_lease(self, job_id: str, *, lease_seconds: int = 600) -> None:
        now = utcnow()
        self.jobs.update_one(
            {"job_id": job_id, "status": "running"},
            {
                "$set": {
                    "lease_expires_at": now + timedelta(seconds=max(1, int(lease_seconds))),
                    "updated_at": now,
                }
            },
        )

    def finish_job(
        self, job_id: str, *, timings: Optional[Mapping[str, Any]] = None
    ) -> None:
        now = utcnow()
        self.jobs.update_one(
            {"job_id": job_id},
            {
                "$set": {
                    "status": "done",
                    "finished_at": now,
                    "updated_at": now,
                    "timings": dict(timings or {}),
                },
                "$unset": {"lease_expires_at": ""},
            },
        )

    def fail_job(
        self,
        job_id: str,
        error: str,
        *,
        max_attempts: int = 3,
        backoff_seconds: int = 30,
    ) -> str:
        """Mark a failed attempt; requeue with backoff unless attempts exhausted.

        Returns the resulting job status (``queued`` or ``failed``).
        """
        job = self.jobs.find_one({"job_id": job_id})
        if job is None:
            return "failed"
        attempts = int(job.get("attempts") or 0)
        now = utcnow()
        if attempts >= max(1, int(max_attempts)):
            status = "failed"
            update: Dict[str, Any] = {
                "$set": {
                    "status": status,
                    "error": str(error)[:2000],
                    "finished_at": now,
                    "updated_at": now,
                },
                "$unset": {"lease_expires_at": ""},
            }
        else:
            status = "queued"
            delay = max(1, int(backoff_seconds)) * attempts
            update = {
                "$set": {
                    "status": status,
                    "error": str(error)[:2000],
                    "next_attempt_at": now + timedelta(seconds=delay),
                    "updated_at": now,
                },
                "$unset": {"lease_expires_at": ""},
            }
        self.jobs.update_one({"job_id": job_id}, update)
        return status

    # ── tables ──────────────────────────────────────────────────────────
    def replace_tables(self, doc_id: str, rows: List[Mapping[str, Any]]) -> int:
        self.tables.delete_many({"doc_id": doc_id})
        if rows:
            self.tables.insert_many([dict(r) for r in rows])
        return len(rows)

    def list_tables(self, doc_id: str) -> List[Dict[str, Any]]:
        return [
            _public(d) or {}
            for d in self.tables.find({"doc_id": doc_id}).sort("page", ASCENDING)
        ]


def make_db(mongo_uri: str, db_name: str):
    from pymongo import MongoClient

    client = MongoClient(mongo_uri)
    return client[db_name]
