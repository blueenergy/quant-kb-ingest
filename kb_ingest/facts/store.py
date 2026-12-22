"""Mongo persistence for research facts (quant_data.research_facts)."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Mapping, Optional

from pymongo import ASCENDING, ReturnDocument

from stock_data_access.research_facts import (
    RESEARCH_FACTS_COLLECTION,
    ensure_research_fact_indexes,
    validate_fact,
)


def utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


class ResearchFactStore:
    def __init__(self, db, collection_name: str = RESEARCH_FACTS_COLLECTION):
        self.db = db
        self.collection = db[collection_name]

    def ensure_indexes(self) -> None:
        ensure_research_fact_indexes(self.collection)

    def upsert_many(self, facts: Iterable[Mapping[str, Any]]) -> int:
        now = utcnow()
        count = 0
        for raw in facts:
            row = validate_fact(raw)
            row["ingested_at"] = now
            row["updated_at"] = now
            self.collection.update_one(
                {"fact_id": row["fact_id"]},
                {"$set": row, "$setOnInsert": {"created_at": now}},
                upsert=True,
            )
            count += 1
        return count

    def delete_for_doc(self, doc_id: str) -> int:
        res = self.collection.delete_many({"doc_id": doc_id})
        return int(res.deleted_count)

    def replace_for_doc(self, doc_id: str, facts: Iterable[Mapping[str, Any]]) -> int:
        self.delete_for_doc(doc_id)
        return self.upsert_many(facts)

    def list_facts(
        self,
        *,
        ts_code: Optional[str] = None,
        period: Optional[str] = None,
        metric: Optional[str] = None,
        doc_id: Optional[str] = None,
        review_status: Optional[str] = None,
        limit: int = 200,
    ) -> List[Dict[str, Any]]:
        query: Dict[str, Any] = {}
        if ts_code:
            query["ts_code"] = ts_code
        if period:
            query["period"] = period
        if metric:
            query["metric"] = metric
        if doc_id:
            query["doc_id"] = doc_id
        if review_status:
            query["review_status"] = review_status
        cursor = (
            self.collection.find(query)
            .sort(
                [
                    ("ts_code", ASCENDING),
                    ("period", ASCENDING),
                    ("metric", ASCENDING),
                    ("source_type", ASCENDING),
                    ("doc_id", ASCENDING),
                    ("page", ASCENDING),
                ]
            )
            .limit(max(1, int(limit)))
        )
        rows = []
        for doc in cursor:
            row = dict(doc)
            row.pop("_id", None)
            rows.append(row)
        return rows
