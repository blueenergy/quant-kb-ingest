"""Adapter from Tushare financial_income rows to research facts."""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from stock_data_access.research_facts import (
    decimal_str,
    fact_alignment_key,
    load_fact_metrics,
    normalize_period,
    normalize_ts_code,
    validate_fact,
)

INCOME_FIELD_UNITS = {
    "revenue": "元",
    "total_revenue": "元",
    "operate_profit": "元",
    "n_income": "元",
    "n_income_attr_p": "元",
    "basic_eps": "元/股",
}


def _metric_for_field(field: str, registry: Mapping[str, Any]) -> Optional[str]:
    for name, spec in registry.items():
        if spec.get("tushare_field") == field:
            return name
    return None


def tushare_income_facts(
    rows: Iterable[Mapping[str, Any]],
    *,
    extractor_version: str = "tushare-p1",
    confidence_auto: float = 0.99,
) -> List[Dict[str, Any]]:
    """Convert raw income rows to validated fact dicts.

    Tushare can return duplicate rows for the same (ts_code, end_date,
    report_type); they collapse onto the same fact_id and deterministic first
    non-null value wins.
    """
    registry = load_fact_metrics()
    by_key: Dict[tuple, Dict[str, Any]] = {}
    for row in rows:
        report_type = str(row.get("report_type") or "").strip()
        if report_type and report_type not in ("1", "1.0"):
            # Only consolidated statements are comparable by default.
            continue
        ts_code = normalize_ts_code(row.get("ts_code"))
        period = normalize_period(row.get("end_date"))
        if not ts_code or not period:
            continue
        ann_date = str(row.get("ann_date") or row.get("f_ann_date") or "")
        doc_id = f"tushare:income:{ts_code}:{period}:{report_type or '1'}"
        for field, unit in INCOME_FIELD_UNITS.items():
            value = row.get(field)
            if value is None or value == "":
                continue
            metric = _metric_for_field(field, registry)
            if not metric:
                continue
            raw_fact = {
                "doc_id": doc_id,
                "knowledge_id": "",
                "chunk_id": "",
                "page": 1,
                "source_type": "tushare",
                "ts_code": ts_code,
                "company": "",
                "period": period,
                "period_basis": "actual",
                "metric": metric,
                "caliber": "reported",
                "value_raw": str(value),
                "unit_raw": unit,
                "quote": f"Tushare income {field}={value} ts_code={ts_code} end_date={period} report_type={report_type or '1'} ann_date={ann_date}",
                "confidence": 0.99,
                "extractor_version": extractor_version,
                "model": "tushare_adapter",
                "review_status": "auto" if 0.99 >= confidence_auto else "needs_review",
                "ann_date": ann_date,
                "report_type": report_type or "1",
            }
            fact = validate_fact(raw_fact, registry=registry)
            key = fact_alignment_key(fact)
            if key not in by_key:
                by_key[key] = fact
    return sorted(
        by_key.values(),
        key=lambda f: (f["ts_code"], f["period"], f["metric"], f["doc_id"]),
    )


def fetch_income_rows(
    trading_db,
    *,
    ts_codes: Optional[Sequence[str]] = None,
    periods: Optional[Sequence[str]] = None,
    limit: int = 5000,
) -> List[Dict[str, Any]]:
    query: Dict[str, Any] = {}
    if ts_codes:
        query["ts_code"] = {"$in": [normalize_ts_code(c) for c in ts_codes if c]}
    if periods:
        query["end_date"] = {"$in": [normalize_period(p) for p in periods if p]}
    cursor = trading_db["financial_income"].find(query).limit(max(1, int(limit)))
    return [dict(row) for row in cursor]


def facts_from_db(
    trading_db,
    *,
    ts_codes: Optional[Sequence[str]] = None,
    periods: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    return tushare_income_facts(
        fetch_income_rows(trading_db, ts_codes=ts_codes, periods=periods)
    )
