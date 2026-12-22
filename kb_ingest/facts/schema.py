"""Research fact schema: LLM JSON schema + canonical validation wrapper."""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional

from stock_data_access.research_facts import (
    PERIOD_BASES,
    RESEARCH_FACTS_COLLECTION,
    SOURCE_TYPES,
    RESEARCH_FACTS_DB_DEFAULT,
    ResearchFactError,
    build_fact_id,
    decimal_str,
    fact_alignment_key,
    fact_effective_decimal,
    load_fact_metrics,
    normalize_metric,
    normalize_period,
    normalize_ts_code,
    normalize_unit,
    validate_fact,
)

__all__ = [
    "FactExtractionError",
    "FACT_JSON_SCHEMA",
    "make_fact",
    "validate_fact",
    "RESEARCH_FACTS_COLLECTION",
    "RESEARCH_FACTS_DB_DEFAULT",
]

FactExtractionError = ResearchFactError


def _metric_names() -> List[str]:
    return sorted(load_fact_metrics().keys())


def FACT_JSON_SCHEMA() -> Dict[str, Any]:  # pragma: no cover - schema helper
    return {
        "name": "research_facts",
        "strict": True,
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["facts"],
            "properties": {
                "facts": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": [
                            "metric",
                            "ts_code",
                            "period",
                            "period_basis",
                            "page",
                            "quote",
                            "confidence",
                        ],
                        "properties": {
                            "metric": {"type": "string", "enum": _metric_names()},
                            "ts_code": {"type": "string"},
                            "company": {"type": "string"},
                            "period": {"type": "string"},
                            "period_basis": {
                                "type": "string",
                                "enum": sorted(PERIOD_BASES),
                            },
                            "source_type": {
                                "type": "string",
                                "enum": sorted(SOURCE_TYPES),
                            },
                            "caliber": {"type": "string"},
                            "page": {"type": "integer", "minimum": 1},
                            "quote": {"type": "string"},
                            "value_raw": {"type": "string"},
                            "unit_raw": {"type": "string"},
                            "value_low": {"type": "string"},
                            "value_high": {"type": "string"},
                            "value_text": {"type": "string"},
                            "confidence": {"type": "number"},
                        },
                    },
                }
            },
        },
    }


def make_fact(
    *,
    doc: Mapping[str, Any],
    metric: str,
    page: int,
    quote: str,
    value_raw: Any,
    unit_raw: Optional[str] = None,
    period: Any = None,
    period_basis: str = "actual",
    source_type: Optional[str] = None,
    ts_code: Optional[str] = None,
    company: Optional[str] = None,
    caliber: str = "reported",
    confidence: float = 0.95,
    review_status: Optional[str] = None,
    extractor_version: str = "p1.0.0",
    model: str = "",
    knowledge_id: Optional[str] = None,
    chunk_id: Optional[str] = None,
    value_low: Any = None,
    value_high: Any = None,
    value_text: Optional[str] = None,
    currency: Optional[str] = None,
    extra_key: str = "",
    registry: Optional[Mapping[str, Any]] = None,
    confidence_auto: float = 0.9,
) -> Dict[str, Any]:
    """Build and validate a fact tied to a document metadata row."""
    source = source_type or str(doc.get("doc_type") or "other")
    # Map common internal doc types to fact source types.
    source_alias = {
        "annual_report": "annual_report",
        "quarterly_report": "quarterly_report",
        "interim_report": "interim_report",
        "research": "research",
        "research_report": "research",
        "announcement": "announcement",
        "forecast": "forecast",
        "earnings_preview": "forecast",
        "preliminary": "preliminary",
        "tushare": "tushare",
    }
    source = source_alias.get(source, source)
    if source not in SOURCE_TYPES:
        source = "other"
    if review_status is None:
        review_status = "auto" if float(confidence) >= confidence_auto else "needs_review"
    fact: Dict[str, Any] = {
        "doc_id": str(doc.get("doc_id") or ""),
        "knowledge_id": str(
            knowledge_id if knowledge_id is not None else doc.get("knowledge_id") or ""
        ),
        "chunk_id": str(chunk_id or ""),
        "page": page,
        "source_type": source,
        "ts_code": ts_code or doc.get("ts_code") or doc.get("ticker") or "",
        "company": company or doc.get("company") or doc.get("issuer") or "",
        "period": period if period is not None else doc.get("report_period") or "",
        "period_basis": period_basis,
        "metric": metric,
        "caliber": caliber,
        "value_raw": value_raw,
        "unit_raw": unit_raw if unit_raw is not None else "",
        "quote": quote,
        "confidence": confidence,
        "extractor_version": str(
            extractor_version or doc.get("extractor_version") or "p1.0.0"
        ),
        "model": model,
        "review_status": review_status,
        "title": str(doc.get("title") or ""),
    }
    if value_low is not None:
        fact["value_low"] = value_low
    if value_high is not None:
        fact["value_high"] = value_high
    if value_text is not None:
        fact["value_text"] = value_text
    if currency:
        fact["currency"] = currency
    if extra_key:
        fact["extra_key"] = extra_key
    return validate_fact(fact, registry=registry)
