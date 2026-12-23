"""Rule-based fact extraction from cleaned table rows.

Deterministic, evidence-backed facts only: every output fact carries the page
and a quote containing the row label, column header and raw cell text.  The
extractor never guesses a currency unit; unknown/unparseable cells are skipped.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from stock_data_access.research_facts import (
    metric_aliases,
    metric_spec,
    normalize_period,
)

from ..preprocess.tables import clean_cell, parse_numeric_cell, table_unit_from_text
from .schema import make_fact

_YEAR_RE = re.compile(r"((?:19|20)\d{2})\s*([EAea])?")
_QUARTER_RE = re.compile(r"(?:([Qq]([1-4]))|([一二三四])季度)")
_DATE_RE = re.compile(r"((?:19|20)\d{2})[-/.年](\d{1,2})[-/.月](\d{1,2})日?")
_HALF_RE = re.compile(r"(?:H1|上半年|1H)")
_PERIOD_END = {"Q1": "0331", "Q2": "0630", "Q3": "0930", "Q4": "1231"}


@dataclass
class RuleExtraction:
    facts: List[Dict[str, Any]] = field(default_factory=list)
    skipped: List[Dict[str, Any]] = field(default_factory=list)


def _strip_parenthetical(text: str) -> str:
    text = unicodedata.normalize("NFKC", str(text or ""))
    text = re.sub(r"\([^)]*\)", "", text)
    text = re.sub(r"\[[^\]]*\]", "", text)
    return text.strip()


def match_metric_label(label: str) -> Optional[str]:
    """Find the metric whose alias matches a row label (longest alias wins)."""
    base = _strip_parenthetical(label)
    if not base:
        return None
    compact = re.sub(r"\s+", "", base)
    growth = any(tok in compact for tok in ("同比", "增速", "增长率", "增长"))
    matched = None
    for alias, metric in metric_aliases():
        needle = re.sub(r"\s+", "", unicodedata.normalize("NFKC", alias))
        if not needle:
            continue
        if needle in compact:
            matched = metric
            break
    if matched is None:
        return None
    if growth and not matched.endswith("_yoy"):
        yoy = f"{matched}_yoy"
        registry = _registry()
        if yoy in registry:
            return yoy
        if "同比" in compact or "增速" in compact or "增长率" in compact:
            return None
    return matched


_REGISTRY_CACHE = None


def _registry():
    global _REGISTRY_CACHE
    if _REGISTRY_CACHE is None:
        from stock_data_access.research_facts import load_fact_metrics

        _REGISTRY_CACHE = load_fact_metrics()
    return _REGISTRY_CACHE


def parse_header_period(header: str) -> Optional[Tuple[str, str]]:
    """Parse a table column header into ``(period YYYYMMDD, period_basis)``.

    Examples: ``2025A`` → (20251231, actual); ``2026E`` → (20261231, forecast);
    ``2026Q3`` → (20260930, actual); ``2026-06-30`` → (20260630, actual).
    """
    text = unicodedata.normalize("NFKC", str(header or "")).strip()
    if not text:
        return None
    compact = re.sub(r"\s+", "", text)
    if "同比" in compact or "增速" in compact or "增长率" in compact:
        return None
    date_match = _DATE_RE.search(compact)
    if date_match:
        y, mo, d = (int(date_match.group(i)) for i in (1, 2, 3))
        if 1 <= mo <= 12 and 1 <= d <= 31:
            return f"{y:04d}{mo:02d}{d:02d}", "actual"
    # Reject columns that mix multiple periods ("2026E/2027E").
    years = _YEAR_RE.findall(compact)
    if len(years) != 1:
        return None
    year, suffix = years[0]
    suffix_u = (suffix or "").upper()
    basis = "forecast" if suffix_u == "E" else "actual"
    if "H1" in compact.upper() or _HALF_RE.search(compact):
        return f"{year}0630", basis
    q = re.search(r"Q([1-4])", compact, re.IGNORECASE)
    if q:
        return f"{year}{_PERIOD_END['Q' + q.group(1)]}", basis
    if "上半年" in compact or "中期" in compact:
        return f"{year}0630", basis
    if "前三季度" in compact:
        return f"{year}0930", basis
    if "一季度" in compact:
        return f"{year}0331", basis
    if "三季度" in compact:
        return f"{year}0930", basis
    # Full-year column: only accept explicit E/A or bare 4-digit year when the
    # header also looks like a period (not e.g. "2025年毛利率").
    if suffix_u in ("E", "A") or re.match(rf"^{year}(?:年|年度|年末|年年底)?$", compact):
        return f"{year}1231", basis
    return None


def _column_period_basis(
    header_periods: Sequence[Optional[Tuple[str, str]]],
    col: int,
    doc_default: Tuple[Optional[str], str],
) -> Optional[Tuple[str, str]]:
    value = header_periods[col] if col < len(header_periods) else None
    if value:
        return value
    if doc_default[0]:
        return doc_default[0], doc_default[1]
    return None


def _doc_default_period(doc: Mapping[str, Any]) -> Tuple[Optional[str], str]:
    period = normalize_period(doc.get("report_period"))
    if not period:
        # Try title/year in title.
        m = _YEAR_RE.search(str(doc.get("title") or ""))
        if m:
            year = m.group(1)
            suffix = (m.group(2) or "").upper()
            basis = "forecast" if suffix == "E" else "actual"
            if "半年" in str(doc.get("title") or ""):
                period = f"{year}0630"
            elif "三季" in str(doc.get("title") or "") or "第三季" in str(doc.get("title") or ""):
                period = f"{year}0930"
            elif "第一季" in str(doc.get("title") or ""):
                period = f"{year}0331"
            else:
                period = f"{year}1231"
            return period, basis
        return None, "actual"
    source = str(doc.get("doc_type") or "")
    basis = "forecast" if source in ("research", "research_report") else "actual"
    if source in ("forecast", "earnings_preview"):
        basis = "guidance"
    if source == "preliminary":
        basis = "preliminary"
    return period, basis


def _table_headers_rows(table: Mapping[str, Any]) -> Tuple[List[str], List[List[str]]]:
    header = list(table.get("header") or [])
    rows = [list(r) for r in (table.get("rows") or [])]
    # A table without a detected header keeps every row as data.  Promoting
    # the first data row would misread its numeric values as column headers.
    return header, rows


_CNY_UNITS = {
    "元",
    "千元",
    "万元",
    "十万元",
    "百万元",
    "千万元",
    "亿元",
}


def _table_segments(
    header_periods: Sequence[Optional[Tuple[str, str]]], max_width: int
) -> Tuple[List[Tuple[int, List[int]]], bool]:
    """Split side-by-side financial tables into (label_col, data_cols) segments.

    A period-header run belongs to the label column immediately to its left,
    e.g. ``[近况 label, 2025A, 2026E, 主要比率, 2025A, 2026E]`` yields two
    segments.  Tables without period headers fall back to a single label
    column at 0.
    """
    runs: List[List[int]] = []
    current: List[int] = []
    for idx, period in enumerate(header_periods):
        if period is not None:
            current.append(idx)
        elif current:
            runs.append(current)
            current = []
    if current:
        runs.append(current)
    segments = [
        (run[0] - 1, run)
        for run in runs
        if run and run[0] >= 1
    ]
    if segments:
        return segments, True
    return [(0, list(range(1, max(1, max_width))))], False


def extract_facts_from_tables(
    doc: Mapping[str, Any],
    tables: Iterable[Mapping[str, Any]],
    *,
    extractor_version: str = "p1.0.0",
    confidence_auto: float = 0.9,
) -> RuleExtraction:
    out = RuleExtraction()
    doc_period, doc_basis = _doc_default_period(doc)
    for table in tables:
        page = int(table.get("page") or 0)
        header, rows = _table_headers_rows(table)
        caption = str(table.get("caption") or "")
        default_unit = table_unit_from_text(caption) or table_unit_from_text(
            " ".join(header)
        ) or table.get("unit")
        header_periods = [parse_header_period(h) for h in header]
        max_width = max([len(header)] + [len(r) for r in rows] + [1])
        segments, has_period_header = _table_segments(
            header_periods, max_width
        )
        for row in rows:
            if not row:
                continue
            for label_col, data_cols in segments:
                if label_col >= len(row):
                    continue
                label = clean_cell(row[label_col])
                if not label:
                    continue
                metric = match_metric_label(label)
                if metric is None:
                    continue
                spec = metric_spec(metric)
                row_unit = table_unit_from_text(label)
                for col in data_cols:
                    if col >= len(row):
                        continue
                    cell_raw = clean_cell(row[col])
                    if not cell_raw:
                        continue
                    parsed = parse_numeric_cell(cell_raw)
                    if parsed is None:
                        out.skipped.append(
                            {"table_id": table.get("table_id"), "label": label, "cell": cell_raw, "reason": "non_numeric"}
                        )
                        continue
                    spec_unit = spec["unit"]
                    if spec_unit == "PERCENT":
                        unit = "%"
                    elif spec_unit == "CNY":
                        raw_unit = parsed.unit or row_unit
                        if raw_unit is None:
                            raw_unit = default_unit
                        if raw_unit not in _CNY_UNITS:
                            out.skipped.append(
                                {"table_id": table.get("table_id"), "label": label, "cell": cell_raw, "reason": "missing_unit"}
                            )
                            continue
                        unit = raw_unit
                    elif spec_unit == "CNY_PER_SHARE":
                        # Per-share rows carry their own 元/股 or (元) label;
                        # never inherit an amount default such as 亿元.
                        per_share = parsed.unit or row_unit
                        if per_share not in (None, "元", "元/股"):
                            out.skipped.append(
                                {"table_id": table.get("table_id"), "label": label, "cell": cell_raw, "reason": "invalid_unit"}
                            )
                            continue
                        unit = "元/股"
                    elif spec_unit == "TIMES":
                        unit = "倍"
                    else:
                        unit = parsed.unit or row_unit or default_unit
                    col_header = clean_cell(header[col]) if col < len(header) else ""
                    period_info = _column_period_basis(
                        header_periods, col, (doc_period, doc_basis)
                    )
                    if period_info is None or (
                        not has_period_header and len(data_cols) > 1
                    ):
                        out.skipped.append(
                            {"table_id": table.get("table_id"), "label": label, "cell": cell_raw, "reason": "no_period"}
                        )
                        continue
                    period, basis = period_info
                    quote = f"{label} | {col_header}: {cell_raw}" if col_header else f"{label}: {cell_raw}"
                    try:
                        fact = make_fact(
                            doc=doc,
                            metric=metric,
                            page=page,
                            quote=quote,
                            value_raw=str(parsed.value),
                            unit_raw=unit,
                            period=period,
                            period_basis=basis,
                            caliber="reported",
                            confidence=0.96,
                            extractor_version=extractor_version,
                            model="rules",
                            confidence_auto=confidence_auto,
                            extra_key=f"{table.get('table_id')}:{label}:{col_header}",
                        )
                    except Exception as exc:
                        out.skipped.append(
                            {"table_id": table.get("table_id"), "label": label, "cell": cell_raw, "reason": str(exc)}
                        )
                        continue
                    out.facts.append(fact)
    return out
