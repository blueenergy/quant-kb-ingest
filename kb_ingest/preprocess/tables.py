"""Table cleaning / normalization for WeKnora table companions (P1-B).

P0 showed PDF table text linearized with spurious spaces inside numbers
(``170,899,152,276.3 4``).  The cleaner normalizes full-width characters,
repairs digits split by whitespace, handles parenthesised negatives, validates
thousands separators, and extracts units / periods without guessing.
"""
from __future__ import annotations

import hashlib
import html
import re
import unicodedata
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from html.parser import HTMLParser
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

_EMPTY_TOKENS = {"", "-", "—", "–", "－", "——", "N/A", "n/a", "NA", "不适用", "无", "—"}

_UNITS = (
    "元/股",
    "百万元",
    "千万元",
    "亿元",
    "万元",
    "千元",
    "元",
    "个百分点",
    "%",
    "％",
    "倍",
    "人",
    "户",
    "股",
    "手",
    "吨",
    "万吨",
)

_UNIT_ALIASES = {
    "％": "%",
    "元/股": "元/股",
    "人民币元": "元",
    "人民币万元": "万元",
    "人民币亿元": "亿元",
}

_NUM_RE = re.compile(r"^[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?$")
_NUM_WITH_UNIT_RE = re.compile(
    r"^(?P<num>[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)"
    r"\s*(?P<unit>"
    + "|".join(re.escape(u) for u in sorted(_UNITS, key=len, reverse=True))
    + r")?$"
)
_LEADING_UNIT_RE = re.compile(
    r"^(?P<unit>"
    + "|".join(re.escape(u) for u in sorted(_UNITS, key=len, reverse=True))
    + r")\s*(?P<num>[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)$"
)
_PAREN_NEG_RE = re.compile(r"^\((.+)\)$")
_UNIT_LINE_RE = re.compile(
    r"单位\s*[:：]?\s*(?:人民币)?\s*("
    + "|".join(re.escape(u) for u in sorted(_UNITS, key=len, reverse=True))
    + r")"
)
_UNIT_PAREN_RE = re.compile(
    r"[\(（]\s*(?:人民币)?\s*("
    + "|".join(re.escape(u) for u in sorted(_UNITS, key=len, reverse=True))
    + r")\s*[\)）]"
)
_YEAR_RE = re.compile(r"((?:19|20)\d{2})\s*(?:年度?|年)")
_DATE_RE = re.compile(r"((?:19|20)\d{2})[-/.年](\d{1,2})[-/.月](\d{1,2})日?")
_YEAR_END_RE = re.compile(r"((?:19|20)\d{2})\s*年?\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日")


def _normalize_width(text: str) -> str:
    return unicodedata.normalize("NFKC", str(text or ""))


def clean_cell(value: Any) -> str:
    """Normalize one table cell while repairing split numeric tokens."""
    if value is None:
        return ""
    text = _normalize_width(value)
    text = text.replace("\u00a0", " ").replace("\u200b", "")
    text = re.sub(r"[\r\n\t]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    if text in _EMPTY_TOKENS:
        return ""
    # Normalize dashes used as minus signs in numeric cells.
    text = text.replace("−", "-").replace("－", "-")
    # A numeric-ish cell: repair spaces inside/around numeric punctuation.
    if re.search(r"\d", text) and not re.search(r"[\u4e00-\u9fff]{2,}", text):
        text = re.sub(r"(?<=[\d,.])\s+(?=[\d,.])", "", text)
        text = re.sub(r"(?<=\d)\s+(?=[%])", "", text)
        text = re.sub(r"(?<=\d)\s+(?=[元万百千亿人股手吨%])", " ", text)
        # Join a trailing digit after a decimal/grouping fragment split by a
        # space was already handled above; handle "3 4." / "123 456".
        text = re.sub(r"(?<=\d)\s+(?=\d)", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    neg = _PAREN_NEG_RE.match(text)
    if neg and _NUM_RE.match(neg.group(1).replace(" ", "")):
        text = "-" + neg.group(1).replace(" ", "")
    elif neg and _NUM_WITH_UNIT_RE.match(neg.group(1).replace(" ", "")):
        text = "-" + neg.group(1).replace(" ", "")
    if text in _EMPTY_TOKENS:
        return ""
    return text


@dataclass(frozen=True)
class ParsedNumber:
    raw: str
    cleaned: str
    value: Decimal
    unit: Optional[str] = None
    is_percent: bool = False


def _strip_comma_validate(num: str) -> Optional[Decimal]:
    if not _NUM_RE.match(num):
        return None
    if "," in num:
        # Validate grouping.
        sign = ""
        body = num
        if body[0] in "+-":
            sign, body = body[0], body[1:]
        parts = body.split(".")
        groups = parts[0].split(",")
        if not (1 <= len(groups[0]) <= 3) or any(len(g) != 3 for g in groups[1:]):
            return None
        num = sign + body.replace(",", "")
    try:
        return Decimal(num)
    except InvalidOperation:
        return None


def parse_numeric_cell(value: Any) -> Optional[ParsedNumber]:
    """Parse a numeric cell (with optional unit / percent) into Decimal."""
    cleaned = clean_cell(value)
    if not cleaned:
        return None
    cleaned = _UNIT_ALIASES.get(cleaned, cleaned)
    unit = None
    body = cleaned
    if body.endswith("%"):
        unit = "%"
        body = body[:-1].strip()
    elif body.startswith("%"):
        unit = "%"
        body = body[1:].strip()
    else:
        m = re.match(
            r"^(.*?)(百分点|百万元|千万元|亿元|万元|千元|元/股|元|倍|人|户|股|手|万吨|吨)$",
            body,
        )
        if m and m.group(1).strip():
            body = m.group(1).strip()
            unit = m.group(2)
        else:
            m = re.match(r"^(百万元|千万元|亿元|万元|千元|元/股|元)(.*)$", body)
            if m and m.group(2).strip():
                unit = m.group(1)
                body = m.group(2).strip()
    # Normalize unit prefixes in negative notation like "-(1,234)".
    neg = _PAREN_NEG_RE.match(body)
    if neg:
        body = "-" + neg.group(1).strip()
    body = body.replace(" ", "")
    value = _strip_comma_validate(body)
    if value is None:
        return None
    return ParsedNumber(
        raw=str(value),
        cleaned=cleaned,
        value=value,
        unit=unit,
        is_percent=(unit == "%"),
    )


def table_unit_from_text(text: str) -> Optional[str]:
    if not text:
        return None
    normalized = _normalize_width(text)
    m = _UNIT_LINE_RE.search(normalized)
    if not m:
        m = _UNIT_PAREN_RE.search(normalized)
    if not m:
        return None
    return _UNIT_ALIASES.get(m.group(1), m.group(1))


def detect_periods(text: str) -> List[str]:
    """Return canonical period tokens found in a title/header (sorted unique)."""
    text = _normalize_width(text or "")
    found: List[str] = []
    for m in re.finditer(r"((?:19|20)\d{2})\s*([EAea])(?![A-Za-z])", text):
        tok = f"{m.group(1)}{m.group(2).upper()}"
        if tok not in found:
            found.append(tok)
    for m in _DATE_RE.finditer(text):
        y, mo, d = (int(m.group(i)) for i in (1, 2, 3))
        if 1 <= mo <= 12 and 1 <= d <= 31:
            found.append(f"{y:04d}-{mo:02d}-{d:02d}")
    for m in _YEAR_END_RE.finditer(text):
        y, mo, d = (int(m.group(i)) for i in (1, 2, 3))
        if 1 <= mo <= 12 and 1 <= d <= 31:
            tok = f"{y:04d}-{mo:02d}-{d:02d}"
            if tok not in found:
                found.append(tok)
    for m in _YEAR_RE.finditer(text):
        tok = f"{m.group(1)}年"
        if not any(t.startswith(m.group(1)) for t in found):
            found.append(tok)
    return sorted(set(found))


def table_id_for(doc_id: str, page: int, index: int = 0) -> str:
    payload = f"{doc_id}:{page}:{index}".encode("utf-8")
    return "tbl_" + hashlib.sha256(payload).hexdigest()[:16]


@dataclass
class CleanTable:
    table_id: str
    doc_id: str
    page: int
    table_index: int
    caption: str = ""
    header: List[str] = field(default_factory=list)
    rows: List[List[str]] = field(default_factory=list)
    unit: Optional[str] = None
    periods: List[str] = field(default_factory=list)
    numeric_rows: List[List[Optional[str]]] = field(default_factory=list)
    source_kind: str = "native"

    def to_mongo(self) -> Dict[str, Any]:
        return {
            "table_id": self.table_id,
            "doc_id": self.doc_id,
            "page": self.page,
            "table_index": self.table_index,
            "caption": self.caption,
            "header": list(self.header),
            "rows": [list(r) for r in self.rows],
            "unit": self.unit,
            "periods": list(self.periods),
            "numeric_rows": [list(r) for r in self.numeric_rows],
            "markdown": self.to_markdown(),
            "source_kind": self.source_kind,
        }

    def to_markdown(self) -> str:
        lines: List[str] = []
        if self.caption:
            lines.append(self.caption)
        if self.unit:
            lines.append(f"单位：{self.unit}")
        header = self.header or []
        rows = self.rows
        if header:
            width = max([len(header)] + [len(r) for r in rows] + [1])
            padded_header = header + [""] * (width - len(header))
            lines.append("| " + " | ".join(_md_escape(c) for c in padded_header) + " |")
            lines.append("| " + " | ".join(["---"] * width) + " |")
            for row in rows:
                padded = row + [""] * (width - len(row))
                lines.append("| " + " | ".join(_md_escape(c) for c in padded) + " |")
        else:
            for row in rows:
                lines.append("| " + " | ".join(_md_escape(c) for c in row) + " |")
        return "\n".join(lines)


def _md_escape(text: str) -> str:
    return str(text or "").replace("|", "\\|").replace("\n", " ")


def _is_numeric_cell(text: str) -> bool:
    return parse_numeric_cell(text) is not None


_PERIOD_HEADER_RE = re.compile(
    r"(?<!\d)(?:19|20)\d{2}\s*(?:[EAea](?![A-Za-z])|年|Q[1-4]|[-/.]\d{1,2})"
)


def _row_has_period_token(row: Sequence[str]) -> bool:
    return bool(_PERIOD_HEADER_RE.search(" ".join(str(c) for c in row)))


def clean_table(
    rows: Sequence[Sequence[Any]],
    *,
    doc_id: str,
    page: int,
    table_index: int = 0,
    caption: str = "",
    header_hint: Optional[Sequence[Any]] = None,
    source_kind: str = "native",
    min_rows: int = 2,
    min_cols: int = 2,
) -> Optional[CleanTable]:
    """Clean raw rows; returns None for tables below size thresholds."""
    cleaned: List[List[str]] = []
    for raw_row in rows or []:
        if raw_row is None:
            continue
        row = [clean_cell(c) for c in raw_row]
        if any(cell for cell in row):
            cleaned.append(row)
    if not cleaned:
        return None
    # Drop trailing/leading completely empty columns.
    width = max(len(r) for r in cleaned)
    padded = [r + [""] * (width - len(r)) for r in cleaned]
    keep_cols = [i for i in range(width) if any(r[i] for r in padded)]
    padded = [[r[i] for i in keep_cols] for r in padded]
    if len(padded) < max(1, int(min_rows)) or len(padded[0]) < max(1, int(min_cols)):
        return None

    # Header detection.  Prefer a header recovered from page text outside the
    # detected table bbox (PyMuPDF often excludes a header that sits above the
    # ruled grid).  Otherwise find the genuine header row among leading
    # non-numeric rows; a lone title row before the real period header must not
    # be promoted, and a table with no header keeps all rows as data.
    header: List[str] = []
    data_rows = padded
    caption_clean = clean_cell(caption)
    hint: List[str] = []
    if header_hint:
        raw_hint = [clean_cell(c) for c in header_hint]
        raw_hint = raw_hint + [""] * max(0, width - len(raw_hint))
        hint = [raw_hint[i] for i in keep_cols] if len(raw_hint) >= width else raw_hint
    if hint and len(hint) == len(padded[0]) and any(hint):
        header = hint
    elif len(padded) >= 2:
        first = padded[0]
        first_numeric = sum(1 for c in first if _is_numeric_cell(c))
        later_numeric = any(
            any(_is_numeric_cell(c) for c in row) for row in padded[1:]
        )
        if first_numeric == 0 and later_numeric:
            # Look at leading non-numeric rows up to the first numeric row.
            lead_end = len(padded)
            for idx, row in enumerate(padded):
                if any(_is_numeric_cell(c) for c in row):
                    lead_end = idx
                    break
            candidates = list(range(max(1, lead_end)))
            chosen = None
            for idx in candidates:
                row = padded[idx]
                if (
                    sum(1 for c in row if c) >= 2
                    and _row_has_period_token(row)
                ):
                    chosen = idx
                    break
            if chosen is None:
                for idx in candidates:
                    if sum(1 for c in padded[idx] if c) >= 2:
                        chosen = idx
                        break
            if chosen is not None:
                header = padded[chosen]
                data_rows = padded[chosen + 1 :]
                if not caption_clean and chosen > 0:
                    title = clean_cell(
                        " ".join(c for c in padded[chosen - 1] if c)
                    )
                    if title:
                        caption_clean = title
    unit = table_unit_from_text(caption_clean)
    if unit is None and header:
        unit = table_unit_from_text(" ".join(header))
    if unit is None:
        for row in data_rows:
            for cell in row:
                parsed = parse_numeric_cell(cell)
                if parsed and parsed.unit and parsed.unit != "%":
                    unit = parsed.unit
                    break
            if unit:
                break

    periods = detect_periods(
        " ".join([caption_clean, " ".join(header), " ".join(" ".join(r) for r in data_rows[:2])])
    )
    numeric_rows: List[List[Optional[str]]] = []
    for row in data_rows:
        parsed_row: List[Optional[str]] = []
        for cell in row:
            parsed = parse_numeric_cell(cell)
            parsed_row.append(str(parsed.value) if parsed else None)
        numeric_rows.append(parsed_row)

    return CleanTable(
        table_id=table_id_for(doc_id, page, table_index),
        doc_id=doc_id,
        page=page,
        table_index=table_index,
        caption=caption_clean,
        header=list(header),
        rows=[list(r) for r in data_rows],
        unit=unit,
        periods=periods,
        numeric_rows=numeric_rows,
        source_kind=source_kind,
    )


# ── HTML / markdown table parsing ─────────────────────────────────────────


class _TableParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tables: List[List[List[str]]] = []
        self._table_stack: List[List[List[str]]] = []
        self._row_stack: List[List[str]] = []
        self._cell_stack: List[List[str]] = []
        self._in_cell = False

    def handle_starttag(self, tag, attrs):
        tag = tag.lower()
        if tag == "table":
            self._table_stack.append([])
        elif tag == "tr" and self._table_stack:
            self._row_stack.append([])
        elif tag in ("td", "th") and self._row_stack:
            self._cell_stack.append([])
            self._in_cell = True
        elif tag == "br" and self._in_cell:
            self._cell_stack[-1].append(" ")

    def handle_endtag(self, tag):
        tag = tag.lower()
        if tag in ("td", "th") and self._in_cell:
            text = html.unescape("".join(self._cell_stack.pop())).strip()
            if self._row_stack:
                self._row_stack[-1].append(text)
            self._in_cell = False
        elif tag == "tr" and self._row_stack:
            self._table_stack[-1].append(self._row_stack.pop())
        elif tag == "table" and self._table_stack:
            self.tables.append(self._table_stack.pop())

    def handle_data(self, data):
        if self._in_cell and self._cell_stack:
            self._cell_stack[-1].append(data)


def parse_html_tables(html_text: str) -> List[List[List[str]]]:
    parser = _TableParser()
    parser.feed(str(html_text or ""))
    return parser.tables


def parse_markdown_table(text: str) -> List[List[str]]:
    rows: List[List[str]] = []
    for line in str(text or "").splitlines():
        line = line.strip()
        if not line or "|" not in line:
            continue
        if re.match(r"^\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)*\|?$", line):
            continue
        parts = line.strip("|").split("|")
        rows.append([p.strip().replace("\\|", "|") for p in parts])
    return rows


def tables_to_companion_markdown(
    title: str,
    page: int,
    tables: Iterable[CleanTable],
    *,
    doc_id: str,
) -> str:
    tables = list(tables)
    lines = [
        f"# {title} — 第 {page} 页表格",
        "",
        f"- doc_id: {doc_id}",
        f"- page: {page}",
        f"- table_ids: {', '.join(t.table_id for t in tables)}",
        "",
    ]
    for idx, table in enumerate(tables, start=1):
        lines.append(f"## 表 {idx}（{table.table_id}）")
        if table.caption:
            lines.append(table.caption)
        if table.unit:
            lines.append(f"单位：{table.unit}")
        md = table.to_markdown()
        if md:
            lines.append(md)
        lines.append("")
    return "\n".join(lines).strip() + "\n"


def companion_metadata(
    doc: Dict[str, Any],
    *,
    page: int,
    table_ids: Sequence[str],
) -> Dict[str, Any]:
    """Metadata attached to a WeKnora table companion upload."""
    return {
        "doc_id": doc.get("doc_id", ""),
        "title": doc.get("title", ""),
        "chunk_kind": "table",
        "page": int(page),
        "table_ids": list(table_ids),
        "ticker": doc.get("ticker", ""),
        "doc_type": doc.get("doc_type", ""),
        "report_period": doc.get("report_period", ""),
        "published_at": doc.get("published_at", ""),
        "industry_name": doc.get("industry_name", ""),
        "source": doc.get("source", ""),
    }
