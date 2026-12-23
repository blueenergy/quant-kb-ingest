"""Tests for table cleaning / normalization."""

from decimal import Decimal

from kb_ingest.preprocess.tables import (
    clean_cell,
    clean_table,
    companion_metadata,
    detect_periods,
    parse_html_tables,
    parse_markdown_table,
    parse_numeric_cell,
    table_unit_from_text,
    tables_to_companion_markdown,
)


def test_split_number_is_repaired():
    assert clean_cell("170,899,152,276.3 4") == "170,899,152,276.34"
    assert parse_numeric_cell("170,899,152,276.3 4").value == Decimal(
        "170899152276.34"
    )


def test_full_width_and_parentheses_negative():
    assert clean_cell("１２３，４５６．７８") == "123,456.78"
    parsed = parse_numeric_cell("(1,234.5)")
    assert parsed.value == Decimal("-1234.5")
    assert parsed.cleaned == "-1,234.5"


def test_invalid_thousands_grouping_rejected():
    assert parse_numeric_cell("1,23,456") is None
    assert parse_numeric_cell("12,34.5") is None


def test_units_and_percent():
    parsed = parse_numeric_cell("1,234.5 万元")
    assert parsed.value == Decimal("1234.5")
    assert parsed.unit == "万元"
    pct = parse_numeric_cell("12.5%")
    assert pct.value == Decimal("12.5")
    assert pct.is_percent is True
    assert parse_numeric_cell("—") is None


def test_clean_table_header_unit_periods():
    rows = [
        ["项目", "2025年", "2024年"],
        ["营业收入", "170,899,152,276.3 4", "150,000,000,000"],
        ["归母净利润", "(1,234.5)", "2,000"],
    ]
    table = clean_table(
        rows, doc_id="A02", page=6, caption="单位：元 2025年年度报告"
    )
    assert table is not None
    assert table.header == ["项目", "2025年", "2024年"]
    assert table.unit == "元"
    assert "2025年" in table.periods
    assert table.rows[0][1] == "170,899,152,276.34"
    assert table.numeric_rows[1][1] == "-1234.5"
    assert table.table_id.startswith("tbl_")
    md = table.to_markdown()
    assert "| 营业收入 | 170,899,152,276.34 |" in md


def test_small_tables_are_rejected():
    assert clean_table([["only"], ["one"]], doc_id="d", page=1, min_cols=2) is None


def test_unit_and_period_helpers():
    assert table_unit_from_text("单位：人民币万元") == "万元"
    assert detect_periods("2025-12-31 和 2024年年度报告") == [
        "2024年",
        "2025-12-31",
    ]


def test_html_and_markdown_parsing():
    html = "<table><tr><th>项目</th><th>金额</th></tr><tr><td>营收</td><td>1,000</td></tr></table>"
    tables = parse_html_tables(html)
    assert tables[0][0] == ["项目", "金额"]
    md = "| 项目 | 金额 |\n| --- | --- |\n| 营收 | 1,000 |"
    assert parse_markdown_table(md) == [["项目", "金额"], ["营收", "1,000"]]


def test_companion_markdown_and_metadata():
    rows = [["项目", "金额"], ["营收", "1,000"]]
    table = clean_table(
        rows, doc_id="A02", page=6, table_index=0, caption="主要会计数据"
    )
    md = tables_to_companion_markdown("年报", 6, [table], doc_id="A02")
    assert "<!--" not in md
    assert "- page: 6" in md
    assert table.table_id in md
    assert "| 营收 | 1,000 |" in md
    meta = companion_metadata(
        {"doc_id": "A02", "title": "年报", "chunk_kind": "irrelevant"},
        page=6,
        table_ids=[table.table_id],
    )
    assert meta["doc_id"] == "A02"
    assert meta["chunk_kind"] == "table"
    assert meta["page"] == 6
    assert meta["table_ids"] == [table.table_id]


def test_header_hint_recovers_external_header_and_no_data_promotion():
    # B01 page 2: PyMuPDF detects only the data rows; the period header sits
    # above the table bbox and is recovered as header_hint.
    rows = [
        ["营业收入(亿元)", "1721", "1753", "1834", "1924"],
        ["EPS(元/股)", "65.85", "66.87", "70.66", "75.16"],
        ["市盈率(P/E)", "21.91", "21.57", "20.42", "19.19"],
    ]
    hint = ["项目\\年度", "2025A", "2026E", "2027E", "2028E"]
    table = clean_table(rows, doc_id="B01", page=2, header_hint=hint)
    assert table is not None
    assert table.header == hint
    assert table.rows[0] == ["营业收入(亿元)", "1721", "1753", "1834", "1924"]
    assert "2025A" in table.periods


def test_title_row_before_period_header_is_skipped():
    # B01 page 3: a one-cell title row precedes the real 10-column header.
    rows = [
        ["财务报表和主要财务比率", "", "", "", "", "", "", "", "", ""],
        ["财务报表(亿元)", "2025A", "2026E", "2027E", "2028E", "主要财务比率", "2025A", "2026E", "2027E", "2028E"],
        ["利润表", "", "", "", "", "成长能力", "", "", "", ""],
        ["营业收入", "1721", "1753", "1834", "1924", "营业收入", "-1.2%", "1.9%", "4.7%", "4.9%"],
    ]
    table = clean_table(rows, doc_id="B01", page=3)
    assert table is not None
    assert table.caption == "财务报表和主要财务比率"
    assert table.header[1:5] == ["2025A", "2026E", "2027E", "2028E"]
    assert table.header[6:10] == ["2025A", "2026E", "2027E", "2028E"]
    assert table.rows[0][0] == "利润表"
    assert table.rows[1][0] == "营业收入"


def test_unit_helper_recognizes_per_share():
    assert table_unit_from_text("EPS(元/股)") == "元/股"
    assert table_unit_from_text("每股收益（元）") == "元"
