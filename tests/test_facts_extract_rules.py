"""Tests for rule-based fact extraction from tables."""

from decimal import Decimal

from kb_ingest.facts.extract_rules import (
    extract_facts_from_tables,
    match_metric_label,
    parse_header_period,
)
from kb_ingest.preprocess.tables import clean_table


def _doc(**overrides):
    base = {
        "doc_id": "B01",
        "title": "中邮证券关于贵州茅台的研报",
        "doc_type": "research",
        "ticker": "600519",
        "ts_code": "600519.SH",
        "company": "贵州茅台",
        "report_period": "",
        "knowledge_id": "k-b01",
    }
    base.update(overrides)
    return base


def test_match_metric_label_handles_units_and_growth():
    assert match_metric_label("营业收入（百万元）") == "revenue"
    assert match_metric_label("归母净利润(亿元)") == "net_profit_attr_p"
    assert match_metric_label("归属母公司净利润(亿元)") == "net_profit_attr_p"
    assert match_metric_label("归属于母公司净利润(亿元)") == "net_profit_attr_p"
    assert match_metric_label("归母净利润同比") == "net_profit_attr_p_yoy"
    assert match_metric_label("营业收入增速") == "revenue_yoy"
    assert match_metric_label("基本每股收益(元)") == "basic_eps"
    assert match_metric_label("毛利率") == "gross_margin"
    assert match_metric_label("营业总收入") == "total_revenue"
    assert match_metric_label("无关行") is None


def test_parse_header_period_variants():
    assert parse_header_period("2025A") == ("20251231", "actual")
    assert parse_header_period("2026E") == ("20261231", "forecast")
    assert parse_header_period("2025年") == ("20251231", "actual")
    assert parse_header_period("2026Q3") == ("20260930", "actual")
    assert parse_header_period("2026-06-30") == ("20260630", "actual")
    assert parse_header_period("2026E/2027E") is None
    assert parse_header_period("同比") is None
    assert parse_header_period("项目") is None


def test_research_report_forecast_table_extraction():
    raw_rows = [
        ["项目", "2026E", "2027E", "2028E"],
        ["营业收入（百万元）", "175,300", "183,400", "192,400"],
        ["归母净利润（百万元）", "83,592", "88,333", "93,957"],
        ["营业收入增速", "1.87%", "4.65%", "4.91%"],
        ["EPS（元）", "66.87", "70.66", "75.16"],
    ]
    table = clean_table(
        raw_rows,
        doc_id="B01",
        page=2,
        caption="盈利预测（百万元）",
        min_rows=2,
        min_cols=2,
    )
    result = extract_facts_from_tables(_doc(), [table.to_mongo()])
    assert result.skipped == []
    by = {(f["metric"], f["period"], f["period_basis"]): f for f in result.facts}
    rev = by[("revenue", "20261231", "forecast")]
    assert rev["value_cny"] == "175300000000"
    assert rev["value_num"] == "175300000000"
    assert rev["unit_raw"] == "百万元"
    assert rev["page"] == 2
    assert rev["quote"] == "营业收入(百万元) | 2026E: 175,300"
    assert rev["knowledge_id"] == "k-b01"
    assert rev["ts_code"] == "600519.SH"
    yoy = by[("revenue_yoy", "20271231", "forecast")]
    assert yoy["value_pct"] == "4.65"
    eps = by[("basic_eps", "20281231", "forecast")]
    assert eps["value_num"] == "75.16"
    assert eps["unit_raw"] == "元/股"
    assert len(result.facts) == 12


def test_annual_report_actual_period_and_parenthesized_negative():
    raw_rows = [
        ["项目", "2025年", "2024年"],
        ["营业收入", "168,838,102,514.79", "170,899,152,276.3 4"],
        ["归母净利润", "82,320,067,101.68", "(1,234.5)"],
    ]
    table = clean_table(raw_rows, doc_id="A02", page=6, caption="单位：元")
    result = extract_facts_from_tables(
        _doc(doc_id="A02", doc_type="annual_report", report_period="2025-12-31"),
        [table.to_mongo()],
    )
    by = {(f["metric"], f["period"]): f for f in result.facts}
    assert by[("revenue", "20241231")]["value_cny"] == "170899152276.34"
    assert by[("net_profit_attr_p", "20241231")]["value_cny"] == "-1234.5"
    assert by[("revenue", "20251231")]["period_basis"] == "actual"


def test_missing_currency_unit_is_skipped_not_guessed():
    raw_rows = [
        ["项目", "2025年"],
        ["营业收入", "168,838"],
    ]
    table = clean_table(raw_rows, doc_id="A02", page=6)
    result = extract_facts_from_tables(
        _doc(doc_id="A02", doc_type="annual_report", report_period="2025-12-31"),
        [table.to_mongo()],
    )
    assert result.facts == []
    assert any(s["reason"] == "missing_unit" for s in result.skipped)


def test_b01_page2_external_header_periods_and_units():
    rows = [
        ["营业收入(亿元)", "1721", "1753", "1834", "1924"],
        ["归属母公司净利润(亿元)", "823.20", "835.92", "883.33", "939.57"],
        ["EPS(元/股)", "65.85", "66.87", "70.66", "75.16"],
        ["市盈率(P/E)", "21.91", "21.57", "20.42", "19.19"],
    ]
    table = clean_table(
        rows,
        doc_id="B01",
        page=2,
        header_hint=["项目\\年度", "2025A", "2026E", "2027E", "2028E"],
    )
    result = extract_facts_from_tables(_doc(), [table.to_mongo()])
    by = {(f["metric"], f["period"], f["period_basis"]): f for f in result.facts}
    eps = by[("basic_eps", "20281231", "forecast")]
    assert eps["value_num"] == "75.16"
    assert eps["unit_raw"] == "元/股"
    pe = by[("pe_ratio", "20281231", "forecast")]
    assert pe["value_num"] == "19.19"
    assert pe["unit_raw"] == "倍"
    rev = by[("revenue", "20251231", "actual")]
    assert rev["value_cny"] == "172100000000"
    assert rev["unit_raw"] == "亿元"
    assert not any(f["period"].startswith("1924") for f in result.facts)


def test_b01_page3_title_header_units_and_periods():
    rows = [
        ["财务报表和主要财务比率", "", "", "", "", "", "", "", "", ""],
        ["财务报表(亿元)", "2025A", "2026E", "2027E", "2028E", "主要财务比率", "2025A", "2026E", "2027E", "2028E"],
        ["利润表", "", "", "", "", "成长能力", "", "", "", ""],
        ["营业收入", "1721", "1753", "1834", "1924", "营业收入", "-1.2%", "1.9%", "4.7%", "4.9%"],
        ["EPS（元）", "65.85", "66.87", "70.66", "75.16", "每股收益", "65.85", "66.87", "70.66", "75.16"],
        ["存货", "614", "644", "668", "670", "PE", "21.91", "21.57", "20.42", "19.19"],
    ]
    table = clean_table(rows, doc_id="B01", page=3)
    result = extract_facts_from_tables(_doc(), [table.to_mongo()])
    by = {(f["metric"], f["period"], f["period_basis"]): f for f in result.facts}
    assert by[("revenue", "20261231", "forecast")]["value_cny"] == "175300000000"
    assert by[("basic_eps", "20271231", "forecast")]["unit_raw"] == "元/股"
    assert by[("pe_ratio", "20281231", "forecast")]["unit_raw"] == "倍"
    # Growth-column percentage cells must not be emitted as CNY revenue.
    assert by[("revenue", "20251231", "actual")]["value_cny"] == "172100000000"
    assert len([f for f in result.facts if f["metric"] == "revenue"]) == 4


def test_headerless_multi_column_table_is_not_mapped_to_doc_period():
    table = clean_table(
        [
            ["营业收入(亿元)", "1721", "1753", "1834", "1924"],
        ],
        doc_id="B01",
        page=2,
        min_rows=1,
    )
    result = extract_facts_from_tables(
        _doc(report_period="2025-12-31"), [table.to_mongo()]
    )
    assert result.facts == []
    assert any(s["reason"] == "no_period" for s in result.skipped)
