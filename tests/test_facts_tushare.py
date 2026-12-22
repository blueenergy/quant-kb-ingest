"""Tests for Tushare adapter parity and fact store."""

import json
from pathlib import Path

import mongomock
import pytest

from kb_ingest.facts.store import ResearchFactStore
from kb_ingest.facts.tushare_adapter import tushare_income_facts

GOLD_PATH = Path("/home/shuyolin/trading/labs/weknora-p0/eval/tushare_gold.json")

FIELD_TO_METRIC = {
    "revenue": "revenue",
    "total_revenue": "total_revenue",
    "operate_profit": "operating_profit",
    "n_income": "net_profit",
    "n_income_attr_p": "net_profit_attr_p",
    "basic_eps": "basic_eps",
}


def _income_row(**overrides):
    row = {
        "ts_code": "600519.SH",
        "end_date": "20251231",
        "ann_date": "20260328",
        "report_type": "1",
        "revenue": 168838102514.79,
        "total_revenue": 172054171890.91,
        "operate_profit": 114808950164.24,
        "n_income": 85310324833.67,
        "n_income_attr_p": 82320067101.68,
        "basic_eps": 65.66,
    }
    row.update(overrides)
    return row


def test_income_row_to_facts():
    facts = tushare_income_facts([_income_row()])
    by_metric = {f["metric"]: f for f in facts}
    assert set(by_metric) == set(FIELD_TO_METRIC.values())
    rev = by_metric["revenue"]
    assert rev["value_cny"] == "168838102514.79"
    assert rev["period"] == "20251231"
    assert rev["period_basis"] == "actual"
    assert rev["source_type"] == "tushare"
    assert rev["ts_code"] == "600519.SH"
    assert rev["page"] == 1
    assert "revenue=168838102514.79" in rev["quote"]


def test_duplicate_rows_and_report_types_are_handled():
    rows = [
        _income_row(),
        _income_row(),  # tushare duplicate
        _income_row(report_type="2", revenue=1.0),
        _income_row(revenue=None),
    ]
    facts = tushare_income_facts(rows)
    rev = [f for f in facts if f["metric"] == "revenue"]
    assert len(rev) == 1
    assert rev[0]["value_cny"] == "168838102514.79"


def test_store_upsert_idempotent_and_query():
    db = mongomock.MongoClient()["quant_data"]
    store = ResearchFactStore(db)
    store.ensure_indexes()
    facts = tushare_income_facts([_income_row()])
    assert store.upsert_many(facts) == len(facts)
    store.upsert_many(facts)
    assert db["research_facts"].count_documents({}) == len(facts)
    rows = store.list_facts(ts_code="600519.SH", metric="revenue")
    assert len(rows) == 1
    assert rows[0]["value_cny"] == "168838102514.79"
    assert store.delete_for_doc(rows[0]["doc_id"]) == len(facts)
    assert store.list_facts() == []


@pytest.mark.skipif(not GOLD_PATH.exists(), reason="P0 tushare gold fixture not present")
def test_tushare_gold_parity_100_percent():
    gold = json.loads(GOLD_PATH.read_text(encoding="utf-8"))
    checked = 0
    for rows in gold.values():
        facts = tushare_income_facts(rows)
        by_key = {(f["metric"], f["period"]): f for f in facts}
        for row in rows:
            for field, metric in FIELD_TO_METRIC.items():
                if row.get(field) is None:
                    continue
                fact = by_key[(metric, row["end_date"])]
                got = fact["value_pct"] if metric == "" else fact["value_num"]
                expected = str(row[field])
                assert got == expected or float(got) == pytest.approx(row[field])
                checked += 1
    assert checked > 0
