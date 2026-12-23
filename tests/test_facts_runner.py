"""Tests for the facts runner (rules + optional LLM → store)."""

from dataclasses import dataclass
from typing import List

import mongomock

from kb_ingest.facts.runner import FactsRunner
from kb_ingest.facts.store import ResearchFactStore
from kb_ingest.preprocess.tables import clean_table


@dataclass
class LlmResult:
    facts: List[dict]
    dropped: List[dict]


class FakeLlm:
    def __init__(self, facts, dropped=None):
        self.facts = facts
        self.dropped = dropped or []
        self.calls = 0

    def extract(self, **kwargs):
        self.calls += 1
        return LlmResult(facts=self.facts, dropped=self.dropped)


def _doc():
    return {
        "doc_id": "B01",
        "title": "研报",
        "doc_type": "research",
        "ticker": "600519",
        "ts_code": "600519.SH",
        "company": "贵州茅台",
    }


def _table():
    table = clean_table(
        [
            ["项目", "2026E"],
            ["营业收入（百万元）", "175,300"],
        ],
        doc_id="B01",
        page=2,
        caption="单位：百万元",
    )
    return table.to_mongo()


def test_runner_stores_rule_facts_and_dedupes_llm():
    db = mongomock.MongoClient()["quant_data"]
    store = ResearchFactStore(db)
    store.ensure_indexes()
    rules_runner = FactsRunner(store)
    result = rules_runner.run_for_doc(_doc(), [_table()])
    assert result["stored"] == 1
    fact = result["facts"][0]
    assert fact["metric"] == "revenue"
    assert fact["value_cny"] == "175300000000"
    assert db["research_facts"].count_documents({}) == 1

    # LLM duplicate of the rule fact is overridden by the rule fact.
    llm_dup = dict(fact)
    llm_dup["confidence"] = 0.7
    llm_dup["extractor_version"] = "llm"
    runner = FactsRunner(store, llm_extractor=FakeLlm([llm_dup]))
    result2 = runner.run_for_doc(_doc(), [_table()], snippets=[object()])
    assert result2["rule_count"] == 1
    assert result2["llm_count"] == 1
    stored = db["research_facts"].find_one({"fact_id": fact["fact_id"]})
    assert stored["extractor_version"] == "p1.0.0"


def test_runner_keeps_rule_facts_when_llm_raises():
    db = mongomock.MongoClient()["quant_data"]
    store = ResearchFactStore(db)
    store.ensure_indexes()

    class BrokenLlm:
        def extract(self, **kwargs):
            raise RuntimeError("llm down")

    runner = FactsRunner(store, llm_extractor=BrokenLlm())
    result = runner.run_for_doc(_doc(), [_table()], snippets=[object()])
    assert result["stored"] == 1
    assert result["dropped_llm"][0]["reason"].startswith("llm_error")


def test_runner_keeps_first_rule_fact_on_duplicate_id():
    db = mongomock.MongoClient()["quant_data"]
    store = ResearchFactStore(db)
    store.ensure_indexes()
    table_precise = clean_table(
        [
            ["项目", "2026E"],
            ["营业收入（百万元）", "175,300.5"],
        ],
        doc_id="B01",
        page=2,
        caption="单位：百万元",
    ).to_mongo()
    table_rounded = clean_table(
        [
            ["项目", "2026E"],
            ["营业收入（百万元）", "175,300"],
        ],
        doc_id="B01",
        page=3,
        caption="单位：百万元",
    ).to_mongo()
    runner = FactsRunner(store)
    result = runner.run_for_doc(_doc(), [table_precise, table_rounded])
    assert result["stored"] == 1
    assert result["facts"][0]["value_cny"] == "175300500000"
    assert result["facts"][0]["page"] == 2
