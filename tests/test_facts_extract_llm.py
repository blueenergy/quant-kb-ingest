"""Tests for LLM fact extraction validation, evidence checks and fallback."""

import json

import httpx
import pytest

from kb_ingest.facts.extract_llm import (
    LlmExtractError,
    LlmFactExtractor,
    Snippet,
    verify_evidence,
)


def _doc():
    return {
        "doc_id": "B01",
        "title": "研报",
        "doc_type": "research",
        "ts_code": "600519.SH",
        "company": "贵州茅台",
        "report_period": "2026-12-31",
        "knowledge_id": "k-b01",
    }


def _extractor(handler, **kwargs):
    return LlmFactExtractor(
        "http://llm.test/v1",
        "key",
        kwargs.pop("model", "primary-model"),
        transport=httpx.MockTransport(handler),
        timeout_seconds=2.0,
        **kwargs,
    )


def _content(facts):
    return {
        "choices": [
            {"message": {"content": json.dumps({"facts": facts}, ensure_ascii=False)}}
        ]
    }


SNIPPETS = [
    Snippet(page=1, text="投资评级：增持（维持）。目标价 1,950 元。", knowledge_id="k", chunk_id="c1"),
    Snippet(page=2, text="2026E 营业收入 1,753 亿元。", knowledge_id="k", chunk_id="c2"),
]


def test_accepts_grounded_facts_and_normalizes():
    def handler(request):
        return httpx.Response(
            200,
            json=_content(
                [
                    {
                        "metric": "rating",
                        "ts_code": "600519.SH",
                        "period": "20261231",
                        "period_basis": "forecast",
                        "page": 1,
                        "quote": "投资评级：增持（维持）",
                        "value_text": "增持",
                        "confidence": 0.95,
                    },
                    {
                        "metric": "target_price",
                        "ts_code": "600519.SH",
                        "period": "20261231",
                        "period_basis": "forecast",
                        "page": 1,
                        "quote": "目标价 1,950 元",
                        "value_raw": "1,950",
                        "unit_raw": "元",
                        "confidence": 0.92,
                    },
                ]
            ),
        )

    with _extractor(handler) as ex:
        result = ex.extract(doc=_doc(), snippets=SNIPPETS)
    assert len(result.facts) == 2
    assert result.dropped == []
    rating = [f for f in result.facts if f["metric"] == "rating"][0]
    assert rating["value_text"] == "增持"
    target = [f for f in result.facts if f["metric"] == "target_price"][0]
    assert target["value_num"] == "1950"


def test_unverified_quote_is_dropped_and_retried():
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        bad = {
            "metric": "revenue",
            "ts_code": "600519.SH",
            "period": "20261231",
            "period_basis": "forecast",
            "page": 2,
            "quote": "营业收入 9,999 亿元",
            "value_raw": "9,999",
            "unit_raw": "亿元",
            "confidence": 0.9,
        }
        good = {
            "metric": "revenue",
            "ts_code": "600519.SH",
            "period": "20261231",
            "period_basis": "forecast",
            "page": 2,
            "quote": "2026E 营业收入 1,753 亿元",
            "value_raw": "1,753",
            "unit_raw": "亿元",
            "confidence": 0.95,
        }
        return httpx.Response(200, json=_content([bad if calls["n"] == 1 else good]))

    with _extractor(handler, max_attempts=2) as ex:
        result = ex.extract(doc=_doc(), snippets=SNIPPETS)
    assert calls["n"] == 2
    assert len(result.facts) == 1
    assert result.facts[0]["value_cny"] == "175300000000"
    assert result.dropped == []


def test_partial_valid_facts_are_kept_without_retry():
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        good = {
            "metric": "revenue",
            "ts_code": "600519.SH",
            "period": "20261231",
            "period_basis": "forecast",
            "page": 2,
            "quote": "2026E 营业收入 1,753 亿元",
            "value_raw": "1,753",
            "unit_raw": "亿元",
            "confidence": 0.95,
        }
        bad = {
            "metric": "revenue",
            "ts_code": "600519.SH",
            "period": "20261231",
            "period_basis": "forecast",
            "page": 2,
            "quote": "不存在的引用",
            "value_raw": "1,753",
            "unit_raw": "亿元",
            "confidence": 0.95,
        }
        return httpx.Response(200, json=_content([good, bad]))

    with _extractor(handler) as ex:
        result = ex.extract(doc=_doc(), snippets=SNIPPETS)
    assert calls["n"] == 1
    assert len(result.facts) == 1
    assert len(result.dropped) == 1
    assert "quote not found" in result.dropped[0]["reason"]


def test_fallback_model_used_on_primary_error():
    seen = []

    def handler(request):
        body = json.loads(request.read())
        seen.append(body["model"])
        if body["model"] == "primary-model":
            return httpx.Response(500, json={"error": "down"})
        return httpx.Response(200, json=_content([]))

    with _extractor(handler, model="primary-model", fallback_model="fallback-model") as ex:
        result = ex.extract(doc=_doc(), snippets=SNIPPETS)
    assert seen == ["primary-model", "fallback-model"]
    assert result.fallback_used is True
    assert result.model == "fallback-model"


def test_all_models_fail_raises():
    def handler(request):
        return httpx.Response(500, json={"error": "down"})

    with _extractor(handler) as ex:
        with pytest.raises(LlmExtractError):
            ex.extract(doc=_doc(), snippets=SNIPPETS)


def test_verify_evidence_requires_page_and_number():
    snippet = [Snippet(page=1, text="营收 1,000 元")]
    assert verify_evidence({"page": 1, "quote": "营收 1,000 元", "value_raw": "1,000"}, snippet) is None
    assert "page" in verify_evidence({"page": 2, "quote": "营收 1,000 元", "value_raw": "1,000"}, snippet)
    assert "quote" in verify_evidence({"page": 1, "quote": "营收 2,000 元", "value_raw": "2,000"}, snippet)
    assert "numeric" in verify_evidence({"page": 1, "quote": "营收 1,000 元", "value_raw": "9,999"}, snippet)
