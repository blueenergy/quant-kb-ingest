"""Schema-constrained LLM fact extraction with evidence verification."""
from __future__ import annotations

import json
import logging
import re
import time
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

import httpx

from stock_data_access.research_facts import (
    RESEARCH_FACTS_METRICS_ENV_VAR,
    load_fact_metrics,
    metric_spec,
)

from .schema import FACT_JSON_SCHEMA, make_fact

_log = logging.getLogger(__name__)


class LlmExtractError(RuntimeError):
    pass


@dataclass
class Snippet:
    page: int
    text: str
    knowledge_id: str = ""
    chunk_id: str = ""


@dataclass
class LlmExtraction:
    facts: List[Dict[str, Any]] = field(default_factory=list)
    dropped: List[Dict[str, Any]] = field(default_factory=list)
    raw_responses: List[str] = field(default_factory=list)
    model: str = ""
    fallback_used: bool = False
    latency_ms: int = 0


SYSTEM_PROMPT = """你是投研结构化事实抽取器。只输出 JSON，不要输出解释。
从给定的原文片段中抽取数字/文本事实：
- 只能抽取原文明确写出的事实，禁止计算、换算、推断未出现的数字。
- metric 只能取给定枚举值；period 用 YYYYMMDD（年报全年用 1231，半年报 0630，三季报 0930，一季报 0331）。
- period_basis: actual=已披露实际值, forecast=研报预测(带 E), guidance=业绩预告区间, preliminary=业绩快报。
- value_raw 必须原样抄原文数字（含千分位），unit_raw 抄原文单位（元/千元/万元/百万元/亿元/%/元每股）。
- page 必须是片段标注的页码，quote 必须是该页原文中逐字存在的证据句（包含数字）。
- 不确定时不要输出该事实；confidence 表示抽取置信度 0-1。
输出格式: {"facts": [ ... ]}。"""


def _normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", str(text or ""))
    return re.sub(r"\s+", "", text)


def _digits_only(text: str) -> str:
    return re.sub(r"[^0-9.]", "", unicodedata.normalize("NFKC", str(text or "")))


def verify_evidence(
    fact: Mapping[str, Any],
    snippets: Sequence[Snippet],
) -> Optional[str]:
    """Return an error string when the fact is not grounded in snippets."""
    page = int(fact.get("page") or 0)
    page_texts = [_normalize_text(s.text) for s in snippets if int(s.page) == page]
    if not page_texts:
        return f"page {page} not in supplied snippets"
    quote_norm = _normalize_text(str(fact.get("quote") or ""))
    if not quote_norm or not any(quote_norm in text for text in page_texts):
        return "quote not found verbatim on cited page"
    joined = "".join(page_texts)
    if fact.get("value_text"):
        val = _normalize_text(str(fact["value_text"]))
        if val and val not in joined:
            return "text value not found on cited page"
        return None
    raw = _digits_only(str(fact.get("value_raw") or ""))
    if not raw:
        return "missing numeric value"
    # Allow the number to appear with or without commas / trailing zeros.
    if raw in _digits_only(joined):
        return None
    # Compare at the quote level too (handles formatted numbers).
    quote_digits = _digits_only(quote_norm)
    if raw in quote_digits:
        return None
    return "numeric value not found on cited page"


class LlmFactExtractor:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        *,
        fallback_model: str = "",
        timeout_seconds: float = 20.0,
        max_tokens: int = 4096,
        temperature: float = 0.0,
        transport: Optional[httpx.BaseTransport] = None,
        max_attempts: int = 2,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.fallback_model = fallback_model
        self.timeout_seconds = timeout_seconds
        self.max_tokens = max_tokens
        self.temperature = temperature
        self._client = httpx.Client(transport=transport, timeout=httpx.Timeout(timeout_seconds))
        self.max_attempts = max(1, max_attempts)

    def close(self) -> None:
        self._client.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def _chat(self, messages: List[Dict[str, str]], model: str) -> str:
        payload = {
            "model": model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "response_format": {"type": "json_object"},
        }
        resp = self._client.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json=payload,
        )
        if resp.status_code >= 400:
            raise LlmExtractError(f"LLM HTTP {resp.status_code}: {resp.text[:300]}")
        data = resp.json()
        try:
            return data["choices"][0]["message"]["content"]
        except Exception as exc:
            raise LlmExtractError(f"unexpected LLM response: {data}") from exc

    def _call_with_fallback(self, messages):
        models = [self.model] + ([self.fallback_model] if self.fallback_model else [])
        last_error: Optional[Exception] = None
        for idx, model in enumerate(models):
            try:
                return self._chat(messages, model), model, idx > 0
            except Exception as exc:
                last_error = exc
                _log.warning("LLM extract model %s failed: %s", model, exc)
        raise LlmExtractError(f"all LLM models failed: {last_error!r}")

    def extract(
        self,
        *,
        doc: Mapping[str, Any],
        snippets: Sequence[Snippet],
        extractor_version: str = "p1.0.0",
        confidence_auto: float = 0.9,
    ) -> LlmExtraction:
        started = time.monotonic()
        result = LlmExtraction()
        if not snippets:
            return result
        metrics_doc = {
            name: {
                "display_name": spec["display_name"],
                "unit": spec["unit"],
                "aliases": spec["aliases"],
            }
            for name, spec in load_fact_metrics().items()
        }
        context_lines = [
            f"[page {s.page}] {s.text.strip()}" for s in snippets if s.text.strip()
        ]
        user_prompt = (
            "文档元数据:\n"
            + json.dumps(
                {
                    "doc_id": doc.get("doc_id"),
                    "title": doc.get("title"),
                    "doc_type": doc.get("doc_type"),
                    "ts_code": doc.get("ts_code") or doc.get("ticker"),
                    "company": doc.get("company"),
                    "report_period": doc.get("report_period"),
                },
                ensure_ascii=False,
            )
            + "\n\n可用 metrics:\n"
            + json.dumps(metrics_doc, ensure_ascii=False)
            + "\n\n原文片段:\n"
            + "\n".join(context_lines)
            + "\n\n请返回 JSON。"
        )
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
        last_errors: List[Dict[str, Any]] = []
        for attempt in range(self.max_attempts):
            text, model, fallback = self._call_with_fallback(messages)
            result.raw_responses.append(text)
            result.model = model
            result.fallback_used = result.fallback_used or fallback
            try:
                payload = json.loads(text)
                raw_facts = payload.get("facts") if isinstance(payload, dict) else None
                if not isinstance(raw_facts, list):
                    raise ValueError("response missing facts list")
            except Exception as exc:
                last_errors.append({"error": f"invalid JSON: {exc}"})
                continue
            accepted: List[Dict[str, Any]] = []
            dropped: List[Dict[str, Any]] = []
            for raw in raw_facts:
                if not isinstance(raw, dict):
                    dropped.append({"raw": raw, "reason": "not an object"})
                    continue
                try:
                    fact = make_fact(
                        doc=doc,
                        metric=str(raw.get("metric") or ""),
                        page=int(raw.get("page") or 0),
                        quote=str(raw.get("quote") or ""),
                        value_raw=raw.get("value_raw"),
                        unit_raw=raw.get("unit_raw"),
                        period=raw.get("period") or doc.get("report_period"),
                        period_basis=str(raw.get("period_basis") or "actual"),
                        source_type=raw.get("source_type") or None,
                        ts_code=raw.get("ts_code") or doc.get("ts_code") or doc.get("ticker"),
                        company=raw.get("company") or doc.get("company"),
                        caliber=str(raw.get("caliber") or "reported"),
                        confidence=float(raw.get("confidence", 0.7)),
                        extractor_version=extractor_version,
                        model=model,
                        value_low=raw.get("value_low"),
                        value_high=raw.get("value_high"),
                        value_text=raw.get("value_text"),
                        extra_key=f"llm:{attempt}:{raw.get('metric')}:{raw.get('page')}:{raw.get('quote')}",
                        confidence_auto=confidence_auto,
                    )
                except Exception as exc:
                    dropped.append({"raw": raw, "reason": str(exc)})
                    continue
                evidence_error = verify_evidence(fact, snippets)
                if evidence_error:
                    dropped.append({"raw": raw, "reason": evidence_error})
                    continue
                accepted.append(fact)
            result.facts = accepted
            result.dropped = dropped
            result.latency_ms = int((time.monotonic() - started) * 1000)
            if not dropped:
                return result
            last_errors = dropped
            # One stricter retry only when nothing valid was extracted;
            # otherwise keep valid facts and record dropped ones.
            if accepted:
                return result
            messages.append(
                {
                    "role": "user",
                    "content": "上一次输出未通过校验："
                    + json.dumps(dropped[:5], ensure_ascii=False)
                    + "。请严格只抽取原文存在、带正确页码和逐字 quote 的事实，重新输出 JSON。",
                }
            )
        result.dropped = last_errors
        result.latency_ms = int((time.monotonic() - started) * 1000)
        return result
