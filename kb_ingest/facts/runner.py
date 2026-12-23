"""Facts extraction runner: rules + optional LLM → research_facts store."""
from __future__ import annotations

import logging
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from .extract_rules import extract_facts_from_tables
from .store import ResearchFactStore

_log = logging.getLogger(__name__)


class FactsRunner:
    def __init__(
        self,
        store: ResearchFactStore,
        *,
        llm_extractor=None,
        extractor_version: str = "p1.0.0",
        confidence_auto: float = 0.9,
    ):
        self.store = store
        self.llm_extractor = llm_extractor
        self.extractor_version = extractor_version
        self.confidence_auto = confidence_auto

    def extract(
        self,
        doc: Mapping[str, Any],
        tables: Sequence[Mapping[str, Any]],
        snippets: Optional[Sequence[Any]] = None,
    ) -> Dict[str, Any]:
        rule_result = extract_facts_from_tables(
            doc,
            tables,
            extractor_version=self.extractor_version,
            confidence_auto=self.confidence_auto,
        )
        llm_facts: List[Dict[str, Any]] = []
        dropped: List[Dict[str, Any]] = []
        if self.llm_extractor is not None and snippets:
            try:
                llm_result = self.llm_extractor.extract(
                    doc=doc,
                    snippets=snippets,
                    extractor_version=self.extractor_version,
                    confidence_auto=self.confidence_auto,
                )
                llm_facts = llm_result.facts
                dropped = llm_result.dropped
            except Exception as exc:  # keep deterministic rule facts
                _log.warning("LLM fact extraction failed for %s: %s", doc.get("doc_id"), exc)
                dropped = [{"reason": f"llm_error: {exc}"}]
        combined: Dict[str, Dict[str, Any]] = {}
        # Rules win on identical fact_id (deterministic, higher precision).
        # When two rule tables repeat the same fact, keep the first (page
        # order); summary/forecast tables often carry more decimal precision
        # than rounded statement tables later in the document.
        for fact in llm_facts:
            combined[fact["fact_id"]] = fact
        rule_by_id = {}
        for fact in rule_result.facts:
            rule_by_id.setdefault(fact["fact_id"], fact)
        combined.update(rule_by_id)
        facts = list(combined.values())
        return {
            "facts": facts,
            "rule_count": len(rule_result.facts),
            "llm_count": len(llm_facts),
            "skipped": rule_result.skipped,
            "dropped_llm": dropped,
        }

    def run_for_doc(
        self,
        doc: Mapping[str, Any],
        tables: Sequence[Mapping[str, Any]],
        snippets: Optional[Sequence[Any]] = None,
        *,
        replace: bool = True,
    ) -> Dict[str, Any]:
        result = self.extract(doc, tables, snippets)
        if replace:
            stored = self.store.replace_for_doc(str(doc.get("doc_id") or ""), result["facts"])
        else:
            stored = self.store.upsert_many(result["facts"])
        return {**result, "stored": stored}
