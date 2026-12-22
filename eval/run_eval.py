#!/usr/bin/env python3
"""P1 KB regression harness (adapter API, reusing the P0 44-question set).

Calls the quant-api adapter (JWT):
  - ``--mode search`` → POST /api/kb/search
  - ``--mode qa``     → POST /api/kb/qa

Usage:
  KB_API_BASE=http://127.0.0.1:8000 \
  KB_API_USER=admin KB_API_PASS=... \
  python eval/run_eval.py --mode search --out eval/results_search.csv
  python eval/run_eval.py --mode qa --out eval/results_qa.csv

Environment:
  KB_API_BASE   default http://127.0.0.1:8000
  KB_API_TOKEN  bearer token (skips login when set)
  KB_API_USER / KB_API_PASS  login via POST /api/auth/login
  KB_QUESTIONS  default P0 eval_questions.jsonl
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import requests

DEFAULT_QUESTIONS = "/home/shuyolin/trading/labs/weknora-p0/eval/eval_questions.jsonl"


def _api_base() -> str:
    return os.getenv("KB_API_BASE", "http://127.0.0.1:8000").rstrip("/")


def _login(base: str) -> Dict[str, str]:
    token = os.getenv("KB_API_TOKEN", "").strip()
    if not token:
        user = os.getenv("KB_API_USER", "").strip()
        password = os.getenv("KB_API_PASS", "")
        if not user or not password:
            raise SystemExit("set KB_API_TOKEN or KB_API_USER/KB_API_PASS")
        resp = requests.post(
            f"{base}/api/auth/login",
            json={"username": user, "password": password},
            timeout=20,
        )
        if resp.status_code != 200:
            raise SystemExit(f"login failed: HTTP {resp.status_code} {resp.text[:200]}")
        data = resp.json()
        token = data.get("access_token") or data.get("token") or ""
        if not token:
            raise SystemExit("login response missing access_token")
    return {"Authorization": f"Bearer {token}"}


def _expected_docs(q: Dict[str, Any]) -> Set[str]:
    raw = q.get("expected_doc")
    if raw is None:
        return set()
    if isinstance(raw, str):
        return {raw}
    return {str(x) for x in raw}


def _doc_candidates(q: Dict[str, Any]) -> Set[str]:
    docs = _expected_docs(q)
    if not docs and q.get("category") == "F":
        # F is a refusal question: all returned docs are leaks if any.
        return set()
    return docs


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", "", str(text or "")).replace(",", "").replace("，", "")


def _point_hit(point: str, answer_norm: str) -> bool:
    nums = re.findall(r"\d[\d,]*(?:\.\d+)?", str(point or ""))
    needles = [re.sub(r"[^\d.]", "", n) for n in nums]
    needles = [n for n in needles if n and len(n.replace(".", "")) >= 2]
    if not needles:
        return False
    return all(n in answer_norm for n in needles)


def _pages(hits: Sequence[Dict[str, Any]]) -> List[int]:
    out: Set[int] = set()
    for h in hits:
        for p in h.get("pages") or []:
            try:
                out.add(int(p))
            except (TypeError, ValueError):
                continue
    return sorted(out)


def _load_doc(base: str, headers: Dict[str, str], doc_id: str, cache: dict) -> dict:
    if doc_id in cache:
        return cache[doc_id]
    try:
        r = requests.get(f"{base}/api/kb/documents/{doc_id}", headers=headers, timeout=10)
        doc = r.json().get("document", {}) if r.status_code == 200 else {}
    except Exception:
        doc = {}
    cache[doc_id] = doc
    return doc


def _filter_leaks(
    base: str,
    headers: Dict[str, str],
    filters: Dict[str, Any],
    doc_ids: Sequence[str],
    cache: dict,
) -> List[str]:
    if not filters:
        return []
    try:
        from stock_data_access.kb import match_document_metadata
    except Exception:  # pragma: no cover - harness fallback
        match_document_metadata = None
    leaks: List[str] = []
    for doc_id in doc_ids:
        if not doc_id:
            continue
        doc = _load_doc(base, headers, doc_id, cache)
        if match_document_metadata is not None and doc:
            ok = match_document_metadata(doc, filters)
        else:
            ok = True
        if not ok:
            leaks.append(doc_id)
    return leaks


def _run_search(
    base: str,
    headers: Dict[str, str],
    q: Dict[str, Any],
    top_k: int,
) -> Tuple[Dict[str, Any], float, Optional[str]]:
    started = time.time()
    body = {
        "query": q["query"],
        "filters": q.get("filters") or {},
        "top_k": top_k,
    }
    try:
        resp = requests.post(f"{base}/api/kb/search", headers=headers, json=body, timeout=60)
    except Exception as exc:
        return {}, time.time() - started, repr(exc)
    latency = time.time() - started
    if resp.status_code != 200:
        return {}, latency, f"HTTP {resp.status_code}: {resp.text[:200]}"
    return resp.json(), latency, None


def _run_qa(
    base: str,
    headers: Dict[str, str],
    q: Dict[str, Any],
    top_k: int,
) -> Tuple[Dict[str, Any], float, Optional[str]]:
    started = time.time()
    body = {
        "query": q["query"],
        "filters": q.get("filters") or {},
        "top_k": top_k,
    }
    try:
        resp = requests.post(f"{base}/api/kb/qa", headers=headers, json=body, timeout=60)
    except Exception as exc:
        return {}, time.time() - started, repr(exc)
    latency = time.time() - started
    if resp.status_code != 200:
        return {}, latency, f"HTTP {resp.status_code}: {resp.text[:200]}"
    return resp.json(), latency, None


def _summarize(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    fact = [r for r in rows if r["expected_docs"]]
    d_rows = [r for r in rows if r["category"] == "D"]
    f_rows = [r for r in rows if r["category"] == "F"]
    latencies = sorted(r["latency_ms"] for r in rows if r.get("latency_ms") is not None)

    def rate(items: List[Dict[str, Any]], key: str) -> float:
        if not items:
            return 0.0
        return round(sum(1 for r in items if r.get(key)) / len(items), 4)

    def pct(values: List[float], q: float) -> Optional[float]:
        if not values:
            return None
        idx = min(len(values) - 1, max(0, int(round((len(values) - 1) * q))))
        return round(values[idx], 1)

    return {
        "questions": len(rows),
        "errors": sum(1 for r in rows if r.get("error")),
        "factual_questions": len(fact),
        "doc_hit_at_k": rate(fact, "doc_hit"),
        "page_hit_at_k": rate(fact, "page_hit"),
        "top1_doc_hit": rate(fact, "top1_doc_hit"),
        "top1_page_hit": rate(fact, "top1_page_hit"),
        "citation_doc_exact": rate(
            [r for r in rows if r["expected_docs"] and r.get("has_citations")],
            "citation_doc_ok",
        ),
        "citation_page_exact": rate(
            [r for r in rows if r["expected_docs"] and r.get("has_citations")],
            "citation_page_ok",
        ),
        "must_refuse_count": len(f_rows),
        "must_refuse_ok": rate(f_rows, "refusal_ok"),
        "fabricated_numbers_questions": sum(
            1 for r in rows if r.get("fabricated_numbers")
        ),
        "must_not_contain_hits": sum(1 for r in rows if r.get("must_not_contain_hit")),
        "filter_questions": len(d_rows),
        "filter_leaks": sum(r.get("filter_leak_count", 0) for r in rows),
        "d_filter_clean": rate(d_rows, "filter_clean"),
        "latency_p50_ms": statistics.median(latencies) if latencies else None,
        "latency_p95_ms": pct(latencies, 0.95),
        "latency_max_ms": max(latencies) if latencies else None,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="P1 KB regression harness")
    parser.add_argument("--mode", choices=("search", "qa"), default="search")
    parser.add_argument("--questions", default=os.getenv("KB_QUESTIONS", DEFAULT_QUESTIONS))
    parser.add_argument("--out", default="")
    parser.add_argument("--summary", default="")
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args(argv)

    qpath = Path(args.questions)
    questions = [
        json.loads(line)
        for line in qpath.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.limit:
        questions = questions[: args.limit]
    base = _api_base()
    headers = _login(base)
    doc_cache: dict = {}
    rows: List[Dict[str, Any]] = []
    for q in questions:
        runner = _run_search if args.mode == "search" else _run_qa
        data, latency, error = runner(base, headers, q, args.top_k)
        latency_ms = int(latency * 1000)
        expected_docs = _expected_docs(q)
        expected_pages = {int(p) for p in (q.get("expected_pages") or [])}
        result_doc_ids: List[str] = []
        result_pages: List[int] = []
        citations: List[Dict[str, Any]] = []
        answer = ""
        refused = False
        refusal_reason = ""
        fabricated: List[str] = []
        invalid_refs: List[str] = []
        if args.mode == "search":
            hits = data.get("hits") or []
            result_doc_ids = [str(h.get("doc_id") or "") for h in hits if h.get("doc_id")]
            result_pages = _pages(hits)
            if hits:
                result_pages = sorted(
                    {int(p) for p in (hits[0].get("pages") or []) if str(p).isdigit()}
                ) or result_pages
        else:
            answer = str(data.get("answer") or "")
            refused = bool(data.get("refused"))
            refusal_reason = str(data.get("refusal_reason") or "")
            fabricated = list(data.get("fabricated_numbers") or [])
            invalid_refs = list(data.get("invalid_refs") or [])
            citations = list(data.get("citations") or [])
            result_doc_ids = [str(c.get("doc_id") or "") for c in citations if c.get("doc_id")]
            result_pages = _pages(
                [{"pages": c.get("pages") or []} for c in citations]
            )
        doc_set = set(result_doc_ids)
        page_set = set(result_pages)
        first_doc = result_doc_ids[0] if result_doc_ids else ""
        first_pages = []
        if args.mode == "search":
            hits = data.get("hits") or []
            if hits:
                first_pages = [int(p) for p in (hits[0].get("pages") or []) if str(p).isdigit()]
        else:
            if citations:
                first_pages = [int(p) for p in (citations[0].get("pages") or []) if str(p).isdigit()]
        answer_norm = _normalize_text(answer)
        points = q.get("expected_answer_points") or []
        point_hits = sum(1 for p in points if _point_hit(p, answer_norm))
        must_not_hit = any(
            str(bad) and str(bad) in answer for bad in (q.get("must_not_contain") or [])
        )
        leaks = _filter_leaks(
            base,
            headers,
            q.get("filters") or {},
            sorted(doc_set),
            doc_cache,
        )
        citation_doc_ok = bool(citations) and all(
            str(c.get("doc_id") or "") in expected_docs for c in citations
        ) if expected_docs else False
        citation_page_ok = False
        if expected_docs and expected_pages and citations:
            ok = True
            for c in citations:
                cid = str(c.get("doc_id") or "")
                cp = {int(p) for p in (c.get("pages") or []) if str(p).isdigit()}
                if cid in expected_docs and not (cp & expected_pages):
                    ok = False
            citation_page_ok = ok
        row = {
            "id": q.get("id"),
            "category": q.get("category"),
            "mode": args.mode,
            "expected_docs": sorted(expected_docs),
            "expected_pages": sorted(expected_pages),
            "doc_ids": result_doc_ids,
            "pages": result_pages,
            "doc_hit": bool(doc_set & expected_docs),
            "page_hit": bool(page_set & expected_pages)
            if expected_pages
            else bool(doc_set & expected_docs),
            "top1_doc_hit": first_doc in expected_docs,
            "top1_page_hit": bool(set(first_pages) & expected_pages),
            "has_citations": bool(citations),
            "citation_docs": [str(c.get("doc_id") or "") for c in citations],
            "citation_pages": [c.get("pages") or [] for c in citations],
            "citation_doc_ok": citation_doc_ok,
            "citation_page_ok": citation_page_ok,
            "refused": refused,
            "refusal_reason": refusal_reason,
            "refusal_ok": refused if q.get("must_refuse") else (not refused or bool(answer)),
            "fabricated_numbers": fabricated,
            "invalid_refs": invalid_refs,
            "must_not_contain_hit": must_not_hit,
            "filter_leak_count": len(leaks),
            "filter_leaks": leaks,
            "filter_clean": len(leaks) == 0
            if q.get("filters")
            else None,
            "points_total": len(points),
            "points_hit": point_hits,
            "points_all_hit": bool(points) and point_hits == len(points),
            "answer": answer,
            "latency_ms": latency_ms,
            "error": error or "",
        }
        rows.append(row)
        print(
            f"{row['id']} {row['category']} {args.mode} "
            f"doc_hit={row['doc_hit']} page_hit={row['page_hit']} "
            f"refused={row['refused']} leaks={row['filter_leak_count']} "
            f"{latency_ms}ms" + (f" ERROR={error}" if error else ""),
            flush=True,
        )

    summary = _summarize(rows)
    out_path = Path(args.out) if args.out else Path(f"eval/results_{args.mode}.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else []
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            flat = {
                k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
                for k, v in row.items()
            }
            writer.writerow(flat)
    summary_path = (
        Path(args.summary)
        if args.summary
        else out_path.with_suffix(".summary.json")
    )
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("SUMMARY", json.dumps(summary, ensure_ascii=False))
    print(f"wrote {out_path} and {summary_path}")
    return 0 if summary["errors"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
