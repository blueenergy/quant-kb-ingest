"""Synchronous WeKnora knowledge-management client for the ingest worker.

Only knowledge management endpoints are used here (upload / get / reparse).
High-level search/chat endpoints are forbidden for the adapter and are
guarded against even in this worker.
"""
from __future__ import annotations

import json
import logging
import time
from typing import Any, Callable, Dict, Iterable, List, Optional

import httpx

_log = logging.getLogger(__name__)

_FORBIDDEN = ("/knowledge-search", "/knowledge-chat")
_ALLOWED_PREFIXES = (
    "/auth/login",
    "/knowledge-bases",
    "/knowledge/",
)


class WeKnoraIngestError(RuntimeError):
    pass


class WeKnoraIngestClient:
    def __init__(
        self,
        base_url: str,
        kb_id: str,
        *,
        email: str = "",
        password: str = "",
        timeout: float = 60.0,
        transport: Optional[httpx.BaseTransport] = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.kb_id = kb_id
        self.email = email
        self.password = password
        self._client = httpx.Client(
            base_url=self.base_url, timeout=httpx.Timeout(timeout), transport=transport
        )
        self._token: Optional[str] = None

    def close(self) -> None:
        self._client.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    # ── plumbing ────────────────────────────────────────────────────────
    @staticmethod
    def _guard(path: str) -> None:
        if any(f in path for f in _FORBIDDEN):
            raise WeKnoraIngestError(f"forbidden endpoint: {path}")
        if not any(path.startswith(p) for p in _ALLOWED_PREFIXES):
            raise WeKnoraIngestError(f"unexpected endpoint: {path}")

    def login(self) -> str:
        if not self.email or not self.password:
            raise WeKnoraIngestError(
                "WEKNORA_ADMIN_EMAIL / WEKNORA_ADMIN_PASSWORD not configured"
            )
        self._guard("/auth/login")
        resp = self._client.post(
            "/auth/login", json={"email": self.email, "password": self.password}
        )
        if resp.status_code != 200:
            raise WeKnoraIngestError(f"login failed: HTTP {resp.status_code}")
        data = resp.json()
        token = data.get("token") or (data.get("data") or {}).get("token")
        if not token:
            raise WeKnoraIngestError("login response missing token")
        self._token = token
        return token

    def _headers(self) -> Dict[str, str]:
        if not self._token:
            self.login()
        return {"Authorization": f"Bearer {self._token}"}

    def _request(
        self,
        method: str,
        path: str,
        *,
        accepted_statuses: Iterable[int] = (),
        **kwargs,
    ) -> httpx.Response:
        self._guard(path)
        accepted = set(accepted_statuses)
        headers = kwargs.pop("headers", {}) or {}
        headers.update(self._headers())
        resp = self._client.request(method, path, headers=headers, **kwargs)
        if resp.status_code == 401:
            self._token = None
            headers.update(self._headers())
            resp = self._client.request(method, path, headers=headers, **kwargs)
        if resp.status_code >= 400 and resp.status_code not in accepted:
            raise WeKnoraIngestError(
                f"{method} {path} -> HTTP {resp.status_code}: {resp.text[:500]}"
            )
        return resp

    # ── knowledge API ───────────────────────────────────────────────────
    def upload_file(
        self,
        file_bytes: bytes,
        filename: str,
        metadata: Dict[str, Any],
        *,
        content_type: str = "application/pdf",
        timeout: float = 180.0,
    ) -> Dict[str, Any]:
        if not self.kb_id:
            raise WeKnoraIngestError("WEKNORA_KB_ID_PUBLIC not configured")
        # WeKnora's metadata is map[string]string: Go's JSON decoder rejects
        # numbers/bools here with "Invalid metadata format".
        str_metadata = {
            str(k): ("" if v is None else str(v)) for k, v in metadata.items()
        }
        resp = self._request(
            "POST",
            f"/knowledge-bases/{self.kb_id}/knowledge/file",
            accepted_statuses=(409,),
            files={"file": (filename, file_bytes, content_type)},
            data={
                "metadata": json.dumps(str_metadata, ensure_ascii=False),
                "enable_multimodel": "false",
            },
            timeout=timeout,
        )
        payload = resp.json()
        if resp.status_code == 409:
            if payload.get("code") == "duplicate_file":
                data = payload.get("data") or {}
                existing = data.get("id") or data.get("knowledge_id")
                if existing:
                    return data
            raise WeKnoraIngestError(
                f"POST /knowledge-bases/{self.kb_id}/knowledge/file -> HTTP 409: "
                f"{resp.text[:500]}"
            )
        data = payload.get("data") or payload
        knowledge_id = data.get("id") or data.get("knowledge_id")
        if not knowledge_id:
            raise WeKnoraIngestError(f"upload response missing id: {payload}")
        return data

    def get_knowledge(self, knowledge_id: str) -> Dict[str, Any]:
        resp = self._request("GET", f"/knowledge/{knowledge_id}")
        payload = resp.json()
        return payload.get("data") or payload

    def download_knowledge(self, knowledge_id: str) -> bytes:
        resp = self._request("GET", f"/knowledge/{knowledge_id}/download")
        return resp.content

    def delete_knowledge(self, knowledge_id: str) -> None:
        self._request(
            "DELETE",
            f"/knowledge/{knowledge_id}",
            accepted_statuses=(404,),
        )

    def reparse(self, knowledge_id: str) -> None:
        self._request("POST", f"/knowledge/{knowledge_id}/reparse", json={})

    def wait_for_ready(
        self,
        knowledge_ids: Iterable[str],
        *,
        timeout_seconds: int = 1800,
        poll_seconds: float = 5.0,
        on_tick: Optional[Callable[[Dict[str, Dict[str, str]]], None]] = None,
    ) -> Dict[str, Dict[str, Any]]:
        """Poll until every knowledge is parsed and summarised.

        WeKnora reports ``summary_status`` as ``none`` for documents without a
        generated summary; both ``completed`` and ``none`` are accepted.
        """
        ids = [k for k in knowledge_ids if k]
        deadline = time.monotonic() + max(1, timeout_seconds)
        final: Dict[str, Dict[str, Any]] = {}
        pending = list(ids)
        while pending:
            remaining: List[str] = []
            for kid in pending:
                data = self.get_knowledge(kid)
                parse_status = str(data.get("parse_status") or "").lower()
                summary_status = str(data.get("summary_status") or "").lower()
                if parse_status in ("failed", "error"):
                    raise WeKnoraIngestError(
                        f"parse failed for {kid}: "
                        f"{(data.get('error_message') or '')[:500]}"
                    )
                if summary_status in ("failed", "error"):
                    raise WeKnoraIngestError(
                        f"summary failed for {kid}: "
                        f"{(data.get('error_message') or '')[:500]}"
                    )
                ready = parse_status in ("completed", "done") and summary_status in (
                    "completed",
                    "none",
                    "",
                )
                if ready:
                    final[kid] = {
                        "knowledge_id": kid,
                        "parse_status": parse_status,
                        "summary_status": summary_status or "none",
                    }
                else:
                    remaining.append(kid)
            if on_tick and remaining:
                on_tick(
                    {
                        kid: {"parse_status": "pending", "summary_status": "pending"}
                        for kid in remaining
                    }
                )
            pending = remaining
            if not pending:
                break
            if time.monotonic() >= deadline:
                raise WeKnoraIngestError(
                    f"parse/summary timeout after {timeout_seconds}s for {pending}"
                )
            time.sleep(max(0.1, poll_seconds))
        return final
