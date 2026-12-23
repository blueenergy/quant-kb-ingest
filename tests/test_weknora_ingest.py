"""Tests for the WeKnora ingest client."""

import json

import httpx
import pytest

from kb_ingest.weknora_ingest import WeKnoraIngestClient, WeKnoraIngestError


def _client(handler, **kwargs):
    return WeKnoraIngestClient(
        "http://weknora.test/api/v1",
        "kb-1",
        email="a@b.c",
        password="pw",
        transport=httpx.MockTransport(handler),
        **kwargs,
    )


def test_forbidden_endpoints_are_guarded():
    with pytest.raises(WeKnoraIngestError):
        WeKnoraIngestClient._guard("/knowledge-search")
    with pytest.raises(WeKnoraIngestError):
        WeKnoraIngestClient._guard("/knowledge-chat/abc")
    with pytest.raises(WeKnoraIngestError):
        WeKnoraIngestClient._guard("/other")


def test_upload_file_sends_metadata_and_returns_id():
    seen = {}

    def handler(request):
        if request.url.path.endswith("/auth/login"):
            return httpx.Response(200, json={"token": "tok"})
        seen["path"] = request.url.path
        seen["auth"] = request.headers.get("authorization")
        body = request.read().decode(errors="ignore")
        seen["body"] = body
        return httpx.Response(200, json={"data": {"id": "k-1"}})

    with _client(handler) as client:
        data = client.upload_file(
            b"abc",
            "A02_body.pdf",
            {"doc_id": "A02", "chunk_kind": "body"},
        )
    assert data["id"] == "k-1"
    assert seen["path"].endswith("/knowledge-bases/kb-1/knowledge/file")
    assert seen["auth"] == "Bearer tok"
    assert '"doc_id": "A02"' in seen["body"]


def test_wait_for_ready_polls_until_completed():
    state = {"n": 0}

    def handler(request):
        if request.url.path.endswith("/auth/login"):
            return httpx.Response(200, json={"token": "tok"})
        state["n"] += 1
        if state["n"] == 1:
            return httpx.Response(
                200,
                json={
                    "data": {
                        "parse_status": "running",
                        "summary_status": "pending",
                    }
                },
            )
        return httpx.Response(
            200,
            json={
                "data": {
                    "parse_status": "completed",
                    "summary_status": "none",
                }
            },
        )

    with _client(handler) as client:
        final = client.wait_for_ready(["k-1"], timeout_seconds=5, poll_seconds=0.01)
    assert final["k-1"]["parse_status"] == "completed"
    assert final["k-1"]["summary_status"] == "none"
    assert state["n"] == 2


def test_wait_for_ready_raises_on_parse_failure():
    def handler(request):
        if request.url.path.endswith("/auth/login"):
            return httpx.Response(200, json={"token": "tok"})
        return httpx.Response(
            200,
            json={
                "data": {
                    "parse_status": "failed",
                    "summary_status": "failed",
                    "error_message": "bad pdf",
                }
            },
        )

    with _client(handler) as client:
        with pytest.raises(WeKnoraIngestError, match="parse failed"):
            client.wait_for_ready(["k-1"], timeout_seconds=1, poll_seconds=0.01)


def test_reparse_posts_to_knowledge_reparse():
    seen = {}

    def handler(request):
        if request.url.path.endswith("/auth/login"):
            return httpx.Response(200, json={"token": "tok"})
        seen["method"] = request.method
        seen["path"] = request.url.path
        return httpx.Response(200, json={"data": {}})

    with _client(handler) as client:
        client.reparse("k-9")
    assert seen["method"] == "POST"
    assert seen["path"].endswith("/knowledge/k-9/reparse")


def test_upload_file_recovers_existing_id_on_duplicate_409():
    def handler(request):
        if request.url.path.endswith("/auth/login"):
            return httpx.Response(200, json={"token": "tok"})
        return httpx.Response(
            409,
            json={
                "code": "duplicate_file",
                "data": {
                    "id": "k-existing",
                    "title": "B01_body.pdf",
                    "parse_status": "completed",
                },
            },
        )

    with _client(handler) as client:
        data = client.upload_file(b"abc", "B01_body.pdf", {"doc_id": "B01"})
    assert data["id"] == "k-existing"
    assert data["parse_status"] == "completed"


def test_download_and_delete_knowledge_use_guarded_endpoints():
    seen = []

    def handler(request):
        if request.url.path.endswith("/auth/login"):
            return httpx.Response(200, json={"token": "tok"})
        seen.append((request.method, request.url.path))
        if request.method == "GET":
            return httpx.Response(200, content=b"markdown bytes")
        return httpx.Response(200, json={"success": True})

    with _client(handler) as client:
        assert client.download_knowledge("k-1") == b"markdown bytes"
        client.delete_knowledge("k-1")
    assert seen[0][1].endswith("/knowledge/k-1/download")
    assert seen[1][0] == "DELETE"
    assert seen[1][1].endswith("/knowledge/k-1")
