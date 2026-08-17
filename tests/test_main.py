from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

import main as main_module
from common.openrouter import OpenRouterError

client = TestClient(main_module.app)


@pytest.fixture(autouse=True)
def fake_connection(monkeypatch):
    fake_conn = MagicMock()
    monkeypatch.setattr(main_module.db, "get_connection", lambda: fake_conn)
    return fake_conn


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_ingest_rejects_empty_text():
    r = client.post("/ingest", json={"source": "s.md", "title": "S", "text": "  "})
    assert r.status_code == 400


def test_ingest_success(monkeypatch):
    monkeypatch.setattr(main_module, "ingest_document", lambda conn, source, title, text: {"document_id": 3, "chunk_count": 2})
    r = client.post("/ingest", json={"source": "s.md", "title": "S", "text": "real content"})
    assert r.status_code == 200
    assert r.json() == {"status": "completed", "document_id": 3, "chunk_count": 2}


def test_query_rejects_empty_question():
    r = client.post("/query", json={"question": "   "})
    assert r.status_code == 400


def test_query_success(monkeypatch):
    fake_chunks = [{"title": "Doc A", "source": "a.md", "content": "x", "chunk_index": 0, "distance": 0.05}]
    monkeypatch.setattr(main_module, "retrieve", lambda conn, question, k: fake_chunks)

    async def fake_generate(question, chunks):
        return {"answer": "the answer", "citations": ["Doc A"], "grounded": True}

    monkeypatch.setattr(main_module, "generate_answer", fake_generate)

    r = client.post("/query", json={"question": "what is X?"})
    assert r.status_code == 200
    body = r.json()
    assert body["answer"] == "the answer"
    assert body["citations"] == ["Doc A"]
    assert body["grounded"] is True
    assert body["retrieved_chunks"] == [{"title": "Doc A", "source": "a.md", "distance": 0.05}]


def test_query_generation_failure_returns_500(monkeypatch):
    monkeypatch.setattr(main_module, "retrieve", lambda conn, question, k: [])

    async def fake_generate(question, chunks):
        raise OpenRouterError("upstream broke")

    monkeypatch.setattr(main_module, "generate_answer", fake_generate)

    r = client.post("/query", json={"question": "what is X?"})
    assert r.status_code == 500
    assert "upstream broke" in r.json()["message"]
