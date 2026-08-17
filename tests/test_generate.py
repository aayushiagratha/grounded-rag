import asyncio

import pytest

import generate


def test_build_context_labels_each_chunk_with_its_source_title():
    chunks = [{"title": "Doc A", "content": "content A"}, {"title": "Doc B", "content": "content B"}]
    ctx = generate.build_context(chunks)
    assert "[Source: Doc A]" in ctx
    assert "content A" in ctx
    assert "[Source: Doc B]" in ctx


def test_generate_answer_with_no_chunks_returns_ungrounded_without_calling_llm(monkeypatch):
    called = False

    async def fake_call(*a, **kw):
        nonlocal called
        called = True
        return {}

    monkeypatch.setattr(generate, "call_json_agent", fake_call)
    result = asyncio.run(generate.generate_answer("some question", []))

    assert called is False
    assert result["grounded"] is False
    assert result["citations"] == []


def test_generate_answer_passes_through_llm_response(monkeypatch):
    async def fake_call(system_prompt, user_prompt, temperature=0.1):
        assert "some question" in user_prompt
        return {"answer": "the answer", "citations": ["Doc A"], "grounded": True}

    monkeypatch.setattr(generate, "call_json_agent", fake_call)
    chunks = [{"title": "Doc A", "content": "relevant text", "source": "a.md", "chunk_index": 0, "distance": 0.1}]
    result = asyncio.run(generate.generate_answer("some question", chunks))

    assert result == {"answer": "the answer", "citations": ["Doc A"], "grounded": True}


def test_generate_answer_raises_when_llm_response_missing_answer(monkeypatch):
    async def fake_call(*a, **kw):
        return {"citations": []}

    monkeypatch.setattr(generate, "call_json_agent", fake_call)
    chunks = [{"title": "Doc A", "content": "x", "source": "a.md", "chunk_index": 0, "distance": 0.1}]
    with pytest.raises(ValueError):
        asyncio.run(generate.generate_answer("q", chunks))


def test_generate_answer_defaults_citations_and_grounded_when_missing(monkeypatch):
    async def fake_call(*a, **kw):
        return {"answer": "unsure"}

    monkeypatch.setattr(generate, "call_json_agent", fake_call)
    chunks = [{"title": "Doc A", "content": "x", "source": "a.md", "chunk_index": 0, "distance": 0.1}]
    result = asyncio.run(generate.generate_answer("q", chunks))

    assert result["citations"] == []
    assert result["grounded"] is False
