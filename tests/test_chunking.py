import pytest

from common.chunking import chunk_text


def test_empty_text_produces_no_chunks():
    assert chunk_text("") == []
    assert chunk_text("   ") == []


def test_short_text_produces_one_chunk():
    text = "A short document."
    assert chunk_text(text) == [text]


def test_long_text_is_split_into_multiple_chunks():
    text = "word " * 1000  # well over the default chunk_size
    chunks = chunk_text(text)
    assert len(chunks) > 1
    assert all(len(c) <= 800 for c in chunks)


def test_chunks_overlap():
    text = "abcdefghij" * 200
    chunks = chunk_text(text, chunk_size=100, overlap=20)
    # the end of chunk N should reappear at the start of chunk N+1
    assert chunks[0][-20:] == chunks[1][:20]


def test_no_content_is_lost_across_chunk_boundaries():
    text = "x" * 50 + "MARKER" + "y" * 50
    chunks = chunk_text(text, chunk_size=60, overlap=10)
    assert any("MARKER" in c for c in chunks)


def test_overlap_must_be_smaller_than_chunk_size():
    with pytest.raises(ValueError):
        chunk_text("some text", chunk_size=50, overlap=50)
