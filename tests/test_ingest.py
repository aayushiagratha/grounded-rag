from unittest.mock import MagicMock, patch

import pytest

from ingest import ingest_document


def test_ingest_document_chunks_embeds_and_stores():
    conn = MagicMock()
    with patch("ingest.embed", return_value=[[0.1] * 384, [0.2] * 384]) as mock_embed, \
         patch("ingest.db.insert_document", return_value=7) as mock_insert_doc, \
         patch("ingest.db.insert_chunks") as mock_insert_chunks, \
         patch("ingest.chunk_text", return_value=["chunk one", "chunk two"]):
        result = ingest_document(conn, source="doc.md", title="Doc", text="chunk one chunk two")

    mock_embed.assert_called_once_with(["chunk one", "chunk two"])
    mock_insert_doc.assert_called_once_with(conn, source="doc.md", title="Doc")
    mock_insert_chunks.assert_called_once_with(
        conn, document_id=7, chunks=["chunk one", "chunk two"], embeddings=[[0.1] * 384, [0.2] * 384]
    )
    assert result == {"document_id": 7, "chunk_count": 2}


def test_ingest_document_rejects_empty_text():
    conn = MagicMock()
    with patch("ingest.chunk_text", return_value=[]):
        with pytest.raises(ValueError):
            ingest_document(conn, source="doc.md", title="Doc", text="")
