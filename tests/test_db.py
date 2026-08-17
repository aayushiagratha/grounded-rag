from unittest.mock import MagicMock

from common import db


def make_mock_conn():
    mock_cur = MagicMock()
    mock_conn = MagicMock()
    mock_conn.cursor.return_value.__enter__.return_value = mock_cur
    mock_conn.cursor.return_value.__exit__.return_value = False
    return mock_conn, mock_cur


def test_insert_document_returns_new_id_and_commits():
    conn, cur = make_mock_conn()
    cur.fetchone.return_value = (42,)

    doc_id = db.insert_document(conn, source="test.md", title="Test Doc")

    assert doc_id == 42
    conn.commit.assert_called_once()
    sql, params = cur.execute.call_args.args
    assert params == ("test.md", "Test Doc")


def test_insert_chunks_writes_one_row_per_chunk():
    conn, cur = make_mock_conn()

    db.insert_chunks(conn, document_id=1, chunks=["a", "b", "c"], embeddings=[[0.1], [0.2], [0.3]])

    assert cur.execute.call_count == 3
    conn.commit.assert_called_once()
    # chunk_index increments in order
    indices = [call.args[1][1] for call in cur.execute.call_args_list]
    assert indices == [0, 1, 2]


def test_insert_chunks_rejects_mismatched_lengths():
    conn, _ = make_mock_conn()
    import pytest
    with pytest.raises(ValueError):
        db.insert_chunks(conn, document_id=1, chunks=["a", "b"], embeddings=[[0.1]])


def test_search_similar_orders_by_distance_ascending():
    conn, cur = make_mock_conn()
    cur.fetchall.return_value = [
        ("chunk text", 0, "source.md", "Title", 0.12),
    ]

    results = db.search_similar(conn, query_embedding=[0.0] * 384, k=5)

    assert results == [
        {"content": "chunk text", "chunk_index": 0, "source": "source.md", "title": "Title", "distance": 0.12}
    ]
    sql = cur.execute.call_args.args[0]
    assert "ORDER BY distance ASC" in sql
    assert "LIMIT" in sql
