from unittest.mock import MagicMock, patch

from retrieve import retrieve


def test_retrieve_embeds_query_and_searches_db():
    conn = MagicMock()
    fake_results = [{"content": "x", "chunk_index": 0, "source": "s.md", "title": "S", "distance": 0.05}]

    with patch("retrieve.embed_one", return_value=[0.1] * 384) as mock_embed, \
         patch("retrieve.db.search_similar", return_value=fake_results) as mock_search:
        results = retrieve(conn, "what is X?", k=3)

    mock_embed.assert_called_once_with("what is X?")
    mock_search.assert_called_once_with(conn, [0.1] * 384, k=3)
    assert results == fake_results
