from common import db
from common.embeddings import embed_one


def retrieve(conn, query: str, k: int = 5) -> list[dict]:
    query_embedding = embed_one(query)
    return db.search_similar(conn, query_embedding, k=k)
