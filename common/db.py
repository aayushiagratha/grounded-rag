import os

import psycopg
from pgvector.psycopg import Vector, register_vector


def get_connection():
    conn = psycopg.connect(
        host=os.environ["PGHOST"],
        port=os.environ.get("PGPORT", "5432"),
        dbname=os.environ["PGDATABASE"],
        user=os.environ["PGUSER"],
        password=os.environ["PGPASSWORD"],
    )
    register_vector(conn)
    return conn


def insert_document(conn, source: str, title: str) -> int:
    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO documents (source, title) VALUES (%s, %s) RETURNING id",
            (source, title),
        )
        document_id = cur.fetchone()[0]
    conn.commit()
    return document_id


def insert_chunks(conn, document_id: int, chunks: list[str], embeddings: list[list[float]]) -> None:
    if len(chunks) != len(embeddings):
        raise ValueError("chunks and embeddings must be the same length")
    with conn.cursor() as cur:
        for i, (content, embedding) in enumerate(zip(chunks, embeddings)):
            cur.execute(
                "INSERT INTO chunks (document_id, chunk_index, content, embedding) "
                "VALUES (%s, %s, %s, %s)",
                (document_id, i, content, Vector(embedding)),
            )
    conn.commit()


def search_similar(conn, query_embedding: list[float], k: int = 5) -> list[dict]:
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT c.content, c.chunk_index, d.source, d.title,
                   c.embedding <=> %s AS distance
            FROM chunks c
            JOIN documents d ON d.id = c.document_id
            ORDER BY distance ASC
            LIMIT %s
            """,
            (Vector(query_embedding), k),
        )
        rows = cur.fetchall()
    return [
        {"content": r[0], "chunk_index": r[1], "source": r[2], "title": r[3], "distance": float(r[4])}
        for r in rows
    ]
