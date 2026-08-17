from common import db
from common.chunking import chunk_text
from common.embeddings import embed


def ingest_document(conn, source: str, title: str, text: str) -> dict:
    chunks = chunk_text(text)
    if not chunks:
        raise ValueError("document produced no chunks (empty text?)")
    embeddings = embed(chunks)
    document_id = db.insert_document(conn, source=source, title=title)
    db.insert_chunks(conn, document_id=document_id, chunks=chunks, embeddings=embeddings)
    return {"document_id": document_id, "chunk_count": len(chunks)}
