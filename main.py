import logging

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from common import db
from common.openrouter import OpenRouterError
from generate import generate_answer
from ingest import ingest_document
from retrieve import retrieve

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("grounded-rag")

app = FastAPI(title="grounded-rag")


class IngestRequest(BaseModel):
    source: str
    title: str
    text: str


class QueryRequest(BaseModel):
    question: str
    k: int = 5


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/ingest")
async def ingest(payload: IngestRequest):
    if not payload.text.strip():
        return JSONResponse(status_code=400, content={"status": "error", "message": "text is empty"})
    conn = db.get_connection()
    try:
        result = ingest_document(conn, source=payload.source, title=payload.title, text=payload.text)
    finally:
        conn.close()
    return {"status": "completed", **result}


@app.post("/query")
async def query(payload: QueryRequest):
    if not payload.question.strip():
        return JSONResponse(status_code=400, content={"status": "error", "message": "question is empty"})
    conn = db.get_connection()
    try:
        chunks = retrieve(conn, payload.question, k=payload.k)
    finally:
        conn.close()
    try:
        result = await generate_answer(payload.question, chunks)
    except OpenRouterError as exc:
        logger.exception("Generation failed")
        return JSONResponse(status_code=500, content={"status": "error", "message": str(exc)})
    return {
        "status": "completed",
        "answer": result["answer"],
        "citations": result["citations"],
        "grounded": result["grounded"],
        "retrieved_chunks": [
            {"title": c["title"], "source": c["source"], "distance": c["distance"]} for c in chunks
        ],
    }
