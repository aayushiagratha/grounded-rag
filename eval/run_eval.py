#!/usr/bin/env python3
"""Retrieval regression check.

Ingests eval/documents.json into a (clean) database, then for each question
in eval/questions.json checks whether the expected source shows up in the
top-K retrieved chunks. This is a hit-rate check, not a full Recall@K /
Precision@K / MRR suite — deliberately small, just enough to prove retrieval
actually works and to catch regressions.

Usage:
    python3 eval/run_eval.py [--k 3] [--threshold 0.8]

Requires PGHOST/PGPORT/PGDATABASE/PGUSER/PGPASSWORD in the environment,
pointing at a database with schema.sql already applied.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common import db
from ingest import ingest_document
from retrieve import retrieve

EVAL_DIR = Path(__file__).resolve().parent


def load_json(name):
    return json.loads((EVAL_DIR / name).read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--threshold", type=float, default=0.8)
    args = parser.parse_args()

    conn = db.get_connection()

    # Clean slate so re-runs are comparable.
    with conn.cursor() as cur:
        cur.execute("TRUNCATE documents, chunks RESTART IDENTITY CASCADE")
    conn.commit()

    documents = load_json("documents.json")
    for doc in documents:
        ingest_document(conn, source=doc["source"], title=doc["title"], text=doc["text"])
    print(f"Ingested {len(documents)} documents.")

    questions = load_json("questions.json")
    hits = 0
    for q in questions:
        results = retrieve(conn, q["question"], k=args.k)
        retrieved_sources = [r["source"] for r in results]
        hit = q["expected_source"] in retrieved_sources
        hits += hit
        status = "PASS" if hit else "FAIL"
        print(f"[{status}] {q['question']!r} -> expected {q['expected_source']}, got {retrieved_sources}")

    hit_rate = hits / len(questions)
    print(f"\nHit rate @ k={args.k}: {hits}/{len(questions)} ({hit_rate:.0%})")

    conn.close()

    if hit_rate < args.threshold:
        print(f"FAILED: hit rate below threshold ({args.threshold:.0%})")
        sys.exit(1)
    print("OK")


if __name__ == "__main__":
    main()
