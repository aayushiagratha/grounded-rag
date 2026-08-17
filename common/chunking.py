"""Fixed-size character chunking with overlap.

# ponytail: character-count chunking, not token-aware or paragraph-aware.
# Simple and predictable; upgrade to a tokenizer-based or semantic chunker
# if retrieval quality on longer/denser documents demands it.
"""

CHUNK_SIZE = 800
CHUNK_OVERLAP = 100


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    text = text.strip()
    if not text:
        return []
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = end - overlap
    return [c for c in chunks if c]
