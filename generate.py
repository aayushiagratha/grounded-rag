from common.openrouter import call_json_agent

SYSTEM_PROMPT = """You are a grounded question-answering assistant. You will be given a
question and a set of retrieved passages, each labeled with a source title.

Rules:
- Answer ONLY using the retrieved passages. Do not use outside knowledge.
- If the passages don't contain enough information to answer, say so plainly.
- Every claim in your answer must be traceable to at least one passage.

Return ONLY valid JSON with this exact structure:
{
  "answer": "the answer, or a statement that the context doesn't cover it",
  "citations": ["Source Title 1", "Source Title 2"],
  "grounded": true
}
"citations" must only contain titles that were actually provided to you.
"grounded" is false if you could not answer from the given passages."""


def build_context(chunks: list[dict]) -> str:
    parts = []
    for c in chunks:
        parts.append(f"[Source: {c['title']}]\n{c['content']}")
    return "\n\n".join(parts)


async def generate_answer(query: str, chunks: list[dict]) -> dict:
    if not chunks:
        return {"answer": "No relevant context was retrieved for this question.", "citations": [], "grounded": False}

    context = build_context(chunks)
    user_prompt = f"CONTEXT:\n{context}\n\nQUESTION:\n{query}"
    result = await call_json_agent(SYSTEM_PROMPT, user_prompt)

    if "answer" not in result:
        raise ValueError("generation response missing 'answer'")
    result.setdefault("citations", [])
    result.setdefault("grounded", bool(result["citations"]))
    return result
