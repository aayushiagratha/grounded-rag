import math

from common.embeddings import EMBEDDING_DIM, embed, embed_one


def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb)


def test_embedding_has_expected_dimension():
    v = embed_one("hello world")
    assert len(v) == EMBEDDING_DIM


def test_empty_list_returns_empty_list():
    assert embed([]) == []


def test_same_text_produces_same_embedding():
    a = embed_one("PositionPilot is a multi-agent GTM strategy engine.")
    b = embed_one("PositionPilot is a multi-agent GTM strategy engine.")
    assert a == b


def test_similar_sentences_are_closer_than_unrelated_ones():
    query = "How does the sponsor register check work?"
    related = "The sponsor register lists which employers hold a Skilled Worker licence."
    unrelated = "The cat sat on the windowsill in the afternoon sun."

    v_query = embed_one(query)
    v_related = embed_one(related)
    v_unrelated = embed_one(unrelated)

    assert cosine(v_query, v_related) > cosine(v_query, v_unrelated)
