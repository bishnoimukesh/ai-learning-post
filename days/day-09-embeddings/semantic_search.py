"""Day 9 mini-project, part 2: semantic search with a real embedding model.

Keyword search finds documents that share WORDS with the query.
Semantic search finds documents that share MEANING, by comparing embeddings.

Run:
    pip install openai numpy
    export OPENAI_API_KEY="sk-..."
    python semantic_search.py
"""

import numpy as np
from openai import OpenAI

client = OpenAI()
MODEL = "text-embedding-3-small"  # returns 1,536 numbers per text by default

DOCS = [
    "How to reset your password if you forgot it",
    "Our refund policy: money back within 30 days",
    "Shipping usually takes 3 to 5 business days",
    "Set up two-factor authentication for extra security",
    "Cancel your subscription anytime from the billing page",
    "Track your package with the link in your confirmation email",
]

QUERIES = [
    "I can't log in to my account",   # no shared keywords with the password doc
    "where is my order?",
    "I want my money back",
]


def embed(texts: list[str]) -> np.ndarray:
    response = client.embeddings.create(model=MODEL, input=texts)
    vectors = np.array([item.embedding for item in response.data])
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)  # unit length


def keyword_overlap(query: str, doc: str) -> int:
    return len(set(query.lower().split()) & set(doc.lower().split()))


if __name__ == "__main__":
    doc_vectors = embed(DOCS)
    print(f"Each text became a vector of {doc_vectors.shape[1]} numbers.\n")

    for query in QUERIES:
        q = embed([query])[0]
        scores = doc_vectors @ q                      # cosine similarity
        best = int(np.argmax(scores))
        print(f"Query: {query!r}")
        print(f"  best match ({scores[best]:.2f}): {DOCS[best]}")
        print(f"  shared keywords with that doc: {keyword_overlap(query, DOCS[best])}\n")
