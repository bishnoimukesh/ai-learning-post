"""Day 11 mini-project: a minimal RAG pipeline, end to end.

RAG = Retrieval-Augmented Generation:
  1. INDEX    : split your documents into chunks and store them searchable
  2. RETRIEVE : find the chunks most relevant to the user's question
  3. AUGMENT  : put those chunks into the prompt as context
  4. GENERATE : ask the LLM to answer USING ONLY that context

The knowledge base is about "Brewly", a made-up coffee subscription company,
so no LLM could know these facts from training. Without retrieval, a model
can only guess (or hallucinate).

Retrieval here uses TF-IDF keyword vectors (scikit-learn) so it runs offline.
Real systems usually use embeddings (Day 9) + a vector DB (Day 10).
Generation runs only if OPENAI_API_KEY is set; otherwise the script prints
the augmented prompt it would send.

Run:
    pip install scikit-learn numpy openai
    python mini_rag.py
"""

import os

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

# ---- Knowledge base: one chunk per fact (real docs get split into chunks) ----
CHUNKS = [
    "Brewly refund policy: unopened coffee bags can be returned within 45 days of delivery for a full refund.",
    "Brewly ships every Monday. Orders placed after Sunday 6 pm go out the following week.",
    "Shipping is free in India for orders above Rs 999. Below that, delivery costs Rs 79.",
    "You can pause your Brewly subscription for up to 3 months from the Account > Subscription page.",
    "Brewly Gold members get 15% off every bag and early access to limited roasts.",
    "Our Monsoon Malabar roast is a low-acidity coffee from Karnataka, best for French press.",
    "To change your delivery address, update it before Sunday 6 pm so it applies to Monday's shipment.",
    "Brewly support is available on chat from 9 am to 9 pm IST, seven days a week.",
    "Grind options: whole bean, espresso, filter, French press and South Indian filter.",
    "Damaged bags must be reported within 7 days with a photo to get a free replacement.",
]

# ---- Test questions with the chunk that should answer them ----
QUESTIONS = [
    ("How many days do I have to return unopened coffee?", 0),
    ("When does Brewly ship orders?", 1),
    ("Is delivery free?", 2),
    ("Can I take a break from my subscription?", 3),
    ("What discount do Gold members get?", 4),
    ("Which coffee is good for a French press?", 5),
    ("I moved house. How do I update where my coffee goes?", 6),
    ("What are your customer service hours?", 7),
    ("My bag arrived torn. What should I do?", 9),
]

# ---- 1. INDEX ----
vectorizer = TfidfVectorizer(stop_words="english")
chunk_vectors = vectorizer.fit_transform(CHUNKS)


# ---- 2. RETRIEVE ----
def retrieve(question: str, k: int = 2) -> list[tuple[int, float]]:
    q = vectorizer.transform([question])
    scores = (chunk_vectors @ q.T).toarray().ravel()   # cosine (TF-IDF rows are unit length)
    top = np.argsort(-scores)[:k]
    return [(int(i), float(scores[i])) for i in top]


# ---- 3. AUGMENT ----
def build_prompt(question: str, chunk_ids: list[int]) -> str:
    context = "\n".join(f"[{i}] {CHUNKS[i]}" for i in chunk_ids)
    return (
        "Answer the question using ONLY the context below. "
        "Cite the chunk number like [3]. If the answer isn't in the context, say you don't know.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
    )


# ---- 4. GENERATE (optional, needs an API key) ----
def generate(prompt: str) -> str:
    from openai import OpenAI
    response = OpenAI().responses.create(model="gpt-4o-mini", input=prompt, temperature=0)
    return response.output_text


if __name__ == "__main__":
    print("RETRIEVAL CHECK (did the right chunk come back?)\n")
    hits_top1 = hits_top2 = 0
    for question, expected in QUESTIONS:
        results = retrieve(question, k=2)
        ids = [i for i, _ in results]
        top1 = ids[0] == expected
        top2 = expected in ids
        hits_top1 += top1
        hits_top2 += top2
        mark = "OK  " if top1 else ("OK@2" if top2 else "MISS")
        print(f"  {mark}  {question:<55} -> chunk {ids[0]} ({results[0][1]:.2f})")
    n = len(QUESTIONS)
    print(f"\n  top-1 hit rate: {hits_top1}/{n}   top-2 hit rate: {hits_top2}/{n}")

    question = "How many days do I have to return unopened coffee?"
    prompt = build_prompt(question, [i for i, _ in retrieve(question)])
    print("\nAUGMENTED PROMPT SENT TO THE LLM\n" + "-" * 60 + f"\n{prompt}\n" + "-" * 60)

    if os.environ.get("OPENAI_API_KEY"):
        print("\nLLM ANSWER:\n", generate(prompt))
    else:
        print("\n(Set OPENAI_API_KEY to run the generation step.)")
