"""Day 10 mini-project, part 2: the same ideas with a real vector database (Chroma).

Chroma is an open-source vector DB that runs inside your Python process.
By default it embeds your documents for you with a small local model
(downloaded on first run), stores vectors + metadata, and searches by similarity.

Run:
    pip install chromadb
    python chroma_quickstart.py
"""

import chromadb

client = chromadb.Client()  # in-memory; use chromadb.PersistentClient(path="db") to keep data
collection = client.create_collection(name="help_center")

collection.add(
    ids=["d1", "d2", "d3", "d4", "d5", "d6"],
    documents=[
        "How to reset your password if you forgot it",
        "Our refund policy: money back within 30 days",
        "Shipping usually takes 3 to 5 business days",
        "पासवर्ड भूल गए? इसे रीसेट करने का तरीका",
        "Set up two-factor authentication for extra security",
        "Track your package with the link in your confirmation email",
    ],
    metadatas=[
        {"lang": "en", "topic": "account"},
        {"lang": "en", "topic": "billing"},
        {"lang": "en", "topic": "shipping"},
        {"lang": "hi", "topic": "account"},
        {"lang": "en", "topic": "account"},
        {"lang": "en", "topic": "shipping"},
    ],
)

# 1. Plain similarity search
results = collection.query(query_texts=["I can't log in"], n_results=2)
print("Top 2 for 'I can't log in':")
for doc, dist in zip(results["documents"][0], results["distances"][0]):
    print(f"  {dist:.3f}  {doc}")

# 2. Similarity search + metadata filter (only English shipping docs)
results = collection.query(
    query_texts=["where is my order?"],
    n_results=2,
    where={"$and": [{"lang": "en"}, {"topic": "shipping"}]},
)
print("\nTop 2 for 'where is my order?' (lang=en, topic=shipping):")
for doc in results["documents"][0]:
    print("  ", doc)
