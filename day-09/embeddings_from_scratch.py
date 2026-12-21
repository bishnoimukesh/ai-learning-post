"""Day 9 mini-project: learn word embeddings from scratch, with no pre-trained model.

Idea (the "distributional hypothesis"): words that appear in similar contexts
have similar meanings. So:
  1. Count which words appear near which other words (co-occurrence matrix).
  2. Re-weight the counts (PPMI) so very common words don't dominate.
  3. Compress each word's row into a short dense vector with SVD.
Words used in similar ways end up with similar vectors = nearby points.

Modern embedding models learn this with neural networks on huge datasets,
but the core idea is the same: meaning becomes position in a vector space.

Run:
    pip install numpy
    python embeddings_from_scratch.py
"""

import numpy as np

rng = np.random.default_rng(7)

TOPICS = {
    "pets":     (["cat", "dog", "kitten", "puppy"],
                 ["the {w} sleeps on the sofa", "my {w} plays with a ball",
                  "i feed my {w} every morning", "the vet checked the {w}",
                  "the {w} sleeps all day", "we adopted a {w}"]),
    "food":     (["pizza", "pasta", "burger", "noodles"],
                 ["we ordered {w} for dinner", "the {w} tastes delicious",
                  "i cooked {w} with cheese", "this restaurant serves great {w}",
                  "we ate {w} for lunch", "hot {w} with extra sauce"]),
    "vehicles": (["car", "truck", "bus", "bike"],
                 ["i drove the {w} to work", "the {w} needs new tyres",
                  "the {w} stopped at the traffic light", "we parked the {w} outside",
                  "the {w} broke down on the highway", "fuel for the {w}"]),
}

# ---- 1. Build a small corpus from templates ----
sentences = []
for words, templates in TOPICS.values():
    for _ in range(60):
        sentences.append(rng.choice(templates).format(w=rng.choice(words)).split())

vocab = sorted({w for s in sentences for w in s})
idx = {w: i for i, w in enumerate(vocab)}

# ---- 2. Co-occurrence counts within a +-3 word window ----
C = np.zeros((len(vocab), len(vocab)))
for s in sentences:
    for i, w in enumerate(s):
        for j in range(max(0, i - 3), min(len(s), i + 4)):
            if i != j:
                C[idx[w], idx[s[j]]] += 1

# ---- 3. PPMI: keep only "more often than chance" associations ----
total = C.sum()
row, col = C.sum(1, keepdims=True), C.sum(0, keepdims=True)
with np.errstate(divide="ignore", invalid="ignore"):
    pmi = np.log((C * total) / (row * col))
ppmi = np.nan_to_num(np.maximum(pmi, 0))

# ---- 4. SVD: compress each word to a dense vector ----
U, S, _ = np.linalg.svd(ppmi)
DIM = 10
emb = U[:, :DIM] * S[:DIM]
emb /= np.linalg.norm(emb, axis=1, keepdims=True)   # unit length -> dot = cosine


def similarity(a: str, b: str) -> float:
    return float(emb[idx[a]] @ emb[idx[b]])


def nearest(word: str, k: int = 3) -> list[tuple[str, float]]:
    candidates = [w for ws, _ in TOPICS.values() for w in ws if w != word]
    return sorted(((w, similarity(word, w)) for w in candidates), key=lambda x: -x[1])[:k]


if __name__ == "__main__":
    print(f"Corpus: {len(sentences)} sentences, {len(vocab)} unique words, "
          f"each word -> {DIM} numbers\n")

    print("Cosine similarity (1.0 = same direction, ~0 = unrelated):")
    for a, b in [("cat", "dog"), ("cat", "kitten"), ("pizza", "pasta"),
                 ("car", "truck"), ("cat", "pizza"), ("dog", "truck")]:
        print(f"  {a:>6} vs {b:<7} {similarity(a, b):+.2f}")

    print("\nNearest neighbours (the model was never told any categories):")
    for w in ["kitten", "burger", "bike"]:
        print(f"  {w:>7}: " + ", ".join(f"{n} ({s:.2f})" for n, s in nearest(w)))

    # 2D "map of meaning": project the 10-number vectors of the 12 topic words
    # down to 2 numbers with PCA, so we can draw them. Some detail is lost.
    words = [w for ws, _ in TOPICS.values() for w in ws]
    X = emb[[idx[w] for w in words]]
    X = X - X.mean(axis=0)
    _, _, Vt = np.linalg.svd(X, full_matrices=False)
    coords = X @ Vt[:2].T
    print("\n2D map coordinates (PCA of the 10-dim vectors):")
    for w, (x, y) in zip(words, coords):
        print(f"  {w:>8}: ({x:+.2f}, {y:+.2f})")
