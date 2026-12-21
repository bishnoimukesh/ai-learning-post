"""Day 10 mini-project: a tiny vector database in NumPy, and the trade-off at its core.

A vector database stores embeddings (+ metadata) and answers one question fast:
"which stored vectors are closest to this query vector?"

Two ways to answer it:
  EXACT (brute force): compare the query with EVERY vector. Always correct,
        but the work grows with the size of the collection.
  APPROXIMATE (ANN index): organise vectors in advance so a query only checks
        a small part of the collection. Much faster, occasionally misses a
        true neighbour. This script uses IVF (inverted file index):
        cluster vectors with k-means, then search only the nearest clusters.

Real vector DBs (Pinecone, Qdrant, Weaviate, Chroma, pgvector, FAISS...) use
more advanced indexes (HNSW, IVF-PQ...), but the trade-off is the same.

Run:
    pip install numpy
    python tiny_vector_db.py
"""

import time

import numpy as np

rng = np.random.default_rng(0)


class TinyVectorDB:
    def __init__(self, dim: int):
        self.dim = dim
        self.vectors = np.empty((0, dim), dtype=np.float32)
        self.metadata: list[dict] = []
        self.centroids = None
        self.lists: list[np.ndarray] = []

    # ---- storing ----
    def add(self, vectors: np.ndarray, metadata: list[dict]) -> None:
        vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)  # cosine-ready
        self.vectors = np.vstack([self.vectors, vectors.astype(np.float32)])
        self.metadata += metadata

    # ---- indexing (done once, ahead of time) ----
    def build_ivf_index(self, n_clusters: int = 256, iters: int = 8) -> None:
        X = self.vectors
        C = X[rng.choice(len(X), n_clusters, replace=False)]
        for _ in range(iters):                                  # plain k-means
            assign = np.argmax(X @ C.T, axis=1)
            for k in range(n_clusters):
                members = X[assign == k]
                if len(members):
                    c = members.mean(axis=0)
                    C[k] = c / np.linalg.norm(c)
        assign = np.argmax(X @ C.T, axis=1)
        self.centroids = C
        self.lists = [np.where(assign == k)[0] for k in range(n_clusters)]

    # ---- searching ----
    def search_exact(self, q: np.ndarray, k: int = 10, where: dict | None = None) -> np.ndarray:
        if not where:  # score every stored vector directly (no copying)
            return top_k(np.arange(len(self.vectors)), self.vectors @ q, k)
        candidates = self._filter(np.arange(len(self.vectors)), where)
        scores = self.vectors[candidates] @ q
        return top_k(candidates, scores, k)

    def search_ivf(self, q: np.ndarray, k: int = 10, n_probe: int = 8,
                   where: dict | None = None) -> np.ndarray:
        nearest_lists = np.argsort(-(self.centroids @ q))[:n_probe]
        candidates = np.concatenate([self.lists[i] for i in nearest_lists])
        candidates = self._filter(candidates, where)
        scores = self.vectors[candidates] @ q
        return top_k(candidates, scores, k)

    def _filter(self, ids: np.ndarray, where: dict | None) -> np.ndarray:
        if not where:
            return ids
        return np.array([i for i in ids
                         if all(self.metadata[i].get(f) == v for f, v in where.items())], dtype=int)


def top_k(ids: np.ndarray, scores: np.ndarray, k: int) -> np.ndarray:
    """Pick the k best without sorting everything (argpartition), then order them."""
    if len(scores) > k:
        part = np.argpartition(-scores, k)[:k]
        ids, scores = ids[part], scores[part]
    return ids[np.argsort(-scores)]


def fake_embeddings(n: int, dim: int, n_topics: int = 500) -> np.ndarray:
    """Clustered random vectors: real embeddings also form 'topic' clusters."""
    topics = rng.normal(size=(n_topics, dim))
    return topics[rng.integers(0, n_topics, n)] + 0.6 * rng.normal(size=(n, dim))


if __name__ == "__main__":
    N, DIM, K, QUERIES = 100_000, 256, 10, 200

    db = TinyVectorDB(DIM)
    langs = ["en", "hi", "es"]
    db.add(fake_embeddings(N, DIM),
           [{"doc_id": i, "lang": langs[i % 3]} for i in range(N)])
    print(f"Stored {len(db.vectors):,} vectors x {DIM} dims "
          f"({db.vectors.nbytes / 1e6:.0f} MB) + metadata\n")

    t0 = time.perf_counter()
    db.build_ivf_index(n_clusters=256)
    print(f"Built IVF index (256 clusters) in {time.perf_counter() - t0:.1f} s  <- done once, ahead of time\n")

    queries = fake_embeddings(QUERIES, DIM)
    queries = (queries / np.linalg.norm(queries, axis=1, keepdims=True)).astype(np.float32)

    t0 = time.perf_counter()
    exact = [db.search_exact(q, K) for q in queries]
    t_exact = (time.perf_counter() - t0) / QUERIES * 1000

    print(f"{'method':<22}{'ms/query':>10}{'recall@10':>12}{'vectors checked':>18}")
    print(f"{'exact (brute force)':<22}{t_exact:>10.2f}{'100%':>12}{N:>18,}")

    for n_probe in (2, 8, 32):
        t0 = time.perf_counter()
        approx = [db.search_ivf(q, K, n_probe=n_probe) for q in queries]
        t_ivf = (time.perf_counter() - t0) / QUERIES * 1000
        recall = np.mean([len(set(a) & set(e)) / K for a, e in zip(approx, exact)])
        checked = np.mean([sum(len(db.lists[i]) for i in np.argsort(-(db.centroids @ q))[:n_probe])
                           for q in queries[:20]])
        print(f"{f'IVF, n_probe={n_probe}':<22}{t_ivf:>10.2f}{recall:>12.0%}{checked:>18,.0f}")

    hits = db.search_exact(queries[0], k=3, where={"lang": "hi"})
    print("\nMetadata filter (lang = 'hi'), top 3:", [db.metadata[i] for i in hits])
