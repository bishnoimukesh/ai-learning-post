# Day 10: Vector Databases

![Day 10 infographic](image.png)

**Roadmap Section:** Introduction → Vector Databases (with Purpose & Functionality, Indexing Embeddings)
**Difficulty:** Beginner
**Learning Objective:** Explain what a vector database stores and does, the difference between exact and approximate (ANN) search, and when you need one.

---

## 1. Understand the Topic

Day 9 turned text into embeddings. Once you have thousands or millions of them, you need somewhere to keep them, and a fast way to answer one question: **"which stored vectors are closest to this query vector?"** That's a vector database.

The roadmap describes vector databases as systems that store, index and retrieve high-dimensional vectors (embeddings of text, images, audio). Unlike traditional databases built for exact matches on structured fields, they're built for **similarity search**, and they use approximate nearest neighbor (ANN) techniques to stay fast on large datasets.

### What a record looks like

| id | vector (embedding) | metadata | (original content) |
|---|---|---|---|
| `doc_42` | `[0.12, -0.08, …, 0.31]` (e.g. 1,536 numbers) | `{lang: "en", topic: "billing"}` | "Our refund policy…" |

You store the vector **plus** an ID, metadata, and often the original text, so a search can return something useful and can be filtered ("only English", "only this customer's documents").

### The core operation: nearest neighbor search

1. Embed the query with the **same model** used for the documents.
2. Compare it with stored vectors (cosine similarity, dot product or Euclidean distance).
3. Return the top-k closest, optionally filtered by metadata.

### Exact vs approximate search

| | Exact (brute force / "flat") | Approximate (ANN index) |
|---|---|---|
| How | Compare the query with **every** vector | Organize vectors ahead of time; check only a promising subset |
| Accuracy | Always finds the true top-k | Usually finds most of them (measured as **recall**) |
| Speed | Work grows linearly with collection size | Much less work per query at large scale |
| Extra cost | None | Building and updating the index, memory |

Common ANN index types:
- **HNSW:** a layered graph of "neighbor" links you hop through. Widely used.
- **IVF:** cluster the vectors, then search only the clusters nearest to the query. That's what today's mini-project builds.
- **PQ (product quantization):** compress vectors to save memory, often combined with IVF.

### Where it fits: RAG

The roadmap's RAG section describes the flow: the query is converted into an embedding, the vector database returns the most similar chunks, and those are given to the LLM to produce a grounded answer. Vector databases are the **retrieval** half of RAG (Day 11).

### Options you'll hear about

- **Dedicated vector databases:** Pinecone, Qdrant, Weaviate, Milvus, Chroma, LanceDB.
- **Libraries:** FAISS (a search library, not a full database).
- **Vector search added to databases you may already use:** PostgreSQL with pgvector (e.g. Supabase), MongoDB Atlas Vector Search, Redis, Elasticsearch/OpenSearch.

Days 54–57 compare these in detail.

### Do you even need one?

Not always. For a few thousand (or even ~100k) vectors, **brute force in memory can be fast enough**, as today's benchmark shows. A vector DB earns its place when you need some combination of large scale, fast ANN search, persistence, frequent updates, metadata filtering and multi-user access.

---

## 2. Key Takeaways

1. **A vector database stores embeddings + IDs + metadata and answers "what's nearest to this?"**, usually combined with metadata filters. It's the retrieval engine behind semantic search and RAG.
2. **Exact search is always right but scales linearly; ANN indexes (HNSW, IVF, PQ) trade some accuracy for speed.** Measure recall alongside latency, and tune parameters like how many clusters to probe.
3. **You don't always need one.** At small scale, brute force in memory works. Reach for a vector DB when scale, persistence, updates, filtering or multi-user access demand it.

---

## 3. Practical Implementation

**Part 1: a tiny vector database in NumPy** ([`tiny_vector_db.py`](tiny_vector_db.py))

`TinyVectorDB` stores normalized vectors with metadata and supports:
- exact search
- an **IVF index** (k-means into 256 clusters, then search only the `n_probe` nearest clusters)
- metadata filters

The benchmark uses 100,000 clustered random vectors with 256 dimensions, standing in for real embeddings, and 200 queries.

```bash
pip install numpy
python tiny_vector_db.py
```

My output (after fixing my own benchmark bugs):

```
Stored 100,000 vectors x 256 dims (102 MB) + metadata

Built IVF index (256 clusters) in 1.4 s  <- done once, ahead of time

method                  ms/query   recall@10   vectors checked
exact (brute force)         3.89        100%           100,000
IVF, n_probe=2              0.13         33%               721
IVF, n_probe=8              0.55         62%             3,057
IVF, n_probe=32             2.23         85%            12,466

Metadata filter (lang = 'hi'), top 3: [{'doc_id': 4861, 'lang': 'hi'}, ...]
```

**The benchmark bugs I fixed (worth knowing):** my first version reported 96 ms for brute force because it:
1. used a full `argsort` of all 100k scores instead of a top-k selection (`argpartition`)
2. copied the entire 100 MB matrix with fancy indexing on every query
3. multiplied float32 vectors by a float64 query, which silently upcasts and copies

Brute force went 94 ms → 65 ms → 3.9 ms, and the "300× speedup" shrank to an honest picture.

What to notice:
- **Recall goes up as you probe more clusters, and so does latency.** That's the dial every ANN index exposes, under different names (`n_probe`, `ef_search` for HNSW…).
- **NumPy brute force is fast at this size** because a single matrix-vector product is highly optimized. A simple IVF written in Python has overhead, and real libraries (FAISS, HNSW implementations) are far more efficient.
- **Brute-force work grows linearly:** 10× more vectors means about 10× more time per query. That's where ANN indexes pay off.

**Part 2: a real vector DB, Chroma** ([`chroma_quickstart.py`](chroma_quickstart.py))

Stores six help-center snippets (including one in Hindi) with metadata. It runs a similarity search for "I can't log in" and a filtered search (`lang = en AND topic = shipping`) for "where is my order?". Chroma embeds the documents with a small local model by default.

```bash
pip install chromadb
python chroma_quickstart.py
```

I couldn't run Part 2 here because chromadb isn't installed in my environment. Run it and check: does the Hindi password-reset document show up for "I can't log in"? (It depends on whether the default model handles Hindi well. A good lesson in checking your embedding model's language support.)

---

## 4. Interview Preparation

**Q1. What is a vector database and how is it different from a traditional database?**
A vector database stores high-dimensional vectors (embeddings) with IDs and metadata and is optimized for **similarity search**: returning the vectors nearest to a query vector by cosine similarity, dot product or Euclidean distance. Traditional databases are optimized for exact matches, ranges and joins on structured fields, and B-tree indexes don't help with "find the most similar". Vector databases use ANN indexes (HNSW, IVF, PQ) to make similarity search fast at scale, usually combined with metadata filtering, persistence and updates. Many traditional databases now add vector search too (pgvector, MongoDB Atlas, Elasticsearch).

**Q2. What's approximate nearest neighbor search, and what's the trade-off?**
Exact k-NN compares the query with every vector: always correct, but the cost grows linearly with the collection. ANN builds an index ahead of time so each query only examines a small part of the data:
- **IVF** probes the nearest clusters.
- **HNSW** walks a graph of neighbors.
- **PQ** compares compressed vectors.

It's much faster and cheaper at scale, but it can miss some true nearest neighbors. Quality is measured as **recall@k**, the fraction of the true top-k returned. Parameters like `n_probe` (IVF) or `ef_search` (HNSW) let you trade recall against latency and memory.

**Q3. When would you NOT use a dedicated vector database?**
- **Small collections:** thousands to around a hundred thousand vectors can be searched in memory with brute force (NumPy or FAISS flat) fast enough.
- **You already run a database with vector support** (PostgreSQL with pgvector, MongoDB Atlas, Elasticsearch, Redis), and adding a new system isn't worth the operational cost.
- **Search mostly needs exact keyword or ID matching,** where a regular search index fits better.

A dedicated vector DB makes sense for large scale, low-latency ANN, frequent updates, heavy metadata filtering, multi-tenancy, or managed operations.

---

## 5. Learning Resources

- [What is a vector database? (Cloudflare)](https://developers.cloudflare.com/vectorize/reference/what-is-a-vector-database/): linked from the roadmap.
- [What are vector databases? (MongoDB)](https://www.mongodb.com/resources/basics/databases/vector-databases): linked from the roadmap.
- [When (not) to use a vector DB (Towards Data Science)](https://towardsdatascience.com/when-not-to-use-vector-db/): linked from the roadmap.
- [Vector Databases Simply Explained! Embeddings & Indexes (video)](https://www.youtube.com/watch?v=dN0lsF2cvm4): linked from the roadmap.
- [Chroma docs](https://docs.trychroma.com/): the open-source vector DB used in Part 2.
- [FAISS wiki (Meta)](https://github.com/facebookresearch/faiss/wiki): index types (flat, IVF, HNSW, PQ) and their trade-offs.
