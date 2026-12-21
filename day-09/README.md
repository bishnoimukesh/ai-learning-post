# Day 9: Embeddings

![Day 9 infographic](image.png)

**Roadmap Section:** Introduction → Embeddings
**Difficulty:** Beginner
**Learning Objective:** Explain what an embedding is, how "similar meaning = nearby vectors" is measured with cosine similarity, and why embeddings power semantic search, recommendations and RAG.

---

## 1. Understand the Topic

On Day 5 we saw that inside an LLM, every token becomes a vector. **Embeddings** take that idea and use it on purpose: turn a word, sentence or document into a list of numbers so that **things with similar meaning get similar numbers**.

The roadmap describes embeddings as dense, continuous vector representations of data (words, sentences, images) that capture semantic relationships, so that similar items sit closer together in the vector space. They're used in NLP, recommendation systems and image recognition.

### The intuition: a map of meaning

Imagine every piece of text placed as a point on a map. Texts about pets end up in one neighborhood, food in another, vehicles in a third. To find text "like" a query, you look at the points closest to it.

Real embedding models use **hundreds to thousands of dimensions**, not two. OpenAI's `text-embedding-3-small`, for example, returns 1,536 numbers by default. Each dimension isn't a human-readable feature like "is an animal". Meaning is spread across all of them.

### Where the numbers come from

Embedding models learn from huge amounts of text. The core idea is old and simple, the **distributional hypothesis**: *words that appear in similar contexts have similar meanings*. "Cat" and "dog" both show up near "feed", "vet" and "sleeps", so they end up close together. Modern models (neural networks, often Transformer-based) learn far richer patterns, and can embed whole sentences and documents, not just words.

### Measuring "close": cosine similarity

The standard measure compares the **direction** of two vectors:

```
cosine_similarity(a, b) = (a · b) / (|a| × |b|)
```

- close to **1** → pointing the same way → very similar
- close to **0** → unrelated
- negative → pointing in opposite directions

If vectors are normalized to length 1 (many APIs return them that way), cosine similarity is simply the **dot product**.

### Why AI engineers care

| Use | How embeddings help |
|---|---|
| **Semantic search** | Find documents by meaning: "I can't log in" matches "reset your password" even with no shared words |
| **RAG** | Retrieve the most relevant chunks to put in the LLM's context (Days 11, 58–65) |
| **Recommendations** | "Users who liked this also liked..." by vector closeness |
| **Clustering & classification** | Group similar tickets, reviews or documents |
| **Anomaly detection** | Flag items far from everything else |
| **Deduplication** | Spot near-identical texts |

### Things to keep in mind

- **An embedding reflects its training data.** Similarity means "used in similar ways in the data", not "dictionary meaning".
- **Vectors from different models aren't compatible.** Always embed queries and documents with the same model.
- **Embedding calls cost tokens too,** but they are much cheaper per token than chat generation, and documents only need to be embedded once.

---

## 2. Key Takeaways

1. **An embedding is a list of numbers that captures meaning:** similar texts get vectors that point in similar directions, measured with cosine similarity.
2. **Embeddings learn usage from data:** words used in similar contexts end up close. That's powerful, and it also means your data defines what "similar" is.
3. **They're the backbone of semantic search, RAG, recommendations and clustering.** Embed with the same model on both sides, and compare vectors instead of keywords.

---

## 3. Practical Implementation

**Part 1: embeddings from scratch** ([`embeddings_from_scratch.py`](embeddings_from_scratch.py)). NumPy only.

It builds 180 template sentences about pets, food and vehicles. Then:
1. It counts which words appear within 3 words of each other.
2. It re-weights the counts with PPMI.
3. It compresses each word into 10 numbers with SVD.

```bash
pip install numpy
python embeddings_from_scratch.py
```

My output:

```
Corpus: 180 sentences, 63 unique words, each word -> 10 numbers

Cosine similarity (1.0 = same direction, ~0 = unrelated):
     cat vs dog     +0.80
     cat vs kitten  +0.90
   pizza vs pasta   +0.98
     car vs truck   +0.96
     cat vs pizza   +0.02
     dog vs truck   +0.03

Nearest neighbours (the model was never told any categories):
   kitten: puppy (1.00), dog (0.98), cat (0.90)
   burger: pizza (0.99), pasta (0.99), noodles (0.84)
     bike: car (1.00), bus (0.99), truck (0.96)
```

Two honest lessons from the output:
- **"kitten" is closest to "puppy", not "cat".** In this tiny corpus, kitten and puppy are used in identical sentences, so the model can't tell them apart.
- **Squeezing 10 numbers into 2 loses information.** My first 2D plot (just the first two SVD dimensions) overlapped pets and vehicles. A proper projection (PCA, used in the script and the image) separates all three groups. Real tools plot embeddings with PCA, t-SNE or UMAP for the same reason.

**Part 2: semantic search with a real model** ([`semantic_search.py`](semantic_search.py))

Embeds six help-center snippets with OpenAI's `text-embedding-3-small`, then finds the best match for queries like *"I can't log in to my account"*. It also prints how many keywords the match shares with the query, so you can see meaning-based matching beat keyword matching.

```bash
pip install openai numpy
export OPENAI_API_KEY="sk-..."
python semantic_search.py
```

I couldn't run Part 2 here because there's no API access in my environment. Run it and check whether "I can't log in" finds the password-reset doc with zero shared keywords.

Then try:
- Add `"tired"` to the pet templates only and see if the clusters shift.
- Add a sentence where "kitten" appears with "cat" and watch kitten move toward cat.
- In Part 2, write a query that's a near-miss (for example "change my email") and see what it matches.

---

## 4. Interview Preparation

**Q1. What is an embedding, and how do you compare two of them?**
An embedding is a dense vector (a list of numbers) that represents a piece of text, an image or another item, such that semantically similar items get vectors close together. The usual comparison is cosine similarity: the dot product divided by the product of the vectors' lengths. It measures whether they point in the same direction, from -1 to 1. With unit-normalized vectors, it's just the dot product. Euclidean distance is also used; for normalized vectors it ranks results the same way.

**Q2. How does semantic search with embeddings differ from keyword search?**
Keyword search (for example BM25) matches documents that share terms with the query, so "I can't log in" won't find "reset your password". Semantic search embeds the query and the documents with the same model and returns the nearest vectors, so it matches by meaning, handling synonyms and paraphrases. Its weaknesses: it can miss exact identifiers (error codes, product IDs, names), it depends on the embedding model's training data, and its results are harder to explain. That's why production systems often combine both (hybrid search).

**Q3. What should you watch out for when using embeddings in production?**
- **Same model on both sides:** queries and documents must be embedded with the same model and version. Vectors from different models aren't comparable, and switching models means re-embedding everything.
- **Domain fit:** a general model may not separate terms that matter in your domain, so evaluate retrieval quality on your own data.
- **Input limits:** long documents must be chunked to fit the model's input limit.
- **Cost and storage:** embedding every document costs tokens, and storing high-dimensional vectors takes space (some models let you request fewer dimensions).
- **Bias:** embeddings can carry biases from their training data.

---

## 5. Learning Resources

- [Vector embeddings guide (OpenAI)](https://developers.openai.com/api/docs/guides/embeddings): how to create embeddings, use cases, and pricing by tokens.
- [text-embedding-3-small model page (OpenAI)](https://developers.openai.com/api/docs/models/text-embedding-3-small)
- [What are embeddings in machine learning? (Cloudflare)](https://www.cloudflare.com/learning/ai/what-are-embeddings/): linked from the roadmap.
- [What is embedding? (IBM)](https://www.ibm.com/topics/embedding): linked from the roadmap.
- [Google Machine Learning Crash Course: Embeddings](https://developers.google.com/machine-learning/crash-course/embeddings): embeddings and how they're learned.
- [Hugging Face LLM Course: Semantic search with FAISS](https://huggingface.co/learn/llm-course/chapter5/6): hands-on semantic search with open-source embeddings.
