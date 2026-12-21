# Day 11: RAG (Retrieval-Augmented Generation)

![Day 11 infographic](image.png)

**Roadmap Section:** Introduction → RAG (with Retrieval Process and Generation)
**Difficulty:** Beginner
**Learning Objective:** Explain how RAG works step by step, why it's used instead of (or alongside) retraining, and why retrieval quality decides answer quality.

---

## 1. Understand the Topic

This is where the last few days come together:
- **Day 4:** LLMs don't know your private data or recent events, and they can hallucinate.
- **Day 7:** you can't paste everything into the context window.
- **Day 9:** embeddings match meaning.
- **Day 10:** vector databases find the nearest matches fast.

**RAG** combines them: *look up the relevant information first, then let the model answer from it.*

The roadmap describes RAG as combining information retrieval with language generation. It first retrieves relevant data from a knowledge base, then uses a language model to generate a response based on that information, which grounds the output in real data.

### The pipeline

**Ahead of time (indexing):**
1. Collect your documents (help center, PDFs, wiki pages, tickets…).
2. Split them into **chunks** (paragraphs or a few hundred tokens each; Day 59).
3. Embed each chunk and store it in a vector database with metadata.

**At question time:**
4. **Retrieve:** embed the question and fetch the top-k most similar chunks.
5. **Augment:** put those chunks into the prompt as context.
6. **Generate:** ask the LLM to answer *using only that context*, cite which chunk it used, and say "I don't know" if the answer isn't there.

```
Question ──► embed ──► vector DB ──► top chunks ──► prompt (+ instructions) ──► LLM ──► grounded answer + citations
```

### An analogy

Without RAG, the model takes a **closed-book exam** on your company, a book it has never read. With RAG it's an **open-book exam**: it still has to read and reason, but the right page is in front of it.

### Why RAG instead of retraining the model?

| | RAG | Fine-tuning / retraining |
|---|---|---|
| Add or update knowledge | Update the documents and re-index (fast) | Retrain on new data (slow, costly) |
| Sources and citations | Yes: you know which chunk was used | No: knowledge is baked into weights |
| Private or permissioned data | Filter retrieval per user | Hard to restrict once trained in |
| Best for | Facts, documents, changing knowledge | Style, format, behavior, specialized skills |

The original RAG paper (Lewis et al., 2020) made this point: models that store knowledge only in their parameters can't easily expand or revise that memory, can't show where their predictions came from, and may hallucinate. Adding a retrieval-based memory helps because that knowledge can be updated and inspected. Day 58 compares RAG and fine-tuning in depth.

### Where RAG goes wrong

RAG has two halves, and either can fail:
- **Retrieval fails:** the right chunk isn't returned (wrong words, bad chunking, too few results). The model then answers from the wrong page, or correctly says it doesn't know.
- **Generation fails:** the right chunk is there, but the model ignores it, mixes in its own "knowledge", or cites wrongly.

Evaluate them **separately**: did retrieval return the right chunk? Did the answer actually follow it?

---

## 2. Key Takeaways

1. **RAG = retrieve, then generate.** Index chunks of your documents ahead of time. At question time, fetch the most relevant ones, put them in the prompt, and have the model answer only from them, with citations.
2. **It's how you give an LLM knowledge it doesn't have** (private, recent or changing data) without retraining, and with traceable sources.
3. **Answer quality is capped by retrieval quality.** If the right chunk isn't retrieved, the model can't use it. Evaluate retrieval and generation separately.

---

## 3. Practical Implementation

**Mini-project: a minimal RAG pipeline** ([`mini_rag.py`](mini_rag.py))

A knowledge base of 10 chunks about **Brewly**, a made-up coffee subscription company: refunds, shipping days, pausing, Gold membership, roasts, support hours, damaged bags… The script:
1. **indexes** the chunks with TF-IDF keyword vectors (scikit-learn), so it runs offline
2. **retrieves** the top 2 chunks for each of 9 test questions and checks whether the expected chunk came back
3. **augments** a prompt with the retrieved chunks, plus instructions to answer only from them, cite chunk numbers, and say "I don't know" otherwise
4. **generates** an answer with an LLM, if `OPENAI_API_KEY` is set

```bash
pip install scikit-learn numpy openai
python mini_rag.py
```

My output (retrieval only; I had no API key here):

```
RETRIEVAL CHECK (did the right chunk come back?)

  OK    How many days do I have to return unopened coffee?      -> chunk 0 (0.46)
  OK    When does Brewly ship orders?                           -> chunk 1 (0.40)
  OK    Is delivery free?                                       -> chunk 2 (0.34)
  OK    Can I take a break from my subscription?                -> chunk 3 (0.69)
  OK    What discount do Gold members get?                      -> chunk 4 (0.49)
  OK    Which coffee is good for a French press?                -> chunk 5 (0.49)
  OK    I moved house. How do I update where my coffee goes?    -> chunk 6 (0.28)
  MISS  What are your customer service hours?                   -> chunk 0 (0.00)
  MISS  My bag arrived torn. What should I do?                  -> chunk 4 (0.35)

  top-1 hit rate: 7/9   top-2 hit rate: 7/9
```

And the augmented prompt it builds:

```
Answer the question using ONLY the context below. Cite the chunk number like [3].
If the answer isn't in the context, say you don't know.

Context:
[0] Brewly refund policy: unopened coffee bags can be returned within 45 days of delivery for a full refund.
[5] Our Monsoon Malabar roast is a low-acidity coffee from Karnataka, best for French press.

Question: How many days do I have to return unopened coffee?
Answer:
```

What to notice:
- **Both misses are vocabulary mismatches.** "customer service hours" vs "support… 9 am to 9 pm" share no words (score 0.00). "torn" vs "damaged" don't match, so the shared word "bag" pulled in the wrong chunk. Embeddings (Day 9) are built to fix exactly this.
- **The second retrieved chunk is often irrelevant** (the French-press roast for a refund question). That's normal. The instructions tell the model to use only what answers the question.
- **"Say you don't know" matters.** When retrieval misses, a well-instructed model should admit it instead of making up support hours.

Then try:
- Run with `OPENAI_API_KEY` set and ask "What are your customer service hours?". Does the model say it doesn't know?
- Swap TF-IDF for embeddings (reuse `semantic_search.py` from Day 9) and see if the two misses get fixed.
- Add a new chunk ("Brewly now ships on Thursdays too") and ask again. No retraining needed.

---

## 4. Interview Preparation

**Q1. Explain RAG and its main components.**
Retrieval-Augmented Generation answers questions using external knowledge retrieved at query time.
- **Indexing (offline):** load documents, split them into chunks, embed the chunks, and store them in a vector database with metadata.
- **Retrieval (online):** embed the query and fetch the top-k most relevant chunks, often with metadata filters, hybrid keyword + vector search, and re-ranking.
- **Generation:** build a prompt with the retrieved chunks and instructions (answer only from the context, cite sources, admit when the answer is missing), and have the LLM generate the response.

**Q2. Why use RAG instead of fine-tuning the model on your documents?**
- **Easy updates:** knowledge changes by updating documents and re-indexing, with no retraining.
- **Traceability:** answers can cite their sources.
- **Access control:** you can restrict retrieval to what each user may see.
- **Less hallucination on factual questions:** the facts are in the prompt.
- **Lower cost** for knowledge that changes often.

Fine-tuning is better for teaching style, format, tone or a specialized skill, not for keeping facts current. They're often combined.

**Q3. A RAG chatbot gives wrong answers. How do you debug it?**
Split the problem into retrieval and generation.
1. **Check retrieval:** log the retrieved chunks for failing questions. Was the right chunk there? If not, look at:
   - chunking (facts split across chunks or buried in long ones)
   - the embedding model (domain or language fit)
   - query wording (consider query rewriting)
   - top-k
   - missing keyword matching (hybrid search)
   - re-ranking
   - metadata filters
2. **Check generation:** if the right chunk was retrieved but the answer is still wrong, tighten the prompt (answer only from context, cite, say "I don't know"), reduce irrelevant chunks, or try a stronger model.
3. **Measure both** with an eval set: a retrieval hit rate and answer faithfulness, so fixes can be verified.

---

## 5. Learning Resources

- [What is Retrieval-Augmented Generation? (Google Cloud)](https://cloud.google.com/use-cases/retrieval-augmented-generation): linked from the roadmap.
- [What Is Retrieval-Augmented Generation, aka RAG? (NVIDIA)](https://blogs.nvidia.com/blog/what-is-retrieval-augmented-generation/): linked from the roadmap.
- [What is RAG? (AWS)](https://aws.amazon.com/what-is/retrieval-augmented-generation/): linked from the roadmap.
- [What is Retrieval-Augmented Generation? (IBM, video)](https://www.youtube.com/watch?v=T-D1OfcDW1M): linked from the roadmap.
- [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks (Lewis et al., 2020)](https://arxiv.org/abs/2005.11401): the original RAG paper.
- [RAG Explained: Understanding Embeddings, Similarity, and Retrieval (Towards Data Science)](https://towardsdatascience.com/rag-explained-understanding-embeddings-similarity-and-retrieval/): linked from the roadmap.
