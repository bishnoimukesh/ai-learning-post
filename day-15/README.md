# Day 15: Pre-trained Models: Benefits & Limitations

![Day 15 infographic](image.png)

**Roadmap Section:** Using Pre-trained Models → Pre-trained Models; Benefits of Pre-trained Models; Limitations and Considerations
**Difficulty:** Beginner
**Learning Objective:** Explain what pre-training gives you (and why it works with little labeled data), what you inherit along with it, and how to decide when a pre-trained model fits.

---

## 1. Understand the Topic

Phase 2 starts here: **using pre-trained models**, the everyday material of AI engineering (Day 1).

The roadmap defines pre-trained models as ML models that have already been trained on a large dataset. They learn patterns, features and representations that can then be fine-tuned or adapted to related tasks. Pre-training gives you a good starting point and reduces the data and compute you'd need to train from scratch.

### Why pre-training works

A model trained on a huge amount of general data (text, images, code) learns **general knowledge** that transfers to new tasks: grammar, word meanings, facts, common patterns. This is **transfer learning**. Your task then needs far less labeled data, sometimes none, because the model isn't starting from zero.

Today's LLMs are **foundation models**: pre-trained on broad data, then adapted in different ways:
- **Prompting** (zero- or few-shot): no training at all (Days 12, 30).
- **RAG:** add your data at question time (Day 11).
- **Fine-tuning:** a small amount of extra training on your data (Day 86).

### Benefits

| Benefit | What it means in practice |
|---|---|
| **Less labeled data** | Strong results from a few examples, or just instructions |
| **Less compute and time** | Skip months of training; start building today |
| **Strong general ability** | Language, reasoning and coding out of the box |
| **Lower barrier** | Teams without ML research expertise can build AI features |
| **Easy to upgrade** | Swap in a newer model as providers improve them (then re-run your evals) |

### Limitations and considerations

| Limitation | Why it happens / what to do |
|---|---|
| **Knowledge cutoff** | It only knows its training data → retrieval, tools (Days 4, 11) |
| **Domain gaps** | Rare jargon, new slang, niche fields, low-resource languages may be weak → test on your data, RAG, fine-tuning |
| **Inherited bias and errors** | Whatever is in the training data comes along → evaluate for bias (Day 40) |
| **Black box** | You can't easily inspect why it answered something → evals, logging, citations |
| **Size, cost, latency** | Large models are expensive to run → pick the smallest model that passes your evals (Day 17) |
| **Licensing and data privacy** | Open-weight licenses vary; API use sends data to a provider → check terms (Days 41, 44) |
| **Less control** | Providers change or retire models → pin versions, keep eval sets |

Stanford's *On the Opportunities and Risks of Foundation Models* named the trade-off well. Building many applications on the same few foundation models gives you enormous leverage, but the foundation model's defects are inherited by every application adapted from it.

---

## 2. Key Takeaways

1. **Pre-training = learning general patterns from lots of (usually unlabeled) data, then reusing them.** Your task then needs far less labeled data and compute. That's transfer learning.
2. **You inherit everything:** the knowledge cutoff, domain gaps, biases and errors of the training data, plus the model's size, cost, license and the provider's version changes.
3. **The AI-engineering default:** start from a pre-trained model, adapt it with prompting and RAG (fine-tuning if needed), and verify on your own data before trusting it.

---

## 3. Practical Implementation

**Mini-project: pre-trained vs from scratch, with 8 labels** ([`pretrain_vs_scratch.py`](pretrain_vs_scratch.py))

- **Task:** positive/negative reviews like "the kettle is superb".
- **Labeled training set:** 8 examples using only *great, excellent, terrible, awful*.
- **Test set:** 48 reviews using **other** words (*superb, brilliant, dreadful, useless…*).

| Approach | What it learns from |
|---|---|
| From scratch | Bag-of-words + logistic regression on the 8 examples only |
| Pre-trained | Word vectors "pre-trained" on 2,000 **unlabeled** sentences (co-occurrence + SVD, as on Day 9), then the same classifier on the same 8 examples |

```bash
pip install numpy scikit-learn
python pretrain_vs_scratch.py
```

My output:

```
Pre-training data: 2,000 unlabeled sentences
Labeled training examples: 8 (words used: great, excellent, terrible, awful)
Test reviews: 48 (only words the labeled set never used)

approach                           test accuracy
from scratch (8 examples)                    52%
pre-trained vectors (8 examples)            100%

Why: similarity to 'great' in the pre-trained vectors
  great vs superb     +0.98
  great vs brilliant  +0.99
  great vs dreadful   +0.33
  great vs useless    +0.43

Limitation: words the pre-training data never contained
  'the phone is mid'         known words: ['the', 'phone', 'is'] -> P(positive) = 0.50
  'the kettle is bussin'     known words: ['the', 'kettle', 'is'] -> P(positive) = 0.50
  'the watch is superb'      known words: ['the', 'watch', 'is', 'superb'] -> P(positive) = 0.52
```

What to notice:
- **52% vs 100%:** with no pre-training, unseen words carry no signal, so the classifier is guessing. With pre-training, "superb" sits right next to "great", so 8 labels generalize.
- **The knowledge comes from unlabeled text.** Nobody labeled the 2,000 sentences. That's why real models can pre-train on web-scale data.
- **Out-of-vocabulary = no idea (0.50).** "Mid" and "bussin" never appeared in the pre-training data. This is the toy version of a knowledge cutoff or domain gap.
- **Correct isn't the same as confident:** "superb" is classified correctly, but only at 0.52. With 8 labels and a tiny model, the margin is thin.

**A mistake worth sharing:** my first version scored **100% for both** approaches. The positive examples always used one set of products and the negative examples another, so the from-scratch model learned product names instead of sentiment. That's **data leakage**. Randomizing the products fixed it, and the from-scratch score dropped to chance. Perfect scores deserve suspicion.

Then try:
- Lower the unlabeled corpus to 100 sentences and see how pre-training quality drops.
- Add "mid" to the pre-training templates and watch the 0.50 change.
- Give the from-scratch model 40 labeled examples covering all the words. How close does it get?

---

## 4. Interview Preparation

**Q1. What is a pre-trained model, and why does pre-training help?**
A pre-trained model has already been trained on a large, general dataset, often with self-supervised objectives like next-token prediction on unlabeled text. It learns general representations (language structure, word meanings, world knowledge, visual features) that transfer to new tasks. Downstream tasks then need much less labeled data and compute: you adapt the model with prompting, a small fine-tune, or a light head on top of its features, instead of learning everything from scratch.

**Q2. What are the main limitations of building on pre-trained models?**
- **Knowledge cutoff:** no information after the training data ends.
- **Domain and language gaps:** rare jargon, new slang, specialized fields, low-resource languages.
- **Inherited bias and errors** from the training data.
- **Limited interpretability.**
- **Size, cost and latency** of large models.
- **Licensing, data-privacy and compliance** constraints.
- **Dependence on a provider**, whose models change or get deprecated.

Because many applications share the same foundation models, their defects propagate downstream. Mitigations: retrieval and tools, evaluation on your own data (including bias checks), fine-tuning where needed, version pinning, and choosing models by measured fit.

**Q3. What is data leakage, and how would you spot it?**
Data leakage is when information about the label sneaks into the features (or the test data overlaps the training data), so the model scores well for the wrong reasons and fails in production. Warning signs:
- suspiciously high scores, especially perfect ones
- a simple baseline doing as well as a sophisticated model
- performance that collapses on new data

To check, inspect which features the model relies on, make sure train and test are properly separated (by time, user or source), and test on data collected independently. In today's project, product names were correlated with the label. Randomizing them dropped the from-scratch accuracy from 100% to 52%.

---

## 5. Learning Resources

- [Pre-trained Models: Past, Present and Future (AI Open)](https://www.sciencedirect.com/science/article/pii/S2666651021000231): survey paper linked from the roadmap.
- [Transforming Language with GPTs (video)](https://www.youtube.com/watch?v=bdICz_sBI34): linked from the roadmap.
- [On the Opportunities and Risks of Foundation Models (Stanford CRFM)](https://crfm.stanford.edu/report.html): the report that named "foundation models"; see "emergence and homogenization".
- [Hugging Face LLM Course: Transfer learning and fine-tuning](https://huggingface.co/learn/llm-course/chapter1/4): how pre-training and fine-tuning relate.
- [Google Machine Learning Crash Course: Data leakage and splitting data](https://developers.google.com/machine-learning/crash-course): the mistake from today's project.
