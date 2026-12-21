# Day 8: Training vs Inference

![Day 8 infographic](image.png)

**Roadmap Section:** Introduction → Training; Inference
**Difficulty:** Beginner
**Learning Objective:** Explain the difference between training and inference, why AI engineers spend most of their time (and money) on inference, and what prefill, decode and time-to-first-token mean.

---

## 1. Understand the Topic

Every model has two lives: the phase where it **learns** and the phase where it's **used**.

### Training: the model learns

The roadmap describes training as teaching a model to recognize patterns by exposing it to data. The model adjusts its internal parameters to reduce the error between its predictions and the actual outcomes, using techniques like gradient descent, so it can generalize to new data.

The training loop, repeated a huge number of times:
1. **Predict:** run the input through the model.
2. **Measure error:** compare the prediction with the correct answer (the loss).
3. **Compute gradients:** work out how each parameter contributed to the error (backpropagation).
4. **Update:** nudge every parameter slightly to reduce the error.

For LLMs this covers **pre-training** (next-token prediction on huge text) and **post-training / fine-tuning** (instructions and feedback, Day 4). It needs large datasets, many GPUs, and days to months of compute. **The weights change.**

### Inference: the model is used

The roadmap describes inference as a trained model making predictions on new, unseen data. Inference is the model actively working.

The weights are **frozen**. Input goes in, a forward pass runs, output comes out. Nothing is learned. Every API call you make is inference.

| | Training | Inference |
|---|---|---|
| Purpose | Learn parameters from data | Use the parameters to produce outputs |
| Weights | Change every step | Frozen |
| Computation | Forward pass + backward pass + update | Forward pass only |
| Data | Large labeled or raw datasets | One request at a time (your prompt) |
| When | Once, or occasionally (re-training, fine-tuning) | Every time anyone uses the model |
| Cost shape | Huge, mostly upfront | Small per request, grows with usage |
| Who pays (usually) | Model providers / ML teams | Whoever runs the app, so AI engineers |

### Why AI engineers live in inference

AI engineers rarely train foundation models (Day 1), but **every feature they ship runs inference on every request**. So the practical questions are inference questions:
- **Cost:** API pricing is per input and output token.
- **Latency:** how long until the user sees something?
- **Throughput:** how many requests per second can we handle?

### Inside an LLM inference call: prefill and decode

LLM inference has two phases:
1. **Prefill:** the model reads your whole prompt **in parallel** in one pass and caches intermediate results (the **KV cache**). This sets **time to first token (TTFT)**, the pause before anything appears.
2. **Decode:** the model generates the answer **one token at a time**, reusing the cache. This sets **inter-token latency**, how fast the text streams.

Practical consequences:
- **Long prompts** mostly increase prefill time and TTFT, plus input cost.
- **Long answers** mostly increase decode time, plus output cost.
- **Streaming** shows tokens as they're decoded, so users see progress sooner.

### Where the line blurs: fine-tuning

Fine-tuning is **training** (weights change) applied to an existing model with a smaller dataset. You run it occasionally, then use the result for **inference** like any other model. It gets its own day later (Day 86).

---

## 2. Key Takeaways

1. **Training changes the weights; inference uses them.** Training is a loop of predict → measure error → compute gradients → update. Inference is a forward pass with frozen weights.
2. **Different cost shapes:** training is a huge, mostly upfront cost paid by model builders. Inference is a small per-request cost that grows with every user, and it's what an AI engineer's app pays for.
3. **LLM inference = prefill + decode:** prefill reads the prompt in parallel and sets time-to-first-token; decode writes one token at a time and sets streaming speed. Long prompts slow the start, long answers slow the finish.

---

## 3. Practical Implementation

**Mini-project: train a tiny neural language model, then run inference** ([`train_then_infer.py`](train_then_infer.py))

A character-level "bigram" neural network: one 25×25 weight matrix (625 parameters) that predicts the next character from the current one, trained on 31 AI-related words with plain NumPy gradient descent.

```bash
pip install numpy
python train_then_infer.py
```

My output:

```
Model: 25x25 = 625 parameters | training pairs: 199

TRAINING (weights change every step)
  step   0: loss 3.220
  step  75: loss 1.855
  step 150: loss 1.816
  step 225: loss 1.805
  step 300: loss 1.799
  -> 300 steps over all 199 examples in 56 ms

INFERENCE (weights frozen, just forward passes)
  generated words: inpry, t, mein, berox, igiutelon, ica, laintonat, grarapr
  -> 8 words in 4.1 ms (0.51 ms per word)

After 'q' the model learned to expect: 'u' 96%, 't' 0%, 'r' 0%
```

What to notice:
- **The loss falls during training.** The weights are being adjusted to make the correct next character more likely.
- **Inference is just forward passes and sampling.** No loss, no gradients, no updates.
- **"q" → "u" at 96%:** the only "q" in the data is in "query", so that's what it learned. The model only knows its training data.
- The generated words look word-like but are nonsense. A model that only sees one previous character can't do better. That's why LLMs use long context and attention (Day 5).
- Timings will differ on your machine, and at this tiny size both are fast. In real LLMs, training takes enormous compute while each inference call takes a fraction of a second to seconds.

Then try:
- Set `steps = 0` (no training) and look at the generated words: pure noise.
- Add your own words to `WORDS` and see what changes.
- Raise or lower the learning rate `lr` and watch how the loss behaves.

---

## 4. Interview Preparation

**Q1. What's the difference between training and inference?**
Training is the learning phase. The model processes data, compares its predictions with the correct outputs using a loss function, computes gradients through backpropagation, and updates its parameters, over many iterations. Inference is the usage phase. The trained parameters are frozen and the model only runs forward passes to produce outputs for new inputs. Training is compute-heavy and done once or occasionally. Inference is lighter per call but happens on every request, so its total cost grows with usage.

**Q2. Why should an AI engineer care more about inference than training?**
Most AI engineers build on pre-trained models and rarely train foundation models themselves. But every request their product handles is an inference call, so inference determines:
- the running cost (per-token pricing)
- the user-facing latency (time to first token, streaming speed)
- scalability (throughput and rate limits)

Choosing models, keeping prompts and outputs lean, caching, streaming and batching are all inference optimizations.

**Q3. Explain prefill and decode in LLM inference. How do they affect latency?**
- **Prefill** processes all input tokens in one parallel forward pass, builds the KV cache, and produces the first output token. It's compute-heavy and determines **time to first token (TTFT)**.
- **Decode** then generates the remaining tokens one at a time, each step reusing the KV cache. It's sequential and limited by memory bandwidth, and it determines **inter-token latency**.

So long prompts mainly increase TTFT, and long outputs mainly increase total generation time. Streaming improves perceived latency by showing decoded tokens as soon as they're ready.

---

## 5. Learning Resources

- [Inference vs Training (Cloudflare)](https://www.cloudflare.com/learning/ai/inference-vs-training/): a clear comparison, linked from the roadmap.
- [Training ML Models (AWS docs)](https://docs.aws.amazon.com/machine-learning/latest/dg/training-ml-models.html): the training process explained.
- [Prefill vs Decode: LLM Inference Phases Explained (Redis)](https://redis.io/blog/prefill-vs-decode/): TTFT, inter-token latency, and what to optimize for each.
- [Google Machine Learning Crash Course: Linear regression & gradient descent](https://developers.google.com/machine-learning/crash-course): how the training loop works.
- [The spelled-out intro to language modeling: building makemore (Andrej Karpathy)](https://www.youtube.com/watch?v=PaCmpygFfXo): builds a bigram neural language model step by step, like today's mini-project.
