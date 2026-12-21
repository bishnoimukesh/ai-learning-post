# Day 4: What is a Large Language Model (LLM)?

![Day 4 infographic](image.png)

**Roadmap Section:** Introduction → LLMs
**Difficulty:** Beginner
**Learning Objective:** Explain what an LLM is, how it generates text, how it's made, and which of its limits an AI engineer has to design around.

---

## 1. Understand the Topic

Days 1–3 were about the AI engineer's role. Day 4 is about the main material that role works with: the **Large Language Model**.

The roadmap defines it like this: an LLM is an AI trained on vast text datasets to understand and generate human-like language **via next-token prediction**. It handles tasks like translation, summarization and writing natively, while capabilities like web browsing or code execution come from software layers wrapped around the model.

### The core idea: next-token prediction

An LLM reads some text and outputs a **probability for every possible next token**. A token is a piece of text, often a word or part of a word (tokens get their own day, Day 6). Generation is a simple loop:

1. Read the text so far (your prompt).
2. Compute a probability for each possible next token.
3. Pick one, append it to the text.
4. Repeat until it produces a stop token or hits a length limit.

```
"The capital of France is"  →  model  →  " Paris" (high), " a" (lower), " the" (lower) ...
"The capital of France is Paris"  →  model  →  "." ...
```

Everything a chatbot writes, including code and long essays, comes from this loop.

### What makes it "large"?

- **Parameters:** the numbers inside the neural network that get adjusted during training. Modern LLMs have billions of them. For scale, GPT-2 small (2019) had 124 million, and Llama 2 70B has 70 billion.
- **Training data:** very large collections of text (web pages, books, code and more).
- **Compute:** training needs large clusters of GPUs running for days or weeks.

Most modern LLMs use the **Transformer** architecture. How it works inside is Day 5.

### How a chat model is made

1. **Pre-training:** the model learns to predict the next token across a huge amount of text. The result is a *base model*. It's good at continuing text, but it doesn't reliably follow instructions or act like an assistant.
2. **Post-training:** the base model is further trained on example conversations and instructions, and tuned with human or AI feedback (for example RLHF). The result is the *instruction-tuned* or *chat* model you call through an API.

### What an AI engineer needs to remember

| LLM trait | What it means in practice |
|---|---|
| Predicts likely text, doesn't look up facts | Can produce fluent but wrong answers (**hallucinations**) |
| Learned from data up to a point in time | Has a **knowledge cutoff**: no built-in knowledge of later events |
| Stateless between API calls | No memory of past requests; apps **re-send the conversation history** |
| Reads a limited amount of text at once | Limited by its **context window** (Day 7) |
| Picks tokens by probability | The same prompt can give **different outputs** |
| Learned from human-written text | Can reflect **biases** in its training data |
| Text in, text out | Browsing, code execution, database access are **tools built around it** |

Almost every later topic in this series (RAG, tools, agents, evals, guardrails) exists to handle one of these traits.

---

## 2. Key Takeaways

1. **An LLM is a next-token predictor.** It assigns probabilities to possible next tokens, picks one, appends it and repeats. All of its output comes from this loop.
2. **Chat models = pre-training + post-training.** Pre-training on huge text produces a base model; training on instructions and feedback turns it into an assistant.
3. **Its limits are predictable:** hallucinations, a knowledge cutoff, no memory between calls, a limited context window, varying outputs and inherited biases. AI engineering is largely about designing around them.

---

## 3. Practical Implementation

**Mini-project 1: a tiny language model in pure Python** ([`tiny_language_model.py`](tiny_language_model.py))

A bigram model "trained" by counting which word follows which in a few sentences. It is nowhere near a real LLM, but it runs the same generate loop. No installs needed:

```bash
python tiny_language_model.py
```

My output:

```
Next-word probabilities after 'the':
  model      38%
  prompt     15%
  answer     15%
  ...
Greedy (always the top word):
  the engineer writes the model predicts the model predicts the model predicts the model

Sampled 3 times (same prompt, different outputs):
  the engineer writes the next word .
  the engineer tests the model predicts again .
  the engineer writes the model adds the model predicts again .

A word it never saw in training:
  banana
```

Three real LLM behaviors show up even in this toy:
- **Sampling** gives different outputs for the same prompt.
- **Greedy decoding** (always taking the top choice) can fall into repetition.
- **Inputs outside the training data** leave it with nothing to say. A real LLM shares a milder version of this: it knows nothing about events after its training data ends.

**Mini-project 2 (optional): peek inside a real model** ([`peek_real_llm.py`](peek_real_llm.py))

Loads GPT-2 small (124M parameters) with Hugging Face Transformers and prints the top 5 next tokens and their probabilities for `"The capital of France is"`.

```bash
pip install transformers torch
python peek_real_llm.py   # first run downloads ~500 MB
```

I couldn't run this one here, because there's no model download in my environment. Run it and compare the probabilities with your intuition. Then change the prompt.

---

## 4. Interview Preparation

**Q1. What is an LLM and how does it generate text?**
An LLM is a large neural network, usually a Transformer, trained on a huge amount of text to predict the next token. To generate, it takes the input text, computes a probability for every possible next token, selects one (the most likely, or by sampling), appends it, and repeats until a stop token or length limit. Long answers, code and conversations are all produced token by token through this loop.

**Q2. Why do LLMs hallucinate?**
Because they are trained to produce *likely* text, not *verified* text. The model has no built-in fact-checking step or database lookup; it generates whatever continuation fits the patterns it learned. When it lacks the right information (a gap in training data, events after its knowledge cutoff, or private company data), it can still produce a fluent, confident answer. Common mitigations:
- Ground it in retrieved data (RAG).
- Ask it to cite sources.
- Validate outputs.
- Evaluate it on known cases.
- Allow "I don't know" as an answer.

**Q3. What's the difference between a base model and an instruction-tuned (chat) model?**
A base model is the result of pre-training only: it is very good at continuing text, but it may not follow instructions. Asked a question, it might continue with more questions instead of answering. An instruction-tuned or chat model goes through post-training: it learns from example instruction–response pairs and is tuned with human or AI feedback (for example RLHF), so it follows instructions, holds a conversation and behaves more safely. Most applications use chat models. Base models are mainly used as a starting point for further training.

---

## 5. Learning Resources

- [roadmap.sh: AI Engineer Roadmap](https://roadmap.sh/ai-engineer)
- [What is a large language model? (Cloudflare)](https://www.cloudflare.com/learning/ai/what-is-large-language-model/): a clear beginner overview.
- [Introduction to Large Language Models (Google for Developers)](https://developers.google.com/machine-learning/resources/intro-llms): language models, LLMs, and how they predict text.
- [Intro to Large Language Models, Andrej Karpathy (1-hour talk)](https://www.youtube.com/watch?v=zjkBMFhNj_g): one of the best general introductions, including pre-training vs fine-tuning.
- [Hugging Face LLM Course](https://huggingface.co/learn/llm-course): hands-on with Transformers.
- [Hugging Face Transformers docs](https://huggingface.co/docs/transformers): the library used in `peek_real_llm.py`.
