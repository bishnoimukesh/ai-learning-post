# Day 5: How LLMs Work: Next-Token Prediction & Transformers

![Day 5 infographic](image.png)

**Roadmap Section:** Introduction → LLMs (how they work under the hood)
**Difficulty:** Beginner → Intermediate
**Learning Objective:** Follow text through an LLM step by step (tokens → embeddings → Transformer blocks → probabilities), understand what self-attention does, and connect the architecture to cost, latency and context limits.

---

## 1. Understand the Topic

Day 4 treated the LLM as a box that predicts the next token. Day 5 opens the box. You don't need the math to be an AI engineer, but knowing the pipeline explains a lot of practical behavior.

### The pipeline: from text to the next token

1. **Tokenize.** Text is split into tokens (word pieces), and each token becomes an integer ID. For example, `"The cat sat"` becomes something like `[464, 3797, 3332]` (the exact IDs depend on the tokenizer).
2. **Embed.** Each token ID is turned into a long list of numbers called a **vector** (an embedding). Information about each token's **position** is added too, because word order matters.
3. **Transformer blocks (repeated many times).** Each block has two main parts:
   - **Self-attention:** each token looks at the other tokens and pulls in the information it needs. This is how "it" can figure out it refers to "cat".
   - **Feed-forward network:** processes each token's vector on its own. A lot of the model's learned knowledge is thought to be stored in these layers.

   Stacking many blocks lets the model build up more complex understanding, layer by layer.
4. **Predict.** The final vector of the **last** token is turned into a score for every token in the vocabulary. **Softmax** turns these scores into probabilities.
5. **Choose and repeat.** A token is picked (the most likely one, or by sampling), added to the text, and the whole process runs again. This is the generation loop from Day 4.

### Self-attention in plain words

For each token, the model creates three vectors:
- a **query**: "what am I looking for?"
- a **key**: "what do I contain?"
- a **value**: "what information can I share?"

The model compares one token's query with every token's key to get relevance scores. It then turns those scores into weights that add up to 100%, and mixes the value vectors using those weights. The result is a new vector for the token that **includes context from the rest of the text**.

In GPT-style models, a **causal mask** stops each token from looking at tokens that come after it. Each position can only use the past, which is exactly what you need to train a model to predict what comes next.

Real models run many attention "heads" in parallel (**multi-head attention**). Each head can learn to track a different kind of relationship.

### How training fits in

During pre-training, the model sees a piece of text and predicts the next token **at every position at once**. It compares its predictions with the real next tokens, measures the error (a loss, usually cross-entropy), and adjusts its parameters slightly to reduce that error (backpropagation). Repeating this over a huge amount of text is where all the parameters' values come from.

### Why the Transformer won

The Transformer was introduced in the 2017 paper *"Attention Is All You Need"*. Earlier sequence models (RNNs) processed text one token at a time. During training, a Transformer can process all positions of a sequence **in parallel**, which makes training on very large datasets practical. Attention also lets any token connect directly to any earlier token, however far back. Modern LLMs like GPT-style models are **decoder-only** Transformers built on these ideas.

### What this means for an AI engineer

| Architecture fact | Practical consequence |
|---|---|
| Output is generated one token at a time | Longer answers take longer. Responses can be **streamed** token by token. |
| Every generated token runs through all the layers | Output tokens drive latency and are usually priced higher than input tokens |
| Attention compares tokens with each other | Longer prompts cost more compute. Context windows have limits (Day 7). |
| Knowledge lives in learned parameters | It can't be "edited" directly. Fresh or private facts are supplied in the prompt (RAG). |
| Next-token training objective | The model optimizes for *likely* text, not *true* text (hallucinations, Day 4) |

---

## 2. Key Takeaways

1. **An LLM is a pipeline:** tokenize → embed (with position) → many stacked Transformer blocks (self-attention + feed-forward) → scores for every vocabulary token → softmax probabilities → pick a token and repeat.
2. **Self-attention lets each token gather context.** Queries, keys and values decide how much each token draws from the others. A causal mask keeps GPT-style models looking only at the past.
3. **The architecture explains practical limits:** token-by-token generation (latency, streaming), attention over the whole prompt (compute cost, context windows), and knowledge stored in parameters (which is why RAG exists).

---

## 3. Practical Implementation

**Mini-project: self-attention from scratch in NumPy** ([`attention_from_scratch.py`](attention_from_scratch.py))

The script runs scaled dot-product self-attention with a causal mask on the sentence *"the cat sat because it was tired"*. It uses hand-made 4-dimensional embeddings (`[animal, action, pronoun, function-word]`) so every number is readable.

```bash
pip install numpy
python attention_from_scratch.py
```

My output:

```
               the      cat      sat  because       it      was    tired
      the     100%        -        -        -        -        -        -
      cat      45%      55%        -        -        -        -        -
      sat      30%      30%      39%        -        -        -        -
  because      28%      23%      22%      28%        -        -        -
       it       9%      63%       9%       9%      11%        -        -
      was      16%      15%      19%      16%      15%      18%        -
    tired      14%      15%      15%      14%      14%      15%      15%

'it' pays the most attention to: 'cat' (63%)
'it' vector before attention: [0. 0. 1. 0.]   (animal dimension = 0.00)
'it' vector after attention:  [0.63 0.09 0.11 0.3 ]   (animal dimension = 0.63)
```

What to notice:
- **The triangle of dashes** is the causal mask: no token can see tokens after it.
- **Every row adds up to 100%**, because softmax turns scores into weights.
- **"it" attends to "cat" most**, so its vector picks up the "animal" signal.

Then try:
- Set `W_q[2, 0] = 0.0` and re-run. "it" no longer looks for animals, and its attention spreads out evenly.
- Add the word "dog" before "cat" and see how attention splits between the two.
- Remove the causal mask and see how every token can now look ahead.

In a real model, the embeddings and the `W_q`, `W_k`, `W_v` matrices are **learned during training**, with thousands of dimensions and many attention heads per layer.

---

## 4. Interview Preparation

**Q1. Walk through what happens inside an LLM when it generates the next token.**
1. The input text is tokenized into IDs.
2. Each ID is mapped to an embedding vector, with position information added.
3. The vectors pass through a stack of Transformer blocks. Each block has self-attention, which mixes in context from other tokens, and a feed-forward network, plus residual connections and normalization.
4. The final vector at the last position is projected to a score (logit) for every vocabulary token, and softmax turns the scores into probabilities.
5. A token is selected by greedy choice or sampling, appended to the text, and the process repeats.

**Q2. Explain self-attention simply. What are queries, keys and values?**
Self-attention lets each token build a context-aware representation by drawing information from other tokens.
- Each token produces a **query** ("what am I looking for"), a **key** ("what I offer for matching") and a **value** ("the information I pass on").
- The dot product of a token's query with every key gives relevance scores. These are scaled by the square root of the key dimension, causally masked in decoder models, and softmaxed into weights.
- The token's output is the weighted sum of the value vectors.

Multi-head attention runs several of these in parallel so different heads can capture different relationships.

**Q3. Why did Transformers replace RNNs for language models, and what are the practical trade-offs?**
- **Parallel training:** RNNs process tokens one after another. Transformers process all positions in parallel during training, which makes training on very large datasets on GPUs practical.
- **Long-range connections:** attention gives every token a direct connection to every earlier token, which helps with long-range dependencies.

The trade-offs:
- **Attention cost:** standard attention compares every pair of tokens, so compute and memory grow quickly with sequence length (quadratically). That's a reason for context-window limits and higher costs on long prompts.
- **Generation is still sequential:** during inference, output tokens are produced one at a time.

---

## 5. Learning Resources

- [Attention Is All You Need (Vaswani et al., 2017)](https://arxiv.org/abs/1706.03762): the original Transformer paper.
- [Transformer Explainer (Georgia Tech Polo Club)](https://poloclub.github.io/transformer-explainer/): an interactive tool that runs GPT-2 in your browser.
- [Attention in transformers, step-by-step (3Blue1Brown)](https://www.3blue1brown.com/lessons/attention): a visual explanation of queries, keys, values and multi-head attention.
- [The Illustrated Transformer (Jay Alammar)](https://jalammar.github.io/illustrated-transformer/): a classic visual walkthrough. It covers the original encoder-decoder design; GPT-style LLMs use the decoder part.
- [Hugging Face LLM Course: How do Transformers work?](https://huggingface.co/learn/llm-course/chapter1/4)
