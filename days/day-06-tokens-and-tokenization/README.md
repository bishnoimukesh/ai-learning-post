# Day 6: Tokens & Tokenization

![Day 6 infographic](image.png)

**Roadmap Section:** Introduction → Tokens
**Difficulty:** Beginner
**Learning Objective:** Explain what tokens are, how a BPE tokenizer creates them, and why token counts drive an LLM app's cost, limits and some strange model behaviors.

---

## 1. Understand the Topic

Day 5's pipeline started with **"1. Tokenize"**. Today zooms in on that step.

The roadmap describes tokens as the fundamental units of text that LLMs process: text broken into smaller pieces such as words, subwords or characters. They matter because models predict the next *token*, API costs are based on token counts, and models have maximum token limits for input and output.

### Text → tokens → IDs

A tokenizer has a fixed **vocabulary**: a list of known pieces, each with an ID number. Encoding splits text into those pieces and returns their IDs. Decoding turns IDs back into text.

```
"Tokenization is fun"  →  ["Token", "ization", " is", " fun"]  →  [IDs...]
```

The exact split depends on the tokenizer. Notice that **the leading space is part of the token** (`" is"`, not `"is"`).

### Why word pieces (subwords)?

| Approach | Problem |
|---|---|
| Whole words | Vocabulary would be enormous, and any new word, typo or name would be "unknown" |
| Single characters | Sequences become very long, which is slow and expensive (attention compares tokens with each other, Day 5) |
| **Subwords** (the standard) | Common words become one token, rare words are split into known pieces, nothing is ever unknown |

### How BPE (byte-pair encoding) builds a vocabulary

Most GPT-style tokenizers are based on **BPE**:
1. Start with the smallest units: single bytes or characters.
2. Count every adjacent pair in a large training corpus.
3. Merge the most frequent pair into a new token.
4. Repeat until the vocabulary reaches its target size. GPT-2's vocabulary has about 50,000 tokens; newer tokenizers have around 200,000.

Because modern tokenizers work at the **byte** level, they can encode any text, including emoji, any language and code, by falling back to smaller pieces.

### Rules of thumb (English)

OpenAI's guidance for English text:
- 1 token ≈ 4 characters
- 1 token ≈ ¾ of a word
- 100 tokens ≈ 75 words

These are estimates only. Counts vary by **language, model and content**.

### Tokenization quirks worth knowing

- **Spaces and capitalization change tokens:** `" red"`, `"Red"` and `"red"` can all be different tokens.
- **Numbers are split in irregular chunks**, one reason arithmetic is harder for LLMs than it looks.
- **Spelling tasks are hard:** the model sees a word like "strawberry" as one or a few chunks, not individual letters, so "count the r's" is surprisingly tricky.
- **Languages differ a lot:** the same text translated into different languages can produce very different token counts. One study found differences of up to 15× in some cases. More tokens means higher cost, more latency and less room in the context window.
- **Every model family has its own tokenizer:** the same text gives different counts on GPT, Claude, Gemini or Llama models. Always count with the tokenizer of the model you're using.

### Why AI engineers care

| Tokens affect... | How |
|---|---|
| **Cost** | APIs bill per token, usually with separate prices for input, output and cached tokens |
| **Limits** | The context window (Day 7) and the max output length are measured in tokens |
| **Latency** | Output is generated one token at a time, so more output tokens means a slower response |
| **Data prep** | Documents are split into token-sized chunks for RAG (Day 59) |

---

## 2. Key Takeaways

1. **Tokens are the unit of everything:** LLMs read, predict and bill in tokens. A token is often a word or a piece of a word, and spaces and capitalization are part of it.
2. **Subword tokenizers (BPE) are a trade-off:** common text gets compact tokens, rare text is split into smaller known pieces, and byte-level fallback means nothing is ever unknown.
3. **Token counts vary:** by language (sometimes by many times), by content type and by model family. Estimate with rules of thumb, but measure with the model's own tokenizer.

---

## 3. Practical Implementation

**Part 1: BPE from scratch** ([`bpe_from_scratch.py`](bpe_from_scratch.py)). No installs needed.

It learns 10 merges from a few words (`low`, `lower`, `lowest`, `newer`, `wider`, `new`), then tokenizes seen and unseen words:

```bash
python bpe_from_scratch.py
```

My output:

```
Learning merges from the corpus:
  merge  1: 'w' + 'e' -> 'we'  (seen 11x)
  merge  2: 'r' + '_' -> 'r_'  (seen 11x)
  merge  3: 'l' + 'o' -> 'lo'  (seen 10x)
  ...
  merge  7: 'ne' + 'wer_' -> 'newer_'  (seen 6x)
  merge  8: 'lo' + 'w_' -> 'low_'  (seen 5x)

Tokenizing words:
  newer    (seen in training) -> ['newer_']  = 1 token
  lowest   (seen in training) -> ['lowes', 't', '_']  = 3 tokens
  newest   (NEW word        ) -> ['ne', 'we', 's', 't', '_']  = 5 tokens
  slower   (NEW word        ) -> ['s', 'lo', 'wer_']  = 3 tokens
  zebra    (NEW word        ) -> ['z', 'e', 'b', 'r', 'a', '_']  = 6 tokens
```

`_` marks the end of a word. Frequent words became single tokens; new words reuse learned pieces; completely unfamiliar words fall back to single characters.

**Part 2: count real tokens** ([`count_tokens.py`](count_tokens.py))

Uses OpenAI's `tiktoken` with the `o200k_base` encoding to show token pieces and counts for six samples: English, Hindi, code, a number, a rare word, and spaces/capitalization. It also estimates the cost of a long prompt using a placeholder price.

```bash
pip install tiktoken
python count_tokens.py
```

I couldn't run this one here because tiktoken isn't installed in my environment. Run it and compare: how many characters per token do you get for English vs Hindi? Then paste the same text into another provider's token counter and compare the counts.

---

## 4. Interview Preparation

**Q1. What is a token, and why do LLMs use subword tokens instead of words or characters?**
A token is the basic unit of text a model processes: a word, part of a word, punctuation or a byte sequence, each mapped to an integer ID in the tokenizer's vocabulary.
- **Whole words** would need a huge vocabulary and couldn't handle new words, names or typos.
- **Characters** would make sequences very long, which raises compute cost (attention grows with sequence length).

Subwords balance the two: frequent words are single tokens, rare ones are composed from smaller pieces, and byte-level fallback means any text can be encoded.

**Q2. How does byte-pair encoding (BPE) work?**
Training:
1. Start from base units (bytes or characters).
2. Count adjacent pairs across a training corpus and merge the most frequent pair into a new token.
3. Repeat until the vocabulary reaches the target size.

The ordered list of merges is the tokenizer. To tokenize new text, split it into base units and apply the learned merges in the same order. Frequent patterns end up as single tokens.

**Q3. How do tokens affect an LLM application, and how do you estimate them?**
They affect:
- **Cost:** billed per input, output and often cached token, usually at different rates.
- **Limits:** the context window and max output length are counted in tokens.
- **Latency:** output tokens are generated one at a time.
- **Design:** for example, RAG chunk sizes.

For quick estimates in English, use about 4 characters or ¾ of a word per token. For anything that matters (budgets, limits, chunking), count with the target model's own tokenizer or the API's usage fields. Counts differ across model families and languages.

---

## 5. Learning Resources

- [What are tokens and how to count them? (OpenAI Help)](https://help.openai.com/en/articles/4936856-what-are-tokens-and-how-to-count-them): rules of thumb, plus input, output, cached and reasoning tokens.
- [OpenAI Tokenizer tool](https://platform.openai.com/tokenizer): paste text and see the tokens highlighted.
- [tiktoken (GitHub)](https://github.com/openai/tiktoken): OpenAI's open-source BPE tokenizer library.
- [Hugging Face LLM Course: Byte-Pair Encoding tokenization](https://huggingface.co/learn/llm-course/chapter6/5): step-by-step BPE.
- [Let's build the GPT Tokenizer (Andrej Karpathy)](https://www.youtube.com/watch?v=zduSFxRajkE): a deep dive into BPE and its quirks.
- [Language Model Tokenizers Introduce Unfairness Between Languages (Petrov et al., NeurIPS 2023)](https://arxiv.org/abs/2305.15425): token-count differences across languages.
- [Explaining Tokens: the Language and Currency of AI (NVIDIA)](https://blogs.nvidia.com/blog/ai-tokens-explained/)
