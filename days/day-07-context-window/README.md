# Day 7: The Context Window

![Day 7 infographic](image.png)

**Roadmap Section:** Introduction → Context Window (and "Capabilities / Context Length" under Pre-trained Models)
**Difficulty:** Beginner
**Learning Objective:** Explain what the context window is, what fills it, what happens when it overflows, and the basic strategies AI engineers use to manage it.

---

## 1. Understand the Topic

Day 6 explained tokens. The **context window** is how many tokens a model can work with **in a single request**.

The roadmap describes it as the amount of text an LLM can process in one request, measured in tokens. It includes the system prompt, conversation history, retrieved documents and the model's own output as it generates. When the total exceeds the limit, older or lower-priority information has to be dropped, summarized or moved out of the active context. And a larger window doesn't guarantee the model uses all of it well.

### Think of it as working memory, with a budget

```
┌──────────────────────── context window ────────────────────────┐
│ system prompt │ conversation history │ documents / tool results │ user message │ → output │
└────────────────────────────────────────────────────────────────┘
```

Everything the model "knows" about this request has to fit inside this box: instructions, history, data and the answer it's writing. Anything outside the box doesn't exist for the model.

### The model has no memory between requests

LLM APIs are **stateless** (Day 4). A chat feels continuous because the app **re-sends the whole conversation on every turn**. That has two consequences:
1. **The context fills up as the chat goes on.** Every user message and every reply is added to the next request.
2. **You pay for the history again and again.** Turn 20 includes turns 1–19 as input. Total cost over a conversation grows much faster than the conversation itself.

### How big are context windows?

They have grown a lot in a few years: from a few thousand tokens in early models, to 32K and 100K, to hundreds of thousands and **1M tokens** for some current models. Anthropic's docs, for example, list a 1M-token window for its newest Claude models and 200k for older ones. Sizes differ by model and provider (and sometimes by platform), so always check the model's documentation. Many APIs also set a separate **maximum output** limit (`max_tokens`).

### What happens when you overflow?

Depending on the API and model, you might get:
- **an error** (the request is rejected), or
- **a cut-off answer** (generation stops when the window is full), or
- **silent forgetting**, when a chat app drops the oldest messages to make room. Some chat interfaces manage context on a rolling "first in, first out" basis.

### Bigger isn't automatically better

- **Cost:** you pay for every input token on every request.
- **Latency:** more input means more computation before the first output token.
- **Quality:** the *Lost in the Middle* study found models use information at the **beginning or end** of a long input best, and performance can drop when the key information sits in the **middle**.

### Basic strategies (each gets its own day later)

| Strategy | Idea |
|---|---|
| **Reserve output space** | Input budget = window − max output tokens |
| **Sliding window** | Keep the system prompt + the most recent messages that fit |
| **Summarize old turns** | Replace old history with a short summary (Day 37) |
| **Retrieve, don't stuff** | Send only the relevant chunks of documents (RAG, Days 58–65) |
| **Put key info at the edges** | Important instructions and data at the start or end, not buried in the middle |
| **Count before you send** | Use the model's tokenizer or a token-counting API |

---

## 2. Key Takeaways

1. **The context window is a shared token budget.** The system prompt, history, documents, tool results, the new message and the model's output all have to fit in one request.
2. **APIs are stateless, so history is re-sent every turn.** The context fills up over a conversation, and total input tokens (and cost) grow much faster than the chat itself.
3. **Manage it; don't just make it bigger.** Large windows cost more, add latency, and models can miss information buried in the middle. Reserve output space, trim or summarize, retrieve selectively, and count tokens.

---

## 3. Practical Implementation

**Mini-project: watch a conversation fill the window** ([`context_budget.py`](context_budget.py)). No installs needed.

The script simulates a 25-turn support chat against a deliberately tiny **2,000-token** window, with 300 tokens reserved for the reply. Tokens are estimated with the English rule of thumb (1 token ≈ 4 characters). For each turn it compares:
- **naive:** send the system prompt plus the entire history
- **trimmed:** a sliding window that keeps the system prompt plus the most recent messages that fit

```bash
python context_budget.py
```

My output (shortened):

```
Context window: 2000 tokens (input budget 1700 + 300 reserved for output)

turn | naive input | fits? | trimmed input | msgs kept
   1 |         102 |   yes |           102 |    1 of 1
  10 |         913 |   yes |           913 |   19 of 19
  18 |        1641 |   yes |          1641 |   35 of 35
  19 |        1732 |    NO |          1700 |   36 of 37
  25 |        2278 |    NO |          1648 |   35 of 49
Total input tokens sent over 25 turns: naive 29,686 vs trimmed 27,224
```

What to notice:
- Each turn adds about 90 tokens, but the **total input sent is about 13× the final conversation size**, because history is re-sent every turn. (The naive total includes the requests that would have failed.)
- From turn 19, the naive request no longer fits.
- The sliding window stays under budget by **forgetting the oldest messages**. Turn 1's question is gone by the end.

Then try:
- Set `CONTEXT_WINDOW = 200_000` and see how many turns it takes to overflow.
- Instead of dropping old messages, replace them with a one-line "summary" message and compare the token counts.
- Put an important fact ("customer is a VIP") in turn 1 and check whether the trimmed version still contains it at turn 25.

---

## 4. Interview Preparation

**Q1. What is a context window, and what counts toward it?**
The context window is the maximum number of tokens a model can handle in a single request. It covers everything the model sees and produces:
- the system prompt
- the conversation history
- retrieved documents and tool results
- the current user message
- the generated output (and, for reasoning models, their thinking tokens)

If the total exceeds the limit, the request fails or the output is cut off. Anything not in the window is invisible to the model.

**Q2. A chatbot gets slower, more expensive, and starts forgetting early details in long conversations. Why, and how would you fix it?**
LLM APIs are stateless, so the app re-sends the full history each turn. Input tokens grow every turn, which raises cost and latency, until the history no longer fits and older messages get dropped. Fixes:
- Reserve output space.
- Use a sliding window for recent turns.
- Summarize older turns into a compact summary.
- Store important facts (user preferences, IDs) separately and re-insert them.
- Retrieve only relevant past messages or documents instead of sending everything.
- Use prompt caching where supported to cut the cost of a repeated prefix.

**Q3. If a model supports 1M tokens, why not just put all your documents in every request?**
- **Cost:** every input token is billed on every request.
- **Latency:** more input means slower responses.
- **Quality:** research such as *Lost in the Middle* shows models can miss information placed in the middle of long inputs, and irrelevant text can distract them.
- **Limits:** you still hit the ceiling as data grows.

Selecting the most relevant context (RAG, filtering, summarization) is usually cheaper, faster and more accurate. Large windows are best when the task truly needs the whole document at once.

---

## 5. Learning Resources

- [What is a context window? (IBM)](https://www.ibm.com/think/topics/context-window): a clear overview.
- [Context windows (Claude API docs)](https://platform.claude.com/docs/en/build-with-claude/context-windows): how history and output accumulate, window sizes by model, and overflow behavior.
- [Lost in the Middle: How Language Models Use Long Contexts (Liu et al.)](https://arxiv.org/abs/2307.03172): why the position of information in a long prompt matters.
- [What are tokens and how to count them? (OpenAI Help)](https://help.openai.com/en/articles/4936856-what-are-tokens-and-how-to-count-them): token limits and counting.
- [Why LLMs get dumb (Context Windows Explained)](https://www.youtube.com/watch?v=TeQDr4DkLYo): a video linked from the roadmap.
