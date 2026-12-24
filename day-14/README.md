# Day 14: AI vs AGI + Phase 1 Recap

![Day 14 infographic](image.png)

**Roadmap Section:** Introduction → AI vs AGI; Common Terminology
**Difficulty:** Beginner
**Learning Objective:** Distinguish today's AI from AGI using real definitions (and see why they disagree), and consolidate every Phase 1 term into a one-line, testable definition.

---

## 1. Understand the Topic

Phase 1 (Days 1–14) covered the foundations. Today closes it with the term everyone uses and few define the same way, **AGI**, and a recap of everything so far.

### AI vs AGI

The roadmap describes today's AI as systems built for specific tasks by mimicking aspects of human intelligence (pattern recognition, decision-making, language processing), often called **narrow AI**. **AGI (Artificial General Intelligence)** is described as a *theoretical* form of intelligence that could understand, learn and apply knowledge across a wide range of tasks at a human-like level, with abstract reasoning and adaptability. The roadmap calls AGI a distant goal with complex challenges in safety, ethics and technical feasibility.

There is **no single agreed definition**. Two widely cited ones show how different they can be:

| Source | Definition / framing | What it emphasizes |
|---|---|---|
| **OpenAI Charter (2018)** | "Highly autonomous systems that outperform humans at most economically valuable work" | Economic usefulness and autonomy |
| **Google DeepMind, "Levels of AGI" (2023/24)** | Not a yes/no line: levels of **performance** (how well) and **generality** (how broadly), plus autonomy, similar to levels of self-driving | Measurable progress in stages |

DeepMind's paper itself notes that the term is controversial, that some prefer "General AI" or "Human-Level AI", and that many definitions leave open questions like *"what tasks?"* and *"which people?"*.

So "are we at AGI yet?" depends heavily on which definition you use, and people disagree, sometimes strongly. For an AI engineer, the practical framing is simpler: **build with what today's systems reliably do, and design around what they reliably get wrong.**

### What Phase 1 says about today's systems

Today's LLMs are remarkably broad: they write, summarize, translate, code and reason across many domains. They also have the **predictable limits** this series has been working around:

| Limit | Where we met it | Engineering response |
|---|---|---|
| Hallucinations | Day 4 | RAG, citations, validation, evals |
| Knowledge cutoff | Day 4 | Retrieval, tools |
| No memory between calls | Days 4, 7 | Re-send history, summarize, store state |
| Context limits | Day 7 | Trimming, retrieval, token budgets |
| Tokenization quirks | Day 6 | Tools for exact tasks (calculators, code) |
| Agents looping | Day 13 | Step limits, guardrails, human approval |

### Phase 1 glossary (one line each)

| Term | One-line definition | Day |
|---|---|---|
| AI engineer | Builds products on top of existing models: prompts, data, tools, evals, guardrails | 1 |
| ML engineer vs AI engineer | ML engineers start from data and train models; AI engineers start from a pre-trained model | 2 |
| LLM | A huge neural network trained on text to predict the next token | 4 |
| Base vs chat model | Base = pre-trained only; chat = post-trained to follow instructions | 4 |
| Hallucination | A fluent, confident answer that is wrong | 4 |
| Transformer / attention | Each token looks at earlier tokens and pulls in the context it needs | 5 |
| Token | A chunk of text (often a word piece) that models read, generate and bill by | 6 |
| Context window | The token budget for one request: instructions + history + data + answer | 7 |
| Training vs inference | Learning the weights (rarely) vs using frozen weights (every request) | 8 |
| TTFT | Time to first token, set by the prefill phase | 8 |
| Embedding | Numbers that place text on a "map of meaning": close = similar | 9 |
| Cosine similarity | How closely two vectors point the same way | 9 |
| Vector database | Stores embeddings + metadata and finds the nearest ones fast | 10 |
| ANN index | Approximate search: much faster, may miss some results (recall) | 10 |
| RAG | Retrieve relevant chunks first, then answer only from them | 11 |
| Prompt engineering | Instructions written like a spec, then tested like code | 12 |
| AI agent | An LLM using tools in a loop: decide, act, observe, repeat | 13 |
| Workflow vs agent | Workflow: your code fixes the steps. Agent: the model picks them | 13 |
| Narrow AI | AI built for specific tasks | 14 |
| AGI | Human-level ability across most tasks; definitions vary | 14 |

### Phase 1 by the numbers

13 build days, **17 scripts**, about **1,170 lines of Python**. Most were built from scratch: a tiny language model, self-attention, a BPE tokenizer, embeddings, a vector index, RAG, an agent loop.

---

## 2. Key Takeaways

1. **AGI has no single agreed definition.** OpenAI's charter frames it economically ("outperform humans at most economically valuable work"); Google DeepMind proposes levels of performance and generality. Today's AI is usually called narrow, though modern LLMs are much broader than older systems.
2. **For an AI engineer, the useful question isn't "is it AGI?"** It's what the system does reliably, and how it fails. Phase 1's limits (hallucinations, cutoffs, context, tokenization, looping agents) all have engineering responses.
3. **Phase 1 in one sentence:** an LLM predicts tokens within a context window; you feed it the right context (RAG), the right instructions (prompts) and the right tools (agents), then measure the results.

---

## 3. Practical Implementation

**Mini-project: Phase 1 flashcards with spaced repetition** ([`flashcards.py`](flashcards.py)). No installs needed.

All 21 Phase 1 terms, each defined in one line, quizzed with the **Leitner system**:
- Every card starts in box 1. Cards you get right move up a box (up to 5), and cards you miss drop back to box 1.
- Lower boxes are picked more often, so weak cards come back sooner.
- Progress is saved to `flashcards_progress.json` between sessions.

```bash
python flashcards.py --list    # print the full glossary (21 cards)
python flashcards.py           # 10-card quiz session
```

I tested it with scripted answers (7 of 10 marked "right"). Missed cards went back to box 1, correct ones moved to box 2, and progress was saved.

Then try:
- Rewrite every definition in your own words before quizzing. Writing them is half the learning.
- Add cards as the series continues (Phase 2 starts with pre-trained models).
- Add a "streak" counter, or export the cards to Anki.

---

## 4. Interview Preparation

**Q1. What's the difference between AI and AGI?**
"AI" broadly covers systems that perform tasks associated with intelligence. Most deployed systems are narrow: built and evaluated for specific tasks, even if modern LLMs cover a very wide range. AGI refers to a hypothetical system with human-level (or better) ability across most tasks, able to learn and adapt to new ones.

There's no single accepted definition. OpenAI's charter defines AGI economically, as highly autonomous systems outperforming humans at most economically valuable work. Google DeepMind's "Levels of AGI" framework rates systems on performance and generality (and autonomy) in stages rather than drawing one line. Whether current systems count as early AGI depends on the definition, and it's actively debated.

**Q2. Why does the lack of a clear AGI definition matter in practice?**
Without an agreed definition, claims about "reaching AGI" can't be verified or compared, and it's hard to set benchmarks, safety thresholds or policy. That's why frameworks like DeepMind's focus on measurable capabilities (performance, generality, autonomy) and on stages. For practitioners, the definition debate matters less than measuring specific capabilities and failure modes on their own tasks.

**Q3. Explain an LLM application end to end using Phase 1 concepts.**
1. The user's question and relevant context are turned into **tokens** that must fit in the **context window**.
2. For knowledge the model lacks, **RAG** embeds the question, searches a **vector database** for similar chunks, and adds them to the prompt.
3. The **prompt** gives clear instructions, rules, examples and an output format.
4. During **inference**, the model (prefill, then decode) predicts tokens using **attention**.
5. If actions are needed, an **agent loop** lets the model call tools, with step limits and guardrails.
6. Outputs are validated and **evaluated** against test cases, because models can **hallucinate**.

---

## 5. Learning Resources

- [What is AGI? (AWS)](https://aws.amazon.com/what-is/artificial-general-intelligence/): linked from the roadmap.
- [The crucial difference between AI and AGI (Forbes)](https://www.forbes.com/sites/bernardmarr/2024/05/20/the-crucial-difference-between-ai-and-agi/): linked from the roadmap.
- [Levels of AGI for Operationalizing Progress on the Path to AGI (Google DeepMind)](https://arxiv.org/abs/2311.02462): the levels framework.
- [OpenAI Charter](https://openai.com/charter/): source of OpenAI's AGI definition.
- [Building effective agents (Anthropic)](https://www.anthropic.com/engineering/building-effective-agents): a good Phase 1 capstone read.
- [The Leitner system (Wikipedia)](https://en.wikipedia.org/wiki/Leitner_system): the spaced-repetition method used in the flashcards.
