# Day 12: Prompt Engineering

![Day 12 infographic](image.png)

**Roadmap Section:** Introduction → Prompt Engineering (with Robust Prompt Engineering)
**Difficulty:** Beginner
**Learning Objective:** Learn the core prompt-writing practices that model providers recommend, rewrite a vague prompt into a robust one, and understand why prompts must be tested like code.

---

## 1. Understand the Topic

Days 4–11 explained what's inside an LLM and how to feed it the right data. **Prompt engineering** is about the instructions you give it.

The roadmap describes prompt engineering as crafting the instructions or inputs given to an LLM so that it produces accurate, relevant outputs. That means understanding the model's capabilities and limits and experimenting with structure, wording and context. **Robust** prompt engineering adds clarity and structure (specific instructions, examples, formats), anticipates problems like misinterpretation, and refines prompts through testing.

### What the official guides agree on

I read the prompting guides from **OpenAI** and **Anthropic**. They overlap a lot:

| Practice | What it means | Example |
|---|---|---|
| **Be clear and specific** | State the task, audience, length, format, style | "Summarize in 3 bullet points for a non-technical manager" |
| **Give context** | Who the output is for, why, what "good" looks like | "You classify reviews for an e-commerce support team" |
| **Say what to do, not only what not to do** | Positive instructions are easier to follow | ❌ "Don't be too long" → ✅ "Answer in 3 to 5 sentences" |
| **Separate instructions from data** | Delimiters (`"""`, `###`) or XML-style tags (`<instructions>`, `<review>`) | Prevents the model from mixing up your instructions with the user's text |
| **Show the output format with examples** | Few-shot examples beat paragraphs of description | Two input → JSON examples |
| **Break big tasks into steps** | Numbered steps, or chain several prompts | Extract → classify → summarize |
| **Iterate and test** | Measure on real examples, change one thing at a time | A small eval set (Day 3) |

Anthropic's "golden rule": show your prompt to a colleague who has minimal context on the task. If they'd be confused, the model probably will be too.

### Before and after

**Vague (≈20 tokens with the review):**
```
Classify this review: {review}
```
Problems: classify into *what*? What about sarcasm or mixed reviews? What format should the answer come back in?

**Robust (≈176 tokens with the review):**
```
You classify customer product reviews for an e-commerce team.
Choose exactly one sentiment from: positive, negative, neutral, mixed.
Use "mixed" when the review has both clear positives and clear negatives.
Treat sarcasm by its real meaning.
Also extract the product being reviewed, in lowercase.

Examples:
Review: "Fast delivery, but the jacket zip broke on day one."
{"sentiment": "mixed", "product": "jacket"}
Review: "Sure, a toaster that burns everything. Exactly what I wanted."
{"sentiment": "negative", "product": "toaster"}

Review:
"""
{review}
"""

Reply with JSON only, exactly in this shape:
{"sentiment": "<label>", "product": "<product>"}
```
It has a role and context, an allowed label set, rules for edge cases, examples, delimiters around the input, and an exact output format.

### What prompt engineering can't do

- **Add knowledge.** No instruction makes the model know your refund policy. That's what RAG is for (Day 11).
- **Guarantee anything.** Outputs are still probabilistic (Day 4). Validate them (Day 1) and evaluate them (Day 3).
- **Transfer perfectly between models.** A prompt tuned for one model may behave differently on another. Re-test when you switch.
- **Come for free.** Every word you add is input tokens on every call (Days 6–7).

Deeper techniques get their own days: system prompts (29), zero-/few-shot (30), chain-of-thought (31), ReAct (32), constraining inputs and outputs (33), and context engineering (34–38).

---

## 2. Key Takeaways

1. **Good prompts are clear specs, not magic phrases:** the task, context, allowed outputs, edge-case rules, examples, delimiters around inputs, and an exact output format.
2. **Prompts can't add knowledge or guarantees.** Use RAG for facts, and validation plus evals for reliability.
3. **Prompt engineering is empirical.** Test prompts on a fixed set of examples, change one thing at a time, and re-test when you change models. Every added word costs tokens on every call.

---

## 3. Practical Implementation

**Mini-project: a prompt lab** ([`prompt_lab.py`](prompt_lab.py))

Three versions of one prompt (classify a review and extract the product):

| Version | What's in it | ~Tokens per call |
|---|---|---|
| `v1_vague` | "Classify this review: {review}" | 20 |
| `v2_specific` | role, allowed labels, edge-case rules, delimiters, exact JSON format | 117 |
| `v3_examples` | v2 + two worked examples (few-shot) | 176 |

The test set has 8 labeled reviews, deliberately including tricky cases:
- sarcasm ("Oh wonderful, my laptop charger died again. Just perfect.")
- mixed opinions ("Great headphones, terrible customer support.")
- a neutral one
- a Hinglish one ("Yeh mixer grinder ekdum mast hai…")

Each output is scored automatically: **valid JSON?**, **right label?**, **product found?**

```bash
pip install openai
python prompt_lab.py --dry-run          # prompts + token estimates, no API calls
export OPENAI_API_KEY="sk-..."
python prompt_lab.py                     # scores all three versions
MODEL=<another-model> python prompt_lab.py
```

What I verified here: the dry run (the token estimates above), and the scoring logic against a fake model. A JSON answer scores 8/8 and a plain-text answer 0/8. I couldn't run a real model in my environment, so **run it and add your real scores**. They'd make a strong follow-up post.

Things to watch when you run it:
- Does `v1` even return JSON? (It was never asked to.) That shows why output format belongs in the prompt.
- Which version handles the **sarcastic** and **mixed** reviews correctly?
- Does `v3` beat `v2` enough to justify roughly 50% more tokens per call?
- Run it twice. Do the scores change? That's non-determinism (Day 4) showing up in your evals.

---

## 4. Interview Preparation

**Q1. What makes a prompt effective? Walk through how you'd improve a vague one.**
- **Make the task specific:** what to do, for whom, and what counts as success.
- **Give the needed context**, and constrain the outputs (allowed labels, length, an exact format such as a JSON schema).
- **Handle edge cases explicitly:** sarcasm, mixed input, missing information ("say you don't know").
- **Separate instructions from user data** with delimiters or tags.
- **Add a few representative examples.**

Then test on a small labeled set with automatic checks, change one thing at a time, and keep the version that scores best for its cost.

**Q2. Why separate instructions from user-provided data in a prompt?**
- **Clarity:** delimiters (`"""`, `###`) or tags (`<review>…</review>`) tell the model exactly where the input starts and ends, so it doesn't mistake part of the user's text for instructions (or the reverse).
- **Reliability:** it improves results when inputs are long or messy.
- **Safety:** it's a first line of defense against **prompt injection**, where user text says "ignore previous instructions" (Day 39). It's not a complete defense, so pair it with output validation and least-privilege design.

**Q3. When would prompt engineering NOT be the right fix?**
- **Missing knowledge:** the model lacks facts (private, recent or domain data) → use RAG.
- **Consistent specialized style or skill:** needed at scale even with good prompts → consider fine-tuning.
- **Latency or cost:** often better fixed by choosing a different model or caching.
- **Guaranteed correctness:** prompts can't promise it → add validation, constrained/structured outputs, human review, and evals.

---

## 5. Learning Resources

- [Prompting best practices (Claude docs)](https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/be-clear-and-direct): clarity, examples, XML structuring.
- [Use XML tags to structure your prompts (Claude docs)](https://docs.claude.com/en/docs/build-with-claude/prompt-engineering/use-xml-tags)
- [Prompt engineering guide (OpenAI)](https://developers.openai.com/api/docs/guides/prompt-engineering)
- [Best practices for prompt engineering with the OpenAI API (OpenAI Help)](https://help.openai.com/en/articles/6654000-best-practices-for-prompt-engineering-with-the-openai-api): the before/after examples (✅/❌).
- [What is Prompt Engineering? (AWS)](https://aws.amazon.com/what-is/prompt-engineering/): linked from the roadmap.
- [Prompt Engineering roadmap (roadmap.sh)](https://roadmap.sh/prompt-engineering): the dedicated roadmap, for going deeper.
