"""Day 14 mini-project: Phase 1 flashcards with spaced repetition (Leitner boxes).

Every term from Days 1-14, defined in one line in my own words.
Cards you get right move up a box and come back less often; cards you miss
go back to box 1. Progress is saved in flashcards_progress.json.

Run (no installs needed):
    python flashcards.py --list      # print the whole glossary
    python flashcards.py             # quiz yourself (10 cards per session)
"""

import json
import random
import sys
from pathlib import Path

CARDS = {
    "AI engineer": "Builds products on top of existing models: prompts, data, tools, evals, guardrails. (Day 1)",
    "ML engineer vs AI engineer": "ML engineers start from data and train models; AI engineers start from a pre-trained model. (Day 2)",
    "LLM": "A huge neural network trained on text to predict the next token, one token at a time. (Day 4)",
    "Base vs chat model": "Base = pre-trained only, continues text; chat = post-trained to follow instructions. (Day 4)",
    "Transformer / attention": "Each token looks at earlier tokens and pulls in the context it needs. (Day 5)",
    "Token": "A chunk of text (often a word piece) that models read, generate and bill by. ~4 English chars. (Day 6)",
    "Context window": "The token budget for one request: instructions + history + data + the answer. (Day 7)",
    "Training": "Adjusting the model's weights to reduce error on data. Expensive, done rarely. (Day 8)",
    "Inference": "Using frozen weights to produce output. Cheap per call, happens on every request. (Day 8)",
    "TTFT": "Time to first token: the wait while the model reads (prefills) your prompt. (Day 8)",
    "Embedding": "A list of numbers that places text in a 'map of meaning': close = similar. (Day 9)",
    "Cosine similarity": "How closely two vectors point the same way: ~1 similar, ~0 unrelated. (Day 9)",
    "Vector database": "Stores embeddings + metadata and finds the nearest ones fast. (Day 10)",
    "ANN index": "Approximate nearest neighbour search: much faster, may miss some results (recall). (Day 10)",
    "RAG": "Retrieve relevant chunks first, then have the LLM answer only from them. (Day 11)",
    "Prompt engineering": "Writing instructions like a spec (task, rules, examples, format) and testing them. (Day 12)",
    "AI agent": "An LLM using tools in a loop: decide, act, observe, repeat. (Day 13)",
    "Workflow vs agent": "Workflow: your code fixes the steps. Agent: the model picks them. (Day 13)",
    "Hallucination": "A fluent, confident answer that is wrong; the model predicts likely text, not true text. (Day 4)",
    "Narrow AI": "AI built for specific tasks. Today's LLMs are far broader, but whether any counts as 'general' is debated. (Day 14)",
    "AGI": "Artificial General Intelligence: human-level ability across most tasks. No single agreed definition. (Day 14)",
}

PROGRESS = Path(__file__).with_name("flashcards_progress.json")
BOX_WEIGHTS = {1: 8, 2: 4, 3: 2, 4: 1, 5: 1}  # lower boxes come up more often


def load() -> dict:
    saved = json.loads(PROGRESS.read_text()) if PROGRESS.exists() else {}
    return {term: saved.get(term, 1) for term in CARDS}


def pick(boxes: dict, n: int) -> list[str]:
    terms = list(CARDS)
    weights = [BOX_WEIGHTS[boxes[t]] for t in terms]
    chosen: list[str] = []
    while len(chosen) < min(n, len(terms)):
        t = random.choices(terms, weights=weights)[0]
        if t not in chosen:
            chosen.append(t)
    return chosen


def quiz(n: int = 10) -> None:
    boxes = load()
    right = 0
    for i, term in enumerate(pick(boxes, n), 1):
        input(f"\n[{i}/{n}] {term}\n  (think of the answer, then press Enter) ")
        print(f"  -> {CARDS[term]}")
        ok = input("  Did you get it? [y/n] ").strip().lower().startswith("y")
        boxes[term] = min(boxes[term] + 1, 5) if ok else 1
        right += ok
    PROGRESS.write_text(json.dumps(boxes, indent=2))
    mastered = sum(b >= 4 for b in boxes.values())
    print(f"\nScore: {right}/{n}. Cards in box 4+: {mastered}/{len(CARDS)}. Progress saved.")


if __name__ == "__main__":
    if "--list" in sys.argv:
        for term, definition in CARDS.items():
            print(f"{term:<28} {definition}")
        print(f"\n{len(CARDS)} cards")
    else:
        quiz()
