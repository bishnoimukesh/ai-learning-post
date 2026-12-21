"""Day 4 mini-project: a tiny "language model" in pure Python.

A real LLM is a neural network with billions of parameters trained on huge
amounts of text. This toy is NOT that. It is a bigram model: it only counts
which word follows which. But it uses the same core loop every LLM uses:

    1. look at the text so far
    2. get a probability for every possible next token
    3. pick one, append it, repeat

Run (no installs needed):
    python tiny_language_model.py
"""

import random
from collections import Counter, defaultdict

CORPUS = """
the model reads the prompt . the model predicts the next word .
the model adds the word to the text . then the model predicts again .
an engineer writes the prompt . an engineer checks the answer .
the answer can be wrong . the engineer tests the model .
"""


def train(text: str) -> dict[str, Counter]:
    """'Training' here = counting which word follows which."""
    words = text.split()
    counts: dict[str, Counter] = defaultdict(Counter)
    for current, nxt in zip(words, words[1:]):
        counts[current][nxt] += 1
    return counts


def next_word_probabilities(counts: dict[str, Counter], word: str) -> dict[str, float]:
    following = counts.get(word, Counter())
    total = sum(following.values())
    return {w: c / total for w, c in following.most_common()} if total else {}


def generate(counts: dict[str, Counter], prompt: str, max_words: int = 12,
             greedy: bool = False, seed: int | None = None) -> str:
    rng = random.Random(seed)
    words = prompt.split()
    for _ in range(max_words):
        probs = next_word_probabilities(counts, words[-1])
        if not probs:
            break  # the model has never seen this word: it has nothing to say
        if greedy:
            nxt = max(probs, key=probs.get)  # always pick the most likely word
        else:
            nxt = rng.choices(list(probs), weights=list(probs.values()))[0]  # sample
        words.append(nxt)
        if nxt == ".":
            break
    return " ".join(words)


if __name__ == "__main__":
    model = train(CORPUS)

    print("Next-word probabilities after 'the':")
    for word, p in next_word_probabilities(model, "the").items():
        print(f"  {word:10} {p:.0%}")

    print("\nGreedy (always the top word):")
    print(" ", generate(model, "the engineer", greedy=True))

    print("\nSampled 3 times (same prompt, different outputs):")
    for seed in (1, 2, 3):
        print(" ", generate(model, "the engineer", seed=seed))

    print("\nA word it never saw in training:")
    print(" ", generate(model, "banana") or "(nothing)")
