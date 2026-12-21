"""Day 6 mini-project: build a tiny BPE (byte-pair encoding) tokenizer from scratch.

BPE is the family of algorithms behind the tokenizers of GPT-style models.
Idea: start with single characters, then repeatedly merge the most frequent
adjacent pair into a new token. Frequent words end up as one token; rare
words get split into smaller known pieces (so nothing is ever "unknown").

Real tokenizers work on bytes (so every possible character is covered), train
on huge corpora, and learn tens of thousands to ~200k tokens. This one learns
10 merges on a few words, and letters it never saw just stay single characters.

Run (no installs needed):
    python bpe_from_scratch.py
"""

from collections import Counter

# Training corpus: word -> how often it appears. "_" marks the end of a word.
CORPUS = {"low": 5, "lower": 2, "lowest": 3, "newer": 6, "wider": 3, "new": 2}
NUM_MERGES = 10


def split_words(corpus: dict[str, int]) -> dict[tuple[str, ...], int]:
    return {tuple(word) + ("_",): freq for word, freq in corpus.items()}


def count_pairs(words: dict[tuple[str, ...], int]) -> Counter:
    pairs: Counter = Counter()
    for symbols, freq in words.items():
        for a, b in zip(symbols, symbols[1:]):
            pairs[(a, b)] += freq
    return pairs


def merge_pair(pair: tuple[str, str], symbols: tuple[str, ...]) -> tuple[str, ...]:
    out, i = [], 0
    while i < len(symbols):
        if i < len(symbols) - 1 and (symbols[i], symbols[i + 1]) == pair:
            out.append(symbols[i] + symbols[i + 1])
            i += 2
        else:
            out.append(symbols[i])
            i += 1
    return tuple(out)


def train(corpus: dict[str, int], num_merges: int) -> list[tuple[str, str]]:
    words = split_words(corpus)
    merges = []
    for step in range(1, num_merges + 1):
        pairs = count_pairs(words)
        if not pairs:
            break
        best, freq = pairs.most_common(1)[0]
        merges.append(best)
        words = {merge_pair(best, s): f for s, f in words.items()}
        print(f"  merge {step:2}: {best[0]!r} + {best[1]!r} -> {best[0] + best[1]!r}  (seen {freq}x)")
    return merges


def tokenize(word: str, merges: list[tuple[str, str]]) -> list[str]:
    symbols = tuple(word) + ("_",)
    for pair in merges:  # apply merges in the order they were learned
        symbols = merge_pair(pair, symbols)
    return list(symbols)


if __name__ == "__main__":
    print("Learning merges from the corpus:")
    merges = train(CORPUS, NUM_MERGES)

    vocab = sorted({ch for w in CORPUS for ch in w} | {"_"} | {a + b for a, b in merges})
    print(f"\nVocabulary ({len(vocab)} tokens): {vocab}")

    print("\nTokenizing words:")
    for word in ["newer", "lowest", "low", "newest", "slower", "zebra"]:
        tokens = tokenize(word, merges)
        seen = "seen in training" if word in CORPUS else "NEW word"
        print(f"  {word:8} ({seen:16}) -> {tokens}  = {len(tokens)} token{'s' if len(tokens) != 1 else ''}")
