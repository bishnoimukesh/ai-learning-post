"""Day 6 mini-project, part 2: see how a real tokenizer splits text.

Uses OpenAI's open-source tokenizer library, tiktoken. "o200k_base" is the
encoding used by GPT-4o-family models. Other providers (Claude, Gemini, Llama...)
use their own tokenizers, so the same text gives different counts there.

Run:
    pip install tiktoken
    python count_tokens.py
"""

import tiktoken

enc = tiktoken.get_encoding("o200k_base")

SAMPLES = {
    "English": "Tokenization turns text into numbers the model can read.",
    "Hindi": "टोकनाइज़ेशन टेक्स्ट को ऐसे नंबरों में बदलता है जिन्हें मॉडल पढ़ सकता है।",
    "Code": "def add(a, b):\n    return a + b",
    "Number": "The total is 1234567.89",
    "Rare word": "Pneumonoultramicroscopicsilicovolcanoconiosis",
    "Spaces/case": "red Red  red RED",
}

PRICE_PER_MILLION_INPUT_TOKENS = 1.00  # placeholder: check your provider's pricing page


def show(label: str, text: str) -> None:
    ids = enc.encode(text)
    pieces = [enc.decode([i]) for i in ids]
    print(f"\n{label}: {len(text)} characters -> {len(ids)} tokens "
          f"({len(text) / len(ids):.1f} chars/token)")
    print("  pieces:", pieces)


if __name__ == "__main__":
    for label, text in SAMPLES.items():
        show(label, text)

    # Token counts drive cost: estimate what a long prompt would cost.
    prompt = SAMPLES["English"] * 1000
    n = len(enc.encode(prompt))
    cost = n / 1_000_000 * PRICE_PER_MILLION_INPUT_TOKENS
    print(f"\nA {len(prompt):,}-character prompt = {n:,} tokens "
          f"≈ ${cost:.4f} at ${PRICE_PER_MILLION_INPUT_TOKENS}/1M input tokens (placeholder price)")
