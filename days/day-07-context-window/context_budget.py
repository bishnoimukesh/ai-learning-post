"""Day 7 mini-project: watch a chat conversation fill up a context window.

LLM APIs are stateless: every request re-sends the system prompt plus the
whole conversation so far. So each turn's INPUT gets bigger, and the TOTAL
tokens you pay for across the conversation grow much faster than the
conversation itself.

This script simulates a chat against a deliberately tiny context window
(2,000 tokens) so you can see it overflow, then applies the simplest fix:
a sliding window that keeps the system prompt and only the most recent
messages that fit.

Token counts are estimated with the English rule of thumb
(1 token ~ 4 characters). Use your model's real tokenizer for exact numbers.

Run (no installs needed):
    python context_budget.py
"""

CONTEXT_WINDOW = 2_000      # tiny on purpose; real models: hundreds of thousands+
MAX_OUTPUT_TOKENS = 300     # space we must reserve for the model's reply
NUM_TURNS = 25

SYSTEM_PROMPT = (
    "You are a helpful support assistant for an online electronics store. "
    "Be concise, friendly and accurate. Never invent order details. " * 2
)


def estimate_tokens(text: str) -> int:
    return max(1, round(len(text) / 4))


def message_tokens(messages: list[dict]) -> int:
    # +4 per message: a rough allowance for role markers / formatting
    return sum(estimate_tokens(m["content"]) + 4 for m in messages)


def fake_turn(i: int) -> tuple[str, str]:
    user = f"Question {i}: my order #{1000 + i} hasn't arrived and the tracking page shows no update since last week. What should I do?"
    assistant = (f"Sorry about the delay with order #{1000 + i}. I've checked the carrier status; "
                 "it is still in transit. If nothing changes in 2 days, reply here and I'll open a claim. "
                 "You can also request a replacement from the Orders page.")
    return user, assistant


def sliding_window(system: dict, history: list[dict], budget: int) -> list[dict]:
    """Keep the system prompt + as many of the MOST RECENT messages as fit."""
    kept, used = [], message_tokens([system])
    for msg in reversed(history):
        cost = message_tokens([msg])
        if used + cost > budget:
            break
        kept.insert(0, msg)
        used += cost
    return [system] + kept


if __name__ == "__main__":
    system = {"role": "system", "content": SYSTEM_PROMPT}
    history: list[dict] = []
    input_budget = CONTEXT_WINDOW - MAX_OUTPUT_TOKENS
    total_naive = total_trimmed = 0

    print(f"Context window: {CONTEXT_WINDOW} tokens "
          f"(input budget {input_budget} + {MAX_OUTPUT_TOKENS} reserved for output)\n")
    print(f"{'turn':>4} | {'naive input':>11} | {'fits?':>5} | {'trimmed input':>13} | {'msgs kept':>9}")
    print("-" * 56)

    for i in range(1, NUM_TURNS + 1):
        user, assistant = fake_turn(i)
        history.append({"role": "user", "content": user})

        naive = message_tokens([system] + history)          # send everything
        trimmed_msgs = sliding_window(system, history, input_budget)
        trimmed = message_tokens(trimmed_msgs)
        total_naive += naive
        total_trimmed += trimmed

        fits = "yes" if naive <= input_budget else "NO"
        print(f"{i:>4} | {naive:>11} | {fits:>5} | {trimmed:>13} | "
              f"{len(trimmed_msgs) - 1:>4} of {len(history):<3}")

        history.append({"role": "assistant", "content": assistant})

    print("-" * 56)
    print(f"Total input tokens sent over {NUM_TURNS} turns: naive {total_naive:,} vs trimmed {total_trimmed:,}")
    print("\nNaive: input grows every turn until it no longer fits (an API error or a cut-off reply).")
    print("Trimmed: stays under budget, but the oldest messages are forgotten.")
