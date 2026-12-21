"""Day 8 mini-project: train a tiny neural language model, then run inference.

The model predicts the next CHARACTER from the current character (a "bigram"
neural network with one weight matrix). It is microscopic compared to an LLM,
but it has both phases every LLM has:

  TRAINING  : show data -> predict -> measure error (loss) -> adjust weights.
              Repeat many times. Weights CHANGE. Expensive. Done once.
  INFERENCE : weights are FROZEN. Feed input -> get probabilities -> sample.
              Cheap per call, but it runs every time someone uses the model.

Run:
    pip install numpy
    python train_then_infer.py
"""

import time

import numpy as np

WORDS = """token model prompt agent vector embed context answer engine python
tensor neural layer weight train infer cache query index search memory output
input logic data cloud batch label stream chain graph""".split()

# ---- Vocabulary: every character, plus "." as start/end marker ----
chars = ["."] + sorted(set("".join(WORDS)))
stoi = {c: i for i, c in enumerate(chars)}
V = len(chars)

# ---- Training data: (current char -> next char) pairs ----
xs, ys = [], []
for w in WORDS:
    seq = ["."] + list(w) + ["."]
    for a, b in zip(seq, seq[1:]):
        xs.append(stoi[a])
        ys.append(stoi[b])
xs, ys = np.array(xs), np.array(ys)
N = len(xs)

rng = np.random.default_rng(42)
W = rng.normal(0, 0.1, size=(V, V))  # the model's parameters (V*V numbers)


def forward(W, x_idx):
    logits = W[x_idx]                                   # one row per input char
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
    return exp / exp.sum(axis=1, keepdims=True)         # softmax -> probabilities


# ===================== TRAINING =====================
print(f"Model: {V}x{V} = {W.size} parameters | training pairs: {N}\n")
print("TRAINING (weights change every step)")
lr, steps = 20.0, 300
t0 = time.perf_counter()
for step in range(steps + 1):
    probs = forward(W, xs)                                 # 1. predict
    loss = -np.log(probs[np.arange(N), ys]).mean()         # 2. measure error
    grad = probs.copy()                                    # 3. gradient of loss
    grad[np.arange(N), ys] -= 1
    grad /= N
    dW = np.zeros_like(W)
    np.add.at(dW, xs, grad)
    W -= lr * dW                                           # 4. update weights
    if step % 75 == 0:
        print(f"  step {step:3}: loss {loss:.3f}")
train_time = time.perf_counter() - t0
print(f"  -> {steps} steps over all {N} examples in {train_time * 1000:.0f} ms\n")

# ===================== INFERENCE =====================
print("INFERENCE (weights frozen, just forward passes)")


def generate(W, rng, max_len=12):
    out, idx = [], stoi["."]
    for _ in range(max_len):
        p = forward(W, np.array([idx]))[0]
        idx = rng.choice(V, p=p)                          # sample next char
        if idx == stoi["."]:
            break
        out.append(chars[idx])
    return "".join(out)


t0 = time.perf_counter()
samples = [generate(W, rng) for _ in range(8)]
infer_time = time.perf_counter() - t0
print("  generated words:", ", ".join(samples))
print(f"  -> 8 words in {infer_time * 1000:.1f} ms "
      f"({infer_time / 8 * 1000:.2f} ms per word)\n")

p = forward(W, np.array([stoi["q"]]))[0]
top = np.argsort(p)[::-1][:3]
print("After 'q' the model learned to expect:",
      ", ".join(f"'{chars[i]}' {p[i]:.0%}" for i in top))
