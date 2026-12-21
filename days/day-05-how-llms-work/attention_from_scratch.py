"""Day 5 mini-project: self-attention, the core idea of the Transformer, in NumPy.

Sentence: "the cat sat because it was tired"
Question attention answers: when the model processes "it", which earlier words
should it pull information from?

Real models LEARN their embeddings and weight matrices from data, with
thousands of dimensions. Here they are hand-made with 4 readable dimensions
so you can see what is happening.

Run:
    pip install numpy
    python attention_from_scratch.py
"""

import numpy as np

np.set_printoptions(precision=2, suppress=True)

tokens = ["the", "cat", "sat", "because", "it", "was", "tired"]

# Hand-made embeddings. Dimensions: [animal, action, pronoun, function-word]
X = np.array([
    [0.0, 0.0, 0.0, 1.0],   # the
    [1.0, 0.0, 0.0, 0.2],   # cat
    [0.0, 1.0, 0.0, 0.0],   # sat
    [0.0, 0.0, 0.0, 1.0],   # because
    [0.0, 0.0, 1.0, 0.0],   # it
    [0.0, 0.8, 0.0, 0.2],   # was
    [0.3, 0.4, 0.0, 0.0],   # tired
])

# Projection matrices (learned during training in a real model).
# W_q makes a pronoun's query "look for" animals; other words mostly look for themselves.
W_q = 0.5 * np.eye(4)
W_q[2, 0] = 4.0           # pronoun dimension -> searches the animal dimension
W_k = np.eye(4)
W_v = np.eye(4)

Q, K, V = X @ W_q, X @ W_k, X @ W_v

# 1. Score every pair of tokens: how relevant is token j to token i?
d_k = K.shape[1]
scores = Q @ K.T / np.sqrt(d_k)

# 2. Causal mask: a token may only look at itself and EARLIER tokens
#    (this is what lets the model be trained to predict the next token).
mask = np.triu(np.ones_like(scores, dtype=bool), k=1)
scores[mask] = -np.inf

# 3. Softmax turns scores into weights that sum to 1 per row.
weights = np.exp(scores - scores.max(axis=1, keepdims=True))
weights /= weights.sum(axis=1, keepdims=True)

# 4. Each token's new vector = weighted mix of the value vectors it attends to.
output = weights @ V

if __name__ == "__main__":
    print("Attention weights (row = token looking, column = token looked at):\n")
    print(" " * 9 + "".join(f"{t:>9}" for t in tokens))
    for t, row in zip(tokens, weights):
        print(f"{t:>9}" + "".join(f"{w:>9.0%}" if w > 0 else f"{'-':>9}" for w in row))

    i = tokens.index("it")
    top = int(weights[i].argmax())
    print(f"\n'it' pays the most attention to: '{tokens[top]}' ({weights[i, top]:.0%})")
    print(f"'it' vector before attention: {X[i]}   (animal dimension = {X[i, 0]:.2f})")
    print(f"'it' vector after attention:  {output[i]}   (animal dimension = {output[i, 0]:.2f})")
    print("\nAfter attention, 'it' carries information about the cat.")
