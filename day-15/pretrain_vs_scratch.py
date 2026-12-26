"""Day 15 mini-project: why pre-training helps (and where it stops helping).

Task: classify short reviews as positive or negative, with only 8 labeled examples.

  FROM SCRATCH : bag-of-words + logistic regression, trained on the 8 examples only.
  PRE-TRAINED  : first "pre-train" word vectors on 2,000 UNLABELED sentences
                 (co-occurrence + SVD, like Day 9), then train the same classifier
                 on top of those vectors using the same 8 examples.

The 8 labeled examples only use the words great/excellent and terrible/awful.
The test reviews use OTHER words (superb, dreadful, ...). From scratch, the model
has never seen them. The pre-trained vectors have, in unlabeled text.

This is a toy: template sentences, tiny vectors. Real pre-trained models learn
from billions of tokens. The mechanism is the same: knowledge learned from lots of
unlabeled data transfers to a task where labeled data is scarce.

Run:
    pip install numpy scikit-learn
    python pretrain_vs_scratch.py
"""

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression

rng = np.random.default_rng(15)

POS = ["great", "excellent", "superb", "fantastic", "wonderful", "brilliant", "amazing", "lovely"]
NEG = ["terrible", "awful", "dreadful", "horrible", "useless", "disappointing", "rubbish", "pathetic"]
PRODUCTS = ["blender", "phone", "kettle", "laptop", "headphones", "backpack", "charger", "watch"]

POS_CONTEXT = ["i would happily recommend the {p} it is {w}", "the {p} is {w} and works perfectly",
               "so happy with this {w} {p}", "five stars the {p} feels {w}", "my {w} {p} arrived and i love it"]
NEG_CONTEXT = ["i want a refund the {p} is {w}", "the {p} is {w} and stopped working",
               "so annoyed with this {w} {p}", "one star the {p} feels {w}", "my {w} {p} arrived broken and i hate it"]


# ---------- 1. PRE-TRAINING DATA: unlabeled sentences ----------
def unlabeled_corpus(n=2000):
    out = []
    for _ in range(n):
        if rng.random() < 0.5:
            t, w = rng.choice(POS_CONTEXT), rng.choice(POS)
        else:
            t, w = rng.choice(NEG_CONTEXT), rng.choice(NEG)
        out.append(t.format(p=rng.choice(PRODUCTS), w=w))
    return out  # no labels are kept: this is "just text"


def pretrain_vectors(sentences, dim=12, window=3):
    vocab = sorted({w for s in sentences for w in s.split()})
    idx = {w: i for i, w in enumerate(vocab)}
    C = np.zeros((len(vocab), len(vocab)))
    for s in sentences:
        ws = s.split()
        for i, w in enumerate(ws):
            for j in range(max(0, i - window), min(len(ws), i + window + 1)):
                if i != j:
                    C[idx[w], idx[ws[j]]] += 1
    total, row, col = C.sum(), C.sum(1, keepdims=True), C.sum(0, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        ppmi = np.nan_to_num(np.maximum(np.log(C * total / (row * col)), 0))
    U, S, _ = np.linalg.svd(ppmi)
    vecs = U[:, :dim] * S[:dim]
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-9
    return {w: vecs[idx[w]] for w in vocab}


def sentence_vector(text, vectors, dim):
    known = [vectors[w] for w in text.split() if w in vectors]
    return np.mean(known, axis=0) if known else np.zeros(dim)


# ---------- 2. SMALL LABELED SET + TEST SET ----------
# Products are assigned at random so they carry no label signal (an earlier version
# of this script leaked the label through the product name; see the README).
def labeled(words, label, n_per_word):
    return [(f"the {rng.choice(PRODUCTS)} is {w}", label) for w in words for _ in range(n_per_word)]


TRAIN = labeled(["great", "excellent"], 1, 2) + labeled(["terrible", "awful"], 0, 2)
TEST = labeled(POS[2:], 1, 4) + labeled(NEG[2:], 0, 4)


if __name__ == "__main__":
    corpus = unlabeled_corpus()
    print(f"Pre-training data: {len(corpus):,} unlabeled sentences")
    print(f"Labeled training examples: {len(TRAIN)} (words used: great, excellent, terrible, awful)")
    print(f"Test reviews: {len(TEST)} (only words the labeled set never used)\n")
    X_tr, y_tr = [t for t, _ in TRAIN], [y for _, y in TRAIN]
    X_te, y_te = [t for t, _ in TEST], np.array([y for _, y in TEST])

    # A. From scratch
    bow = CountVectorizer().fit(X_tr)
    clf_a = LogisticRegression().fit(bow.transform(X_tr), y_tr)
    acc_a = (clf_a.predict(bow.transform(X_te)) == y_te).mean()

    # B. Pre-trained vectors + same tiny labeled set
    DIM = 12
    vectors = pretrain_vectors(corpus, dim=DIM)
    clf_b = LogisticRegression().fit([sentence_vector(t, vectors, DIM) for t in X_tr], y_tr)
    acc_b = (clf_b.predict([sentence_vector(t, vectors, DIM) for t in X_te]) == y_te).mean()

    print(f"{'approach':<34}{'test accuracy':>14}")
    print(f"{'from scratch (8 examples)':<34}{acc_a:>14.0%}")
    print(f"{'pre-trained vectors (8 examples)':<34}{acc_b:>14.0%}")

    print("\nWhy: similarity to 'great' in the pre-trained vectors")
    for w in ["superb", "brilliant", "dreadful", "useless"]:
        print(f"  great vs {w:<10} {float(vectors['great'] @ vectors[w]):+.2f}")

    print("\nLimitation: words the pre-training data never contained")
    for text in ["the phone is mid", "the kettle is bussin", "the watch is superb"]:
        known = [w for w in text.split() if w in vectors]
        p = clf_b.predict_proba([sentence_vector(text, vectors, DIM)])[0][1]
        print(f"  {text!r:<26} known words: {known} -> P(positive) = {p:.2f}")
