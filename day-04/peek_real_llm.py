"""Optional: see the next-token probabilities of a real (small) language model.

GPT-2 small (124M parameters, released 2019) is tiny and dated by today's
standards, but it's free and runs on a laptop CPU. The idea is the same as in
modern LLMs: given some text, output a probability for every possible next token.

Run:
    pip install transformers torch
    python peek_real_llm.py
(The first run downloads the model, roughly 500 MB.)
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2")

prompt = "The capital of France is"
inputs = tokenizer(prompt, return_tensors="pt")

with torch.no_grad():
    logits = model(**inputs).logits[0, -1]  # scores for the token after the prompt

probs = torch.softmax(logits, dim=-1)
top = torch.topk(probs, k=5)

print(f"Prompt: {prompt!r}\nTop 5 next tokens:")
for p, token_id in zip(top.values, top.indices):
    print(f"  {tokenizer.decode(token_id)!r:15} {p.item():.1%}")
