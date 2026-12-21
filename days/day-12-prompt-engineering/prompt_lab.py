"""Day 12 mini-project: test prompts like code.

Three versions of the same prompt for one task (classify a product review and
extract the product), run against a small labeled test set, scored with
automatic checks. Prompt engineering is iterating on prompts and MEASURING.

  v1_vague     : one line, no format
  v2_specific  : clear task, allowed labels, delimiters, exact JSON format
  v3_examples  : v2 + two worked examples (few-shot)

Run:
    pip install openai
    python prompt_lab.py --dry-run        # show prompts + token estimates, no API calls
    export OPENAI_API_KEY="sk-..."
    python prompt_lab.py                  # score every prompt version
    MODEL=<model-name> python prompt_lab.py   # try another model
"""

import json
import os
import sys

MODEL = os.environ.get("MODEL", "gpt-5.5")  # pick any chat model your account can use

TEST_SET = [
    ("Battery lasts two full days on my new Pixel phone. Love it.", "positive", "phone"),
    ("The blender broke after a week. Total waste of money.", "negative", "blender"),
    ("Great headphones, terrible customer support.", "mixed", "headphones"),
    ("Oh wonderful, my laptop charger died again. Just perfect.", "negative", "laptop charger"),
    ("The kettle works. Nothing special, nothing wrong.", "neutral", "kettle"),
    ("Yeh mixer grinder ekdum mast hai, bahut fast chalta hai!", "positive", "mixer grinder"),
    ("Arrived late but the backpack itself is excellent.", "mixed", "backpack"),
    ("Returned the smartwatch. Screen kept freezing.", "negative", "smartwatch"),
]
LABELS = ["positive", "negative", "neutral", "mixed"]

PROMPTS = {
    "v1_vague": "Classify this review: {review}",

    "v2_specific": (
        "You classify customer product reviews for an e-commerce team.\n"
        f"Choose exactly one sentiment from: {', '.join(LABELS)}.\n"
        "Use \"mixed\" when the review has both clear positives and clear negatives.\n"
        "Treat sarcasm by its real meaning.\n"
        "Also extract the product being reviewed, in lowercase.\n\n"
        "Review:\n\"\"\"\n{review}\n\"\"\"\n\n"
        "Reply with JSON only, exactly in this shape:\n"
        "{{\"sentiment\": \"<label>\", \"product\": \"<product>\"}}"
    ),

    "v3_examples": (
        "You classify customer product reviews for an e-commerce team.\n"
        f"Choose exactly one sentiment from: {', '.join(LABELS)}.\n"
        "Use \"mixed\" when the review has both clear positives and clear negatives.\n"
        "Treat sarcasm by its real meaning.\n"
        "Also extract the product being reviewed, in lowercase.\n\n"
        "Examples:\n"
        "Review: \"Fast delivery, but the jacket zip broke on day one.\"\n"
        "{{\"sentiment\": \"mixed\", \"product\": \"jacket\"}}\n"
        "Review: \"Sure, a toaster that burns everything. Exactly what I wanted.\"\n"
        "{{\"sentiment\": \"negative\", \"product\": \"toaster\"}}\n\n"
        "Review:\n\"\"\"\n{review}\n\"\"\"\n\n"
        "Reply with JSON only, exactly in this shape:\n"
        "{{\"sentiment\": \"<label>\", \"product\": \"<product>\"}}"
    ),
}


def estimate_tokens(text: str) -> int:
    return max(1, round(len(text) / 4))  # English rule of thumb (Day 6)


def score(output: str, gold_label: str, gold_product: str) -> dict:
    """Automatic checks: parseable JSON? right label? product found?"""
    try:
        data = json.loads(output.strip().removeprefix("```json").removesuffix("```").strip())
    except json.JSONDecodeError:
        return {"json": False, "label": False, "product": False}
    label = str(data.get("sentiment", "")).lower()
    product = str(data.get("product", "")).lower()
    return {"json": True,
            "label": label == gold_label,
            "product": gold_product in product or product in gold_product and product != ""}


def run(client, prompt_template: str) -> dict:
    totals = {"json": 0, "label": 0, "product": 0}
    for review, gold_label, gold_product in TEST_SET:
        response = client.responses.create(model=MODEL, input=prompt_template.format(review=review))
        result = score(response.output_text, gold_label, gold_product)
        for k in totals:
            totals[k] += result[k]
    return totals


if __name__ == "__main__":
    print(f"Test set: {len(TEST_SET)} reviews (incl. sarcasm, mixed, Hinglish)\n")
    print(f"{'prompt':<14}{'~tokens/call':>13}")
    for name, template in PROMPTS.items():
        print(f"{name:<14}{estimate_tokens(template.format(review=TEST_SET[0][0])):>13}")

    if "--dry-run" in sys.argv:
        print("\n--- v3_examples, as sent for the first review ---")
        print(PROMPTS["v3_examples"].format(review=TEST_SET[0][0]))
        sys.exit(0)

    from openai import OpenAI
    client = OpenAI()
    n = len(TEST_SET)
    print(f"\nScoring with model {MODEL}...\n")
    print(f"{'prompt':<14}{'valid JSON':>12}{'right label':>13}{'product ok':>12}")
    for name, template in PROMPTS.items():
        t = run(client, template)
        print(f"{name:<14}{t['json']:>9}/{n}{t['label']:>10}/{n}{t['product']:>9}/{n}")
