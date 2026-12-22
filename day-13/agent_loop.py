"""Day 13 mini-project: an AI agent is an LLM using tools in a loop.

    while not done:
        decide  -> the "brain" picks the next action (call a tool, or answer)
        act     -> your code runs the tool
        observe -> the result is added to the history the brain sees next

The agent works for Brewly, the made-up coffee company from Day 11, with 3 tools:
    search_docs(query)      -> searches the help-center docs
    lookup_order(order_id)  -> reads the (fake) orders database
    calculate(expression)   -> does arithmetic safely

Two brains:
  * LLM brain (real agent): set OPENAI_API_KEY. The model chooses tools via
    function calling.
  * Scripted brain (offline stand-in): hand-written rules that imitate the
    decisions an LLM would make, so you can watch the loop run with no API.
    It is NOT intelligent; it exists to show the mechanics.

Run:
    pip install scikit-learn numpy openai
    python agent_loop.py              # scripted brain (offline)
    OPENAI_API_KEY=sk-... python agent_loop.py   # real LLM brain
"""

import ast
import json
import operator
import os
import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

MAX_STEPS = 5  # guardrail: an agent must never loop forever

# ----------------------------- tools -----------------------------
DOCS = [
    "Brewly ships every Monday. Orders placed after Sunday 6 pm go out the following week.",
    "Delivery takes 2 to 4 days after shipping within India.",
    "Brewly Gold members get 15% off every bag and early access to limited roasts.",
    "Unopened coffee bags can be returned within 45 days of delivery for a full refund.",
]
ORDERS = {
    "1042": {"status": "shipped", "shipped_on": "Monday 21 Dec", "items": 2},
    "1043": {"status": "processing", "shipped_on": None, "items": 1},
}
_vec = TfidfVectorizer(stop_words="english").fit(DOCS)
_doc_vectors = _vec.transform(DOCS)


def search_docs(query: str) -> str:
    scores = (_doc_vectors @ _vec.transform([query]).T).toarray().ravel()
    best = int(np.argmax(scores))
    return DOCS[best] if scores[best] > 0 else "No relevant document found."


def lookup_order(order_id: str) -> str:
    order = ORDERS.get(str(order_id).strip("#"))
    return json.dumps(order) if order else f"Order {order_id} not found."


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.USub: operator.neg}


def calculate(expression: str) -> str:
    """Safe arithmetic: never eval() text a model produced."""
    def ev(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        raise ValueError("unsupported expression")
    try:
        return str(round(ev(ast.parse(expression, mode="eval").body), 2))
    except Exception as err:
        return f"Error: {err}"


TOOLS = {"search_docs": search_docs, "lookup_order": lookup_order, "calculate": calculate}
TOOL_SPECS = [
    {"type": "function", "name": "search_docs", "description": "Search Brewly help-center docs.",
     "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}},
    {"type": "function", "name": "lookup_order", "description": "Get an order's status by its ID.",
     "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"]}},
    {"type": "function", "name": "calculate", "description": "Evaluate an arithmetic expression like 3*450*0.85.",
     "parameters": {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]}},
]


# ------------------------- scripted brain -------------------------
def scripted_brain(task: str, history: list[dict]) -> dict:
    """Hand-written stand-in for an LLM's decisions (offline demo only)."""
    seen = {h["tool"]: h["result"] for h in history}
    order = re.search(r"#?(\d{4})", task)
    if "order" in task.lower() and order:
        if "lookup_order" not in seen:
            return {"tool": "lookup_order", "args": {"order_id": order.group(1)}}
        if "search_docs" not in seen:
            return {"tool": "search_docs", "args": {"query": "delivery days after shipping"}}
        return {"answer": f"Order data: {seen['lookup_order']} | Policy: {seen['search_docs']}"}
    if "gold" in task.lower() and re.search(r"\d+", task):
        if "search_docs" not in seen:
            return {"tool": "search_docs", "args": {"query": "Gold members discount"}}
        if "calculate" not in seen:
            pct = int(re.search(r"(\d+)%", seen["search_docs"]).group(1))
            bags, price = map(int, re.findall(r"(\d+)", task)[:2])
            return {"tool": "calculate", "args": {"expression": f"{bags}*{price}*(1-{pct}/100)"}}
        return {"answer": f"Total with Gold discount: Rs {seen['calculate']}"}
    # no rule matches: keep searching (this is how agents get stuck)
    return {"tool": "search_docs", "args": {"query": task}}


# --------------------------- LLM brain ----------------------------
def run_with_llm(task: str) -> None:
    from openai import OpenAI
    client = OpenAI()
    model = os.environ.get("MODEL", "gpt-5.5")
    messages = [{"role": "user", "content": task}]
    for step in range(1, MAX_STEPS + 1):
        response = client.responses.create(
            model=model, input=messages, tools=TOOL_SPECS,
            instructions="You are Brewly's support agent. Use tools to find facts; never guess order details.")
        calls = [item for item in response.output if item.type == "function_call"]
        if not calls:
            print(f"  step {step}: ANSWER -> {response.output_text}")
            return
        messages += response.output
        for call in calls:
            result = TOOLS[call.name](**json.loads(call.arguments))
            print(f"  step {step}: {call.name}({call.arguments}) -> {result}")
            messages.append({"type": "function_call_output", "call_id": call.call_id, "output": result})
    print(f"  stopped: hit MAX_STEPS={MAX_STEPS}")


# --------------------------- the loop -----------------------------
def run_scripted(task: str) -> tuple[int, int]:
    history: list[dict] = []
    for step in range(1, MAX_STEPS + 1):
        decision = scripted_brain(task, history)              # 1. decide
        if "answer" in decision:
            print(f"  step {step}: ANSWER -> {decision['answer']}")
            return step, len(history)
        result = TOOLS[decision["tool"]](**decision["args"])   # 2. act
        history.append({"tool": decision["tool"], "result": result})  # 3. observe
        print(f"  step {step}: {decision['tool']}({decision['args']}) -> {result}")
    print(f"  stopped: hit MAX_STEPS={MAX_STEPS} without an answer")
    return MAX_STEPS, len(history)


if __name__ == "__main__":
    tasks = [
        "Where is my order #1042 and when will it arrive?",
        "I'm a Gold member buying 3 bags at Rs 450 each. What do I pay?",
        "What's the weather in Pune today?",
    ]
    use_llm = bool(os.environ.get("OPENAI_API_KEY"))
    print(f"Brain: {'LLM (real agent)' if use_llm else 'scripted stand-in (offline)'}\n")
    for task in tasks:
        print(f"TASK: {task}")
        if use_llm:
            run_with_llm(task)
        else:
            steps, calls = run_scripted(task)
            print(f"  -> {steps} steps, {calls} tool calls")
        print()
