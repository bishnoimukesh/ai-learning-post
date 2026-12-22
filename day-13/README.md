# Day 13: AI Agents

![Day 13 infographic](image.png)

**Roadmap Section:** Introduction → AI Agents (with Agents Use Cases)
**Difficulty:** Beginner
**Learning Objective:** Explain what an AI agent is, how the decide → act → observe loop works, how agents differ from workflows, and why limits and guardrails matter.

---

## 1. Understand the Topic

So far, the LLM has only produced **text**. RAG (Day 11) gave it the right information first, but your code still decided every step. An **agent** lets the model decide *what to do next*, including calling tools, and keeps going until the task is done.

The roadmap describes agents as autonomous systems that can perceive their environment, make decisions and take actions to achieve specific goals, often interacting with external systems, users or other agents.

### The loop at the heart of every agent

```
goal ──► DECIDE (LLM picks: call a tool, or answer)
            │
            ├─► ACT (your code runs the tool: search, API call, calculator, database…)
            │
            └─► OBSERVE (the result goes back into the LLM's context) ──► repeat
```

The LLM never runs anything itself. It *requests* a tool call (a name plus arguments), your code executes it, and the result is added to the conversation for the next decision. This is called **tool use** or **function calling** (Day 66 goes deeper).

### Agents vs workflows

Anthropic's widely cited guide *Building effective agents* puts both under "agentic systems", with an important distinction:
- **Workflows:** LLMs and tools orchestrated through **predefined code paths**. *You* decide the steps (for example, "look up the order, then check the shipping policy").
- **Agents:** the LLM **dynamically directs its own process and tool use**. *The model* decides the steps.

| | Workflow | Agent |
|---|---|---|
| Who decides the steps | Your code | The model |
| Predictability | High | Lower |
| Cost & latency | Lower, known in advance | Higher, varies per task |
| Best for | Well-defined tasks with known steps | Open-ended tasks where steps can't be known upfront |

The guide's advice: start with the simplest solution, and add complexity only when it's clearly needed. Many "agent" problems are really workflows.

### What an agent is made of

- **A model** that can reason about which action to take.
- **Tools** with clear names, descriptions and input formats (search, APIs, code execution, databases).
- **Instructions** (a system prompt) describing the goal, rules and when to stop.
- **Memory / state:** the history of actions and observations (Days 35–38).
- **Guardrails:** step limits, cost limits, permissions, and human approval for risky actions.

### Why guardrails aren't optional

An agent can:
- **Loop:** keep calling tools without making progress.
- **Pick the wrong tool, or pass wrong arguments.**
- **Act on bad information**, including malicious text inside tool results (prompt injection, Day 39).
- **Cost a lot:** every step is another LLM call with a growing context (Day 7).

So agents need a **maximum number of steps**, input validation on every tool, least-privilege access, logging of every step, and a human in the loop for anything irreversible (sending emails, payments, deleting data).

### Use cases

Customer support (look up orders, issue refunds within policy), coding assistants, research (search, read, summarize), data analysis (query, compute, chart), and workflow automation across business tools.

---

## 2. Key Takeaways

1. **An agent is an LLM using tools in a loop:** decide → act → observe → repeat, until it can answer. The model requests tool calls; your code executes them and feeds back the results.
2. **Workflows vs agents:** in a workflow your code fixes the steps; in an agent the model chooses them. Start simple. Use an agent only when the steps can't be known in advance.
3. **Guardrails are part of the design:** step limits, validated tool inputs, least privilege, logging, and human approval for risky actions. Without them, agents loop, misuse tools and run up costs.

---

## 3. Practical Implementation

**Mini-project: an agent loop with three tools** ([`agent_loop.py`](agent_loop.py))

A support agent for **Brewly** (the made-up company from Day 11) with:
- `search_docs(query)`: TF-IDF search over help-center docs
- `lookup_order(order_id)`: a fake orders database
- `calculate(expression)`: safe arithmetic (it parses the expression instead of using `eval()`, because you never execute raw text a model produced)
- `MAX_STEPS = 5`: the guardrail

Two "brains" drive the same loop:
- **LLM brain (the real agent):** with `OPENAI_API_KEY` set, the model picks tools through function calling (Responses API with `tools=`), and each `function_call_output` is fed back.
- **Scripted brain (offline stand-in):** hand-written rules that imitate the decisions, so you can watch the loop run without an API. It isn't intelligent; it exists to show the mechanics.

```bash
pip install scikit-learn numpy openai
python agent_loop.py                          # scripted brain
OPENAI_API_KEY=sk-... python agent_loop.py    # real LLM brain
```

My output (scripted brain):

```
TASK: Where is my order #1042 and when will it arrive?
  step 1: lookup_order({'order_id': '1042'}) -> {"status": "shipped", "shipped_on": "Monday 21 Dec", "items": 2}
  step 2: search_docs({'query': 'delivery days after shipping'}) -> Delivery takes 2 to 4 days after shipping within India.
  step 3: ANSWER -> ...
  -> 3 steps, 2 tool calls

TASK: I'm a Gold member buying 3 bags at Rs 450 each. What do I pay?
  step 1: search_docs({'query': 'Gold members discount'}) -> Brewly Gold members get 15% off every bag ...
  step 2: calculate({'expression': '3*450*(1-15/100)'}) -> 1147.5
  step 3: ANSWER -> Total with Gold discount: Rs 1147.5
  -> 3 steps, 2 tool calls

TASK: What's the weather in Pune today?
  step 1: search_docs(...) -> No relevant document found.
  ... (same call, same result)
  step 5: search_docs(...) -> No relevant document found.
  stopped: hit MAX_STEPS=5 without an answer
```

What to notice:
- **Each step's result changes the next decision.** That's the "observe" part of the loop.
- **The arithmetic comes from a tool, not the model.** LLMs are unreliable at exact math, and tools aren't.
- **The weather task shows the failure mode:** no suitable tool, no progress, the same call repeated. Without `MAX_STEPS`, it would never stop. A real LLM would more likely say "I can't help with that", but repeated calls and loops do happen in practice, which is why the limit exists.

Then try:
- Run it with a real model and compare its tool choices with the scripted ones.
- Add a "no progress" check: stop early if the same tool is called with the same arguments twice.
- Add a `refund_order` tool that requires human confirmation before it runs.

---

## 4. Interview Preparation

**Q1. What is an AI agent, and how does the agent loop work?**
An AI agent is a system where an LLM decides which actions to take to reach a goal, usually by calling tools, and repeats until done. The loop:
1. The model gets the goal, its instructions, the available tool definitions and the history.
2. It either answers or requests a tool call (name + arguments).
3. The application executes the tool and appends the result to the context.
4. The model decides again.

The application enforces limits (max steps, timeouts, cost) and permissions throughout.

**Q2. What's the difference between an agent and a workflow, and how do you choose?**
In a workflow, the steps are predefined in code (for example retrieve → generate, or classify → route). The LLM fills in steps but doesn't choose the path. In an agent, the LLM chooses which steps and tools to use, and in what order, based on intermediate results.
- **Choose a workflow** when the steps are known: it's cheaper, faster, more predictable and easier to test.
- **Choose an agent** when tasks are open-ended and the steps depend on what's discovered along the way, and only if you can tolerate higher cost and variability and have good guardrails and evals.

**Q3. What risks do agents introduce, and how do you mitigate them?**

| Risk | Mitigation |
|---|---|
| Infinite loops or no progress | Max-step and no-progress limits |
| Wrong tool or bad arguments | Clear tool descriptions, input validation, safe implementations (e.g. no `eval`) |
| Prompt injection through tool results | Treat tool output as untrusted data |
| Over-broad permissions | Least privilege, scoped API keys |
| Irreversible actions | Human-in-the-loop approval |
| High and unpredictable cost or latency | Budgets and monitoring |
| Hard to debug | Log every step and evaluate on task suites |

---

## 5. Learning Resources

- [Building effective agents (Anthropic Engineering)](https://www.anthropic.com/engineering/building-effective-agents): workflows vs agents, common patterns, when (not) to use agents.
- [Function calling guide (OpenAI)](https://developers.openai.com/api/docs/guides/function-calling): how tool calls work in the API used by the LLM brain.
- [Tool use with Claude (Claude docs)](https://docs.claude.com/en/docs/agents-and-tools/tool-use/overview)
- [Build an Agent (LangChain tutorial)](https://python.langchain.com/docs/tutorials/agents/): linked from the roadmap.
- [AI Agents and Their Types (DigitalOcean)](https://www.digitalocean.com/resources/articles/types-of-ai-agents): linked from the roadmap.
- [The Complete Guide to Building AI Agents for Beginners (video)](https://youtu.be/MOyl58VF2ak): linked from the roadmap.
