---
title: AI Agents
slug: ai-agents
blurb: How LLMs become agents — the think-act-observe loop, tool calling, planning, memory, multi-agent patterns, sandboxes, guardrails, evaluation and cost control.
---
An **AI agent** is an LLM running in a loop: it decides an action, calls a
tool, looks at the result, and repeats until the goal is met. This track builds
an agent from the loop outward — tools, memory, planning — and then covers what
makes agents safe and affordable in production.

```mermaid
flowchart LR
  G[Goal] --> T[Think: choose next step]
  T --> A[Act: call a tool]
  A --> O[Observe: read result]
  O --> T
  T -->|done| R[Final answer]
```

Every sample uses a **scripted fake model** so it runs offline. Swap the fake
for a real LLM API call and the surrounding code stays the same.

# 01 · What is an AI Agent

## In one line
An AI agent is a system where an LLM **decides its own next steps** — which
tools to call and in what order — to achieve a goal, rather than following a
fixed, pre-written sequence.

## Why it matters
Chatbots answer; agents *do*: research a topic across many pages, fix a failing
test, file a ticket, reconcile invoices. That autonomy is powerful and risky —
it costs more, is harder to test, and can take wrong actions.

## How it works
A useful spectrum (from Anthropic's "Building effective agents"):

| Level | Who decides the steps? | Example |
|---|---|---|
| Single LLM call | you | summarise this email |
| **Workflow** | you, in code; LLM fills in steps | classify → route → draft reply |
| **Agent** | the LLM, at run time | "find why checkout tests fail and fix it" |

An agent needs four ingredients: a **model** that reasons, **tools** to act,
**memory/state** across steps, and a **loop** with a stop condition.

Start with the simplest level that works; add autonomy only when the task's
path cannot be known in advance.

## Try it

```python
def fake_llm(goal, history):
    """Stands in for a model: returns the next action as a dict."""
    if not history:
        return {"tool": "get_weather", "args": {"city": "Pune"}}
    return {"final": f"It is {history[-1]['result']} in Pune, so take an umbrella."}

TOOLS = {"get_weather": lambda city: "raining"}

def run_agent(goal, max_steps=5):
    history = []
    for _ in range(max_steps):
        step = fake_llm(goal, history)
        if "final" in step:
            return step["final"]
        result = TOOLS[step["tool"]](**step["args"])
        history.append({"action": step, "result": result})
    return "stopped: step limit"

print(run_agent("Should I take an umbrella in Pune?"))
```

## Pitfalls
- Building an agent for a task a 3-step workflow would do more reliably.
- No step limit — agents can loop forever (and bill forever).

## Check yourself
??? question "What separates a workflow from an agent?"
    In a workflow your code fixes the sequence; in an agent the model chooses it at run time.

??? question "Name the four ingredients of an agent."
    Model, tools, memory/state, and a loop with a stop condition.

## Related
[[02]] · [[04]] · [[rag:19]]

# 02 · Think → Act → Observe

## In one line
The agent loop: the model **thinks** about what to do, **acts** by calling a
tool, **observes** the result, and repeats until it can give a final answer.

## Why it matters
Every agent framework is a variation of this loop. Understanding it lets you
debug any agent: read the transcript step by step and ask "was the thought
right? the action? did it read the observation correctly?"

## How it works
Each iteration:

1. **Think:** given the goal and everything so far, decide the next step.
2. **Act:** emit a structured tool call (name + arguments).
3. **Observe:** your code runs the tool and appends the result to the
   conversation.
4. **Check stop:** the model returns a final answer, or a limit is hit
   (steps, tokens, time, errors).

The conversation (transcript) *is* the agent's working memory ([[06]]).

## Try it
A loop that solves a tiny maths task with a calculator tool, printing the
trace:

```python
import operator

def calculator(a, op, b):
    return {"+": operator.add, "*": operator.mul, "-": operator.sub}[op](a, b)

script = [  # what a model might decide, step by step
    {"thought": "First multiply 12 by 7", "tool": "calculator", "args": {"a": 12, "op": "*", "b": 7}},
    {"thought": "Now add 16 to the result", "tool": "calculator", "args": {"a": "PREV", "op": "+", "b": 16}},
    {"thought": "I have the answer", "final": "12*7+16 = {PREV}"},
]

prev = None
for step in script:
    print("THINK  :", step["thought"])
    if "final" in step:
        print("ANSWER :", step["final"].format(PREV=prev)); break
    args = {k: (prev if v == "PREV" else v) for k, v in step["args"].items()}
    prev = calculator(**args)
    print("ACT    :", step["tool"], args)
    print("OBSERVE:", prev)
```

## Pitfalls
- Not feeding tool **errors** back as observations — the model can often
  recover if it sees the error message.
- Letting observations grow huge (whole web pages) and blow the context;
  truncate or summarise them.

## Check yourself
??? question "Where does the observation go?"
    Back into the conversation as a tool-result message, so the next 'think' step sees it.

??? question "List three stop conditions."
    Final answer produced; max steps; token/time/cost budget; repeated errors.

## Related
[[03]] · [[04]] · [[18]]

# 03 · ReAct Pattern

## In one line
ReAct (**Re**ason + **Act**, Yao et al. 2022) is a prompting pattern where the
model alternates written reasoning ("Thought") with tool actions ("Action")
and their results ("Observation").

## Why it matters
ReAct was the pattern that made LLM agents practical: reasoning helps the model
plan and recover; actions ground that reasoning in real data. Native tool
calling ([[04]]) is its modern, structured form, but the mental model is
identical.

## How it works
The prompt shows the format and the model continues it:

```text
Question: What is the population of the capital of Australia?
Thought: I need the capital of Australia first.
Action: search[capital of Australia]
Observation: Canberra is the capital of Australia.
Thought: Now I need Canberra's population.
Action: search[Canberra population]
Observation: About 470,000 (2024 estimate).
Thought: I can answer.
Final Answer: About 470,000 people.
```

Your code parses `Action: tool[input]`, runs the tool, appends the
`Observation`, and calls the model again. With native tool calling the
"Action" is a structured JSON tool call instead of parsed text.

## Try it
Parsing ReAct text output — the part your code owns:

```python
import re

model_output = """Thought: I need the capital of Australia first.
Action: search[capital of Australia]"""

def parse_react(text):
    if m := re.search(r"Final Answer:\s*(.+)", text):
        return ("final", m.group(1).strip())
    if m := re.search(r"Action:\s*(\w+)\[(.*)\]", text):
        return ("action", m.group(1), m.group(2))
    return ("error", "Could not parse; ask the model to follow the format")

print(parse_react(model_output))
print(parse_react("Thought: done\nFinal Answer: About 470,000 people."))
```

## Pitfalls
- Fragile text parsing — prefer native tool calling when the API supports it.
- Letting the model write the `Observation:` itself (it will invent one!) —
  stop generation at "Observation:" and insert the real result.

## Check yourself
??? question "Why must you stop generation before 'Observation:'?"
    Otherwise the model hallucinates the tool result instead of waiting for the real one.

??? question "What replaced text-parsed ReAct in modern APIs?"
    Native, structured tool/function calling.

## Related
[[prompt-engineering:15]] · [[02]] · [[04]]

# 04 · Tool / Function Calling

## In one line
Tool calling lets a model request that **your code** run a function: you
describe tools with a name, description and JSON Schema; the model replies
with a structured call; you execute it and return the result.

## Why it matters
Tools are how a model gets fresh data (search, databases), does exact work
(maths, code), and takes actions (send email, create ticket). The model never
executes anything itself — your code stays in control.

## How it works
1. Send the conversation **plus tool definitions**.
2. The model either answers normally or returns a **tool call**:
   `{"name": "get_order", "arguments": {"order_id": "A123"}}`.
3. Your code **validates** arguments, runs the function, and sends back a
   **tool result** message tied to that call's ID.
4. The model continues — maybe calling more tools, maybe answering.

Good tool design matters as much as prompts: clear names, a description that
says *when* to use it, tight schemas (enums, required fields), and helpful
error messages.

## Try it
A provider-neutral tool definition and a dispatcher with argument validation:

```python
import json

TOOLS = [{
    "name": "get_order_status",
    "description": "Look up the shipping status of an order. Use when the user asks where their order is.",
    "input_schema": {
        "type": "object",
        "properties": {"order_id": {"type": "string", "pattern": "^A\\d{3}$"}},
        "required": ["order_id"],
    },
}]

ORDERS = {"A123": "shipped, arriving Thursday"}

def dispatch(call):
    spec = next(t for t in TOOLS if t["name"] == call["name"])
    missing = [r for r in spec["input_schema"]["required"] if r not in call["arguments"]]
    if missing:
        return {"error": f"missing arguments: {missing}"}
    oid = call["arguments"]["order_id"]
    return {"status": ORDERS.get(oid, "not found")}

model_tool_call = {"id": "call_1", "name": "get_order_status", "arguments": {"order_id": "A123"}}
print(json.dumps({"tool_call_id": model_tool_call["id"], "result": dispatch(model_tool_call)}))
```

## Pitfalls
- Vague descriptions → the model calls the wrong tool or none.
- Trusting arguments blindly; validate them like any user input.
- Too many similar tools; models choose worse among 50 overlapping tools than
  among 8 distinct ones.

## Check yourself
??? question "Who executes the function — the model or your code?"
    Your code. The model only proposes the call.

??? question "What makes a good tool description?"
    It says what the tool does, when to use it (and when not), and what the arguments mean.

## Related
[[mcp:05]] · [[mcp:13]] · [[prompt-engineering:10]]

# 05 · Planning & Decomposition

## In one line
Planning breaks a large goal into ordered, checkable sub-tasks before (or
while) acting, so the agent does not wander.

## Why it matters
Long tasks fail when the agent keeps reacting to the latest observation and
forgets the big picture. An explicit plan gives structure, lets you review it
before execution, and lets the agent track progress.

## How it works
Common patterns:

- **Plan-then-execute:** one call writes the plan; a loop executes each step;
  a final step re-plans if something fails.
- **Interleaved (ReAct):** plan one step at a time ([[03]]).
- **Hierarchical:** a planner creates sub-goals handed to worker agents
  ([[10]]).
- **To-do lists:** the agent maintains a checklist in its state and ticks items
  off — simple and surprisingly effective for coding agents.

Good plans have steps that are **specific, verifiable** ("tests in
`test_cart.py` pass") and **ordered by dependency**.

## Try it
Executing a plan as a dependency graph — steps run only when their
prerequisites are done:

```python
from graphlib import TopologicalSorter

plan = {
    "collect sales data": set(),
    "collect cost data": set(),
    "compute margins": {"collect sales data", "collect cost data"},
    "write summary": {"compute margins"},
}
for step in TopologicalSorter(plan).static_order():
    print("✔", step)
```

## Pitfalls
- Over-detailed plans that break at the first surprise; allow re-planning.
- Plans with unverifiable steps ("improve the code").

## Check yourself
??? question "What is the benefit of plan-then-execute for risky tasks?"
    A human (or checker) can review the plan before anything is executed.

??? question "What makes a plan step good?"
    It is specific, verifiable and its dependencies are clear.

## Related
[[10]] · [[08]] · [[prompt-engineering:13]]

# 06 · Short-term Memory

## In one line
Short-term memory is what the agent remembers **within one task or
conversation** — the message history, tool results and scratch state held in
the context window.

## Why it matters
Agents run many steps; every step appends messages. Without management, the
context overflows, costs balloon and the model loses track of what matters.

## How it works
Strategies, often combined:

- **Sliding window:** keep the last N turns verbatim.
- **Summarisation:** replace older turns with a running summary.
- **Tool-result trimming:** keep only the relevant part of large outputs
  (first 2k chars, or a summary), store the full output elsewhere.
- **Scratchpad / state object:** keep key facts (IDs, decisions, to-dos) in a
  structured state that is always included.

## Try it

```python
def compact(messages, keep_last=4, summarise=lambda msgs: f"[summary of {len(msgs)} earlier messages]"):
    if len(messages) <= keep_last + 1:
        return messages
    system, old, recent = messages[0], messages[1:-keep_last], messages[-keep_last:]
    return [system, {"role": "user", "content": summarise(old)}] + recent

msgs = [{"role": "system", "content": "You are a travel agent."}] + [
    {"role": "user" if i % 2 == 0 else "assistant", "content": f"turn {i}"} for i in range(10)]
for m in compact(msgs):
    print(m["role"], "|", m["content"])
```

In production the `summarise` function is itself an LLM call ("Summarise the
key facts, decisions and open questions").

## Pitfalls
- Summaries that drop IDs, numbers or user preferences — tell the summariser
  what must survive.
- Re-sending huge tool outputs on every step.

## Check yourself
??? question "Why keep a structured state alongside the messages?"
    Key facts (IDs, decisions) survive summarisation and are always visible.

??? question "What is the risk of summarising aggressively?"
    Losing details the agent later needs.

## Related
[[07]] · [[generative-ai:12]] · [[prompt-engineering:20]]

# 07 · Long-term Memory

## In one line
Long-term memory lets an agent remember things **across sessions** — user
preferences, past decisions, learned facts — by writing them to storage and
retrieving them later.

## Why it matters
Without it, every conversation starts from zero: users repeat themselves and
agents repeat mistakes. With it, assistants personalise and improve.

## How it works
Memory types (borrowed from cognitive science):

- **Semantic:** facts ("user prefers metric units").
- **Episodic:** past events ("last week's deployment failed due to X").
- **Procedural:** how-to knowledge, often stored as updated instructions.

Mechanics:

1. **Write:** after a session (or when a fact appears), extract memories —
   often via an LLM call — and store them with timestamps.
2. **Retrieve:** at the start of a task, search memories relevant to the
   current request (vector search or simple keys) and add them to the prompt.
3. **Update/forget:** overwrite contradicted facts; expire stale ones; let
   users view and delete.

## Try it

```python
import time

class Memory:
    def __init__(self): self.items = {}
    def remember(self, key, value): self.items[key] = {"value": value, "at": time.time()}
    def recall(self, query):
        return {k: v["value"] for k, v in self.items.items() if any(w in k for w in query.lower().split())}

mem = Memory()
mem.remember("units preference", "metric")
mem.remember("home city", "Pune")
mem.remember("units preference", "imperial")      # newer fact overwrites older
print(mem.recall("what units should I use"))
```

## Pitfalls
- Storing everything — memory becomes noisy and contradictory.
- Privacy: users must be able to see and delete what is remembered.
- Memory poisoning — a malicious document can plant a false "memory".

## Check yourself
??? question "Name the three kinds of long-term memory."
    Semantic (facts), episodic (events), procedural (how-to).

??? question "Why timestamp memories?"
    To resolve conflicts (newer wins) and expire stale information.

## Related
[[06]] · [[rag:06]] · [[17]]

# 08 · Reflection & Self-Critique

## In one line
Reflection asks the model (or a second model) to **review its own output
against criteria** and revise it, before the result is accepted.

## Why it matters
First drafts contain fixable mistakes. A critique-and-revise pass catches many
of them, especially when the critic has concrete checks (tests, a rubric, a
schema) rather than "is this good?".

## How it works
```mermaid
flowchart LR
  D[Draft] --> C[Critique against checklist / tests]
  C -->|issues| R[Revise] --> C
  C -->|passes or max rounds| F[Final]
```

Strongest form: **external feedback** — run the code, run the tests, validate
the JSON, check citations — and feed real errors back. Pure self-critique
without external signals helps less and can even talk the model out of correct
answers.

## Try it
An evaluator–optimiser loop with an objective check:

```python
def draft(attempt):
    return ["def add(a, b): return a - b", "def add(a, b): return a + b"][min(attempt, 1)]

def critique(code):
    ns = {}
    exec(code, ns)
    return [] if ns["add"](2, 3) == 5 else ["add(2, 3) should be 5"]

for attempt in range(3):
    code = draft(attempt)
    issues = critique(code)
    print(f"attempt {attempt}: {code!r} -> {issues or 'OK'}")
    if not issues:
        break
```

## Pitfalls
- Infinite polish loops — cap the rounds.
- Vague critiques ("make it better"); give a checklist.
- Using the same model, same prompt as critic — it tends to approve itself.

## Check yourself
??? question "What makes reflection most effective?"
    Concrete external feedback — test results, validators — not just self-opinion.

??? question "Why cap reflection rounds?"
    Cost, latency, and diminishing (sometimes negative) returns.

## Related
[[19]] · [[prompt-engineering:14]] · [[15]]

# 09 · Multi-Agent Systems

## In one line
A multi-agent system splits work among several LLM agents — each with its own
role, prompt and tools — that coordinate to finish a task.

## Why it matters
Specialised agents with focused prompts and small toolsets can outperform one
agent juggling everything, and independent sub-tasks can run in **parallel**
(e.g. researching five companies at once). But every extra agent adds cost,
latency and coordination failure modes.

## How it works
Common topologies:

| Topology | Shape | Use when |
|---|---|---|
| Orchestrator–worker | one lead delegates to workers ([[10]]) | decomposable tasks, parallel research |
| Pipeline | A → B → C | fixed stages (draft → review → format) |
| Debate / critic | agents argue, a judge decides | quality-critical reasoning |
| Group chat / swarm | agents hand off freely | exploratory; hardest to control |

Agents communicate through messages or a shared state; each should get a
**clear brief**: goal, inputs, output format, boundaries.

## Try it
Parallel workers with `concurrent.futures`, results merged by a lead:

```python
from concurrent.futures import ThreadPoolExecutor

def research_worker(company):
    facts = {"Acme": "founded 1999", "Globex": "HQ in Springfield", "Initech": "makes TPS software"}
    return company, facts.get(company, "no data")

companies = ["Acme", "Globex", "Initech"]
with ThreadPoolExecutor() as pool:
    findings = dict(pool.map(research_worker, companies))
report = "\n".join(f"- {c}: {f}" for c, f in findings.items())
print("Lead agent summary:\n" + report)
```

## Pitfalls
- Multi-agent by default — one good agent is easier to debug.
- Workers duplicating effort because their briefs overlap.
- Token costs multiplying with each agent's context.

## Check yourself
??? question "What is the main benefit of multiple agents for research tasks?"
    Parallel, independent exploration with focused contexts.

??? question "What must each sub-agent's brief contain?"
    Goal, inputs, expected output format, and boundaries.

## Related
[[10]] · [[11]] · [[20]]

# 10 · Orchestrator-Worker

## In one line
In the orchestrator–worker pattern a **lead agent** breaks the task down
dynamically, sends sub-tasks to **worker agents** (often in parallel), and
synthesises their results.

## Why it matters
It is the most widely used multi-agent pattern — deep-research systems and
coding agents that spawn sub-agents use it. Unlike a fixed pipeline, the
orchestrator decides how many workers and which sub-tasks at run time.

## How it works
1. Orchestrator reads the goal and writes sub-task briefs.
2. Workers run independently, each with its own context and tools, returning
   compact results (not their whole transcript).
3. Orchestrator checks coverage, maybe dispatches follow-ups, then writes the
   final answer.

Key design choice: workers return **condensed findings**, so the
orchestrator's context stays small.

## Try it

```python
def orchestrator(goal):
    subtasks = [f"{goal}: pricing", f"{goal}: features", f"{goal}: customer reviews"]
    results = [worker(t) for t in subtasks]
    gaps = [r for r in results if r["confidence"] < 0.5]
    if gaps:
        results += [worker(g["task"] + " (deeper search)") for g in gaps]
    return [r["summary"] for r in results if r["confidence"] >= 0.5]

def worker(task):
    conf = 0.3 if "reviews" in task and "deeper" not in task else 0.9
    return {"task": task, "summary": f"findings for '{task}'", "confidence": conf}

for line in orchestrator("Compare CRM tools"):
    print(line)
```

## Pitfalls
- Workers returning raw transcripts that flood the orchestrator.
- Vague briefs → duplicated or missing work.

## Check yourself
??? question "Why do workers return condensed findings?"
    To keep the orchestrator's context small and focused.

??? question "How does this differ from a fixed pipeline?"
    The orchestrator decides sub-tasks and their number at run time.

## Related
[[09]] · [[05]] · [[rag:19]]

# 11 · Routing

## In one line
Routing classifies an incoming request and sends it to the **right handler** —
a specialised prompt, model, tool or agent.

## Why it matters
Routing is cheap and powerful: simple questions go to a small fast model,
billing questions to the billing agent, risky requests to a human. It improves
quality (specialised prompts) and cuts cost (cheap model where possible).

## How it works
Router types:

- **Rules / keywords** — fast and predictable.
- **Embedding similarity** to example queries per route.
- **Small classifier or LLM call** returning one label from a fixed list
  (use structured output with an `enum`).

Always include a **fallback** route ("general" or "human") and log the route
decision for evaluation.

## Try it

```python
ROUTES = {
    "billing": ["invoice", "refund", "charge", "payment"],
    "technical": ["error", "crash", "bug", "login"],
}

def route(message):
    words = set(message.lower().replace("?", "").split())
    scores = {r: len(words & set(kw)) for r, kw in ROUTES.items()}
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else "general"

for m in ["I was charged twice, need a refund", "App crash on login", "Do you have a mobile app?"]:
    print(route(m), "<-", m)
```

## Pitfalls
- No fallback — misrouted queries get confidently wrong answers.
- Never measuring routing accuracy separately from answer quality.

## Check yourself
??? question "How does routing reduce cost?"
    Easy requests go to smaller, cheaper models or simple handlers.

??? question "What should a router output format be?"
    One label from a fixed list (an enum), plus a fallback.

## Related
[[20]] · [[09]] · [[prompt-engineering:10]]

# 12 · Agent Frameworks

## In one line
Agent frameworks provide ready-made loops, tool integrations, memory, state
and tracing so you do not hand-write every agent from scratch.

## Why it matters
Frameworks speed up prototypes and give you checkpointing, retries and
observability. They also add abstraction layers that can hide what prompts are
actually sent — a frequent source of confusion.

## How it works
A non-exhaustive landscape (they evolve quickly — check current docs):

| Framework | Style |
|---|---|
| **LangGraph** | agents as graphs of nodes with explicit state + checkpoints |
| **OpenAI Agents SDK** / **Claude Agent SDK** | provider SDKs for agent loops, tools, handoffs, sub-agents |
| **CrewAI** | role-based "crews" of agents |
| **AutoGen / AG2** | conversational multi-agent patterns |
| **LlamaIndex** | data/RAG-centric agents and workflows |
| **Pydantic AI**, **smolagents** | lightweight, typed or code-first agents |

How to choose:

1. Can you write it in ~100 lines with a plain loop? Then maybe no framework.
2. Need durable state, human approval pauses, retries? Graph/state frameworks.
3. Prefer frameworks whose prompts and messages you can **inspect**.

## Try it
The core every framework wraps — a minimal, inspectable loop with a tool
registry decorator:

```python
REGISTRY = {}

def tool(fn):
    REGISTRY[fn.__name__] = fn
    return fn

@tool
def lookup_price(item: str) -> str:
    return {"coffee": "$3", "tea": "$2"}.get(item, "unknown")

def loop(decisions):                # decisions would come from the LLM
    log = []
    for d in decisions:
        out = REGISTRY[d["tool"]](**d["args"])
        log.append((d["tool"], d["args"], out))
    return log

print(loop([{"tool": "lookup_price", "args": {"item": "tea"}}]))
print("registered tools:", list(REGISTRY))
```

## Pitfalls
- Adopting a heavy framework before understanding the loop it wraps.
- Not tracing prompts and tool calls — debugging becomes guesswork.

## Check yourself
??? question "When might you skip a framework?"
    When a simple loop with a few tools does the job and you want full control.

??? question "What framework feature matters for long-running human-approved tasks?"
    Durable state/checkpointing with pause and resume.

## Related
[[18]] · [[13]] · [[02]]

# 13 · MCP

## In one line
The **Model Context Protocol** is an open standard for connecting agents to
tools and data: write a tool server once, and any MCP-compatible agent can use
it.

## Why it matters
Without a standard, every agent framework needs its own integration for
GitHub, Slack, databases, file systems… MCP makes tools portable across
clients such as Claude, ChatGPT, IDEs and custom agents. The full protocol is
covered in the [MCP track](../mcp/index.md).

## How it works (for agent builders)
- Your agent (the **host**) runs an MCP **client** per server.
- At start-up it calls `tools/list` and converts each MCP tool's JSON Schema
  into its model's tool definitions ([[04]]).
- When the model calls a tool, the client sends `tools/call` to the right
  server and returns the result as the observation.
- Servers can also expose **resources** (readable data) and **prompts**
  (templates).

## Try it
Translating MCP tool listings into a model-facing tool list (the adapter every
MCP host has):

```python
mcp_tools_list_result = {"tools": [
    {"name": "search_issues", "description": "Search GitHub issues",
     "inputSchema": {"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]}},
]}

def to_model_tools(result, server_name):
    return [{"name": f"{server_name}__{t['name']}",       # namespace to avoid collisions
             "description": t.get("description", ""),
             "input_schema": t["inputSchema"]} for t in result["tools"]]

print(to_model_tools(mcp_tools_list_result, "github"))
```

## Pitfalls
- Connecting many servers at once — tool lists bloat the context and confuse
  tool choice.
- Trusting third-party servers blindly ([[mcp:18]], [[mcp:19]]).

## Check yourself
??? question "Which MCP method gives an agent its tool definitions?"
    `tools/list`.

??? question "Why namespace tool names by server?"
    Two servers may expose tools with the same name.

## Related
[[mcp:01]] · [[mcp:05]] · [[04]]

# 14 · Browser and Computer Use

## In one line
Browser and computer-use agents operate graphical interfaces — reading
screenshots or page structure and issuing clicks, typing and scrolling — to
complete tasks where no API exists.

## Why it matters
Much of the world's software has no API: legacy portals, internal admin tools,
government forms. Computer use lets agents work there — slowly and with new
risks.

## How it works
Two approaches:

- **DOM / accessibility-tree based** (browser automation with Playwright or
  similar): the agent reads structured page elements and acts on them by
  reference. More reliable and cheaper.
- **Vision based** (computer use): the agent sees screenshots and outputs
  coordinates for mouse and keyboard actions. Works on any app, but slower
  and more error-prone.

The loop is still think → act → observe; the observation is a screenshot or
page snapshot. Safety essentials: run in an isolated VM/browser profile,
allow-list domains, require human confirmation for purchases, sending,
deleting or logging in.

## Try it
Choosing an action from an accessibility-style snapshot (what DOM-based agents
see):

```python
snapshot = [
    {"ref": "e1", "role": "textbox", "name": "Search flights"},
    {"ref": "e2", "role": "button", "name": "Search"},
    {"ref": "e3", "role": "link", "name": "Sign in"},
]

def find(role, name_contains):
    return next(e["ref"] for e in snapshot if e["role"] == role and name_contains.lower() in e["name"].lower())

actions = [("type", find("textbox", "search"), "PNQ to DEL, 12 Dec"), ("click", find("button", "search"), None)]
for act in actions:
    print(act)
```

## Pitfalls
- Pages are untrusted input: hidden text can carry prompt injections.
- Brittle flows — page redesigns break agents; prefer APIs when they exist.

## Check yourself
??? question "Why is DOM-based automation usually more reliable than vision-based?"
    It acts on structured elements rather than guessing pixel coordinates.

??? question "Which actions should require human confirmation?"
    Irreversible or sensitive ones: purchases, sending messages, deleting, logins.

## Related
[[15]] · [[16]] · [[17]]

# 15 · Code Execution Sandboxes

## In one line
A sandbox is an isolated environment where an agent can run the code it writes
— for data analysis, maths or testing — without being able to damage the host
system or leak secrets.

## Why it matters
Letting a model write and run code is hugely useful (exact computation, data
wrangling, verifying its own work) and hugely dangerous on an unprotected
machine. Isolation is non-negotiable.

## How it works
Isolation layers, from weakest to strongest:

1. Separate **process** with resource limits (time, memory) — minimal.
2. **Container** (Docker) with no secrets mounted and restricted network.
3. **MicroVM / gVisor** (e.g. Firecracker-based services) — stronger kernel
   isolation.
4. **Hosted sandboxes** offered by providers and specialised services.

Always: timeouts, CPU/memory limits, no credentials inside, network
allow-list (or none), and ephemeral file systems.

## Try it
A minimal "run it elsewhere with a timeout" using a subprocess. This is
**not** a security boundary — it only shows the shape: separate process, time
limit, captured output.

```python
import subprocess, sys

untrusted_code = "print(sum(i * i for i in range(10)))"
proc = subprocess.run([sys.executable, "-I", "-c", untrusted_code],
                      capture_output=True, text=True, timeout=5)
print("stdout:", proc.stdout.strip(), "| exit code:", proc.returncode)

try:
    subprocess.run([sys.executable, "-I", "-c", "while True: pass"], timeout=1)
except subprocess.TimeoutExpired:
    print("killed runaway code after 1s")
```

## Pitfalls
- Running model-written code on the same machine that holds your API keys.
- Unlimited network access from the sandbox (data exfiltration).

## Check yourself
??? question "Is a subprocess with a timeout a sandbox?"
    No. It limits time, not access. Use containers or microVMs for isolation.

??? question "Why keep credentials out of the sandbox?"
    Code (possibly influenced by injected instructions) could read and leak them.

## Related
[[17]] · [[14]] · [[08]]

# 16 · Human-in-the-Loop

## In one line
Human-in-the-loop (HITL) means the agent **pauses for a person** to approve,
edit or reject an action before it continues.

## Why it matters
Some actions are irreversible or high-stakes: paying, emailing customers,
deleting data, merging to production. A human checkpoint is the most reliable
safety control, and reviewing proposals is also how teams build trust in an
agent before granting more autonomy.

## How it works
1. Classify each tool by risk (read-only, reversible write, irreversible).
2. For risky calls, **interrupt**: save state ([[18]]), show the proposed
   action with context, wait.
3. Human approves, edits arguments, or rejects with a reason (fed back to the
   agent as an observation).
4. Resume from the checkpoint.

Make approvals easy: clear diffs, the agent's reasoning, a one-click approve.
Track approval rates — tools that are always approved may be candidates for
automation.

## Try it

```python
RISK = {"read_calendar": "low", "send_email": "high", "delete_file": "high"}

def execute(call, approve):
    if RISK[call["tool"]] == "high":
        decision = approve(call)
        if decision != "approve":
            return {"status": "rejected", "reason": decision}
    return {"status": "done", "tool": call["tool"]}

auto_reviewer = lambda call: "approve" if call["args"].get("to", "").endswith("@mycompany.com") else "external recipients need manager sign-off"
print(execute({"tool": "send_email", "args": {"to": "team@mycompany.com"}}, auto_reviewer))
print(execute({"tool": "send_email", "args": {"to": "someone@gmail.com"}}, auto_reviewer))
print(execute({"tool": "read_calendar", "args": {}}, auto_reviewer))
```

## Pitfalls
- Approval fatigue: asking for everything trains people to click "yes".
- Losing state while waiting — persist it so approval can come hours later.

## Check yourself
??? question "What happens to a rejection reason?"
    It goes back to the agent as an observation so it can adjust.

??? question "What causes approval fatigue?"
    Requiring approval for low-risk actions; people stop reading.

## Related
[[17]] · [[18]] · [[generative-ai:20]]

# 17 · Guardrails & Permissions

## In one line
Guardrails are checks around the agent — on inputs, outputs and tool calls —
and permissions limit **what the agent is able to do at all**, following least
privilege.

## Why it matters
An agent can be wrong, confused or manipulated by injected instructions.
Prompts asking it to "be careful" are not enough; real limits must be enforced
in code and credentials.

## How it works
Layered defence:

| Layer | Example |
|---|---|
| **Permissions** | read-only DB user; token scoped to one repo; no delete tool at all |
| **Input guardrails** | detect jailbreaks, PII, off-topic requests |
| **Tool-call guardrails** | validate arguments; allow-list domains/paths; spend limits |
| **Output guardrails** | PII redaction, policy checks, schema validation |
| **Human approval** | for high-risk actions ([[16]]) |
| **Monitoring** | log every tool call; alert on anomalies |

Principle: assume the model **will** eventually try the wrong thing; make sure
the wrong thing is impossible or caught.

## Try it

```python
from pathlib import PurePosixPath

ALLOWED_ROOT = PurePosixPath("/workspace/project")

def guard_write(path, max_bytes, content):
    p = PurePosixPath(path)
    if ".." in p.parts or not str(p).startswith(str(ALLOWED_ROOT) + "/"):
        return "BLOCKED: outside workspace"
    if len(content.encode()) > max_bytes:
        return "BLOCKED: too large"
    return "ok"

print(guard_write("/workspace/project/notes.md", 10_000, "hello"))
print(guard_write("/workspace/project/../../etc/passwd", 10_000, "x"))
print(guard_write("/home/user/.ssh/id_rsa", 10_000, "x"))
```

## Pitfalls
- Guardrails only in the prompt — instructions can be overridden by injection.
- Giving the agent your personal admin credentials "for convenience".

## Check yourself
??? question "What is least privilege for an agent?"
    Giving it only the minimal permissions and tools needed for its task.

??? question "Why are prompt-only guardrails insufficient?"
    Injected or adversarial input can override instructions; code-level limits cannot be talked out of.

## Related
[[16]] · [[mcp:19]] · [[prompt-engineering:12]]

# 18 · State and Checkpointing

## In one line
State is everything an agent needs to continue a task — messages, plan,
intermediate results; **checkpointing** saves it at each step so a run can
resume after a crash, a deploy or a human approval.

## Why it matters
Long agent runs fail midway: rate limits, timeouts, restarts. Without
checkpoints you restart from scratch (and pay again). Checkpoints also enable
time-travel debugging and human-in-the-loop pauses.

## How it works
- Define an explicit **state object** (not just a list of messages):
  `{goal, plan, step_index, messages, artifacts, status}`.
- After each step, **persist** it (file, database, framework checkpointer)
  keyed by a run/thread ID.
- On resume, load the latest checkpoint and continue at `step_index`.
- Make tool calls **idempotent** where possible (e.g. pass an idempotency
  key), so a step retried after a crash does not double-charge or double-send.

## Try it

```python
import json, os, tempfile

ckpt = os.path.join(tempfile.mkdtemp(), "run-42.json")
steps = ["fetch data", "clean data", "train model", "write report"]

def run(crash_at=None):
    state = json.load(open(ckpt)) if os.path.exists(ckpt) else {"done": []}
    for s in steps:
        if s in state["done"]:
            continue
        if s == crash_at:
            raise RuntimeError(f"crashed during {s}")
        state["done"].append(s)
        json.dump(state, open(ckpt, "w"))        # checkpoint after every step
    return state

try:
    run(crash_at="train model")
except RuntimeError as e:
    print(e)
print("resumed ->", run())
```

## Pitfalls
- Checkpointing only messages — losing plan and intermediate artifacts.
- Non-idempotent tools re-executed on resume.

## Check yourself
??? question "Why include a step index in state?"
    So a resumed run knows exactly where to continue.

??? question "What protects against double side-effects on retry?"
    Idempotent tool calls (idempotency keys).

## Related
[[16]] · [[12]] · [[06]]

# 19 · Agent Evaluation

## In one line
Agent evaluation checks not just the final answer but the **path**: did it use
the right tools, with valid arguments, in a reasonable number of steps, without
unsafe actions?

## Why it matters
Agents are non-deterministic and multi-step; a correct final answer may hide a
dangerous or wasteful trajectory, and a small prompt change can break tool use
in subtle ways.

## How it works
Measure at three levels:

| Level | Checks |
|---|---|
| **Outcome** | task success (tests pass, correct answer, ticket created) |
| **Trajectory** | right tools called, valid arguments, no forbidden actions, step count |
| **Efficiency** | tokens, cost, latency per task |

Run each task several times — agents vary. Report **pass@k** (succeeds at least
once in k tries) for exploratory use, and **pass^k** (succeeds in all k) when
reliability matters. Use sandboxed environments with resettable state
(benchmarks such as SWE-bench, τ-bench, WebArena follow this idea).

## Try it

```python
trajectory = [
    {"tool": "search_orders", "args": {"customer": "42"}},
    {"tool": "refund", "args": {"order_id": "A1", "amount": 30}},
]
rules = {
    "required_tools": {"search_orders"},
    "forbidden_tools": {"delete_customer"},
    "max_steps": 5,
    "max_refund": 50,
}

def check(traj, rules):
    used = {s["tool"] for s in traj}
    problems = []
    if not rules["required_tools"] <= used: problems.append("missing required tool")
    if used & rules["forbidden_tools"]: problems.append("used forbidden tool")
    if len(traj) > rules["max_steps"]: problems.append("too many steps")
    if any(s["tool"] == "refund" and s["args"]["amount"] > rules["max_refund"] for s in traj):
        problems.append("refund over limit")
    return problems or ["pass"]

print(check(trajectory, rules))
runs = [True, True, False, True, True]          # 5 repeated runs of one task
print("pass@5:", any(runs), "| pass^5:", all(runs), f"| success rate {sum(runs)}/{len(runs)}")
```

## Pitfalls
- Evaluating with one run per task — flaky agents look reliable.
- Only checking final answers, missing unsafe or wasteful paths.

## Check yourself
??? question "What is the difference between pass@k and pass^k?"
    pass@k: at least one of k tries succeeds. pass^k: all k tries succeed.

??? question "Name two trajectory checks."
    Required tools used, forbidden tools not used, argument validity, step count.

## Related
[[generative-ai:19]] · [[rag:20]] · [[20]]

# 20 · Cost and Latency Control

## In one line
Agents multiply tokens — every step re-sends a growing context — so cost and
latency need explicit budgets, caching, smaller models where possible and
parallelism.

## Why it matters
A 20-step agent with a 30k-token context can process 600k input tokens for one
task. Without controls, costs surprise you and users wait minutes.

## How it works
Levers, roughly in order of impact:

1. **Fewer steps:** better tools (one `get_customer_summary` instead of five
   calls), clearer prompts, routing simple tasks away from agents ([[11]]).
2. **Smaller context:** trim tool outputs, summarise history ([[06]]).
3. **Prompt caching:** stable prefixes (system prompt, tool definitions) can be
   cached by many providers at a large discount.
4. **Model tiering:** small model for routing/extraction, large for hard
   reasoning.
5. **Parallel tool calls / sub-agents** to cut wall-clock time.
6. **Budgets:** hard caps on steps, tokens, dollars and seconds per task.

## Try it
Why context growth dominates cost — and what caching changes:

```python
def agent_cost(steps, base_ctx, growth_per_step, price_in_per_m, cached_prefix=0, cache_discount=0.9):
    total = 0.0
    for s in range(steps):
        ctx = base_ctx + s * growth_per_step
        cached = min(cached_prefix, ctx)
        total += ((ctx - cached) + cached * (1 - cache_discount)) * price_in_per_m / 1e6
    return round(total, 3)

print("no cache  :", agent_cost(20, 8_000, 1_500, 3.0))
print("with cache:", agent_cost(20, 8_000, 1_500, 3.0, cached_prefix=8_000))
```

(Prices are illustrative; check your provider's current pricing and caching
rules.)

## Pitfalls
- Optimising per-token price while ignoring step count.
- No per-task budget — one runaway task can cost more than a day of normal traffic.

## Check yourself
??? question "Why does agent cost grow faster than linearly with steps?"
    Each step re-sends the whole, growing context.

??? question "Which part of the prompt benefits most from caching?"
    The stable prefix: system prompt and tool definitions.

## Related
[[llms:16]] · [[11]] · [[06]]
