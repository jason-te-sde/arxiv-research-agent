# 7. The agent loop as a LangGraph state graph

Supersedes the decision of [ADR 1](0001-own-react-loop.md), which stays as
the record of why the agent's rules are this project's own code.

## Context

ADR 1 kept the ReAct loop as plain code so its rules could be tested
exactly, and named the cost: no checkpointing, interrupts or
human-in-the-loop without adopting LangGraph. With the service opening to
the public, those are the next features worth having (a run that resumes
after a dropped connection, a step a person approves), and LangGraph's
tracing and graph rendering are what people who maintain agents expect to
find. What ADR 1 rejected was `create_agent`, the prebuilt loop whose limits
live inside the library, not LangGraph's `StateGraph`, where the routing is
the caller's code.

## Decision

`agent/graph.py` builds a `StateGraph` of six nodes:

```mermaid
graph TD;
	__start__([start]) --> prepare;
	prepare --> agent;
	agent -.-> tools;
	agent -.-> correct;
	agent -.-> answer;
	agent -.-> fallback;
	tools --> agent;
	correct -.-> agent;
	correct -.-> fallback;
	answer --> __end__([end]);
	fallback --> __end__;
```

- `prepare` builds the system prompt and the conversation; `agent` makes one
  model call; `tools` runs the calls it asked for; `correct` sends back an
  answer given before any retrieval; `answer` and `fallback` each emit the
  one `Final`.
- The rules stay plain functions: `decide()` sends each reply to the tools,
  a correction, the answer or the fallback with its reason, and the edge
  after a correction checks the budget.
- Per-run dependencies (the tool context, the model with its tools bound,
  conversation memory) travel in the graph's runtime context, not its
  state.
- Nodes emit the same events as before through the custom stream writer,
  and `ResearchAgent.run` streams them, so the API, the CLI and the
  evaluation did not change.
- No checkpointer is configured; conversation memory stays in
  `ConversationMemory`.

## Consequences

- The loop's 19 tests run against the graph with only their import changed
  (`tests/agent/test_graph.py`). New tests pin the nodes and edges, tokens
  reaching the reader while the model still streams, and a reader that stops
  cancelling the node that is running.
- The behaviour ADR 1 lists holds: the three-call budget, the four fallback
  reasons, tools requested on the last call left unrun, memory updated
  before the one `Final`. [The LangGraph evaluation](../evaluation-langgraph.md)
  compares the two on the test set.
- `langgraph` becomes a direct dependency; it was already installed with
  the `eval` extra.
- Checkpointing and interrupts become a `compile()` argument rather than a
  rewrite, with one step first: the state holds only messages and plain
  values and can be checkpointed, but the record of retrieved passages
  (`ToolContext.seen`, which `decide()` reads for the grounding rule) lives
  in the runtime context, so a resumed run would need it moved into the
  state.

## Rejected

- `create_agent`: as in ADR 1, its limits and recovery live inside the
  library, so a test of "three calls, then one fallback call" would test
  LangGraph rather than this project.
- Keeping the loop: it works, but every feature above would mean writing
  by hand what the graph runtime already provides.
