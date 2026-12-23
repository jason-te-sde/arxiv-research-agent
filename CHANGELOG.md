# Changelog

## 0.1.0 (unreleased)

- Ingestion of arXiv papers and local PDFs: pypdf extraction with cleaning,
  token-bounded chunking, a pinned 65-paper corpus on LLM agents.
- Two-stage retrieval: MiniLM dense search over Chroma, cross-encoder rerank.
- A ReAct agent with search, summarize, fetch and compare tools, a
  three-call budget with a direct-retrieval fallback, verified citations and
  conversation memory.
- FastAPI service with SSE streaming; `arxiv-agent` CLI.
- `arxiv-agent mcp`: a read-only MCP server (stdio; `search_papers`,
  `get_passage`, `list_papers`) behind the optional `mcp` extra.
- Evaluation: model-free retrieval metrics from evidence quotes, RAGAS
  answer metrics with a local judge, run metadata and an HTML dashboard.
- An `openai` provider for any OpenAI-compatible endpoint, and per-question
  token usage in every answers run.
- Evaluation of two hosted open-weight agents (DeepSeek V4 Pro, Kimi K3.1
  Pro) on the test set with the same local judge, under a protocol
  committed before the runs. The dashboard keeps the local agent as its
  headline and names the agent of every run.
- A shorter README. The pipeline notes moved to `docs/architecture.md`,
  the MCP server details to `docs/mcp.md`, and the full results summary to
  the top of `docs/evaluation.md`.
- The agent runs as a LangGraph state graph instead of a hand-written loop,
  with the same rules, events and tests (ADR 7), and a before-and-after
  evaluation on the test set under a protocol committed before the runs.
