# arxiv-research-agent

[![ci](https://github.com/jason-te-sde/arxiv-research-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/jason-te-sde/arxiv-research-agent/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

arxiv-research-agent answers questions about arXiv papers with cited answers. It indexes PDFs, retrieves in two stages (embedding search, then a cross-encoder), and runs a ReAct agent that streams its steps and its answer over Server-Sent Events. Every citation is checked against the passages the agent retrieved.

The shipped corpus is 65 papers on LLM agents, tool use, planning and retrieval augmentation, pinned to exact arXiv versions.

## Features

- PDF ingestion with text cleanup and 512-token chunks counted in the embedder's own tokenizer.
- Two-stage retrieval: all-MiniLM-L6-v2 over Chroma returns 20 candidates, and ms-marco-MiniLM-L-6-v2 reranks them to 5.
- A ReAct agent built as a LangGraph state graph, with four tools (`search_papers`, `summarize_paper`, `fetch_paper`, `compare_papers`), a budget of three model calls and a retrieval-only fallback.
- Citations verified against the retrieved passages.
- A FastAPI service with a streaming `/query` endpoint, arXiv and PDF ingestion, and an evaluation dashboard.
- A React and TypeScript web app that streams the agent's steps and answer; each citation opens the passage it cites.
- Guards for a public deployment: CORS, per-client rate limits, a daily question and spend quota, and usage records without question text or client addresses.
- A read-only MCP server with three tools.
- Models from Ollama, Anthropic or any OpenAI-compatible endpoint.
- An evaluation harness for retrieval metrics and RAGAS, with bootstrap intervals.

## Quick start

Requires Python 3.11+, [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com), or an Anthropic API key, or any OpenAI-compatible endpoint (see [configuration](docs/configuration.md)).

```bash
uv sync
ollama pull qwen3:4b-instruct-2507-q4_K_M
uv run arxiv-agent ingest --corpus corpus/agent-papers.toml
uv run arxiv-agent ask "How does Reflexion turn failures into feedback?"
uv run arxiv-agent serve        # http://127.0.0.1:8000
```

The first ingest downloads the 65 PDFs (about 300 MB) from arXiv, three seconds apart as arXiv asks. Indexing them took about two minutes on an M2.

```bash
curl -N -X POST http://127.0.0.1:8000/query \
  -H 'content-type: application/json' \
  -d '{"question": "Compare ReAct and ReWOO on token use"}'
```

To search the library from an MCP client, install the `mcp` extra and run `uv run arxiv-agent mcp`. The tools and a client configuration are in [MCP server](docs/mcp.md).

## Results

On the 30-question test set, with `llama3.1:8b` as the RAGAS judge. The local agent ran on an M2 laptop; the hosted agents ran on DigitalOcean serverless inference, one run each.

| Agent | Evidence retrieved | Context precision | Faithfulness | Median latency | Cost per question |
| --- | --- | --- | --- | --- | --- |
| `qwen3:4b`, local | 18 of 30 | 0.914 | 0.775 | 33 s | no per-token charge |
| DeepSeek V4 Pro, hosted | 25 of 30 | 0.926 | 0.794 | 5.8 s | $0.015 |
| Kimi K3.1 Pro, hosted | 28 of 30 | 0.940 | 0.844 | 17.5 s | $0.029 |

Reranking the top 20 to the top 5 raises retrieval MRR@5 from 0.486 to 0.650 (95% interval of the gain: +0.039 to +0.297). Method, intervals, all four RAGAS metrics and known defects are in [evaluation](docs/evaluation.md) and [hosted agents](docs/evaluation-hosted-agents.md).

## Documentation

- [Architecture](docs/architecture.md): pipeline, modules, invariants
- [Front end](docs/frontend.md)
- [Design decisions](docs/adr)
- [Configuration](docs/configuration.md)
- [MCP server](docs/mcp.md)
- [Evaluation](docs/evaluation.md), [hosted agents](docs/evaluation-hosted-agents.md) and [the LangGraph agent](docs/evaluation-langgraph.md)
- [Contributing](CONTRIBUTING.md) and [security](SECURITY.md)

## Development

```bash
uv sync --extra dev --extra eval --extra mcp
bash scripts/preflight.sh
```

`preflight.sh` runs CI's hygiene, lint, type and test steps locally. The web app lives in `web/` and runs against a mock API by default:

```bash
cd web && npm ci && npm run dev   # http://localhost:5173
```

## Limitations

- The service has no authentication. Read [SECURITY.md](SECURITY.md) before exposing it.
- The test set is 30 questions written for this project, and the judge is a local 8B model with no human grading to calibrate it.
- Two known defects are open: the judge credits passages that cannot hold the answer, and a search that names the right paper can miss it.
- The papers are not redistributed. `arxiv-agent ingest` downloads them from arXiv.

## License

MIT. Each paper keeps its own license.
