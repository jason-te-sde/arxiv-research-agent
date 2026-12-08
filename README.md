# arxiv-research-agent

A research assistant that answers questions about arXiv papers with cited,
retrieval-grounded answers. It ingests PDFs into a vector index, retrieves in
two stages (embedding search, then a cross-encoder), and runs a ReAct agent
with four tools that streams its work and its answer over Server-Sent Events.
Every citation in an answer is checked against the passages the agent
actually retrieved.

The shipped corpus is 65 papers on LLM agents, tool use, planning and
retrieval augmentation, pinned to exact arXiv versions.

## Measured results

On the 30-question test set, with `qwen3:4b-instruct-2507-q4_K_M` as the
agent and `llama3.1:8b` as the judge, both local. Every number comes from a run
committed under [eval/runs](eval/runs);
[docs/evaluation.md](docs/evaluation.md) has the method, the intervals and
what the numbers do not show, with a
[one-screen summary](docs/evaluation.md#method-in-brief) at the top
(why a local 8B judge and a 4B agent, how the intervals are computed, how
the 30 questions were made), and `arxiv-agent eval dashboard` charts them.

| Retrieval | MRR@5 | Hit@5 | Recall@5 |
| --- | --- | --- | --- |
| dense top 5 | 0.486 | 0.633 | 0.600 |
| dense top 20, reranked to top 5 | **0.650** | 0.667 | 0.633 |

Reranking adds 0.164 MRR@5, with a 95% interval of +0.039 to +0.297.

| Answers (RAGAS) | context precision | context recall | faithfulness | answer relevancy |
| --- | --- | --- | --- | --- |
| agent | 0.914 | 0.809 | 0.775 | 0.693 |

All 30 questions were answered within the agent's three calls, at a median
of 33 s each on an M2 laptop.

**The evaluation found two defects, and both were fixed.** The first run of
the test set (0.804, 0.768, 0.746, 0.662) showed that the `qwen3:4b` tag is a
build that always thinks, so the model's reasoning came out as part of every
answer, and that on 11 questions the agent searched only the wrong paper. The
second fix was chosen on the dev set, and the table above is the second run
([how both runs compare](docs/evaluation.md#the-test-set-was-run-twice)).

**Hosted agents.** The same agent code, retriever and judge also ran with two
large hosted open-weight models as the agent, through the `openai` provider,
under a protocol committed before the runs
([protocol and results](docs/evaluation-hosted-agents.md)):

| Agent | evidence retrieved | context precision | context recall | faithfulness | answer relevancy | median latency | cost per question |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `qwen3:4b`, local | 18 of 30 | 0.914 | 0.809 | 0.775 | 0.693 | 33 s | no per-token charge |
| DeepSeek V4 Pro, hosted | 25 of 30 | 0.926 | 0.902 | 0.794 | 0.680 | **5.8 s** | $0.015 |
| Kimi K3.1 Pro, hosted | **28 of 30** | 0.940 | 0.824 | 0.844 | 0.565 | 17.5 s | $0.029 |

Both hosted agents searched more and retrieved a passage holding the
evidence on more questions than the local agent, a gain whose paired
interval stays above zero for each, measured without a model. The judge's
scores do not separate them from the local agent, except Kimi's answer
relevancy, which is lower; on its four largest drops the answer still says
what the reference answer says. One run each, judged by an 8B model.

## Use it from an MCP client

The retrieval is also an [MCP](https://modelcontextprotocol.io) server over
stdio, so any MCP client can search the library without the agent or a
language model. It is read-only: no tool writes, fetches the network or runs
an LLM. It needs the `mcp` extra and an index built by `arxiv-agent ingest`.

```bash
uv sync --extra mcp
uv run arxiv-agent mcp          # speaks MCP on stdin/stdout
```

A client configuration for a generic stdio client (run from the checkout,
where `data/` lives; `ARXIV_AGENT_*` variables work as in
[configuration](docs/configuration.md)):

```json
{
  "mcpServers": {
    "arxiv-research-agent": {
      "command": "uv",
      "args": ["run", "--directory", "/path/to/arxiv-research-agent", "--extra", "mcp",
               "arxiv-agent", "mcp"]
    }
  }
}
```

| Tool | Input | Returns |
| --- | --- | --- |
| `search_papers` | `query` (1 to 1000 characters), `k` (1 to 20, default 5) | the top `k` passages of the two-stage retrieval: `chunk_id`, `paper_id`, `version`, `title`, `page`, `score` (cross-encoder logit) and `text` |
| `get_passage` | `chunk_id` (such as `2210.03629v3#12`, up to 128 characters) | that passage's `text` and its `citation` (`[chunk_id] title, p.N`); an error if it is not in the library |
| `list_papers` | none | every paper's `paper_id`, `version`, `title` and number of passages |

Results are structured content (a `result` list) plus its JSON text. The
server uses the official `mcp` Python SDK 2.3 and serves protocol revision
2026-07-28 to clients that speak it and 2025-11-25 (and earlier handshake
revisions) to the rest; both are covered by the tests.

## How it works

- **Ingestion.** pypdf text, cleaned (ligatures, hyphenation, figure-font
  garbage, everything from the bibliography on), split recursively into
  chunks of 512 tokens of the embedder's own tokenizer, title included, with
  64 overlap. Every chunk is embedded with its paper's title.
- **Retrieval.** all-MiniLM-L6-v2 over Chroma returns 20 candidates;
  ms-marco-MiniLM-L-6-v2 reranks them and the top 5 are kept.
- **Agent.** A ReAct loop over LangChain chat models with four tools:
  `search_papers`, `summarize_paper`, `fetch_paper` (from arXiv) and
  `compare_papers`. It has three model calls and must retrieve before it
  answers (an answer from the model's own memory is sent back once). If it
  has not answered from passages by then, or the model fails, it searches
  with the question itself and answers from those passages in one call, or
  returns the passages if no model is reachable. Conversation memory keeps ten turns and summarizes older ones.
- **Service.** FastAPI: `POST /query` streams `step`, `token` and `final`
  events; `POST /ingest` takes arXiv ids, `POST /ingest/pdf` a PDF;
  `GET /dashboard` shows the evaluation runs.

Design decisions and what they cost are in [docs/adr](docs/adr); the
module map and the invariants each test pins are in
[docs/architecture.md](docs/architecture.md).

## Quick start

Needs Python 3.11+, [uv](https://docs.astral.sh/uv/) and
[Ollama](https://ollama.com) (or an Anthropic API key, or any
OpenAI-compatible endpoint; see [configuration](docs/configuration.md)).

```bash
uv sync
ollama pull qwen3:4b-instruct-2507-q4_K_M
uv run arxiv-agent ingest --corpus corpus/agent-papers.toml
uv run arxiv-agent ask "How does Reflexion turn failures into feedback?"
uv run arxiv-agent serve        # http://127.0.0.1:8000
```

The first ingest downloads the 65 PDFs (about 300 MB) from arXiv, three
seconds apart as arXiv asks; indexing them took about two minutes on an M2.

```bash
curl -N -X POST http://127.0.0.1:8000/query \
  -H 'content-type: application/json' \
  -d '{"question": "Compare ReAct and ReWOO on token use"}'
```

## Development

```bash
uv sync --extra dev --extra eval --extra mcp
bash scripts/preflight.sh
```

See [CONTRIBUTING.md](CONTRIBUTING.md). The service has no authentication;
read [SECURITY.md](SECURITY.md) before exposing it.

## License

MIT. The papers are not redistributed: `arxiv-agent ingest` downloads them
from arXiv, each under its own license.
