# MCP server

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
[configuration](configuration.md)):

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
