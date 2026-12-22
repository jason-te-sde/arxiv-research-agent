# Security

Report vulnerabilities privately through GitHub's
[security advisory form](https://github.com/jason-te-sde/arxiv-research-agent/security/advisories/new),
not in a public issue.

## What the service exposes

`arxiv-agent serve` binds to 127.0.0.1 by default and has no authentication.
Anyone who can reach it can:

- make the server download PDFs from arxiv.org (`POST /ingest`, and the
  agent's `fetch_paper` tool);
- upload PDFs up to 50 MB, which are parsed by pypdf (`POST /ingest/pdf`);
- spend model calls on your Ollama server or Anthropic key (`POST /query`).

Do not expose it beyond localhost as it is. A public deployment should at
least turn ingestion off and set per-client rate limits and a daily quota
([public deployment](docs/configuration.md#public-deployment)); these bound the
cost of anonymous use but do not authenticate anyone.

## Untrusted content

Paper text reaches the model as tool results. A PDF can contain text that
tries to instruct the model; the agent's tools can only search, summarize and
fetch from arXiv, so the worst outcome is a wrong or unhelpful answer, but
answers should be read as model output.
