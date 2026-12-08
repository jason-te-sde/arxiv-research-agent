# Configuration

Everything is set through environment variables; nothing is read from files.

| Variable | Default | Meaning |
| --- | --- | --- |
| `ARXIV_AGENT_DATA_DIR` | `data` | PDFs (`pdfs/`) and the Chroma index (`chroma/`) |
| `ARXIV_AGENT_PROVIDER` | `ollama` | `ollama`, `anthropic`, or `openai` (any OpenAI-compatible chat-completions endpoint) |
| `ARXIV_AGENT_AGENT_MODEL` | `qwen3:4b-instruct-2507-q4_K_M` / `claude-opus-5-5` / none, required | model that runs the agent |
| `ARXIV_AGENT_JUDGE_MODEL` | `llama3.1:8b` / `claude-opus-5-5` / the agent model | RAGAS judge |
| `ARXIV_AGENT_OLLAMA_URL` | `http://localhost:11434` | Ollama server |
| `ARXIV_AGENT_OPENAI_URL` | the client's default | base URL of the OpenAI-compatible endpoint, such as `https://inference.do-ai.run/v1/` |
| `ARXIV_AGENT_AGENT_TEMPERATURE` | unset | agent temperature on the `openai` provider; unset sends none, so the endpoint's default applies |
| `ARXIV_AGENT_AGENT_TOP_P` | unset | agent top-p on the `openai` provider, likewise |
| `ARXIV_AGENT_OLLAMA_NUM_CTX` | `16384` | Ollama context window in tokens; reserved up front as KV cache, so it sets memory use |
| `ARXIV_AGENT_EMBED_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | embedder |
| `ARXIV_AGENT_RERANK_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | reranker |
| `ARXIV_AGENT_CHUNK_SIZE` | `512` | chunk budget in embedder tokens, title and special tokens included |
| `ARXIV_AGENT_CHUNK_OVERLAP` | `64` | overlap in embedder tokens |
| `ARXIV_AGENT_K_CANDIDATES` | `20` | dense candidates passed to the reranker |
| `ARXIV_AGENT_K_FINAL` | `5` | passages returned per search |
| `ARXIV_AGENT_MAX_ITERATIONS` | `3` | model calls before falling back to direct retrieval |

With `ARXIV_AGENT_PROVIDER=anthropic`, the Anthropic SDK reads its key from
`ANTHROPIC_API_KEY`. Requests carry no sampling parameters and opt into
server-side refusal fallbacks.

With `ARXIV_AGENT_PROVIDER=openai`, the OpenAI SDK reads its key from
`OPENAI_API_KEY`. The agent sends the configured temperature and top-p, seed
0 (an endpoint need not honor it), and at most 8,192 output tokens per call,
reasoning tokens included; the judge decodes greedily. Streamed replies ask
for token usage, which evaluation records per question. Rate limits (429),
timeouts and server errors are retried up to six times with the client's
capped exponential backoff; an authentication or billing error is not
retried, so an evaluation stops at the first one.

The judge can run on a different provider from the agent: the `eval judge`
command reads its own settings, so an answers run made with
`ARXIV_AGENT_PROVIDER=openai` can be judged with `ARXIV_AGENT_PROVIDER=ollama`.

Changing the embedder or the chunking selects a different Chroma collection;
run `arxiv-agent ingest` again for it.
