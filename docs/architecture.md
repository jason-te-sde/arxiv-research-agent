# Architecture

```
                 ingestion                                    question answering
 corpus/*.toml ─┐                                    question ──► ResearchAgent (agent/graph.py)
 arXiv ids ─────┼─► ArxivClient ─► PDF ─► extract_text ─► chunk_paper        │  ≤ 3 agent calls + 1 fallback
 uploaded PDF ──┘   (3 s throttle)      (clean, cut bib)  (512 tokens)       ▼
                                                              │       tools (agent/tools.py)
                                                              ▼        search_papers ─────┐
                                              PaperStore (Chroma, cosine)  summarize_paper │
                                              MiniLM-L6 embeddings     ◄── compare_papers  │
                                                              │            fetch_paper ────┘
                                                              ▼
                                    TwoStageRetriever: dense top-20 ─► cross-encoder ─► top-5
```

## Pipeline in brief

- **Ingestion.** pypdf text, cleaned (ligatures, hyphenation, figure-font
  garbage, everything from the bibliography on), split recursively into
  chunks of 512 tokens of the embedder's own tokenizer, title included, with
  64 overlap. Every chunk is embedded with its paper's title.
- **Retrieval.** all-MiniLM-L6-v2 over Chroma returns 20 candidates;
  ms-marco-MiniLM-L-6-v2 reranks them and the top 5 are kept.
- **Agent.** A ReAct agent, a LangGraph state graph over LangChain chat
  models ([ADR 7](adr/0007-langgraph-state-graph.md)), with four tools:
  `search_papers`, `summarize_paper`, `fetch_paper` (from arXiv) and
  `compare_papers`. It has three model calls and must retrieve before it
  answers (an answer from the model's own memory is sent back once). If it
  has not answered from passages by then, or the model fails, it searches
  with the question itself and answers from those passages in one call, or
  returns the passages if no model is reachable. Conversation memory keeps ten turns and summarizes older ones.
- **Service.** FastAPI: `POST /query` streams `step`, `token` and `final`
  events; `POST /ingest` takes arXiv ids, `POST /ingest/pdf` a PDF;
  `GET /dashboard` shows the evaluation runs. A public deployment adds CORS,
  per-client rate limits, a daily question and spend quota, and one
  privacy-preserving record per question ([configuration](configuration.md#public-deployment)).
- **Web app.** React and TypeScript in `web/`: it posts the question, parses
  the event stream, and renders the steps, the answer and its citations
  ([front end](frontend.md)).

## Modules

| Package | Responsibility |
| --- | --- |
| `ingest/` | arXiv API and downloads (`arxiv_client`), the pinned corpus (`corpus`), PDF text and cleaning (`pdf`), token-bounded chunking (`chunking`), PDF to stored chunks (`pipeline`) |
| `retrieval/` | Chroma store (`store`), embedder (`embeddings`), cross-encoder (`rerank`), dense and two-stage retrievers (`retriever`) |
| `agent/` | the ReAct agent as a LangGraph state graph, with its fallback (`graph`), the four tools (`tools`), prompts, citation extraction and verification (`citations`), conversation memory and sessions (`memory`), run events (`events`), model construction (`models`) |
| `api/` | FastAPI app with SSE streaming (`app`), public-deployment guards (`policy`, `limits`) and request records (`request_log`) |
| `eval/` | question sets (`dataset`), model-free relevance (`relevance`), retrieval metrics, answer runs, RAGAS judging, run metadata, the dashboard |
| `mcp_server.py` | read-only MCP server over the store and the two-stage retriever (optional `mcp` extra) |
| `runtime.py` | wires settings into a store, retriever, agent and ingestor |
| `usage.py`, `usage_stats.py` | token usage and cost of a run; the summary of request records |
| `cli.py` | `arxiv-agent ingest / ask / papers / serve / usage / mcp / eval` |
| `web/` | the React front end ([front end](frontend.md)) |

## One question, step by step

1. The system prompt lists every stored paper (`id: title`), the call budget
   and, in a continuing session, a summary of turns older than the last ten.
2. Each model call streams. Text arrives as `token` events. A call that ends
   with tool calls is a reasoning step: each tool runs, its result goes back
   to the model as a tool message, and `step` events report it. A tool error
   (unknown tool, bad arguments, a paper that is not ingested) is returned to
   the model as text and costs a call, not the run.
3. A call that ends with text only is the answer, provided some tool has
   returned passages in this run; an answer given before any retrieval is
   sent back once with a correction ("search first"). Citations in it
   (`[2210.03629v3#12]`) are checked against the chunks the tools returned
   in this run; the rest are reported as unverified.
4. If three calls pass without a grounded answer, the answer is empty, the
   model fails, or the provider refuses, the run searches with the question itself
   and makes one answer call over those passages. If no model is reachable,
   the passages themselves are the answer.
5. The turn is added to memory, then exactly one `final` event is emitted.

## Invariants and where they are enforced

| Invariant | Enforced by |
| --- | --- |
| A run ends in exactly one `Final` | `ResearchAgent.run`; `tests/agent/test_graph.py::final` asserts it in every agent test |
| At most `max_iterations` agent calls, then one fallback call; tools requested on the last call are not run | `test_exhausted_budget_falls_back_to_direct_retrieval`, `test_tools_requested_on_the_last_call_are_not_run` |
| No answer is accepted before something was retrieved | `test_an_ungrounded_answer_gets_one_correction`, `test_answers_that_stay_ungrounded_fall_back` |
| An evaluation run stops on a model failure instead of recording it | `test_a_model_outage_stops_the_run_instead_of_being_recorded` |
| A citation counts only if a tool returned that chunk | `verify_citations`; `test_citation_the_tools_never_returned_is_unverified` |
| Re-ingesting a paper replaces its chunks | `PaperStore.replace_paper`; `test_replacing_a_paper_does_not_duplicate_it` (fails without the delete) |
| Chroma search equals exact search | `test_chroma_search_equals_brute_force` (fails with a narrow HNSW beam) |
| No chunk exceeds its token budget | `test_every_chunk_fits_the_budget_with_its_title_and_special_tokens`, and against the real tokenizer |
| arXiv requests are at least 3 s apart, also from concurrent callers | `test_requests_are_spaced_by_the_minimum_interval`, `test_concurrent_requests_are_still_spaced` |
| Evaluation runs cannot change the corpus | `Runtime.from_settings(allow_fetch=False)` |
| A refused question costs no model call and is still recorded | `test_query_rate_limited_per_ip`, `test_daily_limit` |
| A request record holds no question text and no client address | `test_records_answered_without_question_text` |
| A question the client abandons is recorded as stopped, with its spend | `test_disconnect_records_stopped` |

## What is deliberately simple

- Sessions live in process memory (LRU, 1000 sessions). Two concurrent
  queries on one session id are not serialized.
- Per-client rate limits are counted in each instance's memory, so N
  instances allow up to N times the limit. The daily quota sits behind the
  `DailyLedger` interface; the in-memory ledger is exact for one instance.
- Tool calls within one model reply run one after another.
- Scaling past a few hundred papers would mean batch ingestion and a server
  vector database; nothing here assumes Chroma beyond `PaperStore`.
