# Front end

The web app in `web/` is a single page built with React, TypeScript and Vite.
It posts a question to `POST /query`, reads the Server-Sent Events stream,
and shows the agent's steps, the answer and the passages behind each citation.

```bash
cd web
npm ci
npm run dev        # http://localhost:5173, against the mock API
npm test           # Vitest and Testing Library
npm run lint       # oxlint with the React, jsx-a11y and Vitest plugins
npm run typecheck
npm run build      # static files in web/dist
```

To use a local service instead of the mock, put
`VITE_API_URL=http://127.0.0.1:8000` in `web/.env.development.local` and run
`arxiv-agent serve` with `ARXIV_AGENT_CORS_ORIGINS=http://localhost:5173`.

## Build-time settings

| Variable | Meaning |
| --- | --- |
| `VITE_API_URL` | base URL of the API; empty means the page's own origin |
| `VITE_DATA_NOTICE` | what visitors are told about where their questions go, shown before the first question |

## Structure

| Path | Responsibility |
| --- | --- |
| `src/api/` | event types, the SSE parser (`sse.ts`), the client with typed errors (`client.ts`) |
| `src/state/` | one turn's reducer (`turn.ts`), the conversation hook (`useConversation.ts`) |
| `src/render/` | the answer's Markdown subset parsed to data (`markdown.ts`), its React rendering (`AnswerBody.tsx`), the plain-text copy |
| `src/components/` | page parts: composer, turn, status line, agent steps, citation chip, sources, notices |
| `dev/mockApi.ts` | a dev-server stand-in for the API (below) |

`EventSource` cannot send a POST body, so the stream is read from `fetch`. The
parser decodes bytes as a stream, so a character split across two network
chunks survives, and it accepts the `\r\n` line endings sse-starlette sends.

## What a visitor sees

- Before the first question: what the corpus covers, four example questions,
  how an answer is made, and where questions are sent.
- While the agent works: a status line that says what it is doing, such as
  searching for a given query or writing the answer, with a timer. After four
  seconds with no event it says the server is waking up, since the service
  scales to zero. Only the phase is announced to screen readers, not the
  timer or the streamed text.
- The agent's tool calls, each with its query, its top passage and its time.
  The list folds to one line, such as "2 searches · 6.1 s", when the answer is
  done.
- The answer, rendered from Markdown to React elements. No HTML from the model
  reaches the page.
- Citations as numbered chips in order of first use. A chip opens the cited
  passage with links to the abstract and to the PDF page; on a phone it opens
  as a sheet along the bottom edge. A citation the agent never retrieved is
  marked as unverified.
- Under each answer, the cited papers with their passages, and a button that
  copies the answer with a numbered source list.

Every way a question can end has its own message: an answer built from the
passages directly when the agent ran out of steps, stopped (Stop or Escape)
with the partial answer kept and marked as unchecked, a dropped connection or
a server error with Retry, the per-client rate limit with a countdown, and the
daily quota with its reset time in the visitor's time zone.

Follow-up questions reuse the server session, so the agent sees the
conversation. "New conversation" starts a fresh one.

## Design choices

- One reading column of 760 px. Sources sit under the answer they support, so
  every turn keeps its evidence.
- No UI kit, icon font or web font. The only runtime dependencies are `react`
  and `react-dom`; the production build is 79 KB of JavaScript and 4.7 KB of
  CSS, gzipped.
- One accent color, indigo, and not arXiv's red: the site is not affiliated
  with arXiv. Light and dark themes follow the system setting, and the text
  colors meet WCAG AA contrast in both.
- On load the page calls `/healthz`. That shows the paper count and the model,
  and it starts a scaled-to-zero server while the visitor reads.
- Keyboard: Enter sends, Shift+Enter adds a line, `/` focuses the question
  box, Escape closes a citation or stops an answer. Animations stop when the
  system asks for reduced motion.

## Mock API

`npm run dev` serves `/mock-api`, which replays three answers recorded by the
evaluation harness (`eval/runs/20261208T095719Z-answers-test`, questions C01,
C07 and A05) with realistic timing. Passage texts come from the index those
answers were made with. Add `?scenario=` to the page URL to see the other
states:

| Scenario | What happens |
| --- | --- |
| `answer` (default) | steps, a streamed answer, citations |
| `slow` | six seconds before the first event, as on a cold start |
| `fallback` | an answer built from passages after the step budget ran out |
| `error` | the stream ends with an `error` event |
| `network` | the connection drops mid-stream |
| `ratelimit` | HTTP 429 with a 42-second wait |
| `daily` | HTTP 429 for the daily quota |

The mock is part of the dev server only; it is not in the production build.
