// A stand-in for the API during `npm run dev`, so the page can be built and checked
// without a model. It replays answers recorded by the evaluation harness
// (fixtures.json names the run) with realistic timing. Pick a scenario from the
// page URL, e.g. http://localhost:5173/?scenario=ratelimit
//
//   answer (default) | slow | fallback | error | network | ratelimit | daily

import type { IncomingMessage, ServerResponse } from 'node:http'
import { readFileSync } from 'node:fs'
import type { Plugin } from 'vite'

interface Recorded {
  id: string
  question: string
  answer: string
  citations: { id: string; arxiv_id: string; title: string; page: number; text: string }[]
  unverified_citations: string[]
  fallback: boolean
  reason: string | null
  iterations: number
  tools: string[]
  tool_args: Record<string, unknown>[]
}

const fixtures = JSON.parse(
  readFileSync(new URL('./fixtures.json', import.meta.url), 'utf8'),
) as { model: string; answers: Recorded[] }

const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms))

function scenarioOf(req: IncomingMessage): string {
  try {
    return new URL(req.headers.referer ?? '').searchParams.get('scenario') ?? 'answer'
  } catch {
    return 'answer'
  }
}

function pick(question: string, scenario: string): Recorded {
  const [reflexion, voyager, fallback] = fixtures.answers
  if (scenario === 'fallback') return fallback
  return /voyager/i.test(question) ? voyager : reflexion
}

function nextUtcMidnight(): string {
  const now = new Date()
  const next = Date.UTC(now.getUTCFullYear(), now.getUTCMonth(), now.getUTCDate() + 1)
  return new Date(next).toISOString().replace('.000', '')
}

async function readJson(req: IncomingMessage): Promise<{ question?: string }> {
  let body = ''
  for await (const chunk of req) body += chunk
  return JSON.parse(body || '{}')
}

function json(res: ServerResponse, status: number, body: unknown, headers = {}) {
  res.writeHead(status, { 'content-type': 'application/json', ...headers })
  res.end(JSON.stringify(body))
}

async function query(req: IncomingMessage, res: ServerResponse) {
  const scenario = scenarioOf(req)
  const { question = '' } = await readJson(req)
  if (scenario === 'ratelimit') {
    const message = 'Too many questions from your network. Try again in 42 seconds.'
    return json(res, 429, { error: 'rate_limited', message, retry_after: 42 }, { 'retry-after': '42' })
  }
  if (scenario === 'daily') {
    const message =
      'The demo has answered its daily quota of questions. It resets at 00:00 UTC.'
    return json(res, 429, { error: 'daily_limit', message, resets_at: nextUtcMidnight() })
  }
  if (question.length > 4000) {
    return json(res, 422, { detail: [{ msg: 'String should have at most 4000 characters' }] })
  }

  let open = true
  req.on('close', () => (open = false))
  const send = (event: string, data: unknown) => {
    if (open) res.write(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`)
  }
  res.writeHead(200, {
    'content-type': 'text/event-stream',
    'cache-control': 'no-cache',
    'x-session-id': 'mock-session',
  })

  const recorded = pick(question, scenario)
  await sleep(scenario === 'slow' ? 6000 : 400)
  for (const [i, args] of recorded.tool_args.entries()) {
    const iteration = Math.min(i + 1, recorded.iterations)
    send('step', { kind: 'tool_started', iteration, name: recorded.tools[i], args })
    await sleep(900)
    const first = recorded.citations[0]
    const summary = first ? `[${first.id}] ${first.title}, p.${first.page}\n${first.text}` : ''
    send('step', { kind: 'tool_finished', iteration, name: recorded.tools[i], ok: true, summary: summary.slice(0, 200) })
    if (scenario === 'network') return res.destroy()
    if (scenario === 'error') {
      await sleep(300)
      send('error', { message: 'The agent failed unexpectedly; see the server log.' })
      return res.end()
    }
    await sleep(200)
  }
  const words = recorded.answer.split(/(?<=\s)/)
  for (let i = 0; i < words.length && open; i += 3) {
    send('token', { kind: 'token', iteration: recorded.iterations, text: words.slice(i, i + 3).join('') })
    await sleep(35)
  }
  const { answer, citations, unverified_citations, fallback, reason, iterations } = recorded
  send('final', {
    kind: 'final',
    answer,
    citations,
    unverified_citations,
    fallback,
    reason,
    iterations,
    contexts: [],
    prompt_tokens: [],
    session_id: 'mock-session',
  })
  res.end()
}

export function mockApi(): Plugin {
  return {
    name: 'mock-api',
    apply: 'serve',
    configureServer(server) {
      server.middlewares.use('/mock-api', (req, res) => {
        if (req.url === '/healthz') {
          return json(res, 200, { status: 'ok', papers: 65, model: `${fixtures.model} (recorded)` })
        }
        if (req.url === '/query' && req.method === 'POST') {
          query(req, res).catch(() => res.destroy())
          return
        }
        json(res, 404, { detail: 'Not Found' })
      })
    },
  }
}
