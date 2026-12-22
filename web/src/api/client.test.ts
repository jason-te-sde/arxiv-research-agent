import { describe, expect, it, vi } from 'vitest'
import { ApiError, ask, health } from './client'
import type { AgentEvent } from './types'

function sse(body: string): Response {
  return new Response(body, { status: 200, headers: { 'content-type': 'text/event-stream' } })
}

function jsonResponse(status: number, body: unknown, headers: Record<string, string> = {}) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'content-type': 'application/json', ...headers },
  })
}

async function drain(events: AsyncGenerator<AgentEvent>) {
  const out: AgentEvent[] = []
  for await (const event of events) out.push(event)
  return out
}

async function failure(promise: Promise<unknown>): Promise<ApiError> {
  try {
    await promise
  } catch (error) {
    if (error instanceof ApiError) return error
    throw error
  }
  throw new Error('expected an ApiError')
}

describe('ask', () => {
  it('posts the question and yields typed events', async () => {
    const fetchMock = vi.fn<typeof fetch>().mockResolvedValue(
      sse(
        'event: step\ndata: {"kind":"tool_started","iteration":1,"name":"search_papers","args":{"query":"q"}}\n\n' +
          'event: token\ndata: {"kind":"token","iteration":2,"text":"Hi"}\n\n' +
          'event: final\ndata: {"kind":"final","answer":"Hi","citations":[],"unverified_citations":[],"fallback":false,"reason":null,"iterations":2,"session_id":"s1"}\n\n',
      ),
    )
    vi.stubGlobal('fetch', fetchMock)
    const events = await drain(ask('What is ReAct?', 'abc', new AbortController().signal))
    expect(events.map((e) => e.kind)).toEqual(['tool_started', 'token', 'final'])
    const [url, init] = fetchMock.mock.calls[0]
    expect(String(url)).toMatch(/\/query$/)
    expect(JSON.parse(String(init?.body))).toEqual({ question: 'What is ReAct?', session_id: 'abc' })
  })

  it('reports when the response opens, before any event', async () => {
    vi.stubGlobal('fetch', vi.fn<typeof fetch>().mockResolvedValue(sse('event: token\ndata: {"kind":"token","iteration":1,"text":"a"}\n\n')))
    const order: string[] = []
    for await (const event of ask('q', null, new AbortController().signal, () => order.push('open'))) {
      order.push(event.kind)
    }
    expect(order).toEqual(['open', 'token'])
  })

  it('omits a missing session id', async () => {
    const fetchMock = vi.fn<typeof fetch>().mockResolvedValue(sse(''))
    vi.stubGlobal('fetch', fetchMock)
    await drain(ask('q', null, new AbortController().signal))
    expect(JSON.parse(String(fetchMock.mock.calls[0][1]?.body))).toEqual({ question: 'q' })
  })

  it('turns the server error event into an error event', async () => {
    vi.stubGlobal('fetch', vi.fn<typeof fetch>().mockResolvedValue(sse('event: error\ndata: {"message":"broke"}\n\n')))
    const events = await drain(ask('q', null, new AbortController().signal))
    expect(events).toEqual([{ kind: 'error', message: 'broke' }])
  })

  it('reports a rate limit with its wait', async () => {
    const body = { error: 'rate_limited', message: 'Too many questions.', retry_after: 42 }
    vi.stubGlobal('fetch', vi.fn<typeof fetch>().mockResolvedValue(jsonResponse(429, body, { 'retry-after': '42' })))
    const error = await failure(drain(ask('q', null, new AbortController().signal)))
    expect(error.kind).toBe('rate_limited')
    expect(error.retryAfter).toBe(42)
    expect(error.message).toBe('Too many questions.')
  })

  it('reports the daily limit with its reset time', async () => {
    const body = { error: 'daily_limit', message: 'Quota used.', resets_at: '2026-12-23T00:00:00Z' }
    vi.stubGlobal('fetch', vi.fn<typeof fetch>().mockResolvedValue(jsonResponse(429, body)))
    const error = await failure(drain(ask('q', null, new AbortController().signal)))
    expect(error.kind).toBe('daily_limit')
    expect(error.resetsAt?.toISOString()).toBe('2026-12-23T00:00:00.000Z')
  })

  it('reports a rejected question with the server reason', async () => {
    const body = { detail: [{ msg: 'String should have at most 4000 characters' }] }
    vi.stubGlobal('fetch', vi.fn<typeof fetch>().mockResolvedValue(jsonResponse(422, body)))
    const error = await failure(drain(ask('q', null, new AbortController().signal)))
    expect(error.kind).toBe('invalid')
    expect(error.message).toBe('String should have at most 4000 characters')
  })

  it('reports other statuses', async () => {
    vi.stubGlobal('fetch', vi.fn<typeof fetch>().mockResolvedValue(new Response('down', { status: 503 })))
    const error = await failure(drain(ask('q', null, new AbortController().signal)))
    expect(error.kind).toBe('http')
    expect(error.status).toBe(503)
  })

  it('reports an unreachable server as a network error', async () => {
    vi.stubGlobal('fetch', vi.fn<typeof fetch>().mockRejectedValue(new TypeError('Failed to fetch')))
    const error = await failure(drain(ask('q', null, new AbortController().signal)))
    expect(error.kind).toBe('network')
  })

  it('reports a stream cut mid-answer as a network error', async () => {
    const encoder = new TextEncoder()
    let reads = 0
    const body = new ReadableStream<Uint8Array>({
      pull(controller) {
        reads += 1
        if (reads === 1) {
          controller.enqueue(encoder.encode('event: token\ndata: {"kind":"token","iteration":1,"text":"a"}\n\n'))
        } else {
          controller.error(new TypeError('network error'))
        }
      },
    })
    vi.stubGlobal('fetch', vi.fn<typeof fetch>().mockResolvedValue(new Response(body, { status: 200 })))
    const seen: AgentEvent[] = []
    const error = await failure(
      (async () => {
        for await (const event of ask('q', null, new AbortController().signal)) seen.push(event)
      })(),
    )
    expect(seen).toHaveLength(1)
    expect(error.kind).toBe('network')
  })

  it('lets an abort through untouched', async () => {
    const abort = new DOMException('stopped', 'AbortError')
    vi.stubGlobal('fetch', vi.fn<typeof fetch>().mockRejectedValue(abort))
    await expect(drain(ask('q', null, new AbortController().signal))).rejects.toBe(abort)
  })
})

describe('health', () => {
  it('reads the service status', async () => {
    const body = { status: 'ok', papers: 65, model: 'm' }
    vi.stubGlobal('fetch', vi.fn<typeof fetch>().mockResolvedValue(jsonResponse(200, body)))
    await expect(health()).resolves.toEqual(body)
  })
})
