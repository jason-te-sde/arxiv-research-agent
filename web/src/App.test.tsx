import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { expect, it, vi } from 'vitest'
import { App } from './App'
import { reflexion } from './test/fixtures'

function sse(events: [string, unknown][]): Response {
  const body = events.map(([e, d]) => `event: ${e}\ndata: ${JSON.stringify(d)}\n\n`).join('')
  return new Response(body, { headers: { 'content-type': 'text/event-stream' } })
}

it('asks, streams the answer with sources, and threads a follow-up', async () => {
  const answer = (sessionId: string) =>
    sse([
      ['step', { kind: 'tool_started', iteration: 1, name: 'search_papers', args: { query: 'reflexion' } }],
      ['step', { kind: 'tool_finished', iteration: 1, name: 'search_papers', ok: true, summary: '' }],
      ['token', { kind: 'token', iteration: 2, text: 'It reflects ' }],
      ['final', {
        kind: 'final', answer: `It reflects [${reflexion.id}].`, citations: [reflexion],
        unverified_citations: [], fallback: false, reason: null, iterations: 2, session_id: sessionId,
      }],
    ])
  const fetchMock = vi.fn<typeof fetch>(async (input) => {
    if (String(input).endsWith('/healthz')) {
      return new Response(JSON.stringify({ status: 'ok', papers: 65, model: 'test-model' }))
    }
    return answer('session-1')
  })
  vi.stubGlobal('fetch', fetchMock)
  render(<App />)
  expect(await screen.findByText(/test-model/)).toBeInTheDocument()

  const box = screen.getByRole('textbox', { name: /question/i })
  await userEvent.type(box, 'How does Reflexion learn?{Enter}')
  expect(await screen.findByRole('button', { name: /source 1: reflexion/i })).toBeInTheDocument()

  await userEvent.type(box, 'And its memory?{Enter}')
  await waitFor(() => expect(screen.getAllByRole('button', { name: /source 1/i })).toHaveLength(2))
  const queries = fetchMock.mock.calls.filter(([url]) => String(url).endsWith('/query'))
  expect(JSON.parse(String(queries[1][1]?.body))).toEqual({ question: 'And its memory?', session_id: 'session-1' })

  await userEvent.click(screen.getByRole('button', { name: /new conversation/i }))
  expect(screen.getByRole('heading', { name: /ask the research literature/i })).toBeInTheDocument()
})

it('accepts the next question as soon as the answer is final', async () => {
  const encoder = new TextEncoder()
  const final = {
    kind: 'final', answer: 'Done.', citations: [], unverified_citations: [],
    fallback: false, reason: null, iterations: 1, session_id: 's',
  }
  const fetchMock = vi.fn<typeof fetch>(async (input) => {
    if (String(input).endsWith('/healthz')) {
      return new Response(JSON.stringify({ status: 'ok', papers: 65, model: 'm' }))
    }
    // The final event arrives, but the stream stays open a little longer.
    const body = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(encoder.encode(`event: final\ndata: ${JSON.stringify(final)}\n\n`))
      },
    })
    return new Response(body, { headers: { 'content-type': 'text/event-stream' } })
  })
  vi.stubGlobal('fetch', fetchMock)
  render(<App />)
  const box = screen.getByRole('textbox', { name: /question/i })
  await userEvent.type(box, 'first{Enter}')
  await screen.findByText('Done.')
  await userEvent.type(box, 'second{Enter}')
  await waitFor(() =>
    expect(fetchMock.mock.calls.filter(([url]) => String(url).endsWith('/query'))).toHaveLength(2),
  )
})
