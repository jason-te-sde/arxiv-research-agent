import { act, render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { ApiError } from '../api/client'
import type { FinalEvent } from '../api/types'
import { newTurn, type Turn } from '../state/turn'
import { reflexion } from '../test/fixtures'
import { TurnView } from './TurnView'

const final: FinalEvent = {
  kind: 'final',
  answer: `Reflexion stores verbal feedback [${reflexion.id}].`,
  citations: [reflexion],
  unverified_citations: [],
  fallback: false,
  reason: null,
  iterations: 2,
  session_id: 's1',
}

function turn(patch: Partial<Turn>): Turn {
  return { ...newTurn('t1', 'How does Reflexion learn?', 0), ...patch }
}

function show(t: Turn) {
  const onRetry = vi.fn<() => void>()
  render(<TurnView turn={t} onRetry={onRetry} />)
  return { onRetry }
}

describe('TurnView', () => {
  beforeEach(() => vi.useFakeTimers({ shouldAdvanceTime: true }))
  afterEach(() => vi.useRealTimers())

  it('shows the answer, its steps and its sources', () => {
    show(
      turn({
        status: 'done',
        final,
        endedAt: 6100,
        steps: [{ iteration: 1, name: 'search_papers', args: { query: 'reflexion' }, ok: true, startedAt: 100, endedAt: 900 }],
      }),
    )
    expect(screen.getByRole('heading', { name: 'How does Reflexion learn?' })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /source 1: reflexion/i })).toBeInTheDocument()
    expect(screen.getByText(/1 search/)).toBeInTheDocument()
    expect(screen.getByRole('region', { name: /sources/i })).toHaveTextContent('Reflexion: Language Agents')
  })

  it('explains a fallback answer in plain words', () => {
    show(turn({ status: 'done', final: { ...final, fallback: true, reason: 'budget_exhausted' } }))
    expect(screen.getByText(/built directly from the passages it retrieved/i)).toBeInTheDocument()
  })

  it('limited turn counts down and clears', () => {
    const error = new ApiError('rate_limited', 'Too many questions.', { retryAfter: 3 })
    const { onRetry } = show(turn({ status: 'limited', error, endedAt: Date.now() }))
    expect(screen.getByRole('alert')).toHaveTextContent(/you can ask again at/i)
    // The ticking number is shown but not re-announced every second.
    expect(screen.getByText('3 s')).toHaveAttribute('aria-hidden', 'true')
    act(() => vi.advanceTimersByTime(3000))
    expect(screen.getByText(/you can ask again/i)).toBeInTheDocument()
    act(() => screen.getByRole('button', { name: /ask again/i }).click())
    expect(onRetry).toHaveBeenCalled()
  })

  it('daily limit shows the local reset time and a way to run it yourself', () => {
    const resetsAt = new Date(Date.now() + 5 * 3600_000)
    show(turn({ status: 'limited', error: new ApiError('daily_limit', 'Quota.', { resetsAt }) }))
    const local = resetsAt.toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' })
    expect(screen.getByText(new RegExp(local.replace(/\s/g, '\\s'), 'i'))).toBeInTheDocument()
    expect(screen.getByRole('link', { name: /run it yourself/i })).toHaveAttribute(
      'href',
      expect.stringContaining('github.com/jason-te-sde/arxiv-research-agent'),
    )
  })

  it('reads a long wait in hours and minutes', () => {
    const error = new ApiError('rate_limited', 'Too many questions.', { retryAfter: 85123 })
    show(turn({ status: 'limited', error, endedAt: Date.now() }))
    expect(screen.getByText('23 h 39 min')).toBeInTheDocument()
  })

  it('daily limit lets the visitor ask again once it has reset', () => {
    const resetsAt = new Date(Date.now() - 60_000)
    show(turn({ status: 'limited', error: new ApiError('daily_limit', 'Quota.', { resetsAt }) }))
    expect(screen.getByText(/you can ask again now/i)).toBeInTheDocument()
    expect(screen.queryByText(/\(in /)).not.toBeInTheDocument()
  })

  it('does not call a warm server cold once the connection is open', () => {
    show(turn({ status: 'waiting', startedAt: Date.now(), openedAt: Date.now() }))
    act(() => vi.advanceTimersByTime(5000))
    expect(screen.getByRole('status')).toHaveTextContent(/thinking/i)
  })

  it('offers a retry after a dropped connection', async () => {
    const { onRetry } = show(turn({ status: 'failed', error: new ApiError('network', 'gone') }))
    expect(screen.getByText(/connection dropped|could not reach/i)).toBeInTheDocument()
    await userEvent.click(screen.getByRole('button', { name: /retry/i }))
    expect(onRetry).toHaveBeenCalled()
  })

  it('keeps a stopped partial answer', () => {
    show(turn({ status: 'stopped', draft: 'Reflexion keeps a partial', draftIteration: 2 }))
    expect(screen.getByText(/reflexion keeps a partial/i)).toBeInTheDocument()
    expect(screen.getByText(/stopped/i)).toBeInTheDocument()
  })

  it('announces what the agent is doing while it streams', () => {
    show(
      turn({
        status: 'streaming',
        firstEventAt: 10,
        steps: [{ iteration: 1, name: 'search_papers', args: { query: 'verbal feedback' }, startedAt: 10 }],
      }),
    )
    expect(screen.getByRole('status')).toHaveTextContent(/searching papers for “verbal feedback”/i)
  })

  it('says the server is waking when nothing arrives for a while', () => {
    show(turn({ status: 'waiting', startedAt: Date.now() }))
    expect(screen.getByRole('status')).toHaveTextContent(/connecting/i)
    act(() => vi.advanceTimersByTime(4500))
    expect(screen.getByRole('status')).toHaveTextContent(/waking the server/i)
  })
})
