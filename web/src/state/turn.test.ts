import { describe, expect, it } from 'vitest'
import { ApiError } from '../api/client'
import type { AgentEvent, FinalEvent } from '../api/types'
import { newTurn, type Turn, turnReducer } from './turn'

const final: FinalEvent = {
  kind: 'final',
  answer: 'Done.',
  citations: [],
  unverified_citations: [],
  fallback: false,
  reason: null,
  iterations: 2,
  session_id: 's1',
}

function play(events: AgentEvent[], turn: Turn = newTurn('t1', 'q', 0)): Turn {
  return events.reduce((t, event, i) => turnReducer(t, { type: 'event', event, at: 100 * (i + 1) }), turn)
}

describe('turnReducer', () => {
  it('starts waiting and records the first event time', () => {
    const turn = newTurn('t1', 'q', 0)
    expect(turn.status).toBe('waiting')
    const next = play([{ kind: 'token', iteration: 1, text: 'Hel' }])
    expect(next.status).toBe('streaming')
    expect(next.firstEventAt).toBe(100)
  })

  it('notes when the connection opens without leaving waiting', () => {
    const turn = turnReducer(newTurn('t1', 'q', 0), { type: 'opened', at: 50 })
    expect(turn).toMatchObject({ status: 'waiting', openedAt: 50 })
  })

  it('appends tokens to the draft', () => {
    const turn = play([
      { kind: 'token', iteration: 1, text: 'Hel' },
      { kind: 'token', iteration: 1, text: 'lo' },
    ])
    expect(turn.draft).toBe('Hello')
  })

  it('treats text before a tool call as reasoning and clears it', () => {
    const turn = play([
      { kind: 'token', iteration: 1, text: 'Let me search.' },
      { kind: 'tool_started', iteration: 1, name: 'search_papers', args: { query: 'react' } },
    ])
    expect(turn.draft).toBe('')
    expect(turn.steps).toEqual([
      { iteration: 1, name: 'search_papers', args: { query: 'react' }, startedAt: 200 },
    ])
  })

  it('starts a fresh draft for a new iteration', () => {
    const turn = play([
      { kind: 'token', iteration: 1, text: 'old' },
      { kind: 'token', iteration: 2, text: 'new' },
    ])
    expect(turn.draft).toBe('new')
  })

  it('closes the matching step when the tool finishes', () => {
    const turn = play([
      { kind: 'tool_started', iteration: 1, name: 'search_papers', args: {} },
      { kind: 'tool_finished', iteration: 1, name: 'search_papers', ok: true, summary: '[x] T, p.1' },
    ])
    expect(turn.steps[0]).toMatchObject({ ok: true, summary: '[x] T, p.1', endedAt: 200 })
  })

  it('finishes with the final answer', () => {
    const turn = play([{ kind: 'token', iteration: 2, text: 'Do' }, final])
    expect(turn.status).toBe('done')
    expect(turn.final).toEqual(final)
    expect(turn.endedAt).toBe(200)
  })

  it('fails on a server error event', () => {
    const turn = play([{ kind: 'error', message: 'broke' }])
    expect(turn.status).toBe('failed')
    expect(turn.error).toEqual({ kind: 'server', message: 'broke' })
  })

  it('marks limits apart from failures', () => {
    const turn = newTurn('t1', 'q', 0)
    const limited = turnReducer(turn, {
      type: 'failed',
      error: new ApiError('rate_limited', 'slow down', { retryAfter: 42 }),
      at: 5,
    })
    expect(limited.status).toBe('limited')
    const failed = turnReducer(turn, { type: 'failed', error: new ApiError('network', 'gone'), at: 5 })
    expect(failed.status).toBe('failed')
  })

  it('stops a running turn but not a finished one', () => {
    const running = play([{ kind: 'token', iteration: 1, text: 'part' }])
    expect(turnReducer(running, { type: 'stopped', at: 900 })).toMatchObject({ status: 'stopped', draft: 'part' })
    const done = play([final])
    expect(turnReducer(done, { type: 'stopped', at: 900 }).status).toBe('done')
  })
})
