import type { ApiError } from '../api/client'
import type { AgentEvent, FinalEvent } from '../api/types'

export type TurnStatus = 'waiting' | 'streaming' | 'done' | 'stopped' | 'failed' | 'limited'

export interface Step {
  iteration: number
  name: string
  args: Record<string, unknown>
  ok?: boolean
  summary?: string
  startedAt: number
  endedAt?: number
}

export type TurnError = ApiError | { kind: 'server'; message: string }

/** One question and everything its run produced. */
export interface Turn {
  id: string
  question: string
  status: TurnStatus
  steps: Step[]
  /** Model text of the current iteration; text before a tool call is reasoning. */
  draft: string
  draftIteration: number
  final?: FinalEvent
  error?: TurnError
  startedAt: number
  /** When the service accepted the question (response headers arrived). */
  openedAt?: number
  firstEventAt?: number
  endedAt?: number
}

export type TurnAction =
  | { type: 'opened'; at: number }
  | { type: 'event'; event: AgentEvent; at: number }
  | { type: 'failed'; error: ApiError; at: number }
  | { type: 'stopped'; at: number }

export function newTurn(id: string, question: string, at: number): Turn {
  return { id, question, status: 'waiting', steps: [], draft: '', draftIteration: 0, startedAt: at }
}

export function isLive(turn: Turn): boolean {
  return turn.status === 'waiting' || turn.status === 'streaming'
}

function onEvent(turn: Turn, event: AgentEvent, at: number): Turn {
  const t: Turn = { ...turn, firstEventAt: turn.firstEventAt ?? at, status: 'streaming' }
  switch (event.kind) {
    case 'token':
      return event.iteration === t.draftIteration
        ? { ...t, draft: t.draft + event.text }
        : { ...t, draft: event.text, draftIteration: event.iteration }
    case 'tool_started': {
      const { iteration, name, args } = event
      return { ...t, draft: '', steps: [...t.steps, { iteration, name, args, startedAt: at }] }
    }
    case 'tool_finished': {
      const index = t.steps.findLastIndex(
        (s) => s.name === event.name && s.iteration === event.iteration && s.endedAt === undefined,
      )
      if (index === -1) return t
      const steps = t.steps.slice()
      steps[index] = { ...steps[index], ok: event.ok, summary: event.summary, endedAt: at }
      return { ...t, steps }
    }
    case 'final':
      return { ...t, status: 'done', final: event, endedAt: at }
    case 'error':
      return { ...t, status: 'failed', error: { kind: 'server', message: event.message }, endedAt: at }
  }
}

export function turnReducer(turn: Turn, action: TurnAction): Turn {
  if (!isLive(turn)) return turn
  switch (action.type) {
    case 'opened':
      return { ...turn, openedAt: turn.openedAt ?? action.at }
    case 'event':
      return onEvent(turn, action.event, action.at)
    case 'failed': {
      const limited = action.error.kind === 'rate_limited' || action.error.kind === 'daily_limit'
      return { ...turn, status: limited ? 'limited' : 'failed', error: action.error, endedAt: action.at }
    }
    case 'stopped':
      return { ...turn, status: 'stopped', endedAt: action.at }
  }
}
