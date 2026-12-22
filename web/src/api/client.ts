import { parseSSE } from './sse'
import type { AgentEvent, Health } from './types'

export const API_URL = (import.meta.env.VITE_API_URL ?? '').replace(/\/+$/, '')

export type ApiErrorKind = 'rate_limited' | 'daily_limit' | 'invalid' | 'http' | 'network'

export class ApiError extends Error {
  readonly kind: ApiErrorKind
  /** Seconds to wait, for rate_limited. */
  readonly retryAfter?: number
  /** When the quota resets, for daily_limit. */
  readonly resetsAt?: Date
  readonly status?: number

  constructor(
    kind: ApiErrorKind,
    message: string,
    extra: { retryAfter?: number; resetsAt?: Date; status?: number } = {},
  ) {
    super(message)
    this.name = 'ApiError'
    this.kind = kind
    this.retryAfter = extra.retryAfter
    this.resetsAt = extra.resetsAt
    this.status = extra.status
  }
}

function isAbort(error: unknown): boolean {
  return error instanceof DOMException && error.name === 'AbortError'
}

async function refusal(response: Response): Promise<ApiError> {
  const body = await response.json().catch(() => null)
  if (response.status === 429 && body?.error === 'daily_limit') {
    return new ApiError('daily_limit', body.message, { resetsAt: new Date(body.resets_at) })
  }
  if (response.status === 429) {
    const retryAfter = Number(body?.retry_after ?? response.headers.get('retry-after') ?? 60)
    return new ApiError('rate_limited', body?.message ?? 'Too many questions.', { retryAfter })
  }
  if (response.status === 422) {
    const reason = Array.isArray(body?.detail) ? body.detail[0]?.msg : body?.detail
    return new ApiError('invalid', String(reason ?? 'The question was not accepted.'))
  }
  return new ApiError('http', `The service answered ${response.status}.`, {
    status: response.status,
  })
}

/** Ask a question; yields the run's events in order. `onOpen` runs once the service
 * has accepted it, before the first event. Throws ApiError, or the AbortError when
 * `signal` stops it. */
export async function* ask(
  question: string,
  sessionId: string | null,
  signal: AbortSignal,
  onOpen?: () => void,
): AsyncGenerator<AgentEvent> {
  let response: Response
  try {
    response = await fetch(`${API_URL}/query`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify(sessionId ? { question, session_id: sessionId } : { question }),
      signal,
    })
  } catch (error) {
    if (isAbort(error)) throw error
    throw new ApiError('network', 'Could not reach the service.')
  }
  if (!response.ok) throw await refusal(response)
  onOpen?.()
  if (!response.body) return
  try {
    for await (const { event, data } of parseSSE(response.body)) {
      if (event === 'error') {
        yield { kind: 'error', message: JSON.parse(data).message }
      } else if (event === 'step' || event === 'token' || event === 'final') {
        yield JSON.parse(data) as AgentEvent
      }
    }
  } catch (error) {
    if (isAbort(error)) throw error
    throw new ApiError('network', 'The connection dropped before the answer finished.')
  }
}

export async function health(): Promise<Health> {
  const response = await fetch(`${API_URL}/healthz`)
  if (!response.ok) throw new ApiError('http', 'Health check failed.', { status: response.status })
  return (await response.json()) as Health
}
