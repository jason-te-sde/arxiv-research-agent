// Mirrors the service's /query events (src/arxiv_agent/agent/events.py).

export interface Citation {
  id: string
  arxiv_id: string
  title: string
  page: number
  text: string
}

export interface ToolStarted {
  kind: 'tool_started'
  iteration: number
  name: string
  args: Record<string, unknown>
}

export interface ToolFinished {
  kind: 'tool_finished'
  iteration: number
  name: string
  ok: boolean
  summary: string
}

export interface TokenEvent {
  kind: 'token'
  iteration: number
  text: string
}

export interface FinalEvent {
  kind: 'final'
  answer: string
  citations: Citation[]
  unverified_citations: string[]
  fallback: boolean
  reason: string | null
  iterations: number
  session_id: string
}

/** The run broke outside the agent's own fallbacks (the SSE `error` event). */
export interface ServerError {
  kind: 'error'
  message: string
}

export type AgentEvent = ToolStarted | ToolFinished | TokenEvent | FinalEvent | ServerError

export interface Health {
  status: string
  papers: number
  model: string
}
