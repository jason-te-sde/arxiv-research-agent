import type { Step } from '../state/turn'

interface ToolCopy {
  live: string
  done: string
  one: string
  many: string
}

const TOOLS: Record<string, ToolCopy> = {
  search_papers: { live: 'Searching papers', done: 'Searched papers', one: 'search', many: 'searches' },
  summarize_paper: { live: 'Summarizing a paper', done: 'Summarized a paper', one: 'summary', many: 'summaries' },
  compare_papers: { live: 'Comparing papers', done: 'Compared papers', one: 'comparison', many: 'comparisons' },
  fetch_paper: { live: 'Looking up a paper', done: 'Looked up a paper', one: 'lookup', many: 'lookups' },
}

function copyFor(name: string): ToolCopy {
  return TOOLS[name] ?? { live: `Running ${name}`, done: `Ran ${name}`, one: 'step', many: 'steps' }
}

/** What a step is about: the search query, or the papers it reads. */
export function stepDetail(step: Step): string | null {
  const { query, arxiv_id, arxiv_ids } = step.args as {
    query?: unknown
    arxiv_id?: unknown
    arxiv_ids?: unknown
  }
  if (typeof query === 'string' && query) return `“${query}”`
  if (Array.isArray(arxiv_ids)) return arxiv_ids.join(', ')
  if (typeof arxiv_id === 'string') return arxiv_id
  return null
}

export function liveLabel(step: Step): string {
  const { query } = step.args as { query?: unknown }
  const base = copyFor(step.name).live
  return step.name === 'search_papers' && typeof query === 'string' && query
    ? `${base} for “${query}”`
    : base
}

export function doneLabel(step: Step): string {
  return copyFor(step.name).done
}

/** The first passage a search returned, from the step's summary line. */
export function topHit(step: Step): string | null {
  const match = /^\[[^\]]+\]\s+(.+?), p\.(\d+)/.exec(step.summary ?? '')
  return match ? `${match[1]}, p. ${match[2]}` : null
}

export function stepCounts(steps: Step[]): string {
  const counts = new Map<string, number>()
  for (const s of steps) counts.set(s.name, (counts.get(s.name) ?? 0) + 1)
  return [...counts.entries()]
    .map(([name, n]) => `${n} ${n === 1 ? copyFor(name).one : copyFor(name).many}`)
    .join(' · ')
}

export function seconds(ms: number): string {
  const s = Math.max(ms, 0) / 1000
  return s < 10 ? `${s.toFixed(1)} s` : `${Math.round(s)} s`
}
