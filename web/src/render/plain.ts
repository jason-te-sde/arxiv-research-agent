import type { Citation } from '../api/types'
import { arxivLinks } from './links'
import { PASSAGE_ID, numberCitations, parseAnswer } from './markdown'

const BRACKET = /\[([^[\]]+)\]/g

/** The answer as plain text for the clipboard: numbered citations and a source list. */
export function answerAsText(answer: string, citations: Citation[]): string {
  const byId = new Map(citations.map((c) => [c.id, c]))
  const numbers = numberCitations(parseAnswer(answer), new Set(byId.keys()))
  const body = answer.replace(BRACKET, (whole, inner: string) => {
    const ids = inner.split(/[;,]/).map((s) => s.trim())
    if (!ids.every((id) => PASSAGE_ID.test(id))) return whole
    return ids.map((id) => `[${numbers.get(id) ?? '?'}]`).join('')
  })
  const sources = [...numbers.entries()].map(([id, n]) => {
    const c = byId.get(id)!
    const link = arxivLinks(c)
    return `[${n}] ${c.title}, p. ${c.page}${link ? `, ${link.abs}` : ''}`
  })
  return sources.length ? `${body}\n\nSources\n${sources.join('\n')}` : body
}
