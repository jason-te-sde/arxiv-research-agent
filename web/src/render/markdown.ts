// The subset of Markdown the agent writes, parsed to plain data so answers render
// as React elements: no HTML from the model ever reaches the page, and citation
// markers become first-class nodes instead of text to patch afterwards.

export type Inline =
  | { type: 'text'; text: string }
  | { type: 'strong'; children: Inline[] }
  | { type: 'em'; children: Inline[] }
  | { type: 'code'; text: string }
  | { type: 'link'; href: string; children: Inline[] }
  | { type: 'cite'; ids: string[] }

export interface ListItem {
  depth: number
  inlines: Inline[]
}

export type Block =
  | { type: 'paragraph'; inlines: Inline[] }
  | { type: 'heading'; level: number; inlines: Inline[] }
  | { type: 'list'; ordered: boolean; items: ListItem[] }
  | { type: 'code'; text: string }
  | { type: 'table'; header: Inline[][]; rows: Inline[][][] }

// The service's passage ids (src/arxiv_agent/agent/citations.py).
export const PASSAGE_ID = /^(?:\d{4}\.\d{4,5}v\d+|local-[0-9a-f]{12})#\d+$/
const BRACKET = /^\[([^[\]]+)\]/
const LINK = /^\[([^[\]]+)\]\((https?:\/\/[^\s)]+)\)/
const HEADING = /^(#{1,4})\s+(.*)$/
const LIST_ITEM = /^(\s*)([-*+]|\d+[.)])\s+(.*)$/
const TABLE_RULE = /^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)*\|?\s*$/

function pushText(out: Inline[], text: string) {
  const last = out.at(-1)
  if (last?.type === 'text') last.text += text
  else if (text) out.push({ type: 'text', text })
}

export function parseInline(source: string): Inline[] {
  const out: Inline[] = []
  let i = 0
  while (i < source.length) {
    const rest = source.slice(i)
    const ch = source[i]
    if (ch === '`') {
      const end = source.indexOf('`', i + 1)
      if (end > i) {
        out.push({ type: 'code', text: source.slice(i + 1, end) })
        i = end + 1
        continue
      }
    } else if (rest.startsWith('**')) {
      const end = source.indexOf('**', i + 2)
      if (end > i + 2) {
        out.push({ type: 'strong', children: parseInline(source.slice(i + 2, end)) })
        i = end + 2
        continue
      }
    } else if ((ch === '*' || ch === '_') && /\S/.test(source[i + 1] ?? '')) {
      const atBoundary = ch === '*' || !/\w/.test(source[i - 1] ?? '')
      const end = source.indexOf(ch, i + 1)
      if (atBoundary && end > i + 1 && (ch === '*' || !/\w/.test(source[end + 1] ?? ''))) {
        out.push({ type: 'em', children: parseInline(source.slice(i + 1, end)) })
        i = end + 1
        continue
      }
    } else if (ch === '[') {
      const bracket = BRACKET.exec(rest)
      const ids = bracket?.[1].split(/[;,]/).map((p) => p.trim())
      if (bracket && ids?.every((id) => PASSAGE_ID.test(id))) {
        out.push({ type: 'cite', ids: [...new Set(ids)] })
        i += bracket[0].length
        continue
      }
      const link = LINK.exec(rest)
      if (link) {
        out.push({ type: 'link', href: link[2], children: parseInline(link[1]) })
        i += link[0].length
        continue
      }
    }
    pushText(out, ch)
    i += 1
  }
  return out
}

function cells(row: string): string[] {
  return row
    .trim()
    .replace(/^\|/, '')
    .replace(/\|$/, '')
    .split('|')
    .map((c) => c.trim())
}

export function parseAnswer(text: string): Block[] {
  const lines = text.replace(/\r\n?/g, '\n').split('\n')
  const blocks: Block[] = []
  let paragraph: string[] = []
  let list: { ordered: boolean; items: { depth: number; text: string }[] } | null = null

  const flush = () => {
    if (paragraph.length) blocks.push({ type: 'paragraph', inlines: parseInline(paragraph.join('\n')) })
    if (list) {
      const items = list.items.map((it) => ({ depth: it.depth, inlines: parseInline(it.text) }))
      blocks.push({ type: 'list', ordered: list.ordered, items })
    }
    paragraph = []
    list = null
  }

  for (let n = 0; n < lines.length; n++) {
    const line = lines[n]
    if (line.trim().startsWith('```')) {
      flush()
      const code: string[] = []
      while (++n < lines.length && !lines[n].trim().startsWith('```')) code.push(lines[n])
      blocks.push({ type: 'code', text: code.join('\n') })
      continue
    }
    if (!line.trim()) {
      flush()
      continue
    }
    if (line.includes('|') && TABLE_RULE.test(lines[n + 1] ?? '')) {
      flush()
      const header = cells(line).map(parseInline)
      const rows: Inline[][][] = []
      n += 1
      while (n + 1 < lines.length && lines[n + 1].includes('|') && lines[n + 1].trim()) {
        n += 1
        rows.push(cells(lines[n]).map(parseInline))
      }
      blocks.push({ type: 'table', header, rows })
      continue
    }
    const heading = HEADING.exec(line)
    if (heading) {
      flush()
      blocks.push({ type: 'heading', level: heading[1].length, inlines: parseInline(heading[2]) })
      continue
    }
    const item = LIST_ITEM.exec(line)
    if (item) {
      const ordered = /\d/.test(item[2])
      const depth = Math.min(Math.floor(item[1].replace(/\t/g, '  ').length / 2), 3)
      if (paragraph.length || (list && depth === 0 && list.ordered !== ordered)) flush()
      list ??= { ordered, items: [] }
      list.items.push({ depth, text: item[3] })
      continue
    }
    if (list) {
      // A wrapped line continues the item above it.
      list.items[list.items.length - 1].text += ` ${line.trim()}`
      continue
    }
    paragraph.push(line)
  }
  flush()
  return blocks
}

function* citesIn(inlines: Inline[]): Generator<string> {
  for (const inline of inlines) {
    if (inline.type === 'cite') yield* inline.ids
    else if ('children' in inline) yield* citesIn(inline.children)
  }
}

function* citesInBlock(block: Block): Generator<string> {
  if (block.type === 'paragraph' || block.type === 'heading') yield* citesIn(block.inlines)
  else if (block.type === 'list') for (const item of block.items) yield* citesIn(item.inlines)
  else if (block.type === 'table') {
    for (const row of [block.header, ...block.rows]) for (const cell of row) yield* citesIn(cell)
  }
}

/** Display numbers for the verified ids, in order of first appearance. */
export function numberCitations(blocks: Block[], verified: Set<string>): Map<string, number> {
  const numbers = new Map<string, number>()
  for (const block of blocks) {
    for (const id of citesInBlock(block)) {
      if (verified.has(id) && !numbers.has(id)) numbers.set(id, numbers.size + 1)
    }
  }
  return numbers
}
