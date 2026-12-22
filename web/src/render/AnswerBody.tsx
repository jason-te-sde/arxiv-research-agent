import { Fragment, type ReactNode, useMemo } from 'react'
import type { Citation } from '../api/types'
import { CitationChip } from '../components/CitationChip'
import styles from './AnswerBody.module.css'
import { type Block, type Inline, numberCitations, parseAnswer } from './markdown'

interface Props {
  text: string
  /** The verified citations, or null while the answer is still streaming. */
  citations: Citation[] | null
  unverified: string[]
}

export function AnswerBody({ text, citations, unverified }: Props) {
  const blocks = useMemo(() => parseAnswer(text), [text])
  const byId = useMemo(() => new Map((citations ?? []).map((c) => [c.id, c])), [citations])
  const numbers = useMemo(() => numberCitations(blocks, new Set(byId.keys())), [blocks, byId])
  const unverifiedIds = useMemo(() => new Set(unverified), [unverified])

  const cite = (id: string, key: number): ReactNode => {
    const citation = byId.get(id)
    const n = numbers.get(id)
    if (citation && n) return <CitationChip key={key} n={n} citation={citation} />
    if (citations === null) {
      return (
        <span
          key={key}
          className={styles.pending}
          aria-label="Citation, checked when the answer is complete"
        />
      )
    }
    if (unverifiedIds.has(id)) {
      return (
        <span
          key={key}
          className={styles.unverified}
          aria-label="Unverified citation: the agent cited a passage it did not retrieve"
          title="Unverified: the agent cited a passage it did not retrieve"
        >
          ?
        </span>
      )
    }
    return null
  }

  const inline = (nodes: Inline[]): ReactNode =>
    nodes.map((node, i) => {
      switch (node.type) {
        case 'text':
          return <Fragment key={i}>{node.text}</Fragment>
        case 'strong':
          return <strong key={i}>{inline(node.children)}</strong>
        case 'em':
          return <em key={i}>{inline(node.children)}</em>
        case 'code':
          return <code key={i}>{node.text}</code>
        case 'link':
          return (
            <a key={i} href={node.href} target="_blank" rel="noreferrer">
              {inline(node.children)}
            </a>
          )
        case 'cite':
          return (
            <span key={i} className={styles.cites}>
              {node.ids.map((id, j) => cite(id, j))}
            </span>
          )
      }
    })

  const block = (b: Block, i: number): ReactNode => {
    switch (b.type) {
      case 'paragraph':
        return <p key={i}>{inline(b.inlines)}</p>
      case 'heading': {
        // Answers sit under the page's own headings, so they start at h3.
        const Tag = b.level <= 2 ? 'h3' : 'h4'
        return <Tag key={i}>{inline(b.inlines)}</Tag>
      }
      case 'list': {
        const List = b.ordered ? 'ol' : 'ul'
        return (
          <List key={i}>
            {b.items.map((item, j) => (
              <li key={j} data-depth={item.depth || undefined}>
                {inline(item.inlines)}
              </li>
            ))}
          </List>
        )
      }
      case 'code':
        return (
          <pre key={i}>
            <code>{b.text}</code>
          </pre>
        )
      case 'table':
        return (
          <div key={i} className={styles.tableWrap}>
            <table>
              <thead>
                <tr>
                  {b.header.map((cell, j) => (
                    <th key={j} scope="col">
                      {inline(cell)}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {b.rows.map((row, j) => (
                  <tr key={j}>
                    {row.map((cell, k) => (
                      <td key={k}>{inline(cell)}</td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )
    }
  }

  return <div className={styles.body}>{blocks.map(block)}</div>
}
