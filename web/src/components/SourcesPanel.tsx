import { useMemo } from 'react'
import type { Citation } from '../api/types'
import { arxivLinks } from '../render/links'
import { numberCitations, parseAnswer } from '../render/markdown'
import styles from './SourcesPanel.module.css'

interface Paper {
  arxivId: string
  title: string
  passages: { n: number; citation: Citation }[]
}

function group(answer: string, citations: Citation[]): Paper[] {
  const byId = new Map(citations.map((c) => [c.id, c]))
  const numbers = numberCitations(parseAnswer(answer), new Set(byId.keys()))
  const papers = new Map<string, Paper>()
  for (const [id, n] of numbers) {
    const citation = byId.get(id)!
    const paper = papers.get(citation.arxiv_id) ?? {
      arxivId: citation.arxiv_id,
      title: citation.title,
      passages: [],
    }
    paper.passages.push({ n, citation })
    papers.set(citation.arxiv_id, paper)
  }
  return [...papers.values()]
}

/** The papers an answer cites, each with the passages it relied on. */
export function SourcesPanel({ answer, citations }: { answer: string; citations: Citation[] }) {
  const papers = useMemo(() => group(answer, citations), [answer, citations])
  if (!papers.length) return null
  return (
    <section className={styles.sources} aria-label="Sources">
      <h3 className={styles.title}>
        Sources <span className={styles.count}>{papers.length === 1 ? '1 paper' : `${papers.length} papers`}</span>
      </h3>
      <ul className={styles.papers}>
        {papers.map((paper) => {
          const links = arxivLinks({ arxiv_id: paper.arxivId, page: 1 })
          return (
            <li key={paper.arxivId} className={styles.paper}>
              <div className={styles.paperHead}>
                {links ? (
                  <a href={links.abs} target="_blank" rel="noreferrer" className={styles.paperTitle}>
                    {paper.title}
                  </a>
                ) : (
                  <span className={styles.paperTitle}>{paper.title}</span>
                )}
                <span className={styles.paperId}>{links ? `arXiv ${paper.arxivId}` : 'Uploaded paper'}</span>
              </div>
              {paper.passages.map(({ n, citation }) => {
                const pageLinks = arxivLinks(citation)
                return (
                  <details key={citation.id} className={styles.passage}>
                    <summary>
                      <span className={styles.n}>{n}</span>
                      <span className={styles.page}>p. {citation.page}</span>
                      <span className={styles.preview}>{citation.text}</span>
                    </summary>
                    <p className={styles.text}>{citation.text}</p>
                    {pageLinks && (
                      <a href={pageLinks.pdf} target="_blank" rel="noreferrer" className={styles.pdf}>
                        Open the PDF at page {citation.page}
                      </a>
                    )}
                  </details>
                )
              })}
            </li>
          )
        })}
      </ul>
    </section>
  )
}
