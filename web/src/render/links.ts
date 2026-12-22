import type { Citation } from '../api/types'

/** arXiv links for a cited passage; uploaded papers have none. */
export function arxivLinks(citation: Pick<Citation, 'arxiv_id' | 'page'>) {
  if (citation.arxiv_id.startsWith('local-')) return null
  return {
    abs: `https://arxiv.org/abs/${citation.arxiv_id}`,
    pdf: `https://arxiv.org/pdf/${citation.arxiv_id}#page=${citation.page}`,
  }
}
