import { BookIcon, CheckIcon, InfoIcon, SearchIcon } from './icons'
import styles from './EmptyState.module.css'
import { EXAMPLES } from './examples'


const DATA_NOTICE =
  import.meta.env.VITE_DATA_NOTICE ??
  'Questions are sent to a hosted model provider, so leave out personal information.'

interface Props {
  papers?: number
  model?: string
  onAsk: (q: string) => void
}

export function EmptyState({ papers, model, onAsk }: Props) {
  const count = papers ?? 65
  return (
    <section className={styles.empty} aria-labelledby="empty-title">
      <h1 id="empty-title" className={styles.title}>
        Ask the research literature on LLM agents
      </h1>
      <p className={styles.lede}>
        Answers draw on {count} papers about agents, tool use, planning and retrieval. Every claim
        cites the passage it rests on, so you can open it and check.
      </p>
      <h2 className="visually-hidden">Example questions</h2>
      <ul className={styles.examples}>
        {EXAMPLES.map((e) => (
          <li key={e.question}>
            <button type="button" className={styles.example} onClick={() => onAsk(e.question)}>
              <span className={styles.kind} aria-hidden="true">
                {e.kind}
              </span>
              <span>{e.question}</span>
            </button>
          </li>
        ))}
      </ul>
      <h2 className={styles.howTitle}>How an answer is made</h2>
      <ol className={styles.how}>
        <li>
          <SearchIcon />
          <span>
            <strong>Retrieve.</strong> Embedding search over the papers, then a cross-encoder
            reranks the best passages.
          </span>
        </li>
        <li>
          <BookIcon />
          <span>
            <strong>Reason.</strong> An agent decides what to search, summarize or compare, and
            streams its steps as it works.
          </span>
        </li>
        <li>
          <CheckIcon />
          <span>
            <strong>Verify.</strong> Each citation is checked against the passages the agent
            actually retrieved.
          </span>
        </li>
      </ol>
      <p className={styles.about}>
        <InfoIcon />
        <span>
          {model ? `Answers are written by ${model}. ` : ''}
          {DATA_NOTICE}
        </span>
      </p>
    </section>
  )
}
