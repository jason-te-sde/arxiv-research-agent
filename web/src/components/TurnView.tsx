import { useEffect, useState } from 'react'
import { AnswerBody } from '../render/AnswerBody'
import { answerAsText } from '../render/plain'
import { isLive, type Turn } from '../state/turn'
import { AgentSteps } from './AgentSteps'
import { CheckIcon, CopyIcon } from './icons'
import { SourcesPanel } from './SourcesPanel'
import { StatusLine } from './StatusLine'
import { TurnNotice } from './TurnNotice'
import styles from './TurnView.module.css'

function CopyButton({ text }: { text: string }) {
  const [copied, setCopied] = useState(false)
  useEffect(() => {
    if (!copied) return
    const timer = setTimeout(() => setCopied(false), 2000)
    return () => clearTimeout(timer)
  }, [copied])
  if (!navigator.clipboard) return null
  return (
    <button
      type="button"
      className={styles.tool}
      onClick={() => navigator.clipboard.writeText(text).then(() => setCopied(true))}
    >
      {copied ? <CheckIcon /> : <CopyIcon />}
      <span aria-live="polite">{copied ? 'Copied' : 'Copy answer'}</span>
    </button>
  )
}

export function TurnView({ turn, onRetry }: { turn: Turn; onRetry: () => void }) {
  const live = isLive(turn)
  const { final } = turn
  const answer = final ? final.answer : turn.draft
  const totalMs = turn.endedAt !== undefined ? turn.endedAt - turn.startedAt : undefined
  const headingId = `q-${turn.id}`

  return (
    <article id={turn.id} className={styles.turn} aria-labelledby={headingId} aria-busy={live}>
      <h2 id={headingId} className={styles.question}>
        {turn.question}
      </h2>
      {live && <StatusLine turn={turn} />}
      <AgentSteps
        steps={turn.steps}
        live={live}
        answered={final !== undefined}
        totalMs={live ? undefined : totalMs}
      />
      {answer && (
        <div className={styles.answer} data-streaming={live || undefined}>
          <AnswerBody
            text={answer}
            citations={final ? final.citations : null}
            unverified={final?.unverified_citations ?? []}
          />
        </div>
      )}
      <TurnNotice turn={turn} onRetry={onRetry} />
      {final && <SourcesPanel answer={final.answer} citations={final.citations} />}
      {final && final.answer && (
        <div className={styles.tools}>
          <CopyButton text={answerAsText(final.answer, final.citations)} />
        </div>
      )}
    </article>
  )
}
