import type { Step } from '../state/turn'
import { CheckIcon, CrossIcon, SearchIcon } from './icons'
import { doneLabel, liveLabel, seconds, stepCounts, stepDetail, topHit } from './steps'
import styles from './AgentSteps.module.css'

interface Props {
  steps: Step[]
  live: boolean
  /** Whether the run ended in an answer. */
  answered: boolean
  /** The whole run's time, once it has ended. */
  totalMs?: number
}

/** The agent's tool calls: open while it works, folded to one line when done. */
export function AgentSteps({ steps, live, answered, totalMs }: Props) {
  if (!steps.length) return null
  return (
    <details className={styles.steps} open={live || undefined}>
      <summary className={styles.summary}>
        <span>{live ? 'Working' : answered ? 'How the agent answered' : 'Agent steps'}</span>
        <span className={styles.counts}>
          {stepCounts(steps)}
          {totalMs !== undefined && ` · ${seconds(totalMs)}`}
        </span>
      </summary>
      <ol className={styles.list}>
        {steps.map((step, i) => {
          const running = step.endedAt === undefined
          const detail = stepDetail(step)
          const hit = topHit(step)
          return (
            <li key={i} className={styles.step} data-state={running ? 'running' : step.ok ? 'ok' : 'failed'}>
              <span className={styles.icon} aria-hidden="true">
                {running ? <SearchIcon /> : step.ok ? <CheckIcon /> : <CrossIcon />}
              </span>
              <span className={styles.body}>
                <span className={styles.label}>
                  {running ? liveLabel(step) : doneLabel(step)}
                  {!running && detail && <span className={styles.detail}> {detail}</span>}
                  {!running && !step.ok && <span className={styles.failed}> (failed)</span>}
                </span>
                {hit && <span className={styles.hit}>Top passage: {hit}</span>}
              </span>
              {!running && step.endedAt !== undefined && (
                <span className={styles.time}>{seconds(step.endedAt - step.startedAt)}</span>
              )}
            </li>
          )
        })}
      </ol>
    </details>
  )
}
