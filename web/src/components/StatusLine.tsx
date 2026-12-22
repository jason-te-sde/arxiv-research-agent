import { isLive, type Turn } from '../state/turn'
import { useNow } from '../state/useNow'
import { liveLabel, seconds } from './steps'
import styles from './StatusLine.module.css'

export const COLD_START_MS = 4000

function phase(turn: Turn, now: number): string {
  if (turn.status === 'waiting') {
    // Once the service has answered, a quiet spell is the model thinking.
    if (turn.openedAt !== undefined) return 'Thinking…'
    return now - turn.startedAt < COLD_START_MS
      ? 'Connecting…'
      : 'Waking the server. The first question after a quiet spell can take up to half a minute.'
  }
  const active = turn.steps.findLast((s) => s.endedAt === undefined)
  if (active) return `${liveLabel(active)}…`
  return turn.draft ? 'Writing the answer…' : 'Thinking…'
}

/** What the agent is doing now. Only the phase is announced; the timer is not. */
export function StatusLine({ turn }: { turn: Turn }) {
  const now = useNow(isLive(turn))
  return (
    <div className={styles.status}>
      <span className={styles.pulse} aria-hidden="true" />
      <output className={styles.text}>{phase(turn, now)}</output>
      <span className={styles.time} aria-hidden="true">
        {seconds(now - turn.startedAt)}
      </span>
    </div>
  )
}
