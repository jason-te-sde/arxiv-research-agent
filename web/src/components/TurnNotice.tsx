import type { ReactNode } from 'react'
import { REPO_URL } from './Header'
import { AlertIcon, ClockIcon, InfoIcon, RetryIcon } from './icons'
import { clockTime, formatWait } from '../render/time'
import { useNow } from '../state/useNow'
import type { Turn } from '../state/turn'
import styles from './TurnNotice.module.css'

const FALLBACK_REASONS: Record<string, string> = {
  budget_exhausted:
    'The agent used its step budget before finishing, so this answer is built directly from the passages it retrieved.',
  empty_answer:
    'The model returned an empty answer, so this one is built directly from the passages it retrieved.',
  ungrounded_answer:
    'The model answered without reading any passages, so this answer is built directly from the passages it retrieved.',
  model_error:
    'The model was unavailable, so this answer is built directly from the passages it retrieved.',
}

type Tone = 'info' | 'warn' | 'danger'

function Notice({ tone, children, action }: { tone: Tone; children: ReactNode; action?: ReactNode }) {
  const Icon = tone === 'info' ? InfoIcon : tone === 'warn' ? ClockIcon : AlertIcon
  return (
    <div className={styles.notice} data-tone={tone} role={tone === 'info' ? undefined : 'alert'}>
      <Icon className={styles.icon} />
      <div className={styles.text}>{children}</div>
      {action}
    </div>
  )
}

function RetryButton({ onRetry, label = 'Retry' }: { onRetry: () => void; label?: string }) {
  return (
    <button type="button" className={styles.action} onClick={onRetry}>
      <RetryIcon />
      {label}
    </button>
  )
}

function RateLimit({ turn, onRetry }: { turn: Turn; onRetry: () => void }) {
  const wait = turn.error && 'retryAfter' in turn.error ? (turn.error.retryAfter ?? 60) : 60
  const since = turn.endedAt ?? turn.startedAt
  const now = useNow(true)
  const left = Math.ceil(wait - (now - since) / 1000)
  if (left > 0) {
    // The alert's words stay fixed so screen readers announce them once; the
    // ticking number beside them is for the eye only.
    const at = clockTime(new Date(since + wait * 1000))
    return (
      <Notice
        tone="warn"
        action={
          <span className={styles.countdown} aria-hidden="true">
            {formatWait(left)}
          </span>
        }
      >
        Questions are coming in quickly from your network. You can ask again at {at}.
      </Notice>
    )
  }
  return (
    <Notice tone="info" action={<RetryButton onRetry={onRetry} label="Ask again" />}>
      You can ask again now.
    </Notice>
  )
}

function DailyLimit({ resetsAt, onRetry }: { resetsAt: Date; onRetry: () => void }) {
  const now = useNow(true, 30_000)
  const left = Math.ceil((resetsAt.getTime() - now) / 1000)
  if (left <= 0) {
    return (
      <Notice tone="info" action={<RetryButton onRetry={onRetry} label="Ask again" />}>
        The daily quota has reset. You can ask again now.
      </Notice>
    )
  }
  return (
    <Notice
      tone="warn"
      action={
        <span className={styles.countdown} aria-hidden="true">
          {formatWait(left)}
        </span>
      }
    >
      This demo has used today's question quota. It resets at {clockTime(resetsAt)} your time.
      You can also{' '}
      <a href={`${REPO_URL}#quick-start`} target="_blank" rel="noreferrer">
        run it yourself
      </a>{' '}
      with a local model.
    </Notice>
  )
}

/** What happened to a turn that did not end in a plain answer. */
export function TurnNotice({ turn, onRetry }: { turn: Turn; onRetry: () => void }) {
  const { status, error, final } = turn
  if (status === 'done' && final?.fallback) {
    const reason = FALLBACK_REASONS[final.reason ?? ''] ?? FALLBACK_REASONS.budget_exhausted
    return <Notice tone="info">{reason}</Notice>
  }
  if (status === 'stopped') {
    return (
      <Notice tone="info" action={<RetryButton onRetry={onRetry} />}>
        Stopped. {turn.draft ? 'The partial answer above is not checked.' : 'Nothing was answered.'}
      </Notice>
    )
  }
  if (status === 'limited' && error?.kind === 'rate_limited') {
    return <RateLimit turn={turn} onRetry={onRetry} />
  }
  if (status === 'limited' && error && 'resetsAt' in error && error.resetsAt) {
    return <DailyLimit resetsAt={error.resetsAt} onRetry={onRetry} />
  }
  if (status === 'failed' && error) {
    if (error.kind === 'invalid') {
      return <Notice tone="danger">The question was not accepted: {error.message}</Notice>
    }
    const message =
      error.kind === 'server'
        ? 'The agent failed unexpectedly. Trying again usually works.'
        : error.kind === 'http'
          ? `The service is unavailable right now (${error.status}). Try again in a moment.`
          : turn.firstEventAt
            ? 'The connection dropped before the answer finished.'
            : 'Could not reach the service. Check your connection, then retry.'
    return (
      <Notice tone="danger" action={<RetryButton onRetry={onRetry} />}>
        {message}
      </Notice>
    )
  }
  return null
}
