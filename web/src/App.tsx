import { useEffect, useRef, useState } from 'react'
import { health } from './api/client'
import type { Health } from './api/types'
import styles from './App.module.css'
import { Composer } from './components/Composer'
import { EmptyState } from './components/EmptyState'
import { Footer } from './components/Footer'
import { Header } from './components/Header'
import { TurnView } from './components/TurnView'
import { formatWait } from './render/time'
import { useConversation } from './state/useConversation'
import { useNow } from './state/useNow'

function useBlockedReason(turns: ReturnType<typeof useConversation>['turns']): string | undefined {
  const last = turns.at(-1)
  const limited = last?.status === 'limited' ? last : undefined
  const now = useNow(limited !== undefined, 1000)
  if (!limited?.error) return undefined
  if ('resetsAt' in limited.error && limited.error.resetsAt) {
    return limited.error.resetsAt.getTime() > now
      ? "Today's question quota is used up. It resets at 00:00 UTC."
      : undefined
  }
  const wait = 'retryAfter' in limited.error ? (limited.error.retryAfter ?? 0) : 0
  const left = Math.ceil(wait - (now - (limited.endedAt ?? limited.startedAt)) / 1000)
  return left > 0 ? `You can ask again in ${formatWait(left)}.` : undefined
}

export function App() {
  const { turns, busy, ask, stop, retry, reset } = useConversation()
  const [info, setInfo] = useState<Health | null>(null)
  const blockedReason = useBlockedReason(turns)
  const seen = useRef(0)

  // Also wakes a scaled-to-zero server while the visitor reads and types.
  useEffect(() => {
    health()
      .then(setInfo)
      .catch(() => setInfo(null))
  }, [])

  // Bring each new question to the top of the view.
  useEffect(() => {
    if (turns.length > seen.current) {
      const reduce = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches
      document
        .getElementById(turns[turns.length - 1].id)
        ?.scrollIntoView?.({ block: 'start', behavior: reduce ? 'auto' : 'smooth' })
    }
    seen.current = turns.length
  }, [turns])

  return (
    <div className={styles.app}>
      <a className={styles.skip} href="#question">
        Skip to the question box
      </a>
      <Header onReset={turns.length ? reset : undefined} />
      <main className={styles.main}>
        {turns.length === 0 ? (
          <EmptyState papers={info?.papers} model={info?.model} onAsk={ask} />
        ) : (
          <>
            <h1 className="visually-hidden">Conversation</h1>
            {turns.map((turn) => (
              <TurnView key={turn.id} turn={turn} onRetry={() => retry(turn.id)} />
            ))}
          </>
        )}
      </main>
      <div className={styles.dock}>
        <div className={styles.dockInner}>
          <Composer
            busy={busy}
            followUp={turns.length > 0}
            onAsk={ask}
            onStop={stop}
            blockedReason={blockedReason}
          />
          <Footer />
        </div>
      </div>
    </div>
  )
}
