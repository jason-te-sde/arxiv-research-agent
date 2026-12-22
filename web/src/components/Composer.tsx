import { type FormEvent, type KeyboardEvent, useEffect, useId, useLayoutEffect, useRef, useState } from 'react'
import { SendIcon, StopIcon } from './icons'
import styles from './Composer.module.css'

export const MAX_CHARS = 4000
const SHOW_COUNT_FROM = 3500
const format = new Intl.NumberFormat('en-US')

interface Props {
  busy: boolean
  followUp: boolean
  onAsk: (question: string) => void
  onStop: () => void
  /** Why asking is not possible right now, e.g. a rate-limit countdown. */
  blockedReason?: string
}

export function Composer({ busy, followUp, onAsk, onStop, blockedReason }: Props) {
  const [text, setText] = useState('')
  const box = useRef<HTMLTextAreaElement>(null)
  const hintId = useId()
  const question = text.trim()
  const tooLong = text.length > MAX_CHARS
  const canSend = !busy && !blockedReason && question.length > 0 && !tooLong

  // Grow with the text up to about eight lines, then scroll.
  useLayoutEffect(() => {
    const el = box.current
    if (!el) return
    el.style.height = ''
    // An empty box keeps its one-line height; a long placeholder must not grow it.
    if (text) el.style.height = `${Math.min(el.scrollHeight, 220)}px`
  }, [text])

  // "/" jumps to the box; Escape stops a running answer. On window, so an open
  // citation panel (a document listener) handles its own Escape first.
  useEffect(() => {
    const onKey = (e: globalThis.KeyboardEvent) => {
      if (e.defaultPrevented) return
      const typing = e.target instanceof HTMLElement && e.target.closest('input, textarea, [contenteditable]')
      if (e.key === '/' && !typing) {
        e.preventDefault()
        box.current?.focus()
      } else if (e.key === 'Escape' && busy) {
        onStop()
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [busy, onStop])

  const submit = (e?: FormEvent) => {
    e?.preventDefault()
    if (!canSend) return
    onAsk(question)
    setText('')
  }

  const onKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault()
      submit()
    }
  }

  const hint = tooLong
    ? `Questions can be up to ${format.format(MAX_CHARS)} characters.`
    : blockedReason

  return (
    <form className={styles.form} onSubmit={submit} id="composer">
      <div className={styles.field} data-invalid={tooLong || undefined}>
        <label htmlFor="question" className="visually-hidden">
          Question
        </label>
        <textarea
          ref={box}
          id="question"
          className={styles.box}
          rows={1}
          value={text}
          placeholder={followUp ? 'Ask a follow-up…' : 'Ask a question about LLM agents…'}
          onChange={(e) => setText(e.target.value)}
          onKeyDown={onKeyDown}
          aria-describedby={hint ? hintId : undefined}
          aria-invalid={tooLong || undefined}
          autoFocus
          enterKeyHint="send"
        />
        <div className={styles.side}>
          {text.length >= SHOW_COUNT_FROM && (
            <span className={styles.count} data-over={tooLong || undefined}>
              {format.format(text.length)} / {format.format(MAX_CHARS)}
            </span>
          )}
          {busy ? (
            <button type="button" className={styles.stop} onClick={onStop}>
              <StopIcon />
              <span>Stop</span>
            </button>
          ) : (
            <button type="submit" className={styles.send} disabled={!canSend} aria-label="Ask">
              <SendIcon />
            </button>
          )}
        </div>
      </div>
      {hint && (
        <p id={hintId} className={styles.hint} data-tone={tooLong ? 'danger' : 'warn'}>
          {hint}
        </p>
      )}
    </form>
  )
}
