import { useCallback, useRef, useState } from 'react'
import { ApiError, ask } from '../api/client'
import { isLive, newTurn, type Turn, type TurnAction, turnReducer } from './turn'

function isAbort(error: unknown): boolean {
  return error instanceof DOMException && error.name === 'AbortError'
}

/** The conversation: its turns, the server session that threads follow-ups, and
 * the one request that may be running. */
export function useConversation() {
  const [turns, setTurns] = useState<Turn[]>([])
  const controller = useRef<AbortController | null>(null)
  const session = useRef<string | null>(null)
  const nextId = useRef(0)

  const update = useCallback((id: string, action: TurnAction) => {
    setTurns((all) => all.map((t) => (t.id === id ? turnReducer(t, action) : t)))
  }, [])

  const run = useCallback(
    async (id: string, question: string) => {
      const ctrl = new AbortController()
      controller.current = ctrl
      try {
        const opened = () => update(id, { type: 'opened', at: Date.now() })
        for await (const event of ask(question, session.current, ctrl.signal, opened)) {
          if (event.kind === 'final') session.current = event.session_id
          // The run is over at its final or error event; the next question need not
          // wait for the connection to close.
          if ((event.kind === 'final' || event.kind === 'error') && controller.current === ctrl) {
            controller.current = null
          }
          update(id, { type: 'event', event, at: Date.now() })
        }
        // The stream closed without a final answer: the connection ended early.
        const error = new ApiError('network', 'The connection closed before the answer finished.')
        update(id, { type: 'failed', error, at: Date.now() })
      } catch (error) {
        const at = Date.now()
        if (isAbort(error)) update(id, { type: 'stopped', at })
        else if (error instanceof ApiError) update(id, { type: 'failed', error, at })
        else update(id, { type: 'failed', error: new ApiError('network', 'Reading the answer failed.'), at })
      } finally {
        if (controller.current === ctrl) controller.current = null
      }
    },
    [update],
  )

  const askQuestion = useCallback(
    (question: string) => {
      if (controller.current) return
      nextId.current += 1
      const id = `t${nextId.current}`
      setTurns((all) => [...all, newTurn(id, question, Date.now())])
      void run(id, question)
    },
    [run],
  )

  const stop = useCallback(() => controller.current?.abort(), [])

  const retry = useCallback(
    (id: string) => {
      const turn = turns.find((t) => t.id === id)
      if (!turn || controller.current) return
      setTurns((all) => all.filter((t) => t.id !== id))
      askQuestion(turn.question)
    },
    [turns, askQuestion],
  )

  const reset = useCallback(() => {
    controller.current?.abort()
    controller.current = null
    session.current = null
    setTurns([])
  }, [])

  return { turns, busy: turns.some(isLive), ask: askQuestion, stop, retry, reset }
}
