export interface SSEMessage {
  event: string
  data: string
}

/**
 * Server-Sent Events from a fetch body. EventSource only speaks GET, and /query is
 * a POST, so the stream is parsed here: bytes are decoded as a stream (a character
 * can straddle two chunks), and an event ends at a blank line.
 */
export async function* parseSSE(body: ReadableStream<Uint8Array>): AsyncGenerator<SSEMessage> {
  const reader = body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''
  let event = 'message'
  let data: string[] = []

  function* dispatch(): Generator<SSEMessage> {
    if (data.length) yield { event, data: data.join('\n') }
    event = 'message'
    data = []
  }

  function* lines(text: string, final: boolean): Generator<SSEMessage> {
    buffer += text
    // A trailing "\r" may be half of a "\r\n" that the next chunk completes.
    const held = !final && buffer.endsWith('\r') ? '\r' : ''
    const parts = (held ? buffer.slice(0, -1) : buffer).split(/\r\n|\r|\n/)
    buffer = final ? '' : (parts.pop() ?? '') + held
    if (final && parts.at(-1) === '') parts.pop()
    for (const line of parts) {
      if (line === '') {
        yield* dispatch()
      } else if (!line.startsWith(':')) {
        const colon = line.indexOf(':')
        const field = colon === -1 ? line : line.slice(0, colon)
        const value = colon === -1 ? '' : line.slice(colon + 1).replace(/^ /, '')
        if (field === 'event') event = value
        else if (field === 'data') data.push(value)
      }
    }
  }

  try {
    for (;;) {
      const { done, value } = await reader.read()
      if (done) break
      yield* lines(decoder.decode(value, { stream: true }), false)
    }
    yield* lines(decoder.decode(), true)
    yield* dispatch()
  } finally {
    reader.releaseLock()
  }
}
