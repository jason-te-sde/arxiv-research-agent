import { describe, expect, it } from 'vitest'
import { parseSSE } from './sse'

function streamOf(...chunks: (string | Uint8Array)[]): ReadableStream<Uint8Array> {
  const encoder = new TextEncoder()
  return new ReadableStream({
    start(controller) {
      for (const chunk of chunks) {
        controller.enqueue(typeof chunk === 'string' ? encoder.encode(chunk) : chunk)
      }
      controller.close()
    },
  })
}

async function collect(stream: ReadableStream<Uint8Array>) {
  const out = []
  for await (const message of parseSSE(stream)) out.push(message)
  return out
}

describe('parseSSE', () => {
  it('parses named events', async () => {
    const messages = await collect(streamOf('event: step\ndata: {"a":1}\n\n'))
    expect(messages).toEqual([{ event: 'step', data: '{"a":1}' }])
  })

  it('parses events split mid-line and mid-character', async () => {
    const bytes = new TextEncoder().encode('event: token\ndata: {"text":"caf\u00e9"}\n\n')
    const cut = bytes.indexOf(0xa9) // the second byte of the two-byte "\u00e9"
    const messages = await collect(
      streamOf('ev', bytes.slice(2, 9), bytes.slice(9, cut), bytes.slice(cut)),
    )
    expect(messages).toEqual([{ event: 'token', data: '{"text":"caf\u00e9"}' }])
  })

  it('joins multi-line data with newlines', async () => {
    const messages = await collect(streamOf('data: one\ndata: two\n\n'))
    expect(messages).toEqual([{ event: 'message', data: 'one\ntwo' }])
  })

  it('ignores comments and pings', async () => {
    const messages = await collect(streamOf(': ping - 2026-12-22\n\n', 'event: final\ndata: {}\n\n'))
    expect(messages).toEqual([{ event: 'final', data: '{}' }])
  })

  it('handles CRLF line endings', async () => {
    const messages = await collect(streamOf('event: step\r\ndata: x\r\n\r\nevent: final\r\ndata: y\r\n\r\n'))
    expect(messages.map((m) => m.event)).toEqual(['step', 'final'])
  })

  it('keeps a CRLF split across chunks as one line break', async () => {
    const messages = await collect(streamOf('data: one\r', '\ndata: two\r\n\r\n'))
    expect(messages).toEqual([{ event: 'message', data: 'one\ntwo' }])
  })

  it('emits a last event that has no trailing blank line', async () => {
    const messages = await collect(streamOf('event: final\ndata: z'))
    expect(messages).toEqual([{ event: 'final', data: 'z' }])
  })
})
