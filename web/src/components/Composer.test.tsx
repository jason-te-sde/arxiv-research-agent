import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it, vi } from 'vitest'
import { Composer } from './Composer'

function setup(props: Partial<Parameters<typeof Composer>[0]> = {}) {
  const onAsk = vi.fn<(q: string) => void>()
  const onStop = vi.fn<() => void>()
  render(<Composer busy={false} followUp={false} onAsk={onAsk} onStop={onStop} {...props} />)
  return { onAsk, onStop, box: screen.getByRole('textbox', { name: /question/i }) }
}

describe('Composer', () => {
  it('sends the trimmed question on Enter and clears the box', async () => {
    const { onAsk, box } = setup()
    await userEvent.type(box, '  What is ReAct?  {Enter}')
    expect(onAsk).toHaveBeenCalledWith('What is ReAct?')
    expect(box).toHaveValue('')
  })

  it('adds a line on Shift+Enter instead of sending', async () => {
    const { onAsk, box } = setup()
    await userEvent.type(box, 'one{Shift>}{Enter}{/Shift}two')
    expect(onAsk).not.toHaveBeenCalled()
    expect(box).toHaveValue('one\ntwo')
  })

  it('cannot send an empty question', async () => {
    const { onAsk, box } = setup()
    await userEvent.type(box, '   {Enter}')
    expect(onAsk).not.toHaveBeenCalled()
    expect(screen.getByRole('button', { name: /^ask$/i })).toBeDisabled()
  })

  it('counts characters near the limit and blocks a question over it', async () => {
    const { onAsk, box } = setup()
    await userEvent.click(box)
    await userEvent.paste('x'.repeat(4001))
    expect(screen.getByText('4,001 / 4,000')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /^ask$/i })).toBeDisabled()
    await userEvent.keyboard('{Enter}')
    expect(onAsk).not.toHaveBeenCalled()
  })

  it('offers Stop while an answer streams, and Escape stops too', async () => {
    const { onStop } = setup({ busy: true })
    await userEvent.click(screen.getByRole('button', { name: /stop/i }))
    await userEvent.keyboard('{Escape}')
    expect(onStop).toHaveBeenCalledTimes(2)
  })

  it('explains why it is blocked', () => {
    setup({ blockedReason: 'Try again in 42 seconds.' })
    expect(screen.getByRole('button', { name: /^ask$/i })).toBeDisabled()
    expect(screen.getByText('Try again in 42 seconds.')).toBeInTheDocument()
  })
})
