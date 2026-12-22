import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { expect, it, vi } from 'vitest'
import { EmptyState } from './EmptyState'
import { EXAMPLES } from './examples'

it('asks an example question in one click', async () => {
  const onAsk = vi.fn<(q: string) => void>()
  render(<EmptyState papers={65} onAsk={onAsk} />)
  expect(screen.getByText(/65 papers/)).toBeInTheDocument()
  await userEvent.click(screen.getByRole('button', { name: new RegExp(EXAMPLES[1].question) }))
  expect(onAsk).toHaveBeenCalledWith(EXAMPLES[1].question)
})
