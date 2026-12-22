import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it } from 'vitest'
import { reflexion } from '../test/fixtures'
import { CitationChip } from './CitationChip'

describe('CitationChip', () => {
  it('names the source it points to', () => {
    render(<CitationChip n={2} citation={reflexion} />)
    const chip = screen.getByRole('button', { name: /source 2: reflexion.*page 4/i })
    expect(chip).toHaveTextContent('2')
    expect(chip).toHaveAttribute('aria-expanded', 'false')
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument()
  })

  it('opens the passage with links to the paper', async () => {
    render(<CitationChip n={1} citation={reflexion} />)
    await userEvent.click(screen.getByRole('button', { name: /source 1/i }))
    const dialog = screen.getByRole('dialog', { name: /source 1/i })
    expect(dialog).toHaveTextContent('Reflexion: Language Agents')
    expect(dialog).toHaveTextContent('page 4')
    expect(dialog).toHaveTextContent('three distinct models')
    expect(screen.getByRole('link', { name: /abstract/i })).toHaveAttribute(
      'href',
      'https://arxiv.org/abs/2303.11366v4',
    )
    expect(screen.getByRole('link', { name: /pdf, page 4/i })).toHaveAttribute(
      'href',
      'https://arxiv.org/pdf/2303.11366v4#page=4',
    )
  })

  it('closes on Escape and returns focus to the chip', async () => {
    render(<CitationChip n={1} citation={reflexion} />)
    const chip = screen.getByRole('button', { name: /source 1/i })
    await userEvent.click(chip)
    await userEvent.keyboard('{Escape}')
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument()
    expect(chip).toHaveFocus()
  })

  it('closes on a click elsewhere', async () => {
    render(
      <p>
        outside <CitationChip n={1} citation={reflexion} />
      </p>,
    )
    await userEvent.click(screen.getByRole('button', { name: /source 1/i }))
    await userEvent.click(screen.getByText(/outside/))
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument()
  })

  it('has no arXiv links for an uploaded paper', async () => {
    const upload = { ...reflexion, id: 'local-0123456789ab#1', arxiv_id: 'local-0123456789ab' }
    render(<CitationChip n={1} citation={upload} />)
    await userEvent.click(screen.getByRole('button', { name: /source 1/i }))
    expect(screen.queryByRole('link')).not.toBeInTheDocument()
  })
})
