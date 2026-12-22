import { render, screen } from '@testing-library/react'
import { describe, expect, it } from 'vitest'
import { reflexion, voyager } from '../test/fixtures'
import { AnswerBody } from './AnswerBody'

const text = `**Voyager** verifies [${voyager.id}]; Reflexion reflects [${reflexion.id}; ${voyager.id}].

- one [9999.99999v1#0]
- two`

describe('AnswerBody', () => {
  it('numbers verified citations in order of appearance', () => {
    render(<AnswerBody text={text} citations={[reflexion, voyager]} unverified={['9999.99999v1#0']} />)
    const chips = screen.getAllByRole('button', { name: /^source/i })
    expect(chips.map((c) => c.textContent)).toEqual(['1', '2', '1'])
    expect(chips[1]).toHaveAccessibleName(/source 2: reflexion/i)
  })

  it('flags a citation the agent did not retrieve', () => {
    render(<AnswerBody text={text} citations={[reflexion, voyager]} unverified={['9999.99999v1#0']} />)
    expect(screen.getByLabelText(/unverified citation/i)).toBeInTheDocument()
  })

  it('shows neutral markers while citations are not known yet', () => {
    render(<AnswerBody text={text} citations={null} unverified={[]} />)
    expect(screen.queryAllByRole('button')).toHaveLength(0)
    expect(screen.getAllByLabelText(/citation, checked when the answer is complete/i)).toHaveLength(4)
  })

  it('renders lists and emphasis as elements', () => {
    const { container } = render(<AnswerBody text={text} citations={[]} unverified={[]} />)
    expect(container.querySelector('strong')).toHaveTextContent('Voyager')
    expect(container.querySelectorAll('li')).toHaveLength(2)
  })
})
