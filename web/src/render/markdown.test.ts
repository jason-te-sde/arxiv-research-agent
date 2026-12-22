import { describe, expect, it } from 'vitest'
import { numberCitations, parseAnswer } from './markdown'

describe('parseAnswer', () => {
  it('splits paragraphs, headings and lists', () => {
    const blocks = parseAnswer('## Summary\n\nFirst line\ncontinues.\n\n- one\n- two\n\n1. a\n2. b')
    expect(blocks.map((b) => b.type)).toEqual(['heading', 'paragraph', 'list', 'list'])
    expect(blocks[0]).toMatchObject({ type: 'heading', level: 2 })
    expect(blocks[1]).toEqual({ type: 'paragraph', inlines: [{ type: 'text', text: 'First line\ncontinues.' }] })
    expect(blocks[2]).toMatchObject({ type: 'list', ordered: false, items: [{}, {}] })
    expect(blocks[3]).toMatchObject({ type: 'list', ordered: true, items: [{}, {}] })
  })

  it('keeps nested list depth', () => {
    const [list] = parseAnswer('- top\n  - nested\n- next')
    expect(list.type === 'list' && list.items.map((i) => i.depth)).toEqual([0, 1, 0])
  })

  it('parses fenced code verbatim', () => {
    const [code] = parseAnswer('```\nx = **1**\n```')
    expect(code).toEqual({ type: 'code', text: 'x = **1**' })
  })

  it('parses bold, italic and inline code', () => {
    const [p] = parseAnswer('**bold** and *it* and `code`')
    expect(p.type === 'paragraph' && p.inlines).toEqual([
      { type: 'strong', children: [{ type: 'text', text: 'bold' }] },
      { type: 'text', text: ' and ' },
      { type: 'em', children: [{ type: 'text', text: 'it' }] },
      { type: 'text', text: ' and ' },
      { type: 'code', text: 'code' },
    ])
  })

  it('groups ids in one bracket into one citation', () => {
    const [p] = parseAnswer('Acts [2210.03629v3#4; 2303.11366v4#2] well.')
    expect(p.type === 'paragraph' && p.inlines[1]).toEqual({
      type: 'cite',
      ids: ['2210.03629v3#4', '2303.11366v4#2'],
    })
  })

  it('accepts uploaded-paper ids', () => {
    const [p] = parseAnswer('see [local-0123456789ab#7]')
    expect(p.type === 'paragraph' && p.inlines[1]).toEqual({ type: 'cite', ids: ['local-0123456789ab#7'] })
  })

  it('leaves brackets that are not passage ids as text', () => {
    const [p] = parseAnswer('a list [1] and [see above]')
    expect(p.type === 'paragraph' && p.inlines).toEqual([{ type: 'text', text: 'a list [1] and [see above]' }])
  })

  it('makes http links but not script links', () => {
    const [p] = parseAnswer('[docs](https://arxiv.org/abs/2210.03629) [x](javascript:alert(1))')
    if (p.type !== 'paragraph') throw new Error('paragraph expected')
    expect(p.inlines[0]).toEqual({ type: 'link', href: 'https://arxiv.org/abs/2210.03629', children: [{ type: 'text', text: 'docs' }] })
    expect(p.inlines.some((i) => i.type === 'link' && i.href.startsWith('javascript'))).toBe(false)
  })

  it('parses a table', () => {
    const [table] = parseAnswer('| Method | Calls |\n| :--- | ---: |\n| ReAct | 3 |\n| ReWOO | 1 |')
    expect(table.type).toBe('table')
    if (table.type !== 'table') return
    expect(table.header).toEqual([[{ type: 'text', text: 'Method' }], [{ type: 'text', text: 'Calls' }]])
    expect(table.rows).toHaveLength(2)
    expect(table.rows[1][0]).toEqual([{ type: 'text', text: 'ReWOO' }])
  })

  it('treats an unclosed marker as text while the answer is still streaming', () => {
    const [p] = parseAnswer('so **far')
    expect(p.type === 'paragraph' && p.inlines).toEqual([{ type: 'text', text: 'so **far' }])
  })
})

describe('numberCitations', () => {
  it('numbers verified ids by first appearance', () => {
    const [a, b, c] = ['2210.03629v3#4', '2303.11366v4#7', '2305.16291v2#9']
    const blocks = parseAnswer(`B [${b}]. A [${a}; ${b}]. C [${c}].`)
    const numbers = numberCitations(blocks, new Set([a, b]))
    expect([...numbers.entries()]).toEqual([
      [b, 1],
      [a, 2],
    ])
  })

  it('finds citations inside lists, tables and emphasis', () => {
    const id = '2210.03629v3#4'
    const blocks = parseAnswer(`| a | b |\n| --- | --- |\n| x | **y [${id}]** |`)
    expect(numberCitations(blocks, new Set([id])).get(id)).toBe(1)
  })
})
