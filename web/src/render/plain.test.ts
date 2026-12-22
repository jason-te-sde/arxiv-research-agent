import { expect, it } from 'vitest'
import { reflexion, voyager } from '../test/fixtures'
import { answerAsText } from './plain'

it('replaces passage ids with numbers and lists the sources', () => {
  const answer = `A [${voyager.id}]. B [${reflexion.id}; 9999.99999v1#0].`
  expect(answerAsText(answer, [reflexion, voyager])).toBe(
    'A [1]. B [2][?].\n\nSources\n' +
      `[1] ${voyager.title}, p. 5, https://arxiv.org/abs/2305.16291v2\n` +
      `[2] ${reflexion.title}, p. 4, https://arxiv.org/abs/2303.11366v4`,
  )
})

it('leaves brackets that are not passage ids alone', () => {
  expect(answerAsText('See [issue #12] and [1].', [])).toBe('See [issue #12] and [1].')
})
