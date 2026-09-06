import { describe, expect, test } from 'bun:test'

import {
  OFF_UNDECLARED_FIGURES_MARKER,
  splitOffUndeclaredFigures
} from './offUndeclaredFigures'

describe('splitOffUndeclaredFigures', () => {
  test('returns null without marker', () => {
    expect(splitOffUndeclaredFigures('### References\n- [1] a.md')).toBeNull()
  })

  test('returns null when marker has no figure lines yet', () => {
    const content = `### References\n- [1] a.md\n\n${OFF_UNDECLARED_FIGURES_MARKER}`
    expect(splitOffUndeclaredFigures(content)).toBeNull()
  })

  test('splits marker and figure lines', () => {
    const content = [
      'Answer body.',
      '',
      '### References',
      '- [1] doc.md',
      '',
      OFF_UNDECLARED_FIGURES_MARKER,
      '- [a] im-abc-0001 | Name',
      '- [b] im-abc-0002'
    ].join('\n')

    const split = splitOffUndeclaredFigures(content)
    expect(split).not.toBeNull()
    expect(split!.beforeAndMarker.endsWith(OFF_UNDECLARED_FIGURES_MARKER)).toBe(
      true
    )
    expect(split!.beforeAndMarker).toContain('- [1] doc.md')
    expect(split!.foldedLines).toBe(
      '- [a] im-abc-0001 | Name\n- [b] im-abc-0002'
    )
    expect(split!.after).toBe('')
  })

  test('keeps trailing content after figure lines', () => {
    const content = [
      OFF_UNDECLARED_FIGURES_MARKER,
      '- [a] im-x-0001',
      '',
      '## Next'
    ].join('\n')

    const split = splitOffUndeclaredFigures(content)
    expect(split!.foldedLines).toBe('- [a] im-x-0001')
    expect(split!.after).toBe('\n## Next')
  })
})
