/** Must match server `OFF_REFERENCES_APPEND_MARKER` in query_attachments.py */
export const OFF_UNDECLARED_FIGURES_MARKER = '模型未声明，检索图如下所示：'

/** Off-mode References figure lines: `- [a] im-…` / `* [aa] im-…` */
const FIGURE_REF_LINE_RE = /^\s*[-*]\s+\[[a-z]+\]\s+im-/i

export type OffUndeclaredFiguresSplit = {
  /** Content through the marker line (marker included). */
  beforeAndMarker: string
  /** Markdown list of `- [a] im-…` lines to show collapsed by default. */
  foldedLines: string
  /** Any trailing content after the figure list (often empty). */
  after: string
}

/**
 * Split assistant markdown so off-mode undeclared figure lines can be folded.
 * Returns null when the marker is absent, or present but no figure lines yet
 * (e.g. still streaming) — caller should render `content` unchanged.
 */
export function splitOffUndeclaredFigures(
  content: string
): OffUndeclaredFiguresSplit | null {
  const idx = content.indexOf(OFF_UNDECLARED_FIGURES_MARKER)
  if (idx < 0) {
    return null
  }

  const markerEnd = idx + OFF_UNDECLARED_FIGURES_MARKER.length
  const restRaw = content.slice(markerEnd)
  const leadingWs = restRaw.match(/^[ \t]*\r?\n/)
  const rest = leadingWs ? restRaw.slice(leadingWs[0].length) : restRaw

  const lines = rest.split('\n')
  let i = 0
  while (i < lines.length && lines[i].trim() === '') {
    i++
  }

  const folded: string[] = []
  while (i < lines.length && FIGURE_REF_LINE_RE.test(lines[i])) {
    folded.push(lines[i])
    i++
  }

  if (folded.length === 0) {
    return null
  }

  return {
    beforeAndMarker: content.slice(0, markerEnd),
    foldedLines: folded.join('\n'),
    after: lines.slice(i).join('\n')
  }
}
