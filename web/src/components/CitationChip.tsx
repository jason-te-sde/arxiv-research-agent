import { useCallback, useEffect, useId, useLayoutEffect, useRef, useState } from 'react'
import type { Citation } from '../api/types'
import { arxivLinks } from '../render/links'
import styles from './CitationChip.module.css'

const GAP = 8
const MARGIN = 12

/** A numbered citation that opens the cited passage, so a reader can check the claim
 * without leaving the answer. */
export function CitationChip({ n, citation }: { n: number; citation: Citation }) {
  const [open, setOpen] = useState(false)
  const [full, setFull] = useState(false)
  const [pos, setPos] = useState<{ top: number; left: number } | null>(null)
  const id = useId()
  const wrap = useRef<HTMLSpanElement>(null)
  const chip = useRef<HTMLButtonElement>(null)
  const panel = useRef<HTMLSpanElement>(null)
  const links = arxivLinks(citation)

  const close = useCallback((refocus: boolean) => {
    setOpen(false)
    setFull(false)
    if (refocus) chip.current?.focus()
  }, [])

  useEffect(() => {
    if (!open) return
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') close(true)
    }
    const onPointer = (e: PointerEvent) => {
      if (!wrap.current?.contains(e.target as Node)) close(false)
    }
    document.addEventListener('keydown', onKey)
    document.addEventListener('pointerdown', onPointer)
    return () => {
      document.removeEventListener('keydown', onKey)
      document.removeEventListener('pointerdown', onPointer)
    }
  }, [open, close])

  // Fixed coordinates keep the panel out of any scrolling box (a wide table) and
  // inside the viewport; it flips above the chip when there is no room below.
  // On a phone the stylesheet makes it a bottom sheet instead.
  const place = useCallback(() => {
    const anchor = chip.current?.getBoundingClientRect()
    const box = panel.current
    if (!anchor || !box || window.matchMedia?.('(max-width: 640px)').matches) {
      setPos(null)
      return
    }
    const { offsetWidth: w, offsetHeight: h } = box
    // The client box, not innerWidth/innerHeight: those include the scrollbars.
    const { clientWidth, clientHeight } = document.documentElement
    const left = Math.min(
      Math.max(anchor.left + anchor.width / 2 - w / 2, MARGIN),
      clientWidth - MARGIN - w,
    )
    const below = anchor.bottom + GAP
    const above = anchor.top - GAP - h
    const top = below + h > clientHeight - MARGIN && above > MARGIN ? above : below
    setPos({ top, left })
  }, [])

  useLayoutEffect(() => {
    if (open) place()
  }, [open, full, place])

  useEffect(() => {
    if (!open) return
    window.addEventListener('scroll', place, true)
    window.addEventListener('resize', place)
    return () => {
      window.removeEventListener('scroll', place, true)
      window.removeEventListener('resize', place)
    }
  }, [open, place])

  return (
    <span className={styles.wrap} ref={wrap}>
      <button
        ref={chip}
        type="button"
        className={styles.chip}
        aria-expanded={open}
        aria-controls={open ? id : undefined}
        aria-label={`Source ${n}: ${citation.title}, page ${citation.page}`}
        onClick={() => (open ? close(false) : setOpen(true))}
      >
        {n}
      </button>
      {open && (
        <span
          ref={panel}
          id={id}
          // A <dialog> may not sit inside the paragraph that holds the citation, and
          // an inline panel keeps the tab order: chip, then the panel's links.
          // oxlint-disable-next-line jsx-a11y/prefer-tag-over-role
          role="dialog"
          aria-label={`Source ${n}`}
          className={styles.panel}
          style={pos ?? undefined}
        >
          <span className={styles.head}>
            <span className={styles.title}>{citation.title}</span>
            <button
              type="button"
              className={styles.close}
              aria-label="Close source"
              onClick={() => close(true)}
            >
              ×
            </button>
          </span>
          <span className={styles.meta}>
            {links ? `arXiv ${citation.arxiv_id}` : 'Uploaded paper'} · page {citation.page}
          </span>
          <span className={styles.passage} data-full={full}>
            {citation.text}
          </span>
          <span className={styles.actions}>
            <button type="button" className={styles.more} onClick={() => setFull(!full)}>
              {full ? 'Show less' : 'Show full passage'}
            </button>
            {links && (
              <>
                <a href={links.abs} target="_blank" rel="noreferrer">
                  Abstract
                </a>
                <a href={links.pdf} target="_blank" rel="noreferrer">
                  PDF, page {citation.page}
                </a>
              </>
            )}
          </span>
        </span>
      )}
    </span>
  )
}
