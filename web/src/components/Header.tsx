import { GitHubIcon, LogoIcon, PlusIcon } from './icons'
import styles from './Header.module.css'

export const REPO_URL = 'https://github.com/jason-te-sde/arxiv-research-agent'

export function Header({ onReset }: { onReset?: () => void }) {
  return (
    <header className={styles.header}>
      <div className={styles.inner}>
        <a className={styles.brand} href="/">
          <span className={styles.mark}>
            <LogoIcon />
          </span>
          <span>arXiv Research Agent</span>
        </a>
        <nav className={styles.actions} aria-label="Site">
          {onReset && (
            <button type="button" className={styles.button} onClick={onReset}>
              <PlusIcon />
              <span>New conversation</span>
            </button>
          )}
          <a className={styles.icon} href={REPO_URL} target="_blank" rel="noreferrer" aria-label="Source code on GitHub">
            <GitHubIcon />
          </a>
        </nav>
      </div>
    </header>
  )
}
