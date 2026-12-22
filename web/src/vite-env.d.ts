/// <reference types="vite/client" />

interface ImportMetaEnv {
  /** Base URL of the API, e.g. https://api.example.com; empty means same origin. */
  readonly VITE_API_URL?: string
  /** What the deployment tells visitors about where their questions go. */
  readonly VITE_DATA_NOTICE?: string
}
