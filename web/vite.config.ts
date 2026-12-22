/// <reference types="vitest/config" />
import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'
import { mockApi } from './dev/mockApi.ts'

export default defineConfig({
  plugins: [react(), mockApi()],
  build: {
    target: 'es2022',
    // One small app: a single chunk loads faster than a waterfall of tiny ones.
    modulePreload: { polyfill: false },
  },
  test: {
    environment: 'jsdom',
    setupFiles: ['./src/test/setup.ts'],
    css: { modules: { classNameStrategy: 'non-scoped' } },
    restoreMocks: true,
  },
})
