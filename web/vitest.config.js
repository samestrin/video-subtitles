import { defineConfig } from 'vitest/config';

// Logic tests only; the browser tests in tests/e2e/ run under Playwright.
export default defineConfig({
  test: {
    include: ['tests/unit/**/*.test.js'],
  },
});
