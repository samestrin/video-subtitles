import { defineConfig, devices } from '@playwright/test';

const PORT = 4173;

// Browser tests in tests/e2e/, on Chromium and Firefox, against web/ served as
// static files. The service is never real: tests/helpers/mock-service.js
// answers /v1/ from the recorded fixtures.
export default defineConfig({
  testDir: 'tests/e2e',
  forbidOnly: !!process.env.CI,
  retries: 0,
  workers: process.env.CI ? 2 : 1,
  reporter: process.env.CI ? [['list'], ['github']] : 'list',
  use: {
    baseURL: `http://127.0.0.1:${PORT}`,
    trace: 'retain-on-failure',
  },
  projects: [
    { name: 'chromium', use: { ...devices['Desktop Chrome'] } },
    { name: 'firefox', use: { ...devices['Desktop Firefox'] } },
  ],
  webServer: {
    command: 'node tests/helpers/serve.js',
    url: `http://127.0.0.1:${PORT}/tests/fixtures/subtitles/manifest.json`,
    env: { PORT: String(PORT) },
    reuseExistingServer: !process.env.CI,
  },
});
