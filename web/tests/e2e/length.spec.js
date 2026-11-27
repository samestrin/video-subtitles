// The length check in a real browser: real WebM fixtures at both sides of
// each cap, read from the <video> metadata before anything is decoded or sent.
import { expect, test } from '@playwright/test';
import { mockService } from '../helpers/mock-service.js';

const UNREADABLE = 'The length of this video could not be read. Please choose another file.';

function fixture(name) {
  return new URL(`../fixtures/video/${name}`, import.meta.url).pathname;
}

async function openPage(page) {
  const service = await mockService(page);
  await page.goto('/');
  await expect(page.locator('#preset option')).toHaveCount(3);
  return service;
}

const CASES = [
  { preset: 'demo', secret: 'demo-1', seconds: 179, ok: true, cap: 180 },
  { preset: 'demo', secret: 'demo-1', seconds: 180, ok: true, cap: 180 },
  { preset: 'demo', secret: 'demo-1', seconds: 181, ok: false, cap: 180 },
  { preset: 'openai', secret: 'sk-test-1', seconds: 899, ok: true, cap: 900 },
  { preset: 'openai', secret: 'sk-test-1', seconds: 900, ok: true, cap: 900 },
  { preset: 'openai', secret: 'sk-test-1', seconds: 901, ok: false, cap: 900 },
];

for (const c of CASES) {
  test(`${c.seconds} s with ${c.preset === 'demo' ? 'a demo code' : 'a key'}: ${c.ok ? 'accept' : 'refuse'}`, async ({ page }) => {
    const service = await openPage(page);
    await page.selectOption('#preset', c.preset);
    await page.fill('#secret', c.secret);
    await page.setInputFiles('#video-file', fixture(`len-${c.seconds}.webm`));
    const status = page.locator('#status');
    await expect(status).toHaveAttribute('data-length-check', c.ok ? 'ok' : 'refused');
    const text = await status.textContent();
    // The plain message names both numbers.
    expect(text).toContain(`${c.seconds} s`);
    expect(text).toContain(`${c.cap} s`);
    // Nothing was decoded or sent: the only request is the preset list.
    expect(service.requests.map((r) => `${r.method} ${r.path}`)).toEqual(['GET /v1/presets']);
  });
}

test('changing the credential re-checks the same video against the other cap', async ({ page }) => {
  await openPage(page);
  await page.setInputFiles('#video-file', fixture('len-899.webm'));
  const status = page.locator('#status');
  await expect(status).toHaveAttribute('data-length-check', 'refused');
  await expect(status).toContainText('180 s');
  await page.selectOption('#preset', 'openai');
  await page.fill('#secret', 'sk-test-1');
  await expect(status).toHaveAttribute('data-length-check', 'ok');
  await expect(status).toContainText('900 s');
  // Clearing the key falls back to the stricter demo cap.
  await page.click('#clear');
  await expect(status).toHaveAttribute('data-length-check', 'refused');
  await expect(status).toContainText('180 s');
});

test('a key preset with no key yet is checked at the demo cap', async ({ page }) => {
  await openPage(page);
  await page.selectOption('#preset', 'openai');
  await page.setInputFiles('#video-file', fixture('len-181.webm'));
  const status = page.locator('#status');
  await expect(status).toHaveAttribute('data-length-check', 'refused');
  await expect(status).toContainText('180 s');
  await expect(status).toContainText('demo code');
});

test('a file whose length cannot be read is refused with a plain message', async ({ page }) => {
  const service = await openPage(page);
  await page.setInputFiles('#video-file', fixture('not-a-video.webm'));
  const status = page.locator('#status');
  await expect(status).toHaveAttribute('data-length-check', 'refused');
  await expect(status).toHaveText(UNREADABLE);
  expect(service.requests.filter((r) => r.method === 'POST')).toEqual([]);
});

test('clearing the file choice clears the length message', async ({ page }) => {
  await openPage(page);
  await page.setInputFiles('#video-file', fixture('len-181.webm'));
  const status = page.locator('#status');
  await expect(status).toHaveAttribute('data-length-check', 'refused');
  await page.setInputFiles('#video-file', []);
  await expect(status).toHaveText('');
  expect(await status.getAttribute('data-length-check')).toBeNull();
});