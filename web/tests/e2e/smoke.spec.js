// The harness itself, in a real browser: web/ is served, and the route mock
// answers the page's service calls and records what the page sent.
import { expect, test } from '@playwright/test';
import { loadFixture } from '../helpers/fixtures.js';
import { mockService } from '../helpers/mock-service.js';

// A same-origin page with no app script, so the mock records only what each
// test sends itself (the shell at / fetches /v1/presets on load).
const PAGE = '/tests/fixtures/subtitles/manifest.json';

test('web/ is served', async ({ page }) => {
  const response = await page.goto(PAGE);
  expect(response.status()).toBe(200);
});

test('the route mock answers the page and records the request body', async ({ page }) => {
  const service = await mockService(page, { subtitles: 'fr-translated-en.json' });
  await page.goto(PAGE);
  const answer = await page.evaluate(async () => {
    const form = new FormData();
    form.append('audio', new Blob([new Uint8Array([0x66, 0x4c, 0x61, 0x43])], { type: 'audio/flac' }), 'a.flac');
    const r = await fetch('/v1/subtitles', { method: 'POST', body: form, headers: { 'X-Demo-Code': 'demo-1' } });
    return { status: r.status, body: await r.json() };
  });
  expect(answer).toEqual({ status: 200, body: loadFixture('fr-translated-en.json').body });
  const [sent] = service.requests;
  expect(sent.method).toBe('POST');
  expect(sent.headers['x-demo-code']).toBe('demo-1');
  expect(sent.body.includes(Buffer.from('fLaC'))).toBe(true);
});

test('an error fixture comes back with its status', async ({ page }) => {
  await mockService(page, { subtitles: 'error-audio-too-long.json' });
  await page.goto(PAGE);
  const status = await page.evaluate(async () => (await fetch('/v1/subtitles', { method: 'POST' })).status);
  expect(status).toBe(422);
});

test('a request the service does not answer fails and is recorded', async ({ page }) => {
  const service = await mockService(page);
  await page.goto(PAGE);
  const failed = await page.evaluate(() => fetch('/v1/jobs').then(() => false, () => true));
  expect(failed).toBe(true);
  expect(service.unexpected.map((r) => r.path)).toEqual(['/v1/jobs']);
});
